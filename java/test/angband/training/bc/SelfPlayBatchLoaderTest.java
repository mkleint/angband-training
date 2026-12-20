package angband.training.bc;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.Trainer;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import angband.training.Snapshot;
import angband.training.TraceWriter;
import angband.training.rl.RlSidecar;
import angband.training.rl.ValueHead;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SelfPlayBatchLoaderTest {

    private static Snapshot makeSnap(int turn, int depth, int clvl) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.CHP] = 10;
        stats[Snapshot.MHP] = 30;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 8000;
        for (int s : stats) b.putInt(s);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (int i = 0; i < Snapshot.CELLS; i++) b.putChar(i == 5 * 80 + 20 ? '@' : ' ');
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void selfPlayLanesLoadSidecarWeightsAndReturnsWhileOfflineLanesStayNeutral(@TempDir Path dir) throws Exception {
        Path offline = dir.resolve("offline.btr");
        Path sp = dir.resolve("worker-00.btr");

        // Offline file: life 0 (30 records -> trimmed by deathTail=50), life 1 (100 records)
        try (TraceWriter w = new TraceWriter(offline)) {
            for (int i = 0; i < 30; i++) w.write(0, makeSnap(i + 1, 1, 1), new int[] {'6'}, 0);
            for (int i = 0; i < 100; i++) w.write(1, makeSnap(i + 1, 5, 6), new int[] {'4'}, 0);
        }

        // Self-play file + .rlw sidecar: 10 survived steps (weight=2.5, R=+8.0) + 10 fatal steps (weight=0.0, R=-3.0)
        try (TraceWriter w = new TraceWriter(sp);
             RlSidecar.Writer rw = new RlSidecar.Writer(RlSidecar.forTrace(sp))) {
            for (int i = 0; i < 10; i++) {
                long seq = w.write(0, makeSnap(i + 1, 1, 2), new int[] {'2'}, 0);
                rw.write(seq, 2.5f, 8.0f);
            }
            for (int i = 0; i < 10; i++) {
                long seq = w.write(0, makeSnap(20 + i, 2, 2), new int[] {'8'}, 0);
                rw.write(seq, 0.0f, -3.0f);
            }
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(offline), List.of(sp), 0.5f, 4, 8, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            assertEquals(2, loader.selfplayLanes(), "expected 2/4 self-play lanes");

            boolean sawSurvived = false, sawFatal = false, sawOffline = false;
            for (int b = 0; b < 8; b++) {
                Batch batch = loader.next();
                for (int lane = 0; lane < 4; lane++) {
                    for (int t = 0; t < 8; t++) {
                        int idx = lane * 8 + t;
                        if (lane < 2) {
                            assertEquals(1.0f, batch.rlValueMask[idx], 1e-6f,
                                    "all sidecar-backed self-play steps should train critic V(s)");
                            if (Math.abs(batch.actionWeight[idx] - 2.5f) < 1e-4f
                                    && Math.abs(batch.rlReturn[idx] - 8.0f) < 1e-4f) {
                                sawSurvived = true;
                            }
                            if (batch.actionWeight[idx] == 0.0f
                                    && Math.abs(batch.rlReturn[idx] - (-3.0f)) < 1e-4f) {
                                sawFatal = true;
                            }
                        } else {
                            assertEquals(0.0f, batch.rlValueMask[idx], 1e-6f,
                                    "offline replay lanes must have rlValueMask == 0");
                            assertEquals(1.0f, batch.actionWeight[idx], 1e-6f);
                            sawOffline = true;
                        }
                    }
                }
            }
            assertTrue(sawSurvived, "expected survived self-play steps with restWeight=2.5 and R=+8.0");
            assertTrue(sawFatal, "expected fatal self-play steps with restWeight=0.0 and R=-3.0 preserved for critic");
            assertTrue(sawOffline, "expected offline anchor steps");
            assertTrue(loader.filterReport().contains("selfplay-lanes: 2/4"));
        }
    }

    @Test
    void valueHeadTrainsOnDetachedCoreContextWithHuberLoss() {
        Device dev = Device.cpu();
        try (Model polModel = Model.newInstance("bc", dev);
             Model valModel = Model.newInstance("val", dev)) {
            BcPolicyV2 policy = new BcPolicyV2();
            policy.setReturnContext(true);
            polModel.setBlock(policy);
            valModel.setBlock(new ValueHead());

            DefaultTrainingConfig valCfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(1e-2f)).build())
                    .optDevices(new Device[] {dev});
            try (Trainer valTrainer = valModel.newTrainer(valCfg)) {
                valTrainer.initialize(ValueHead.initShapes());
                NDManager mgr = valTrainer.getManager();
                NDArray fakeCtx = mgr.randomUniform(-1f, 1f, new Shape(8, BcPolicyV2.HIDDEN));
                NDArray target = mgr.create(new float[] {10f, 10f, 10f, 10f, -2f, -2f, -2f, -2f});
                NDArray mask = mgr.create(new float[] {1f, 1f, 1f, 1f, 1f, 1f, 0f, 0f});

                float firstLoss = 0f, lastLoss = 0f;
                for (int step = 0; step < 30; step++) {
                    try (NDManager sub = mgr.newSubManager()) {
                        NDArray c = fakeCtx.duplicate();
                        c.attach(sub);
                        NDArray t = target.duplicate();
                        t.attach(sub);
                        NDArray m = mask.duplicate();
                        m.attach(sub);
                        try (GradientCollector gc = valTrainer.newGradientCollector()) {
                            NDArray pred = valTrainer.forward(new NDList(c)).singletonOrThrow();
                            NDArray[] out = ValueHead.huberLoss(pred, t, m, 5.0f);
                            gc.backward(out[0]);
                            float l = out[0].getFloat();
                            if (step == 0) firstLoss = l;
                            lastLoss = l;
                        }
                        valTrainer.step();
                    }
                }
                assertTrue(lastLoss < firstLoss * 0.25f,
                        "ValueHead Huber loss should drop cleanly: first=" + firstLoss + " last=" + lastLoss);
            }
        }
    }
}
