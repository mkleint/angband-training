package angband.training.bc;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;
import angband.training.Snapshot;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BcPolicyV2Test {

    private static Snapshot syntheticSnap(int step) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) {
            int v = switch (i) {
                case Snapshot.TURN -> step * 10;
                case Snapshot.DEPTH -> 1;
                case Snapshot.LEV -> 3;
                case Snapshot.CHP, Snapshot.MHP -> 30;
                case Snapshot.FOOD -> 5000;
                default -> 0;
            };
            b.putInt(v);
        }
        int px = 20 + step, py = 5;
        b.putShort((short) px).putShort((short) py);
        for (int y = 0; y < Snapshot.ROWS; y++) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                char ch = (x == px && y == py) ? '@' : (y == 0 && x < 5 ? "Hello".charAt(x) : '.');
                b.putChar(ch);
            }
        }
        b.position(b.position() + Snapshot.CELLS);
        // 4 empty panels
        for (int p = 0; p < Snapshot.PANELS; p++) {
            for (int i = 0; i < Snapshot.CELLS; i++) b.putChar(' ');
            b.position(b.position() + Snapshot.CELLS);
        }
        b.position(0);
        return Snapshot.read(b);
    }

    @Test
    void forwardMatchesStepByStepCoreAndDecode() {
        Device dev = Device.cpu();
        int steps = 4;
        Snapshot[] snaps = new Snapshot[steps];
        for (int t = 0; t < steps; t++) snaps[t] = syntheticSnap(t);

        try (Model model = Model.newInstance("bc", dev)) {
            BcPolicyV2 policy = new BcPolicyV2();
            model.setBlock(policy);
            NDManager root = model.getNDManager();
            policy.initialize(root, DataType.FLOAT32, BcPolicyV2.initShapes(1, steps));
            ParameterStore ps = new ParameterStore(root, false);

            Batch bSeq = new Batch(1, steps);
            ObservationEncoder.StepState st = new ObservationEncoder.StepState();
            for (int t = 0; t < steps; t++) {
                ObservationEncoder.encode(snaps[t], st, t == 0, bSeq, t);
                bSeq.reset[t] = (t == 0) ? 1 : 0;
                bSeq.actionIn[t * ActionCodec.MAX_LEN] = ActionCodec.BOS;
                st.update(snaps[t]);
            }

            float[] seqLogits;
            try (NDManager sub = root.newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, bSeq);
                NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDList out = policy.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false);
                seqLogits = out.get(0).toFloatArray();
            }

            ObservationEncoder.StepState st2 = new ObservationEncoder.StepState();
            float maxDiff = 0f;
            try (NDManager sm = root.newSubManager()) {
                NDArray h = sm.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c = sm.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                for (int t = 0; t < steps; t++) {
                    Batch b1 = new Batch(1, 1);
                    ObservationEncoder.encode(snaps[t], st2, t == 0, b1, 0);
                    b1.reset[0] = (t == 0) ? 1 : 0;
                    st2.update(snaps[t]);
                    try (NDManager sub = root.newSubManager()) {
                        NDList nd = BatchTensors.toNDList(sub, b1);
                        h.attach(sub);
                        c.attach(sub);
                        NDList core = policy.core(ps, BcPolicyV2.inputs(nd, nd.get(BatchTensors.ACTION_IN), h, c), false);
                        NDArray logits = policy.decode(ps, core.get(0), core.get(3), core.get(4),
                                sub.create(new long[] {ActionCodec.BOS}, new Shape(1, 1)), false);
                        float[] l = logits.toFloatArray();
                        for (int v = 0; v < ActionCodec.VOCAB; v++) {
                            maxDiff = Math.max(maxDiff, Math.abs(l[v] - seqLogits[t * ActionCodec.VOCAB + v]));
                        }
                        NDArray nh = core.get(1), nc = core.get(2);
                        nh.attach(sm);
                        nc.attach(sm);
                        h = nh;
                        c = nc;
                    }
                }
            }
            float finalDiff = maxDiff;
            assertTrue(finalDiff < 1e-4f, () -> "forward vs step-by-step logit diff too large: " + finalDiff);
        }
    }

    @Test
    void inferenceLoopDoesNotLeakManagedArrays() {
        Device dev = Device.cpu();
        int parallel = 2;
        try (Model model = Model.newInstance("bc", dev);
             NDManager stateManager = model.getNDManager().newSubManager()) {
            BcPolicyV2 policy = new BcPolicyV2();
            model.setBlock(policy);
            NDManager root = model.getNDManager();
            policy.initialize(root, DataType.FLOAT32, BcPolicyV2.initShapes(parallel, 1));
            ParameterStore ps = new ParameterStore(root, false);

            NDArray h = stateManager.zeros(new Shape(parallel, BcPolicyV2.HIDDEN));
            NDArray c = stateManager.zeros(new Shape(parallel, BcPolicyV2.HIDDEN));
            int rootAfterFirst = -1;
            int stateAfterFirst = -1;

            for (int step = 1; step <= 8; step++) {
                try (NDManager sub = root.newSubManager()) {
                    Batch b = new Batch(parallel, 1);
                    NDList nd = BatchTensors.toNDList(sub, b);
                    h.attach(sub);
                    c.attach(sub);
                    NDList core = policy.core(ps, BcPolicyV2.inputs(nd, nd.get(BatchTensors.ACTION_IN), h, c), false);
                    for (int k = 0; k < 2; k++) {
                        long[] in = new long[parallel * (k + 1)];
                        NDArray logits = policy.decode(ps, core.get(0), core.get(3), core.get(4),
                                sub.create(in, new Shape(parallel, k + 1)), false).get(":, " + k + ", :");
                        logits.toFloatArray();
                    }
                    NDArray nh = core.get(1), nc = core.get(2);
                    nh.attach(stateManager);
                    nc.attach(stateManager);
                    h = nh;
                    c = nc;
                }
                if (step == 1) {
                    rootAfterFirst = root.getManagedArrays().size();
                    stateAfterFirst = stateManager.getManagedArrays().size();
                } else {
                    assertEquals(rootAfterFirst, root.getManagedArrays().size(), "root NDManager leaked at step " + step);
                    assertEquals(stateAfterFirst, stateManager.getManagedArrays().size(), "state NDManager leaked at step " + step);
                }
            }
        }
    }
}
