package angband.training.bc;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.Parameter;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import ai.djl.training.Trainer;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import angband.training.Snapshot;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BcPolicyV2Test {

    private static Snapshot syntheticSnap(int step) {
        return syntheticSnap(step, null);
    }

    private static Snapshot syntheticSnap(int step, String row23) {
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
                char ch;
                if (y == Snapshot.ROWS - 1 && row23 != null && x < row23.length()) {
                    ch = row23.charAt(x);
                } else if (x == px && y == py) {
                    ch = '@';
                } else if (y == 0 && x < 5) {
                    ch = "Hello".charAt(x);
                } else {
                    ch = '.';
                }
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

    @Test
    void widensLegacyStats35CheckpointWithBitIdenticalLogitsAndLearnableColumns() throws Exception {
        Device dev = Device.cpu();
        int legacyCols = BcPolicyV2.LEGACY_STATS_35 + 2 * BcPolicyV2.CAT_DIM; // 59
        int newCols = ObservationEncoder.STATS + 2 * BcPolicyV2.CAT_DIM;      // 65
        int insertAt = BcPolicyV2.LEGACY_LF_INSERT_COL;                       // 31
        int lfLen = 3; // new lf_* columns
        int breederLen = 3; // new breeder columns at BREEDER_OFFSET (38)

        Snapshot snapNoLf = syntheticSnap(0, "             Light 2");
        Snapshot snapOmens = syntheticSnap(0, "             LF:9-5 Light 2");

        Batch bNoLf = new Batch(1, 1);
        ObservationEncoder.encode(snapNoLf, null, true, bNoLf, 0);
        bNoLf.reset[0] = 1;
        bNoLf.actionIn[0] = ActionCodec.BOS;

        Batch bOmens = new Batch(1, 1);
        ObservationEncoder.encode(snapOmens, null, true, bOmens, 0);
        bOmens.reset[0] = 1;
        bOmens.actionIn[0] = ActionCodec.BOS;

        byte[] legacyBytes;
        float[] refLogits;
        float[] legacyWeightVals;

        // 1. Create a reference model with zero LF columns, capture its exact logits, then serialize
        //    a genuine legacy stats=35 (59-col) checkpoint stream.
        try (Model refModel = Model.newInstance("bc-ref", dev)) {
            BcPolicyV2 ref = new BcPolicyV2();
            refModel.setBlock(ref);
            NDManager m = refModel.getNDManager();
            ref.initialize(m, DataType.FLOAT32, BcPolicyV2.initShapes(1, 1));

            Block statsNet = ref.statsNetBlock();
            Parameter weightParam = statsNet.getChildren().valueAt(0).getDirectParameters().get("weight");
            int rows = Math.toIntExact(weightParam.getArray().getShape().get(0));
            float[] fullW = weightParam.getArray().toFloatArray();
            legacyWeightVals = new float[rows * legacyCols];
            for (int r = 0; r < rows; r++) {
                int dst = r * legacyCols;
                int src = r * newCols;
                // legacy[0..31) = new[0..31); legacy[31..35) = new[34..38); legacy[35..59) = new[41..65)
                System.arraycopy(fullW, src, legacyWeightVals, dst, insertAt);
                System.arraycopy(fullW, src + insertAt + lfLen, legacyWeightVals, dst + insertAt,
                        BcPolicyV2.LEGACY_STATS_35 - insertAt);
                System.arraycopy(fullW, src + ObservationEncoder.BREEDER_OFFSET + breederLen,
                        legacyWeightVals, dst + BcPolicyV2.LEGACY_STATS_35, 2 * BcPolicyV2.CAT_DIM);
                for (int k = 0; k < lfLen; k++) fullW[src + insertAt + k] = 0f;
                for (int k = 0; k < breederLen; k++) fullW[src + ObservationEncoder.BREEDER_OFFSET + k] = 0f;
            }
            weightParam.getArray().set(fullW);

            ParameterStore ps = new ParameterStore(m, false);
            try (NDManager sub = m.newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, bNoLf);
                NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                refLogits = ref.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false).get(0).toFloatArray();
            }

            // Replace statsNet's first Linear weight with the 59-col legacy matrix & metadata, then save.
            byte[] encodedLegacyParam;
            try (NDManager sub = m.newSubManager()) {
                NDArray arr = sub.create(legacyWeightVals, new Shape(rows, legacyCols));
                arr.setName(weightParam.getName());
                ByteArrayOutputStream pBaos = new ByteArrayOutputStream();
                try (DataOutputStream dos = new DataOutputStream(pBaos)) {
                    dos.writeChar('P');
                    dos.writeByte(1);
                    dos.writeUTF(weightParam.getName());
                    dos.write(arr.encode());
                }
                encodedLegacyParam = pBaos.toByteArray();
            }
            weightParam.getArray().close();
            weightParam.load(m, new DataInputStream(new ByteArrayInputStream(encodedLegacyParam)));
            statsNet.initialize(m, DataType.FLOAT32, new Shape(1, legacyCols));

            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            ref.saveParameters(new DataOutputStream(baos));
            legacyBytes = baos.toByteArray();
        }

        // 2. Load the legacy stats=35 stream into a fresh BcPolicyV2: must auto-widen to 65 cols,
        //    match reference logits bit-identically regardless of LF, round-trip cleanly, and learn.
        byte[] resavedBytes;
        try (Model loaded = Model.newInstance("bc-loaded", dev)) {
            BcPolicyV2 policy = new BcPolicyV2();
            loaded.setBlock(policy);
            NDManager m = loaded.getNDManager();
            policy.loadParameters(m, new DataInputStream(new ByteArrayInputStream(legacyBytes)));
            assertEquals(35, policy.widenedFromStats());

            Block statsNet = policy.statsNetBlock();
            Parameter weightParam = statsNet.getChildren().valueAt(0).getDirectParameters().get("weight");
            Shape s = weightParam.getArray().getShape();
            assertEquals(new Shape(192, newCols), s);

            float[] widened = weightParam.getArray().toFloatArray();
            for (int r = 0; r < 192; r++) {
                int wOff = r * newCols;
                int lOff = r * legacyCols;
                for (int c = 0; c < insertAt; c++) {
                    assertEquals(legacyWeightVals[lOff + c], widened[wOff + c]);
                }
                for (int k = 0; k < lfLen; k++) {
                    assertEquals(0f, widened[wOff + insertAt + k], "new LF columns must be zero");
                }
                for (int c = insertAt; c < BcPolicyV2.LEGACY_STATS_35; c++) {
                    assertEquals(legacyWeightVals[lOff + c], widened[wOff + c + lfLen]);
                }
                for (int k = 0; k < breederLen; k++) {
                    assertEquals(0f, widened[wOff + ObservationEncoder.BREEDER_OFFSET + k],
                            "new breeder columns must be zero");
                }
                for (int c = BcPolicyV2.LEGACY_STATS_35; c < legacyCols; c++) {
                    assertEquals(legacyWeightVals[lOff + c],
                            widened[wOff + ObservationEncoder.BREEDER_OFFSET + breederLen + (c - BcPolicyV2.LEGACY_STATS_35)]);
                }
            }

            ParameterStore ps = new ParameterStore(m, false);
            for (Batch batch : new Batch[] {bNoLf, bOmens}) {
                try (NDManager sub = m.newSubManager()) {
                    NDList nd = BatchTensors.toNDList(sub, batch);
                    NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                    NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                    NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                    float[] got = policy.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false).get(0).toFloatArray();
                    float maxDiff = 0f;
                    for (int i = 0; i < refLogits.length; i++) {
                        maxDiff = Math.max(maxDiff, Math.abs(got[i] - refLogits[i]));
                    }
                    float fd = maxDiff;
                    assertTrue(fd < 1e-6f, () -> "widened logits diverged from legacy reference: " + fd);
                }
            }

            // Re-save the widened checkpoint so we can verify native stats=41 reload.
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            policy.saveParameters(new DataOutputStream(baos));
            resavedBytes = baos.toByteArray();

            // Verify gradients flow into all 3 newly widened LF columns on the very first training step.
            DefaultTrainingConfig cfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optOptimizer(Optimizer.sgd().setLearningRateTracker(Tracker.fixed(1e-2f)).build())
                    .optDevices(new Device[] {dev});
            try (Trainer trainer = loaded.newTrainer(cfg)) {
                trainer.initialize(BcPolicyV2.initShapes(1, 1));
                try (NDManager sub = trainer.getManager().newSubManager()) {
                    NDList nd = BatchTensors.toNDList(sub, bOmens);
                    NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                    NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                    NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                    try (GradientCollector gc = trainer.newGradientCollector()) {
                        NDArray logits = trainer.forward(BcPolicyV2.inputs(nd, ain, h0, c0)).get(0);
                        gc.backward(logits.mul(logits).mean());
                    }
                    trainer.step();
                }
            }
            float[] afterStep = weightParam.getArray().toFloatArray();
            for (int k = 0; k < lfLen; k++) {
                float maxAbs = 0f;
                for (int r = 0; r < 192; r++) {
                    maxAbs = Math.max(maxAbs, Math.abs(afterStep[r * newCols + insertAt + k]));
                }
                int col = k;
                float ma = maxAbs;
                assertTrue(ma > 0f, () -> "widened LF column " + col + " did not receive gradients");
            }
        }

        // 3. Reloading the re-saved stats=41 checkpoint loads natively without widening.
        try (Model nativeModel = Model.newInstance("bc-native", dev)) {
            BcPolicyV2 policy = new BcPolicyV2();
            nativeModel.setBlock(policy);
            NDManager m = nativeModel.getNDManager();
            policy.loadParameters(m, new DataInputStream(new ByteArrayInputStream(resavedBytes)));
            assertEquals(0, policy.widenedFromStats());

            ParameterStore ps = new ParameterStore(m, false);
            try (NDManager sub = m.newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, bOmens);
                NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                float[] got = policy.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false).get(0).toFloatArray();
                for (int i = 0; i < refLogits.length; i++) {
                    assertEquals(refLogits[i], got[i], 1e-6f);
                }
            }
        }
    }

    @Test
    void widenStatsWeightMaps35And38To41WithZeroedNewColumns() {
        int rows = 2;
        // 35 -> 41 (59 -> 65 cols)
        float[] old35 = new float[rows * 59];
        for (int i = 0; i < old35.length; i++) old35[i] = i + 1;
        float[] new41 = new float[rows * 65];
        BcPolicyV2.widenStatsWeight(old35, rows, 59, new41, 65);
        for (int r = 0; r < rows; r++) {
            int s = r * 59, d = r * 65;
            for (int c = 0; c < 31; c++) assertEquals(old35[s + c], new41[d + c]);
            for (int c = 31; c < 34; c++) assertEquals(0f, new41[d + c]);
            for (int c = 31; c < 35; c++) assertEquals(old35[s + c], new41[d + c + 3]);
            for (int c = 38; c < 41; c++) assertEquals(0f, new41[d + c]);
            for (int c = 35; c < 59; c++) assertEquals(old35[s + c], new41[d + 41 + (c - 35)]);
        }
        // 38 -> 41 (62 -> 65 cols)
        float[] old38 = new float[rows * 62];
        for (int i = 0; i < old38.length; i++) old38[i] = 100 + i;
        float[] widened = new float[rows * 65];
        BcPolicyV2.widenStatsWeight(old38, rows, 62, widened, 65);
        for (int r = 0; r < rows; r++) {
            int s = r * 62, d = r * 65;
            for (int c = 0; c < 38; c++) assertEquals(old38[s + c], widened[d + c]);
            for (int c = 38; c < 41; c++) assertEquals(0f, widened[d + c]);
            for (int c = 38; c < 62; c++) assertEquals(old38[s + c], widened[d + 41 + (c - 38)]);
        }
    }

    private static Snapshot syntheticBreederSnap() {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) {
            b.putInt(switch (i) {
                case Snapshot.DEPTH -> 1;
                case Snapshot.LEV -> 3;
                case Snapshot.CHP, Snapshot.MHP -> 30;
                case Snapshot.FOOD -> 5000;
                default -> 0;
            });
        }
        b.putShort((short) 20).putShort((short) 5);
        for (int y = 0; y < Snapshot.ROWS; y++) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                b.putChar((x == 20 && y == 5) ? '@' : '.');
            }
        }
        b.position(b.position() + Snapshot.CELLS);
        // All panel chars first, then all panel attrs (Snapshot layout, not interleaved).
        for (int p = 0; p < Snapshot.PANELS; p++) {
            for (int i = 0; i < Snapshot.CELLS; i++) {
                String row = (p == Snapshot.MONLIST && i / Snapshot.COLS == 0)
                        ? "You can see 4 monsters:"
                        : (p == Snapshot.MONLIST && i / Snapshot.COLS == 1)
                                ? "w   4 white worm masses"
                                : " ";
                b.putChar(i % Snapshot.COLS < row.length() ? row.charAt(i % Snapshot.COLS) : ' ');
            }
        }
        b.position(b.position() + Snapshot.PANELS * Snapshot.CELLS);
        b.position(0);
        return Snapshot.read(b);
    }

    @Test
    void widensLegacyStats38CheckpointWithBitIdenticalLogits() throws Exception {
        Device dev = Device.cpu();
        int legacyCols = BcPolicyV2.LEGACY_STATS_38 + 2 * BcPolicyV2.CAT_DIM; // 62
        int newCols = ObservationEncoder.STATS + 2 * BcPolicyV2.CAT_DIM;      // 65
        Batch batch = new Batch(1, 1);
        ObservationEncoder.encode(syntheticBreederSnap(), null, true, batch, 0);
        batch.reset[0] = 1;
        batch.actionIn[0] = ActionCodec.BOS;
        assertTrue(batch.stats[ObservationEncoder.BREEDER_OFFSET] > 0f,
                "breeder snapshot must produce non-zero breeder features");

        byte[] legacyBytes;
        float[] refLogits;
        float[] legacyWeightVals;
        try (Model refModel = Model.newInstance("bc-ref38", dev)) {
            BcPolicyV2 ref = new BcPolicyV2();
            refModel.setBlock(ref);
            NDManager m = refModel.getNDManager();
            ref.initialize(m, DataType.FLOAT32, BcPolicyV2.initShapes(1, 1));
            Block statsNet = ref.statsNetBlock();
            Parameter weightParam = statsNet.getChildren().valueAt(0).getDirectParameters().get("weight");
            int rows = Math.toIntExact(weightParam.getArray().getShape().get(0));
            float[] fullW = weightParam.getArray().toFloatArray();
            legacyWeightVals = new float[rows * legacyCols];
            for (int r = 0; r < rows; r++) {
                int src = r * newCols, dst = r * legacyCols;
                System.arraycopy(fullW, src, legacyWeightVals, dst, BcPolicyV2.BREEDER_INSERT_COL);
                System.arraycopy(fullW, src + ObservationEncoder.BREEDER_OFFSET + 3,
                        legacyWeightVals, dst + BcPolicyV2.BREEDER_INSERT_COL, 2 * BcPolicyV2.CAT_DIM);
                for (int k = 0; k < 3; k++) fullW[src + ObservationEncoder.BREEDER_OFFSET + k] = 0f;
            }
            weightParam.getArray().set(fullW);
            ParameterStore ps = new ParameterStore(m, false);
            try (NDManager sub = m.newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, batch);
                NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                refLogits = ref.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false).get(0).toFloatArray();
            }
            byte[] encodedLegacyParam;
            try (NDManager sub = m.newSubManager()) {
                NDArray arr = sub.create(legacyWeightVals, new Shape(rows, legacyCols));
                arr.setName(weightParam.getName());
                ByteArrayOutputStream pBaos = new ByteArrayOutputStream();
                try (DataOutputStream dos = new DataOutputStream(pBaos)) {
                    dos.writeChar('P');
                    dos.writeByte(1);
                    dos.writeUTF(weightParam.getName());
                    dos.write(arr.encode());
                }
                encodedLegacyParam = pBaos.toByteArray();
            }
            weightParam.getArray().close();
            weightParam.load(m, new DataInputStream(new ByteArrayInputStream(encodedLegacyParam)));
            statsNet.initialize(m, DataType.FLOAT32, new Shape(1, legacyCols));
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            ref.saveParameters(new DataOutputStream(baos));
            legacyBytes = baos.toByteArray();
        }

        try (Model loaded = Model.newInstance("bc-loaded38", dev)) {
            BcPolicyV2 policy = new BcPolicyV2();
            loaded.setBlock(policy);
            NDManager m = loaded.getNDManager();
            policy.loadParameters(m, new DataInputStream(new ByteArrayInputStream(legacyBytes)));
            assertEquals(38, policy.widenedFromStats());
            Block statsNet = policy.statsNetBlock();
            Parameter weightParam = statsNet.getChildren().valueAt(0).getDirectParameters().get("weight");
            assertEquals(new Shape(192, newCols), weightParam.getArray().getShape());
            float[] widened = weightParam.getArray().toFloatArray();
            for (int r = 0; r < 192; r++) {
                int wOff = r * newCols, lOff = r * legacyCols;
                for (int c = 0; c < 38; c++) assertEquals(legacyWeightVals[lOff + c], widened[wOff + c]);
                for (int k = 0; k < 3; k++) assertEquals(0f, widened[wOff + 38 + k]);
                for (int c = 38; c < legacyCols; c++) {
                    assertEquals(legacyWeightVals[lOff + c], widened[wOff + 41 + (c - 38)]);
                }
            }
            ParameterStore ps = new ParameterStore(m, false);
            try (NDManager sub = m.newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, batch);
                NDArray ain = nd.get(BatchTensors.ACTION_IN).get(":, :, :1");
                NDArray h0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                NDArray c0 = sub.zeros(new Shape(1, BcPolicyV2.HIDDEN));
                float[] got = policy.forward(ps, BcPolicyV2.inputs(nd, ain, h0, c0), false).get(0).toFloatArray();
                for (int i = 0; i < refLogits.length; i++) {
                    assertEquals(refLogits[i], got[i], 1e-6f);
                }
            }
        }
    }
}
