package angband.training.gear;

import angband.training.bc.IdEmbedding;

import ai.djl.Device;
import ai.djl.MalformedModelException;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.Parameter;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.Dropout;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/**
 * Context-aware gear value network {@code V(item, ctx) -> scalar} trained with pairwise
 * Bradley-Terry loss on Borg wield/buy/drop/sell decisions.
 *
 * <p>The context encodes both the character (race, class, clvl, depth, STR..CON, HP/SP, gold,
 * burden, target slot) and all 11 other equipped slots (both explicit kit resist/flag/modifier
 * aggregates and a shared item encoder pooled across the 11 slots). Each candidate item also gets
 * explicit marginal coverage features (which resists/flags it newly adds vs duplicates).
 *
 * <p>Forward inputs (single candidate per row):
 * <ol>
 *   <li>0: candFeats [N, ITEM_DIM] (float32)</li>
 *   <li>1: candIds [N, 3] (int64: kindId, egoId, artId)</li>
 *   <li>2: candInteract [N, INTERACT_DIM] (float32)</li>
 *   <li>3: otherFeats [N, 11, ITEM_DIM] (float32)</li>
 *   <li>4: otherIds [N, 11, 3] (int64)</li>
 *   <li>5: kitAgg [N, KIT_AGG_DIM] (float32)</li>
 *   <li>6: charFeats [N, CHAR_DIM] (float32)</li>
 *   <li>7: race [N] (int64)</li>
 *   <li>8: cls [N] (int64)</li>
 * </ol>
 * Output: scalar score [N] (float32).
 */
public final class GearScorer extends AbstractBlock {

    static final int KIND_DIM = 24, EGO_DIM = 16, ART_DIM = 16, CAT_DIM = 8;
    static final int KIT_ITEM_OUT = 64, CTX_OUT = 128;

    private final int numKinds, numEgos, numArts;
    private final IdEmbedding kindEmb, egoEmb, artEmb, raceEmb, classEmb;
    private final Block kitItemNet, ctxNet, scoreNet;
    private boolean widenedFromLegacy121;

    public GearScorer() {
        this(GearCatalog.get().numKinds(), GearCatalog.get().numEgos(), GearCatalog.get().numArts());
    }

    public GearScorer(int numKinds, int numEgos, int numArts) {
        this.numKinds = numKinds;
        this.numEgos = numEgos;
        this.numArts = numArts;
        kindEmb = addChildBlock("kindEmb", new IdEmbedding(numKinds, KIND_DIM));
        egoEmb = addChildBlock("egoEmb", new IdEmbedding(numEgos, EGO_DIM));
        artEmb = addChildBlock("artEmb", new IdEmbedding(numArts, ART_DIM));
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(GearFeatureEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(GearFeatureEncoder.CLASS_VOCAB, CAT_DIM));
        kitItemNet = addChildBlock("kitItemNet", new SequentialBlock()
                .add(Linear.builder().setUnits(KIT_ITEM_OUT).build()).add(Activation::relu));
        ctxNet = addChildBlock("ctxNet", new SequentialBlock()
                .add(Linear.builder().setUnits(192).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.15f).build())
                .add(Linear.builder().setUnits(CTX_OUT).build()).add(Activation::relu));
        scoreNet = addChildBlock("scoreNet", new SequentialBlock()
                .add(Linear.builder().setUnits(256).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.15f).build())
                .add(Linear.builder().setUnits(128).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.10f).build())
                .add(Linear.builder().setUnits(1).build()));
    }

    private static NDArray fwd(Block b, ParameterStore ps, NDArray x, boolean training) {
        return b.forward(ps, new NDList(x), training).singletonOrThrow();
    }

    /** Concatenates item continuous features [..., ITEM_DIM] with kind/ego/art embeddings [..., 56]. */
    private NDArray embedItems(ParameterStore ps, NDArray feats, NDArray ids, boolean training) {
        long n = feats.getShape().get(0);
        NDArray k = fwd(kindEmb, ps, ids.get(":, 0"), training);
        NDArray e = fwd(egoEmb, ps, ids.get(":, 1"), training);
        NDArray a = fwd(artEmb, ps, ids.get(":, 2"), training);
        return NDArrays.concat(new NDList(feats, k, e, a), 1);
    }

    /**
     * Encodes the shared context (character + all 11 other equipped slots) into [B, CTX_OUT].
     * Can be called once per pair (or once per slot query) and reused across multiple candidates.
     */
    public NDArray encodeContext(ParameterStore ps, NDArray otherFeats, NDArray otherIds,
            NDArray kitAgg, NDArray charFeats, NDArray race, NDArray cls, boolean training) {
        long B = otherFeats.getShape().get(0);
        long K = GearFeatureEncoder.NUM_OTHER;
        NDArray flatFeats = otherFeats.reshape(B * K, GearFeatureEncoder.ITEM_DIM);
        NDArray flatIds = otherIds.reshape(B * K, 3);
        NDArray kitEncoded = fwd(kitItemNet, ps, embedItems(ps, flatFeats, flatIds, training), training)
                .reshape(B, K, KIT_ITEM_OUT);
        // Zero out empty slots before pooling (ReLU output is >= 0 so masked max is exact).
        NDArray mask = otherFeats.get(":, :, 0:1");
        NDArray masked = kitEncoded.mul(mask);
        NDArray kitMax = masked.max(new int[] {1});
        NDArray kitMean = masked.mean(new int[] {1});

        NDArray rEmb = fwd(raceEmb, ps, race, training);
        NDArray cEmb = fwd(classEmb, ps, cls, training);
        NDArray ctxIn = NDArrays.concat(new NDList(charFeats, rEmb, cEmb, kitAgg, kitMax, kitMean), 1);
        return fwd(ctxNet, ps, ctxIn, training);
    }

    /** Scores candidates [N, ...] against pre-encoded contexts [N, CTX_OUT]; returns [N]. */
    public NDArray scoreCandidates(ParameterStore ps, NDArray candFeats, NDArray candIds,
            NDArray candInteract, NDArray ctxEmb, boolean training) {
        NDArray itemVec = embedItems(ps, candFeats, candIds, training);
        NDArray in = NDArrays.concat(new NDList(itemVec, candInteract, ctxEmb), 1);
        return fwd(scoreNet, ps, in, training).squeeze(1);
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
        NDArray ctx = encodeContext(ps, in.get(3), in.get(4), in.get(5), in.get(6), in.get(7), in.get(8), training);
        NDArray score = scoreCandidates(ps, in.get(0), in.get(1), in.get(2), ctx, training);
        return new NDList(score);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputs) {
        return new Shape[] {new Shape(inputs[0].get(0))};
    }

    /** True if {@link #loadParameters} widened a legacy 121-dim interact checkpoint to {@link GearFeatureEncoder#INTERACT_DIM}. */
    public boolean wasWidenedFromLegacy121() {
        return widenedFromLegacy121;
    }

    /**
     * Loads parameters, transparently widening legacy {@code INTERACT_DIM=121} checkpoints (e.g.
     * {@code runs/gear-20261219-091824}) to {@link GearFeatureEncoder#INTERACT_DIM} by zero-padding
     * the new interaction columns before {@code ctxEmb} (preserving bit-identical logits).
     */
    @Override
    public void loadParameters(NDManager manager, DataInputStream is)
            throws IOException, MalformedModelException {
        super.loadParameters(manager, is);
        widenedFromLegacy121 = widenLegacyScoreNetIfNeeded(manager);
    }

    private boolean widenLegacyScoreNetIfNeeded(NDManager manager)
            throws IOException, MalformedModelException {
        Block firstLinear = scoreNet.getChildren().valueAt(0);
        Parameter weightParam = firstLinear.getDirectParameters().get("weight");
        if (weightParam == null || !weightParam.isInitialized()) return false;
        NDArray oldArr = weightParam.getArray();
        Shape shape = oldArr.getShape();
        int itemIn = GearFeatureEncoder.ITEM_DIM + KIND_DIM + EGO_DIM + ART_DIM;
        int legacyCols = itemIn + GearFeatureEncoder.LEGACY_INTERACT_DIM_121 + CTX_OUT;
        int expectedCols = itemIn + GearFeatureEncoder.INTERACT_DIM + CTX_OUT;
        if (shape.dimension() != 2 || shape.get(1) != legacyCols || expectedCols == legacyCols) {
            return false;
        }
        int rows = Math.toIntExact(shape.get(0));
        int insertAt = itemIn + GearFeatureEncoder.LEGACY_INTERACT_DIM_121;
        int insertLen = expectedCols - legacyCols;
        float[] oldW;
        try (NDManager sub = oldArr.getManager().newSubManager()) {
            oldArr.tempAttach(sub);
            oldW = oldArr.toFloatArray();
        }
        float[] newW = new float[rows * expectedCols];
        for (int r = 0; r < rows; r++) {
            int src = r * legacyCols;
            int dst = r * expectedCols;
            System.arraycopy(oldW, src, newW, dst, insertAt);
            // New interaction columns [insertAt .. insertAt + insertLen) remain 0.0f.
            System.arraycopy(oldW, src + insertAt, newW, dst + insertAt + insertLen, legacyCols - insertAt);
        }
        byte[] encoded;
        try (NDManager cpu = NDManager.newBaseManager(Device.cpu())) {
            NDArray arr = cpu.create(newW, new Shape(rows, expectedCols));
            arr.setName(weightParam.getName());
            ByteArrayOutputStream baos = new ByteArrayOutputStream(newW.length * 4 + 128);
            try (DataOutputStream dos = new DataOutputStream(baos)) {
                dos.writeChar('P');
                dos.writeByte(1);
                dos.writeUTF(weightParam.getName());
                dos.write(arr.encode());
            }
            encoded = baos.toByteArray();
        }
        DataType dt = oldArr.getDataType();
        oldArr.close();
        weightParam.load(manager, new DataInputStream(new ByteArrayInputStream(encoded)));
        scoreNet.initialize(manager, dt, new Shape(1, expectedCols));
        return true;
    }

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        int itemIn = GearFeatureEncoder.ITEM_DIM + KIND_DIM + EGO_DIM + ART_DIM;
        kindEmb.initialize(m, dt, new Shape(1));
        egoEmb.initialize(m, dt, new Shape(1));
        artEmb.initialize(m, dt, new Shape(1));
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        kitItemNet.initialize(m, dt, new Shape(1, itemIn));
        ctxNet.initialize(m, dt, new Shape(1, GearFeatureEncoder.CHAR_DIM + 2 * CAT_DIM
                + GearFeatureEncoder.KIT_AGG_DIM + 2 * KIT_ITEM_OUT));
        scoreNet.initialize(m, dt, new Shape(1, itemIn + GearFeatureEncoder.INTERACT_DIM + CTX_OUT));
    }
}
