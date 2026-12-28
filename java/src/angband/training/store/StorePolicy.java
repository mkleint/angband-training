package angband.training.store;

import angband.training.bc.IdEmbedding;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearFeatureEncoder;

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
 * Listwise Store Controller network (Module B): scores every legal store ware to {@code BUY},
 * every legal inventory item to {@code SELL}, and the explicit {@code LEAVE} action.
 *
 * <p>Inputs:
 * <ol>
 *   <li>0: ctxFeats [B, CTX_DIM] (float32)</li>
 *   <li>1: storeType [B] (int64)</li>
 *   <li>2: race [B] (int64)</li>
 *   <li>3: cls [B] (int64)</li>
 *   <li>4: wareFeats [B, MAX_WARES, WARE_DIM] (float32)</li>
 *   <li>5: wareIds [B, MAX_WARES, 4] (int64: itemId+1, gearKindId, gearEgoId, gearArtId)</li>
 *   <li>6: wareMask [B, MAX_WARES] (float32: 1 if legal buy, 0 otherwise)</li>
 *   <li>7: sellFeats [B, MAX_INVEN, SELL_DIM] (float32)</li>
 *   <li>8: sellIds [B, MAX_INVEN, 4] (int64)</li>
 *   <li>9: sellMask [B, MAX_INVEN] (float32: 1 if legal sell, 0 otherwise)</li>
 * </ol>
 * Output: masked logits [B, NUM_ACTIONS] (0..23 = BUY, 24..46 = SELL, 47 = LEAVE).
 */
public final class StorePolicy extends AbstractBlock {

    static final int ITEM_DIM = 32, KIND_DIM = 16, EGO_DIM = 12, ART_DIM = 12, CAT_DIM = 8;
    static final int CTX_OUT = 128, OPT_HIDDEN = 96;
    static final float MASK_NEG = -1e4f;

    private final IdEmbedding itemEmb, kindEmb, egoEmb, artEmb, storeEmb, raceEmb, classEmb;
    private final Block ctxNet, buyEnc, buyOut, sellEnc, sellOut, leaveNet;
    private boolean widenedFromLegacyV1;

    public StorePolicy() {
        GearCatalog gc = GearCatalog.get();
        itemEmb = addChildBlock("itemEmb", new IdEmbedding(StoreFeatureEncoder.ITEM_VOCAB, ITEM_DIM));
        kindEmb = addChildBlock("kindEmb", new IdEmbedding(gc.numKinds(), KIND_DIM));
        egoEmb = addChildBlock("egoEmb", new IdEmbedding(gc.numEgos(), EGO_DIM));
        artEmb = addChildBlock("artEmb", new IdEmbedding(gc.numArts(), ART_DIM));
        storeEmb = addChildBlock("storeEmb", new IdEmbedding(StoreScreen.NUM_STORES, CAT_DIM));
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(GearFeatureEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(GearFeatureEncoder.CLASS_VOCAB, CAT_DIM));

        ctxNet = addChildBlock("ctxNet", new SequentialBlock()
                .add(Linear.builder().setUnits(160).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.10f).build())
                .add(Linear.builder().setUnits(CTX_OUT).build()).add(Activation::relu));

        buyEnc = addChildBlock("buyEnc", new SequentialBlock()
                .add(Linear.builder().setUnits(160).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.10f).build())
                .add(Linear.builder().setUnits(OPT_HIDDEN).build()).add(Activation::relu));
        buyOut = addChildBlock("buyOut", Linear.builder().setUnits(1).build());

        sellEnc = addChildBlock("sellEnc", new SequentialBlock()
                .add(Linear.builder().setUnits(160).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.10f).build())
                .add(Linear.builder().setUnits(OPT_HIDDEN).build()).add(Activation::relu));
        sellOut = addChildBlock("sellOut", Linear.builder().setUnits(1).build());

        leaveNet = addChildBlock("leaveNet", new SequentialBlock()
                .add(Linear.builder().setUnits(128).build()).add(Activation::relu)
                .add(Dropout.builder().optRate(0.10f).build())
                .add(Linear.builder().setUnits(1).build()));
    }

    private static NDArray fwd(Block b, ParameterStore ps, NDArray x, boolean training) {
        return b.forward(ps, new NDList(x), training).singletonOrThrow();
    }

    private NDArray embedIds(ParameterStore ps, NDArray idsFlat, boolean training) {
        NDArray it = fwd(itemEmb, ps, idsFlat.get(":, 0"), training);
        NDArray k = fwd(kindEmb, ps, idsFlat.get(":, 1"), training);
        NDArray e = fwd(egoEmb, ps, idsFlat.get(":, 2"), training);
        NDArray a = fwd(artEmb, ps, idsFlat.get(":, 3"), training);
        return NDArrays.concat(new NDList(it, k, e, a), 1);
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
        NDArray ctxFeats = in.get(0);
        NDArray storeType = in.get(1), race = in.get(2), cls = in.get(3);
        NDArray wareFeats = in.get(4), wareIds = in.get(5), wareMask = in.get(6);
        NDArray sellFeats = in.get(7), sellIds = in.get(8), sellMask = in.get(9);

        long B = ctxFeats.getShape().get(0);
        long W = StoreFeatureEncoder.MAX_WARES;
        long M = StoreFeatureEncoder.MAX_INVEN;

        NDArray ctxIn = NDArrays.concat(new NDList(
                ctxFeats,
                fwd(storeEmb, ps, storeType, training),
                fwd(raceEmb, ps, race, training),
                fwd(classEmb, ps, cls, training)), 1);
        NDArray ctxEmb = fwd(ctxNet, ps, ctxIn, training); // [B, CTX_OUT]

        // Score all wares
        NDArray ctxW = ctxEmb.expandDims(1).repeat(1, W).reshape(B * W, CTX_OUT);
        NDArray wEmb = embedIds(ps, wareIds.reshape(B * W, 4), training);
        NDArray wIn = NDArrays.concat(new NDList(wareFeats.reshape(B * W, StoreFeatureEncoder.WARE_DIM), wEmb, ctxW), 1);
        NDArray wHid = fwd(buyEnc, ps, wIn, training); // [B*W, OPT_HIDDEN]
        NDArray wLogits = fwd(buyOut, ps, wHid, training).reshape(B, W);
        wLogits = wLogits.mul(wareMask).add(wareMask.mul(-1f).add(1f).mul(MASK_NEG));

        // Score all inventory items for selling
        NDArray ctxM = ctxEmb.expandDims(1).repeat(1, M).reshape(B * M, CTX_OUT);
        NDArray sEmb = embedIds(ps, sellIds.reshape(B * M, 4), training);
        NDArray sIn = NDArrays.concat(new NDList(sellFeats.reshape(B * M, StoreFeatureEncoder.SELL_DIM), sEmb, ctxM), 1);
        NDArray sHid = fwd(sellEnc, ps, sIn, training); // [B*M, OPT_HIDDEN]
        NDArray sLogits = fwd(sellOut, ps, sHid, training).reshape(B, M);
        sLogits = sLogits.mul(sellMask).add(sellMask.mul(-1f).add(1f).mul(MASK_NEG));

        // Pool legal buy/sell hidden states so LEAVE compares directly against available options
        NDArray wPool = wHid.reshape(B, W, OPT_HIDDEN).mul(wareMask.expandDims(2)).max(new int[] {1});
        NDArray sPool = sHid.reshape(B, M, OPT_HIDDEN).mul(sellMask.expandDims(2)).max(new int[] {1});
        NDArray hasLegalBuy = wareMask.max(new int[] {1}).expandDims(1);
        NDArray hasLegalSell = sellMask.max(new int[] {1}).expandDims(1);
        NDArray leaveIn = NDArrays.concat(new NDList(ctxEmb, wPool, sPool, hasLegalBuy, hasLegalSell), 1);
        NDArray leaveLogit = fwd(leaveNet, ps, leaveIn, training); // [B, 1]

        NDArray logits = NDArrays.concat(new NDList(wLogits, sLogits, leaveLogit), 1); // [B, 48]
        return new NDList(logits);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputs) {
        return new Shape[] {new Shape(inputs[0].get(0), StoreFeatureEncoder.NUM_ACTIONS)};
    }

    /** True if {@link #loadParameters} widened a legacy v1 checkpoint (CTX=40, WARE=47, SELL=39). */
    public boolean wasWidenedFromLegacyV1() {
        return widenedFromLegacyV1;
    }

    /**
     * Loads parameters, transparently widening legacy v1 checkpoints (e.g.
     * {@code runs/store-20261219-091824}, with {@code CTX_DIM=40}, {@code WARE_DIM=47},
     * {@code SELL_DIM=39}) by zero-padding the newly appended feature columns before the
     * concatenated embeddings/context (preserving bit-identical logits).
     */
    @Override
    public void loadParameters(NDManager manager, DataInputStream is)
            throws IOException, MalformedModelException {
        super.loadParameters(manager, is);
        int idDim = ITEM_DIM + KIND_DIM + EGO_DIM + ART_DIM;
        boolean wCtx = widenFirstLinearIfNeeded(manager, ctxNet,
                StoreFeatureEncoder.LEGACY_CTX_DIM_40 + 3 * CAT_DIM,
                StoreFeatureEncoder.CTX_DIM + 3 * CAT_DIM,
                StoreFeatureEncoder.LEGACY_CTX_DIM_40);
        boolean wBuy = widenFirstLinearIfNeeded(manager, buyEnc,
                StoreFeatureEncoder.LEGACY_WARE_DIM_47 + idDim + CTX_OUT,
                StoreFeatureEncoder.WARE_DIM + idDim + CTX_OUT,
                StoreFeatureEncoder.LEGACY_WARE_DIM_47);
        boolean wSell = widenFirstLinearIfNeeded(manager, sellEnc,
                StoreFeatureEncoder.LEGACY_SELL_DIM_39 + idDim + CTX_OUT,
                StoreFeatureEncoder.SELL_DIM + idDim + CTX_OUT,
                StoreFeatureEncoder.LEGACY_SELL_DIM_39);
        widenedFromLegacyV1 = wCtx || wBuy || wSell;
    }

    private static boolean widenFirstLinearIfNeeded(NDManager manager, Block seqBlock,
            int legacyCols, int expectedCols, int insertAt) throws IOException, MalformedModelException {
        Block firstLinear = seqBlock.getChildren().valueAt(0);
        Parameter weightParam = firstLinear.getDirectParameters().get("weight");
        if (weightParam == null || !weightParam.isInitialized()) return false;
        NDArray oldArr = weightParam.getArray();
        Shape shape = oldArr.getShape();
        if (shape.dimension() != 2 || shape.get(1) != legacyCols || expectedCols == legacyCols) {
            return false;
        }
        int rows = Math.toIntExact(shape.get(0));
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
            // Newly added feature columns [insertAt .. insertAt + insertLen) remain 0.0f.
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
        seqBlock.initialize(manager, dt, new Shape(1, expectedCols));
        return true;
    }

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        int idDim = ITEM_DIM + KIND_DIM + EGO_DIM + ART_DIM;
        itemEmb.initialize(m, dt, new Shape(1));
        kindEmb.initialize(m, dt, new Shape(1));
        egoEmb.initialize(m, dt, new Shape(1));
        artEmb.initialize(m, dt, new Shape(1));
        storeEmb.initialize(m, dt, new Shape(1));
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        ctxNet.initialize(m, dt, new Shape(1, StoreFeatureEncoder.CTX_DIM + 3 * CAT_DIM));
        buyEnc.initialize(m, dt, new Shape(1, StoreFeatureEncoder.WARE_DIM + idDim + CTX_OUT));
        buyOut.initialize(m, dt, new Shape(1, OPT_HIDDEN));
        sellEnc.initialize(m, dt, new Shape(1, StoreFeatureEncoder.SELL_DIM + idDim + CTX_OUT));
        sellOut.initialize(m, dt, new Shape(1, OPT_HIDDEN));
        leaveNet.initialize(m, dt, new Shape(1, CTX_OUT + 2 * OPT_HIDDEN + 2));
    }
}
