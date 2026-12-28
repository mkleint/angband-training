package angband.training.inven;

import angband.training.bc.IdEmbedding;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.Dropout;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

/**
 * Context-aware inventory marginal utility network {@code U(+1 unit of item | PackState) -> scalar}
 * trained with pairwise Bradley-Terry loss on Borg dungeon drop/pickup/swap and store buy/sell/leave
 * decisions.
 *
 * <p>Structural zero anchor: the output is multiplied by {@code candFeats[:, 0]} (the candidate's
 * {@code present} bit), so {@link InvenCatalog.InvenItem#EMPTY} scores identically {@code 0.0f}.
 * Consequently, {@code U(item | state) > 0} means "worth holding/adding +1 unit", while
 * {@code U(item | state) < 0} means "redundant/obsolete clutter — drop, sell, or stop buying".
 *
 * <p>Forward inputs (single candidate per row):
 * <ol>
 *   <li>0: candFeats [N, ITEM_DIM] (float32; col 0 = present mask)</li>
 *   <li>1: candId [N] (int64: 0 = EMPTY/unknown, 1..V-1 = ItemCatalog id + 1)</li>
 *   <li>2: candMarginal [N, MARGINAL_DIM] (float32)</li>
 *   <li>3: packFeats [N, MAX_PACK, ITEM_DIM] (float32)</li>
 *   <li>4: packIds [N, MAX_PACK] (int64)</li>
 *   <li>5: packAgg [N, PACK_AGG_DIM] (float32)</li>
 *   <li>6: charFeats [N, CHAR_DIM] (float32)</li>
 *   <li>7: race [N] (int64)</li>
 *   <li>8: cls [N] (int64)</li>
 * </ol>
 * Output: scalar marginal utility [N] (float32).
 */
public final class InvenScorer extends AbstractBlock {

    static final int ITEM_EMB_DIM = 24, CAT_DIM = 8;
    static final int PACK_ITEM_OUT = 64, CTX_OUT = 128;

    private final IdEmbedding itemEmb, raceEmb, classEmb;
    private final Block packItemNet, ctxNet, scoreNet;

    public InvenScorer() {
        this(InvenFeatureEncoder.itemIdVocab());
    }

    public InvenScorer(int itemVocab) {
        itemEmb = addChildBlock("itemEmb", new IdEmbedding(itemVocab, ITEM_EMB_DIM));
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(InvenFeatureEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(InvenFeatureEncoder.CLASS_VOCAB, CAT_DIM));
        packItemNet = addChildBlock("packItemNet", new SequentialBlock()
                .add(Linear.builder().setUnits(PACK_ITEM_OUT).build()).add(Activation::relu));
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

    private NDArray embedItems(ParameterStore ps, NDArray feats, NDArray ids, boolean training) {
        NDArray e = fwd(itemEmb, ps, ids, training);
        return NDArrays.concat(new NDList(feats, e), 1);
    }

    /**
     * Encodes the shared baseline pack context (character + equipment/spell/capability summary +
     * pooled per-slot pack embeddings) into {@code [B, CTX_OUT]}.
     */
    public NDArray encodeContext(ParameterStore ps, NDArray packFeats, NDArray packIds,
            NDArray packAgg, NDArray charFeats, NDArray race, NDArray cls, boolean training) {
        long B = packFeats.getShape().get(0);
        long P = InvenFeatureEncoder.MAX_PACK;
        NDArray flatFeats = packFeats.reshape(B * P, InvenFeatureEncoder.ITEM_DIM);
        NDArray flatIds = packIds.reshape(B * P);
        NDArray slotEncoded = fwd(packItemNet, ps, embedItems(ps, flatFeats, flatIds, training), training)
                .reshape(B, P, PACK_ITEM_OUT);
        // Zero out empty pack slots before pooling (ReLU output is >= 0 so masked max is exact).
        NDArray mask = packFeats.get(":, :, 0:1");
        NDArray masked = slotEncoded.mul(mask);
        NDArray packMax = masked.max(new int[] {1});
        NDArray packMean = masked.mean(new int[] {1});

        NDArray rEmb = fwd(raceEmb, ps, race, training);
        NDArray cEmb = fwd(classEmb, ps, cls, training);
        NDArray ctxIn = NDArrays.concat(new NDList(charFeats, rEmb, cEmb, packAgg, packMax, packMean), 1);
        return fwd(ctxNet, ps, ctxIn, training);
    }

    /**
     * Scores candidate +1 unit additions {@code [N, ...]} against pre-encoded baseline contexts
     * {@code [N, CTX_OUT]}; returns {@code [N]} with {@code EMPTY} anchored identically to {@code 0.0}.
     */
    public NDArray scoreCandidates(ParameterStore ps, NDArray candFeats, NDArray candId,
            NDArray candMarginal, NDArray ctxEmb, boolean training) {
        NDArray itemVec = embedItems(ps, candFeats, candId, training);
        NDArray in = NDArrays.concat(new NDList(itemVec, candMarginal, ctxEmb), 1);
        NDArray raw = fwd(scoreNet, ps, in, training).squeeze(1);
        NDArray presentMask = candFeats.get(":, 0");
        return raw.mul(presentMask);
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

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        int itemIn = InvenFeatureEncoder.ITEM_DIM + ITEM_EMB_DIM;
        itemEmb.initialize(m, dt, new Shape(1));
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        packItemNet.initialize(m, dt, new Shape(1, itemIn));
        ctxNet.initialize(m, dt, new Shape(1, InvenFeatureEncoder.CHAR_DIM + 2 * CAT_DIM
                + InvenFeatureEncoder.PACK_AGG_DIM + 2 * PACK_ITEM_OUT));
        scoreNet.initialize(m, dt, new Shape(1, itemIn + InvenFeatureEncoder.MARGINAL_DIM + CTX_OUT));
    }
}
