package angband.training.bc;

import angband.training.Snapshot;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.types.SparseFormat;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.Blocks;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.core.Linear;
import ai.djl.nn.recurrent.GRU;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

/**
 * Behavior-cloning policy: encodes each screen, runs an LSTM over the decisions of a lane and
 * decodes the Borg's key sequence for every decision with a GRU.
 *
 * <p>Inputs (see {@link BatchTensors}): screenChars, screenAttrs [B,T,24,80], panelChars,
 * panelAttrs [U,24,80] (distinct panels), panelIndex [B,T,P], cropChars, cropAttrs [B,T,C,C],
 * stats [B,T,S], race, class [B,T],
 * actionIn [B,T,L], reset [B,T], and the
 * LSTM state h, c [B,HIDDEN] from the previous batch of the same lanes. Outputs: logits
 * [B,T,L,VOCAB] and the new h, c.
 *
 * <p>Panels (inventory, equipment, monster list, spells) are text lists where the row matters
 * (the item letter is the row; the spells panel lists the class's spells in book order), so each row is encoded on its own by 1-D convolutions along the line
 * and a full-width kernel, and the row vectors of all panels are concatenated in order. Each
 * distinct panel of the batch is encoded once and looked up per step through panelIndex.
 */
public final class BcPolicy extends AbstractBlock {
    public static final int HIDDEN = 512;
    static final int CHAR_DIM = 16, ATTR_DIM = 8, CAT_DIM = 8, TOKEN_DIM = 64, CTX_DIM = 64, DECODER = 256;
    static final int PANEL_ROW = 48, PANEL_OUT = 256;

    private final IdEmbedding charEmb, attrEmb, raceEmb, classEmb, tokenEmb;
    private final Block screenNet, panelRowNet, panelHead, cropNet, statsNet, fuse, lstmX, lstmH, ctxProj, initProj, decoder, out;

    public BcPolicy() {
        charEmb = addChildBlock("charEmb", new IdEmbedding(ObservationEncoder.CHAR_VOCAB, CHAR_DIM));
        attrEmb = addChildBlock("attrEmb", new IdEmbedding(ObservationEncoder.ATTR_VOCAB, ATTR_DIM));
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(ObservationEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(ObservationEncoder.CLASS_VOCAB, CAT_DIM));
        screenNet = addChildBlock("screenNet", convNet(256));
        panelRowNet = addChildBlock("panelRowNet", rowNet());
        panelHead = addChildBlock("panelHead", new SequentialBlock()
                .add(Linear.builder().setUnits(PANEL_OUT).build()).add(Activation::relu));
        cropNet = addChildBlock("cropNet", convNet(256));
        statsNet = addChildBlock("statsNet", new SequentialBlock()
                .add(Linear.builder().setUnits(64).build()).add(Activation::relu));
        fuse = addChildBlock("fuse", new SequentialBlock()
                .add(Linear.builder().setUnits(HIDDEN).build()).add(Activation::relu));
        lstmX = addChildBlock("lstmX", Linear.builder().setUnits(4 * HIDDEN).build());
        lstmH = addChildBlock("lstmH", Linear.builder().setUnits(4 * HIDDEN).optBias(false).build());
        tokenEmb = addChildBlock("tokenEmb", new IdEmbedding(ActionCodec.VOCAB, TOKEN_DIM));
        ctxProj = addChildBlock("ctxProj", Linear.builder().setUnits(CTX_DIM).build());
        initProj = addChildBlock("initProj", Linear.builder().setUnits(DECODER).build());
        decoder = addChildBlock("decoder", GRU.builder().setStateSize(DECODER).setNumLayers(1)
                .optBatchFirst(true).optReturnState(false).build());
        out = addChildBlock("out", Linear.builder().setUnits(ActionCodec.VOCAB).build());
    }

    private static SequentialBlock convNet(int units) {
        return new SequentialBlock()
                .add(Conv2d.builder().setFilters(32).setKernelShape(new Shape(3, 3)).optPadding(new Shape(1, 1)).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(new Shape(3, 3)).optStride(new Shape(2, 2)).optPadding(new Shape(1, 1)).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(new Shape(3, 3)).optStride(new Shape(2, 2)).optPadding(new Shape(1, 1)).build())
                .add(Activation::relu)
                .add(Blocks.batchFlattenBlock())
                .add(Linear.builder().setUnits(units).build())
                .add(Activation::relu);
    }

    /** Per-row encoder for [M, glyph, 24, 80] panels: [M, PANEL_ROW * 24], row-major by row. */
    private static SequentialBlock rowNet() {
        Shape k = new Shape(1, 3), pad = new Shape(0, 1), stride = new Shape(1, 2);
        return new SequentialBlock()
                .add(Conv2d.builder().setFilters(32).setKernelShape(k).optPadding(pad).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(k).optStride(stride).optPadding(pad).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(k).optStride(stride).optPadding(pad).build())
                .add(Activation::relu)
                // Width is now COLS / 4; one kernel spanning it acts as a per-row linear layer.
                .add(Conv2d.builder().setFilters(PANEL_ROW).setKernelShape(new Shape(1, Snapshot.COLS / 4)).build())
                .add(Activation::relu)
                .add(Blocks.batchFlattenBlock());
    }

    /** Input order, matching {@link #forwardInternal}. */
    public static NDList inputs(NDList batch, NDArray actionIn, NDArray h, NDArray c) {
        return new NDList(batch.get(BatchTensors.SCREEN_CHARS), batch.get(BatchTensors.SCREEN_ATTRS),
                batch.get(BatchTensors.PANEL_CHARS), batch.get(BatchTensors.PANEL_ATTRS),
                batch.get(BatchTensors.PANEL_INDEX),
                batch.get(BatchTensors.CROP_CHARS), batch.get(BatchTensors.CROP_ATTRS),
                batch.get(BatchTensors.STATS), batch.get(BatchTensors.RACE), batch.get(BatchTensors.CLASS),
                actionIn, batch.get(BatchTensors.RESET), h, c);
    }

    private static NDArray fwd(Block b, ParameterStore ps, NDArray x, boolean training) {
        return b.forward(ps, new NDList(x), training).singletonOrThrow();
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
        NDList core = core(ps, in, training);
        NDArray actionIn = in.get(10);
        long B = actionIn.getShape().get(0), T = actionIn.getShape().get(1), L = actionIn.getShape().get(2);
        NDArray logits = decode(ps, core.get(0), actionIn.reshape(B * T, L), training)
                .reshape(B, T, L, ActionCodec.VOCAB);
        return new NDList(logits, core.get(1), core.get(2));
    }

    /**
     * Observation encoders and the LSTM: takes the same inputs as {@link #forwardInternal}
     * (actionIn is ignored) and returns the per-decision context [B*T, HIDDEN] and the new h, c.
     * Inference runs this once per decision and {@link #decode} once per generated key.
     */
    public NDList core(ParameterStore ps, NDList in, boolean training) {
        NDArray screenChars = in.get(0), screenAttrs = in.get(1), panelChars = in.get(2), panelAttrs = in.get(3);
        NDArray panelIndex = in.get(4), cropChars = in.get(5), cropAttrs = in.get(6);
        NDArray stats = in.get(7), race = in.get(8), cls = in.get(9), reset = in.get(11);
        NDArray h = in.get(12), c = in.get(13);
        long B = screenChars.getShape().get(0), T = screenChars.getShape().get(1), N = B * T;
        int crop = ObservationEncoder.CROP;

        NDArray screen = glyphs(ps, screenChars.reshape(N, Snapshot.ROWS, Snapshot.COLS),
                screenAttrs.reshape(N, Snapshot.ROWS, Snapshot.COLS), training);
        NDArray cropX = glyphs(ps, cropChars.reshape(N, crop, crop), cropAttrs.reshape(N, crop, crop), training);
        NDArray screenF = fwd(screenNet, ps, screen, training);
        NDArray distinct = fwd(panelRowNet, ps, glyphs(ps, panelChars, panelAttrs, training), training);
        NDArray idx = panelIndex.reshape(N * Snapshot.PANELS);
        // Row lookup with gradient into the looked-up table.
        NDArray perStep = idx.getNDArrayInternal().embedding(idx, distinct, SparseFormat.DENSE).singletonOrThrow();
        NDArray panelF = fwd(panelHead, ps, perStep.reshape(N, -1), training);
        NDArray cropF = fwd(cropNet, ps, cropX, training);
        NDArray statsF = fwd(statsNet, ps, NDArrays.concat(new NDList(
                stats.reshape(N, ObservationEncoder.STATS),
                fwd(raceEmb, ps, race.reshape(N), training),
                fwd(classEmb, ps, cls.reshape(N), training)), 1), training);
        NDArray feat = fwd(fuse, ps, NDArrays.concat(new NDList(screenF, panelF, cropF, statsF), 1), training);

        // LSTM over the T decisions of each lane; state is zeroed where reset = 1.
        NDArray gx = fwd(lstmX, ps, feat, training).reshape(B, T, 4L * HIDDEN);
        NDList hs = new NDList();
        for (long t = 0; t < T; t++) {
            NDArray keep = reset.get(":, " + t).mul(-1).add(1).expandDims(1);
            h = h.mul(keep);
            c = c.mul(keep);
            NDList g = gx.get(":, " + t + ", :").add(fwd(lstmH, ps, h, training)).split(4, 1);
            c = Activation.sigmoid(g.get(1)).mul(c).add(Activation.sigmoid(g.get(0)).mul(g.get(2).tanh()));
            h = Activation.sigmoid(g.get(3)).mul(c.tanh());
            hs.add(h);
        }
        return new NDList(NDArrays.stack(hs, 1).reshape(N, HIDDEN), h, c);
    }

    /**
     * Key decoder: logits [N, L, VOCAB] for the next key after each prefix of actionIn [N, L]
     * (BOS + previous keys), given the context [N, HIDDEN] from {@link #core}.
     */
    public NDArray decode(ParameterStore ps, NDArray core, NDArray actionIn, boolean training) {
        long N = actionIn.getShape().get(0), L = actionIn.getShape().get(1);
        NDArray tokens = fwd(tokenEmb, ps, actionIn, training);
        NDArray ctx = fwd(ctxProj, ps, core, training).expandDims(1).repeat(1, L);
        NDArray h0 = fwd(initProj, ps, core, training).tanh().expandDims(0);
        NDArray y = decoder.forward(ps, new NDList(NDArrays.concat(new NDList(tokens, ctx), 2), h0), training)
                .singletonOrThrow();
        return fwd(out, ps, y.reshape(N * L, DECODER), training).reshape(N, L, ActionCodec.VOCAB);
    }

    /** Char + colour embeddings of an [N,H,W] glyph grid as [N, CHAR_DIM+ATTR_DIM, H, W]. */
    private NDArray glyphs(ParameterStore ps, NDArray chars, NDArray attrs, boolean training) {
        Shape s = chars.getShape();
        long n = s.get(0), h = s.get(1), w = s.get(2), d = CHAR_DIM + ATTR_DIM;
        // The transposed view has channels-last strides, which makes the conv backward pass ~6x
        // slower on MPS; reshaping through 2-D forces a contiguous NCHW copy.
        return NDArrays.concat(new NDList(fwd(charEmb, ps, chars, training), fwd(attrEmb, ps, attrs, training)), 3)
                .transpose(0, 3, 1, 2).reshape(n, d * h * w).reshape(n, d, h, w);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputs) {
        Shape a = inputs[10];
        return new Shape[] {new Shape(a.get(0), a.get(1), a.get(2), ActionCodec.VOCAB),
            new Shape(a.get(0), HIDDEN), new Shape(a.get(0), HIDDEN)};
    }

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        int crop = ObservationEncoder.CROP, glyph = CHAR_DIM + ATTR_DIM;
        charEmb.initialize(m, dt, new Shape(1, 1));
        attrEmb.initialize(m, dt, new Shape(1, 1));
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        tokenEmb.initialize(m, dt, new Shape(1, 1));
        screenNet.initialize(m, dt, new Shape(1, glyph, Snapshot.ROWS, Snapshot.COLS));
        panelRowNet.initialize(m, dt, new Shape(1, glyph, Snapshot.ROWS, Snapshot.COLS));
        panelHead.initialize(m, dt, new Shape(1, Snapshot.PANELS * Snapshot.ROWS * PANEL_ROW));
        cropNet.initialize(m, dt, new Shape(1, glyph, crop, crop));
        statsNet.initialize(m, dt, new Shape(1, ObservationEncoder.STATS + 2 * CAT_DIM));
        fuse.initialize(m, dt, new Shape(1, 256 + PANEL_OUT + 256 + 64));
        lstmX.initialize(m, dt, new Shape(1, HIDDEN));
        lstmH.initialize(m, dt, new Shape(1, HIDDEN));
        ctxProj.initialize(m, dt, new Shape(1, HIDDEN));
        initProj.initialize(m, dt, new Shape(1, HIDDEN));
        decoder.initialize(m, dt, new Shape(1, 1, TOKEN_DIM + CTX_DIM));
        out.initialize(m, dt, new Shape(1, DECODER));
    }
}
