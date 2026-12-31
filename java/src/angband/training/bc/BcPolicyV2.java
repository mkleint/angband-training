package angband.training.bc;

import angband.training.Snapshot;

import ai.djl.Device;
import ai.djl.MalformedModelException;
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
import ai.djl.nn.Parameter;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.LayerNorm;
import ai.djl.nn.recurrent.GRU;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/**
 * Behavior-cloning policy V2 (~12.2M parameters):
 * <ul>
 *   <li>Cleanly separates Row 0 ({@code msgNet} 1D text encoder) from Rows 1..22 ({@code mapNet}
 *       IMPALA-style 2D ResNet with dilated blocks, CoordConv + {@code @}-relative coordinates,
 *       cursor channel, and spatial attention pooling).</li>
 *   <li>Deeper tactical {@code cropNet} (21x21 ResNet around {@code @} with full-resolution Stage 1).</li>
 *   <li>Separate full-width (INVEN/EQUIP/MONLIST) and 48-entry half-width (SPELLS) panel row
 *       encoders, aggregated with permutation-invariant multi-query attention pooling for
 *       inventory, monster list, and spells, plus a fixed 12-slot head for equipment.</li>
 *   <li>41-dim enriched stats (core + Row-23 status flags/level feeling + sidebar + step deltas
 *       + breeder perception), fused into a 1-layer 768-dim LSTM.</li>
 *   <li>Wider GRU key decoder (512 hidden, 256 step context) with 4-head cross-attention over
 *       the 96 entity rows (24 inventory + 24 monster list + 48 spells).</li>
 * </ul>
 */
public final class BcPolicyV2 extends AbstractBlock {
    public static final int HIDDEN = 768;
    static final int CHAR_DIM = 16, ATTR_DIM = 8, GLYPH_DIM = CHAR_DIM + ATTR_DIM; // 24
    static final int CAT_DIM = 12, TOKEN_DIM = 96, CTX_DIM = 256, DECODER = 512;
    static final int ROW_DIM = 64, ATTN_QUERIES = 4;
    static final int MAP_H = Snapshot.ROWS - 2; // 22 (rows 1..22)
    static final int MAP_W = Snapshot.COLS;     // 80
    static final int MAP_CHANNELS = GLYPH_DIM + 5; // + y, x, dy_@, dx_@, is_cursor
    static final int CROP_CHANNELS = GLYPH_DIM + 2; // + dy, dx
    static final int EQUIP_SLOTS = 12;
    static final int MEM_LEN = Snapshot.ROWS + Snapshot.ROWS + ObservationEncoder.SPELL_ENTRIES; // 24+24+48 = 96
    static final int DEC_HEADS = 4, DEC_HEAD_DIM = 32, DEC_ATTN_DIM = DEC_HEADS * DEC_HEAD_DIM; // 128
    static final int LEGACY_STATS_35 = 35;
    static final int LEGACY_STATS_38 = 38;
    static final int LEGACY_LF_INSERT_COL = ObservationEncoder.CORE_STATS + StatusParser.IDX_LF_KNOWN; // 31
    /** Breeder features (38..40) were appended after the 38-stat layout. */
    static final int BREEDER_INSERT_COL = ObservationEncoder.BREEDER_OFFSET; // 38

    private final IdEmbedding charEmb, attrEmb, raceEmb, classEmb, tokenEmb;
    private final Block msgNet, msgHead;
    private final Block mapConv1, mapConv2, mapRes2a, mapRes2b, mapConv3, mapRes3a, mapRes3b;
    private final Block mapCoarse, mapSpatialAttn, mapHead;
    private final Block cropConv1, cropRes1, cropConv2, cropRes2, cropConv3, cropRes3, cropCoarse, cropHead;
    private final Block fullRowNet, spellRowNet;
    private final QueryAttnPool invenHead, monHead, spellHead;
    private final Block equipHead;
    private final Block statsNet, fuseIn, fuseRes, fuseNorm;
    private final Block lstmX, lstmH;
    private final Block ctxProj, initProj, decoder;
    private final Block decQ, decK, decV, out;
    /** Legacy stats width this checkpoint was widened from (0 = native current width). */
    private int widenedFromStats;

    public BcPolicyV2() {
        charEmb = addChildBlock("charEmb", new IdEmbedding(ObservationEncoder.CHAR_VOCAB, CHAR_DIM));
        attrEmb = addChildBlock("attrEmb", new IdEmbedding(ObservationEncoder.ATTR_VOCAB, ATTR_DIM));
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(ObservationEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(ObservationEncoder.CLASS_VOCAB, CAT_DIM));
        tokenEmb = addChildBlock("tokenEmb", new IdEmbedding(ActionCodec.VOCAB, TOKEN_DIM));

        // Row 0 message line encoder
        msgNet = addChildBlock("msgNet", new SequentialBlock()
                .add(Conv2d.builder().setFilters(48).setKernelShape(new Shape(1, 3)).optPadding(new Shape(0, 1)).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(new Shape(1, 3))
                        .optStride(new Shape(1, 2)).optPadding(new Shape(0, 1)).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(96).setKernelShape(new Shape(1, 3))
                        .optStride(new Shape(1, 2)).optPadding(new Shape(0, 1)).build())
                .add(Activation::relu));
        msgHead = addChildBlock("msgHead", linearLnRelu(128));

        // Full map/body IMPALA-style ResNet (22x80 stem -> 11x40 -> 6x20)
        // Single lightweight 22x80 stem preserves 1-tile detail before striding; cropNet handles
        // deep 1-tile tactical reasoning around '@'.
        mapConv1 = addChildBlock("mapConv1", conv3x3(32, 1));
        mapConv2 = addChildBlock("mapConv2", conv3x3(64, 2));
        mapRes2a = addChildBlock("mapRes2a", new ResBlock(64, 1));
        mapRes2b = addChildBlock("mapRes2b", new ResBlock(64, 2));
        mapConv3 = addChildBlock("mapConv3", conv3x3(96, 2));
        mapRes3a = addChildBlock("mapRes3a", new ResBlock(96, 1));
        mapRes3b = addChildBlock("mapRes3b", new ResBlock(96, 2));
        mapCoarse = addChildBlock("mapCoarse", new SequentialBlock()
                .add(Conv2d.builder().setFilters(16).setKernelShape(new Shape(1, 1)).build())
                .add(Activation::relu)
                .add(Blocks.batchFlattenBlock())
                .add(Linear.builder().setUnits(192).build())
                .add(Activation::relu));
        mapSpatialAttn = addChildBlock("mapSpatialAttn", new QueryAttnPool(96, ATTN_QUERIES, 128));
        mapHead = addChildBlock("mapHead", linearLnRelu(256));

        // Local 21x21 tactical crop ResNet (21x21 -> 11x11 -> 6x6)
        cropConv1 = addChildBlock("cropConv1", conv3x3(48, 1));
        cropRes1 = addChildBlock("cropRes1", new ResBlock(48, 1));
        cropConv2 = addChildBlock("cropConv2", conv3x3(96, 2));
        cropRes2 = addChildBlock("cropRes2", new ResBlock(96, 1));
        cropConv3 = addChildBlock("cropConv3", conv3x3(128, 2));
        cropRes3 = addChildBlock("cropRes3", new ResBlock(128, 1));
        cropCoarse = addChildBlock("cropCoarse", new SequentialBlock()
                .add(Conv2d.builder().setFilters(16).setKernelShape(new Shape(1, 1)).build())
                .add(Activation::relu)
                .add(Blocks.batchFlattenBlock()));
        cropHead = addChildBlock("cropHead", linearLnRelu(256));

        // Split panel row encoders
        fullRowNet = addChildBlock("fullRowNet", rowNet(Snapshot.COLS));
        spellRowNet = addChildBlock("spellRowNet", rowNet(ObservationEncoder.SPELL_WIDTH));
        invenHead = addChildBlock("invenHead", new QueryAttnPool(ROW_DIM, ATTN_QUERIES, 192));
        monHead = addChildBlock("monHead", new QueryAttnPool(ROW_DIM, ATTN_QUERIES, 192));
        spellHead = addChildBlock("spellHead", new QueryAttnPool(ROW_DIM, ATTN_QUERIES, 192));
        equipHead = addChildBlock("equipHead", linearLnRelu(128));

        // Stats + prevAction + fusion + residual MLP
        statsNet = addChildBlock("statsNet", new SequentialBlock()
                .add(Linear.builder().setUnits(192).build())
                .add(LayerNorm.builder().build())
                .add(Activation::relu)
                .add(Linear.builder().setUnits(128).build())
                .add(Activation::relu));
        fuseIn = addChildBlock("fuseIn", linearLnRelu(HIDDEN));
        fuseRes = addChildBlock("fuseRes", new SequentialBlock()
                .add(Linear.builder().setUnits(HIDDEN).build())
                .add(Activation::relu)
                .add(Linear.builder().setUnits(HIDDEN).build()));
        fuseNorm = addChildBlock("fuseNorm", LayerNorm.builder().build());

        // Recurrent core (1-layer 768 LSTM)
        lstmX = addChildBlock("lstmX", Linear.builder().setUnits(4 * HIDDEN).build());
        lstmH = addChildBlock("lstmH", Linear.builder().setUnits(4 * HIDDEN).optBias(false).build());

        // Key decoder + 4-head entity cross-attention
        ctxProj = addChildBlock("ctxProj", Linear.builder().setUnits(CTX_DIM).build());
        initProj = addChildBlock("initProj", Linear.builder().setUnits(DECODER).build());
        decoder = addChildBlock("decoder", GRU.builder().setStateSize(DECODER).setNumLayers(1)
                .optBatchFirst(true).optReturnState(false).build());
        decQ = addChildBlock("decQ", Linear.builder().setUnits(DEC_ATTN_DIM).build());
        decK = addChildBlock("decK", Linear.builder().setUnits(DEC_ATTN_DIM).build());
        decV = addChildBlock("decV", Linear.builder().setUnits(DEC_ATTN_DIM).build());
        out = addChildBlock("out", Linear.builder().setUnits(ActionCodec.VOCAB).build());
    }

    private static Conv2d conv3x3(int filters, int stride) {
        return Conv2d.builder()
                .setFilters(filters)
                .setKernelShape(new Shape(3, 3))
                .optStride(new Shape(stride, stride))
                .optPadding(new Shape(1, 1))
                .build();
    }

    private static SequentialBlock linearLnRelu(int units) {
        return new SequentialBlock()
                .add(Linear.builder().setUnits(units).build())
                .add(LayerNorm.builder().build())
                .add(Activation::relu);
    }

    /** Per-row encoder for [M, glyph, rows, width] panels -> [M, ROW_DIM, rows, 1]. */
    private static SequentialBlock rowNet(int width) {
        Shape k = new Shape(1, 3), pad = new Shape(0, 1), stride = new Shape(1, 2);
        return new SequentialBlock()
                .add(Conv2d.builder().setFilters(32).setKernelShape(k).optPadding(pad).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(k).optStride(stride).optPadding(pad).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(64).setKernelShape(k).optStride(stride).optPadding(pad).build())
                .add(Activation::relu)
                .add(Conv2d.builder().setFilters(ROW_DIM).setKernelShape(new Shape(1, width / 4)).build())
                .add(Activation::relu);
    }

    /** Input order, matching {@link #forwardInternal} and {@link #core}. */
    public static NDList inputs(NDList batch, NDArray actionIn, NDArray h, NDArray c) {
        return new NDList(
                batch.get(BatchTensors.SCREEN_CHARS),
                batch.get(BatchTensors.SCREEN_ATTRS),
                batch.get(BatchTensors.FULL_PANEL_CHARS),
                batch.get(BatchTensors.FULL_PANEL_ATTRS),
                batch.get(BatchTensors.FULL_PANEL_MASK),
                batch.get(BatchTensors.FULL_PANEL_INDEX),
                batch.get(BatchTensors.SPELL_PANEL_CHARS),
                batch.get(BatchTensors.SPELL_PANEL_ATTRS),
                batch.get(BatchTensors.SPELL_PANEL_MASK),
                batch.get(BatchTensors.SPELL_PANEL_INDEX),
                batch.get(BatchTensors.CROP_CHARS),
                batch.get(BatchTensors.CROP_ATTRS),
                batch.get(BatchTensors.MAP_META),
                batch.get(BatchTensors.STATS),
                batch.get(BatchTensors.RACE),
                batch.get(BatchTensors.CLASS),
                actionIn,
                batch.get(BatchTensors.RESET),
                h, c);
    }

    /** Input shapes matching {@link #inputs} for {@code trainer.initialize(...)}. */
    public static Shape[] initShapes(int lanes, int steps) {
        int C = ObservationEncoder.CROP, L = ActionCodec.MAX_LEN;
        return new Shape[] {
                new Shape(lanes, steps, Snapshot.ROWS, Snapshot.COLS),
                new Shape(lanes, steps, Snapshot.ROWS, Snapshot.COLS),
                new Shape(lanes * steps * ObservationEncoder.FULL_PANELS, Snapshot.ROWS, Snapshot.COLS),
                new Shape(lanes * steps * ObservationEncoder.FULL_PANELS, Snapshot.ROWS, Snapshot.COLS),
                new Shape(lanes * steps * ObservationEncoder.FULL_PANELS, Snapshot.ROWS),
                new Shape(lanes, steps, ObservationEncoder.FULL_PANELS),
                new Shape(lanes * steps, ObservationEncoder.SPELL_ENTRIES, ObservationEncoder.SPELL_WIDTH),
                new Shape(lanes * steps, ObservationEncoder.SPELL_ENTRIES, ObservationEncoder.SPELL_WIDTH),
                new Shape(lanes * steps, ObservationEncoder.SPELL_ENTRIES),
                new Shape(lanes, steps),
                new Shape(lanes, steps, C, C),
                new Shape(lanes, steps, C, C),
                new Shape(lanes, steps, ObservationEncoder.MAP_META),
                new Shape(lanes, steps, ObservationEncoder.STATS),
                new Shape(lanes, steps),
                new Shape(lanes, steps),
                new Shape(lanes, steps, L),
                new Shape(lanes, steps),
                new Shape(lanes, HIDDEN),
                new Shape(lanes, HIDDEN)
        };
    }

    private static NDArray fwd(Block b, ParameterStore ps, NDArray x, boolean training) {
        return b.forward(ps, new NDList(x), training).singletonOrThrow();
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
        NDList core = core(ps, in, training);
        NDArray actionIn = in.get(16);
        long B = actionIn.getShape().get(0), T = actionIn.getShape().get(1), L = actionIn.getShape().get(2);
        NDArray logits = decode(ps, core.get(0), core.get(3), core.get(4), actionIn.reshape(B * T, L), training)
                .reshape(B, T, L, ActionCodec.VOCAB);
        return new NDList(logits, core.get(1), core.get(2));
    }

    /**
     * Observation encoders and LSTM.
     *
     * @return {@code [context [N, HIDDEN], newH [B, HIDDEN], newC [B, HIDDEN], mem [N, 96, 64], memMask [N, 96]]}
     */
    public NDList core(ParameterStore ps, NDList in, boolean training) {
        NDArray screenChars = in.get(0), screenAttrs = in.get(1);
        NDArray fullChars = in.get(2), fullAttrs = in.get(3), fullMask = in.get(4), fullIdx = in.get(5);
        NDArray spellChars = in.get(6), spellAttrs = in.get(7), spellMask = in.get(8), spellIdx = in.get(9);
        NDArray cropChars = in.get(10), cropAttrs = in.get(11);
        NDArray mapMeta = in.get(12), stats = in.get(13), race = in.get(14), cls = in.get(15);
        NDArray reset = in.get(17);
        NDArray h = in.get(18), c = in.get(19);

        long B = screenChars.getShape().get(0), T = screenChars.getShape().get(1), N = B * T;
        int crop = ObservationEncoder.CROP;
        NDManager m = screenChars.getManager();

        // 1. Split screen into Row 0 (message line) and Rows 1..22 (map/body)
        NDArray scFlat = screenChars.reshape(N, Snapshot.ROWS, Snapshot.COLS);
        NDArray saFlat = screenAttrs.reshape(N, Snapshot.ROWS, Snapshot.COLS);
        NDArray msgGlyph = glyphs(ps, scFlat.get(":, 0:1, :"), saFlat.get(":, 0:1, :"), training);
        NDArray msgConv = fwd(msgNet, ps, msgGlyph, training); // [N, 96, 1, 20]
        NDArray msgFlat = msgConv.reshape(N, 96, -1);
        NDArray msgF = fwd(msgHead, ps, NDArrays.concat(new NDList(
                msgFlat.max(new int[] {2}), msgFlat.mean(new int[] {2})), 1), training);

        // 2. Map/body ResNet with CoordConv + @-relative offsets + cursor channel
        NDArray bodyGlyph = glyphs(ps, scFlat.get(":, 1:23, :"), saFlat.get(":, 1:23, :"), training); // [N, 24, 22, 80]
        NDArray mapInput = NDArrays.concat(new NDList(bodyGlyph, buildMapCoords(m, mapMeta.reshape(N, ObservationEncoder.MAP_META))), 1);
        NDArray mx = Activation.relu(fwd(mapConv1, ps, mapInput, training));
        mx = fwd(mapConv2, ps, mx, training);
        mx = fwd(mapRes2a, ps, mx, training);
        mx = fwd(mapRes2b, ps, mx, training);
        mx = fwd(mapConv3, ps, mx, training);
        mx = fwd(mapRes3a, ps, mx, training);
        mx = Activation.relu(fwd(mapRes3b, ps, mx, training)); // [N, 96, 6, 20]
        NDArray mapCoarseF = fwd(mapCoarse, ps, mx, training); // [N, 192]
        NDArray mapTokens = mx.reshape(N, 96, 120).transpose(0, 2, 1); // [N, 120, 96]
        NDArray mapAttnF = mapSpatialAttn.forward(ps, new NDList(mapTokens), training).singletonOrThrow(); // [N, 128]
        NDArray mapF = fwd(mapHead, ps, NDArrays.concat(new NDList(mapCoarseF, mapAttnF), 1), training); // [N, 256]

        // 3. Tactical 21x21 crop ResNet with relative coordinate channels
        NDArray cropGlyph = glyphs(ps, cropChars.reshape(N, crop, crop), cropAttrs.reshape(N, crop, crop), training);
        NDArray cropInput = NDArrays.concat(new NDList(cropGlyph, buildCropCoords(m, N, crop)), 1);
        NDArray cx = fwd(cropConv1, ps, cropInput, training);
        cx = fwd(cropRes1, ps, cx, training);
        cx = fwd(cropConv2, ps, cx, training);
        cx = fwd(cropRes2, ps, cx, training);
        cx = fwd(cropConv3, ps, cx, training);
        cx = Activation.relu(fwd(cropRes3, ps, cx, training)); // [N, 128, 6, 6]
        NDArray cxFlat = cx.reshape(N, 128, -1);
        NDArray cropF = fwd(cropHead, ps, NDArrays.concat(new NDList(
                fwd(cropCoarse, ps, cx, training),
                cxFlat.max(new int[] {2}),
                cxFlat.mean(new int[] {2})), 1), training); // [N, 256]

        // 4. Deduplicated full-width panels (INVEN, EQUIP, MONLIST)
        long uf = fullChars.getShape().get(0);
        NDArray fullEnc = fwd(fullRowNet, ps, glyphs(ps, fullChars, fullAttrs, training), training)
                .squeeze(-1).transpose(0, 2, 1).reshape(uf, Snapshot.ROWS * ROW_DIM);
        NDArray fIdxFlat = fullIdx.reshape(N * ObservationEncoder.FULL_PANELS);
        NDArray fullRows = fIdxFlat.getNDArrayInternal()
                .embedding(fIdxFlat, fullEnc, SparseFormat.DENSE).singletonOrThrow()
                .reshape(N, ObservationEncoder.FULL_PANELS, Snapshot.ROWS, ROW_DIM);
        NDArray fullMasks = fIdxFlat.getNDArrayInternal()
                .embedding(fIdxFlat, fullMask, SparseFormat.DENSE).singletonOrThrow()
                .reshape(N, ObservationEncoder.FULL_PANELS, Snapshot.ROWS);

        NDArray invenRows = fullRows.get(":, 0, :, :"); // [N, 24, 64]
        NDArray invenMask = fullMasks.get(":, 0, :");   // [N, 24]
        NDArray equipRows = fullRows.get(":, 1, 0:" + EQUIP_SLOTS + ", :"); // [N, 12, 64]
        NDArray monRows = fullRows.get(":, 2, :, :");   // [N, 24, 64]
        NDArray monMask = fullMasks.get(":, 2, :");     // [N, 24]

        // 5. Deduplicated spells panel (48 entries of width 40)
        long us = spellChars.getShape().get(0);
        NDArray spellEnc = fwd(spellRowNet, ps, glyphs(ps, spellChars, spellAttrs, training), training)
                .squeeze(-1).transpose(0, 2, 1).reshape(us, ObservationEncoder.SPELL_ENTRIES * ROW_DIM);
        NDArray sIdxFlat = spellIdx.reshape(N);
        NDArray spellRows = sIdxFlat.getNDArrayInternal()
                .embedding(sIdxFlat, spellEnc, SparseFormat.DENSE).singletonOrThrow()
                .reshape(N, ObservationEncoder.SPELL_ENTRIES, ROW_DIM);
        NDArray spellMasks = sIdxFlat.getNDArrayInternal()
                .embedding(sIdxFlat, spellMask, SparseFormat.DENSE).singletonOrThrow()
                .reshape(N, ObservationEncoder.SPELL_ENTRIES);

        // Per-panel heads (permutation-invariant for inven/mon/spells, positional for 12 equip slots)
        NDArray invenF = invenHead.forward(ps, new NDList(invenRows, invenMask), training).singletonOrThrow(); // [N, 192]
        NDArray monF = monHead.forward(ps, new NDList(monRows, monMask), training).singletonOrThrow();         // [N, 192]
        NDArray spellF = spellHead.forward(ps, new NDList(spellRows, spellMasks), training).singletonOrThrow();// [N, 192]
        NDArray equipF = fwd(equipHead, ps, equipRows.reshape(N, EQUIP_SLOTS * ROW_DIM), training);            // [N, 128]
        NDArray panelF = NDArrays.concat(new NDList(invenF, equipF, monF, spellF), 1);                         // [N, 704]

        // 6. Stats + race/class
        NDArray statsF = fwd(statsNet, ps, NDArrays.concat(new NDList(
                stats.reshape(N, ObservationEncoder.STATS),
                fwd(raceEmb, ps, race.reshape(N), training),
                fwd(classEmb, ps, cls.reshape(N), training)), 1), training); // [N, 128]

        // 7. Fusion + residual MLP + 1-layer 768 LSTM
        NDArray f0 = fwd(fuseIn, ps, NDArrays.concat(new NDList(mapF, cropF, msgF, panelF, statsF), 1), training);
        NDArray feat = Activation.relu(fwd(fuseNorm, ps, f0.add(fwd(fuseRes, ps, f0, training)), training));

        NDArray gx = fwd(lstmX, ps, feat, training).reshape(B, T, 4L * HIDDEN);
        NDList hs = new NDList();
        for (long t = 0; t < T; t++) {
            NDArray keep = reset.get(":, " + t).mul(-1).add(1).expandDims(1);
            // Use keep (owned by the batch sub-manager) as receiver so h, c, and lstmH outputs never
            // leak onto a caller's long-lived state manager.
            h = keep.mul(h);
            c = keep.mul(c);
            NDList g = gx.get(":, " + t + ", :").add(fwd(lstmH, ps, h, training)).split(4, 1);
            c = Activation.sigmoid(g.get(1)).mul(c).add(Activation.sigmoid(g.get(0)).mul(g.get(2).tanh()));
            h = Activation.sigmoid(g.get(3)).mul(c.tanh());
            hs.add(h);
        }

        // Entity memory for decoder cross-attention: [inven (24), mon (24), spells (48)] = 96 rows
        NDArray mem = NDArrays.concat(new NDList(invenRows, monRows, spellRows), 1);         // [N, 96, 64]
        NDArray memMask = NDArrays.concat(new NDList(invenMask, monMask, spellMasks), 1);    // [N, 96]

        return new NDList(NDArrays.stack(hs, 1).reshape(N, HIDDEN), h, c, mem, memMask);
    }

    /**
     * Key decoder with 4-head cross-attention over entity memory ({@code mem [N, 96, 64]}).
     * Returns logits {@code [N, L, VOCAB]}.
     */
    public NDArray decode(ParameterStore ps, NDArray core, NDArray mem, NDArray memMask,
            NDArray actionIn, boolean training) {
        long N = actionIn.getShape().get(0), L = actionIn.getShape().get(1);
        NDArray tokens = fwd(tokenEmb, ps, actionIn, training); // [N, L, 96]
        NDArray ctx = fwd(ctxProj, ps, core, training).expandDims(1).repeat(1, L); // [N, L, 256]
        NDArray h0 = fwd(initProj, ps, core, training).tanh().expandDims(0);      // [1, N, 512]
        NDArray y = decoder.forward(ps, new NDList(NDArrays.concat(new NDList(tokens, ctx), 2), h0), training)
                .singletonOrThrow(); // [N, L, 512]

        // 4-head scaled dot-product cross-attention (folded into 3D matMul for MPS)
        NDArray q = fwd(decQ, ps, y.reshape(N * L, DECODER), training)
                .reshape(N, L, DEC_HEADS, DEC_HEAD_DIM).transpose(0, 2, 1, 3)
                .reshape(N * DEC_HEADS, L, DEC_HEAD_DIM);
        NDArray memFlat = mem.reshape(N * MEM_LEN, ROW_DIM);
        NDArray k = fwd(decK, ps, memFlat, training)
                .reshape(N, MEM_LEN, DEC_HEADS, DEC_HEAD_DIM).transpose(0, 2, 3, 1)
                .reshape(N * DEC_HEADS, DEC_HEAD_DIM, MEM_LEN);
        NDArray v = fwd(decV, ps, memFlat, training)
                .reshape(N, MEM_LEN, DEC_HEAD_DIM * DEC_HEADS)
                .mul(memMask.expandDims(-1))
                .reshape(N, MEM_LEN, DEC_HEADS, DEC_HEAD_DIM).transpose(0, 2, 1, 3)
                .reshape(N * DEC_HEADS, MEM_LEN, DEC_HEAD_DIM);

        NDArray negMask = memMask.mul(-1f).add(1f).mul(-1e4f)
                .expandDims(1).repeat(1, DEC_HEADS).reshape(N * DEC_HEADS, 1, MEM_LEN);
        NDArray attn = q.matMul(k).div((float) Math.sqrt(DEC_HEAD_DIM)).add(negMask).softmax(-1);
        NDArray attended = attn.matMul(v)
                .reshape(N, DEC_HEADS, L, DEC_HEAD_DIM).transpose(0, 2, 1, 3)
                .reshape(N, L, DEC_ATTN_DIM);

        NDArray combined = NDArrays.concat(new NDList(y, attended), 2); // [N, L, 512 + 128]
        return fwd(out, ps, combined.reshape(N * L, DECODER + DEC_ATTN_DIM), training)
                .reshape(N, L, ActionCodec.VOCAB);
    }

    /** Builds [N, 5, 22, 80] CoordConv + @-relative offset + cursor indicator channels on device. */
    private static NDArray buildMapCoords(NDManager m, NDArray meta) {
        long N = meta.getShape().get(0);
        NDArray ys = m.arange(0f, MAP_H, 1f, DataType.FLOAT32).reshape(1, 1, MAP_H, 1);
        NDArray xs = m.arange(0f, MAP_W, 1f, DataType.FLOAT32).reshape(1, 1, 1, MAP_W);

        NDArray yNorm = ys.div((MAP_H - 1) / 2f).sub(1f).broadcast(new Shape(N, 1, MAP_H, MAP_W));
        NDArray xNorm = xs.div((MAP_W - 1) / 2f).sub(1f).broadcast(new Shape(N, 1, MAP_H, MAP_W));

        NDArray py = meta.get(":, 0").reshape(N, 1, 1, 1);
        NDArray px = meta.get(":, 1").reshape(N, 1, 1, 1);
        NDArray hasAt = meta.get(":, 2").reshape(N, 1, 1, 1);
        NDArray cy = meta.get(":, 3").reshape(N, 1, 1, 1);
        NDArray cx = meta.get(":, 4").reshape(N, 1, 1, 1);

        NDArray dyAt = ys.sub(py).div((float) MAP_H).mul(hasAt).broadcast(new Shape(N, 1, MAP_H, MAP_W));
        NDArray dxAt = xs.sub(px).div((float) MAP_W).mul(hasAt).broadcast(new Shape(N, 1, MAP_H, MAP_W));
        NDArray isCy = ys.sub(cy).abs().lt(0.5f).toType(DataType.FLOAT32, false);
        NDArray isCx = xs.sub(cx).abs().lt(0.5f).toType(DataType.FLOAT32, false);
        NDArray isCursor = isCy.mul(isCx); // [N, 1, 22, 80]

        return NDArrays.concat(new NDList(yNorm, xNorm, dyAt, dxAt, isCursor), 1);
    }

    /** Builds [N, 2, C, C] relative coordinate channels in [-1, 1] for the tactical crop. */
    private static NDArray buildCropCoords(NDManager m, long N, int crop) {
        float half = (crop - 1) / 2f;
        NDArray g = m.arange(0f, crop, 1f, DataType.FLOAT32).sub(half).div(half);
        NDArray dy = g.reshape(1, 1, crop, 1).broadcast(new Shape(N, 1, crop, crop));
        NDArray dx = g.reshape(1, 1, 1, crop).broadcast(new Shape(N, 1, crop, crop));
        return NDArrays.concat(new NDList(dy, dx), 1);
    }

    /** Char + colour embeddings of an [N,H,W] glyph grid as contiguous NCHW [N, 24, H, W]. */
    private NDArray glyphs(ParameterStore ps, NDArray chars, NDArray attrs, boolean training) {
        Shape s = chars.getShape();
        long n = s.get(0), h = s.get(1), w = s.get(2), d = GLYPH_DIM;
        // Reshaping through 2-D forces a contiguous NCHW copy, avoiding ~6x slower MPS conv backward.
        return NDArrays.concat(new NDList(fwd(charEmb, ps, chars, training), fwd(attrEmb, ps, attrs, training)), 3)
                .transpose(0, 3, 1, 2).reshape(n, d * h * w).reshape(n, d, h, w);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputs) {
        Shape a = inputs[16];
        return new Shape[] {
                new Shape(a.get(0), a.get(1), a.get(2), ActionCodec.VOCAB),
                new Shape(a.get(0), HIDDEN),
                new Shape(a.get(0), HIDDEN)
        };
    }

    /**
     * Legacy stats width widened from by {@link #loadParameters} (35 or 38), or 0 if the
     * checkpoint was already at the current {@link ObservationEncoder#STATS} width.
     */
    public int widenedFromStats() {
        return widenedFromStats;
    }

    /** @deprecated use {@link #widenedFromStats()} != 0. */
    @Deprecated
    public boolean wasWidenedFromLegacy35() {
        return widenedFromStats != 0;
    }

    Block statsNetBlock() {
        return statsNet;
    }

    /**
     * Loads parameters, transparently widening legacy {@code stats=35} / {@code stats=38}
     * checkpoints to the current {@link ObservationEncoder#STATS} width by zero-initializing
     * the new columns of {@code statsNet}'s first linear layer (preserving bit-identical
     * logits at step 0, since the new features are multiplied by zero weights).
     */
    @Override
    public void loadParameters(NDManager manager, DataInputStream is)
            throws IOException, MalformedModelException {
        super.loadParameters(manager, is);
        widenedFromStats = widenLegacyStatsNetIfNeeded(manager);
    }

    /**
     * Pure column mapping for legacy widening, exposed for tests. Fills {@code newW}
     * (rows x newCols) from {@code oldW} (rows x oldCols), zero-filling inserted columns:
     * <ul>
     *   <li>{@code 35 -> 41}: {@code src[0..31) -> dst[0..31)}, zeros {@code [31..34)},
     *       {@code src[31..35) -> dst[34..38)}, zeros {@code [38..41)},
     *       {@code src[35..59) -> dst[41..65)}.</li>
     *   <li>{@code 38 -> 41}: {@code src[0..38) -> dst[0..38)}, zeros {@code [38..41)},
     *       {@code src[38..62) -> dst[41..65)}.</li>
     * </ul>
     */
    static void widenStatsWeight(float[] oldW, int rows, int oldCols, float[] newW, int newCols) {
        int oldStats = oldCols - 2 * CAT_DIM;
        int newStats = newCols - 2 * CAT_DIM;
        if (oldStats == LEGACY_STATS_35 && newStats == ObservationEncoder.STATS) {
            for (int r = 0; r < rows; r++) {
                int src = r * oldCols;
                int dst = r * newCols;
                System.arraycopy(oldW, src, newW, dst, LEGACY_LF_INSERT_COL);
                // [LEGACY_LF_INSERT_COL .. +3) stay 0.0f (new lf_* columns).
                System.arraycopy(oldW, src + LEGACY_LF_INSERT_COL, newW, dst + LEGACY_LF_INSERT_COL + 3,
                        LEGACY_STATS_35 - LEGACY_LF_INSERT_COL);
                // [BREEDER_INSERT_COL .. +3) stay 0.0f (new breeder columns).
                System.arraycopy(oldW, src + LEGACY_STATS_35, newW, dst + newStats, 2 * CAT_DIM);
            }
        } else if (oldStats == LEGACY_STATS_38 && newStats == ObservationEncoder.STATS) {
            for (int r = 0; r < rows; r++) {
                int src = r * oldCols;
                int dst = r * newCols;
                System.arraycopy(oldW, src, newW, dst, BREEDER_INSERT_COL);
                // [BREEDER_INSERT_COL .. +3) stay 0.0f (new breeder columns).
                System.arraycopy(oldW, src + BREEDER_INSERT_COL, newW, dst + newStats, 2 * CAT_DIM);
            }
        } else {
            throw new IllegalArgumentException("unsupported stats widening " + oldStats + " -> " + newStats);
        }
    }

    private int widenLegacyStatsNetIfNeeded(NDManager manager)
            throws IOException, MalformedModelException {
        Block firstLinear = statsNet.getChildren().valueAt(0);
        Parameter weightParam = firstLinear.getDirectParameters().get("weight");
        if (weightParam == null || !weightParam.isInitialized()) return 0;
        NDArray oldArr = weightParam.getArray();
        Shape shape = oldArr.getShape();
        int expectedCols = ObservationEncoder.STATS + 2 * CAT_DIM;
        if (shape.dimension() != 2 || shape.get(1) == expectedCols) {
            return 0;
        }
        int oldStats = Math.toIntExact(shape.get(1)) - 2 * CAT_DIM;
        if (oldStats != LEGACY_STATS_35 && oldStats != LEGACY_STATS_38) {
            return 0;
        }
        int legacyCols = Math.toIntExact(shape.get(1));
        int rows = Math.toIntExact(shape.get(0));
        float[] oldW;
        try (NDManager sub = oldArr.getManager().newSubManager()) {
            oldArr.tempAttach(sub);
            oldW = oldArr.toFloatArray();
        }
        float[] newW = new float[rows * expectedCols];
        widenStatsWeight(oldW, rows, legacyCols, newW, expectedCols);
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
        statsNet.initialize(manager, dt, new Shape(1, expectedCols));
        return oldStats;
    }

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        int crop = ObservationEncoder.CROP;
        charEmb.initialize(m, dt, new Shape(1, 1));
        attrEmb.initialize(m, dt, new Shape(1, 1));
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        tokenEmb.initialize(m, dt, new Shape(1, 1));

        msgNet.initialize(m, dt, new Shape(1, GLYPH_DIM, 1, Snapshot.COLS));
        msgHead.initialize(m, dt, new Shape(1, 96 * 2));

        mapConv1.initialize(m, dt, new Shape(1, MAP_CHANNELS, MAP_H, MAP_W));
        mapConv2.initialize(m, dt, new Shape(1, 32, MAP_H, MAP_W));
        mapRes2a.initialize(m, dt, new Shape(1, 64, 11, 40));
        mapRes2b.initialize(m, dt, new Shape(1, 64, 11, 40));
        mapConv3.initialize(m, dt, new Shape(1, 64, 11, 40));
        mapRes3a.initialize(m, dt, new Shape(1, 96, 6, 20));
        mapRes3b.initialize(m, dt, new Shape(1, 96, 6, 20));
        mapCoarse.initialize(m, dt, new Shape(1, 96, 6, 20));
        mapSpatialAttn.initialize(m, dt, new Shape(1, 120, 96));
        mapHead.initialize(m, dt, new Shape(1, 192 + 128));

        cropConv1.initialize(m, dt, new Shape(1, CROP_CHANNELS, crop, crop));
        cropRes1.initialize(m, dt, new Shape(1, 48, crop, crop));
        cropConv2.initialize(m, dt, new Shape(1, 48, crop, crop));
        cropRes2.initialize(m, dt, new Shape(1, 96, 11, 11));
        cropConv3.initialize(m, dt, new Shape(1, 96, 11, 11));
        cropRes3.initialize(m, dt, new Shape(1, 128, 6, 6));
        cropCoarse.initialize(m, dt, new Shape(1, 128, 6, 6));
        cropHead.initialize(m, dt, new Shape(1, 16 * 6 * 6 + 128 * 2));

        fullRowNet.initialize(m, dt, new Shape(1, GLYPH_DIM, Snapshot.ROWS, Snapshot.COLS));
        spellRowNet.initialize(m, dt, new Shape(1, GLYPH_DIM, ObservationEncoder.SPELL_ENTRIES, ObservationEncoder.SPELL_WIDTH));
        invenHead.initialize(m, dt, new Shape(1, Snapshot.ROWS, ROW_DIM), new Shape(1, Snapshot.ROWS));
        monHead.initialize(m, dt, new Shape(1, Snapshot.ROWS, ROW_DIM), new Shape(1, Snapshot.ROWS));
        spellHead.initialize(m, dt, new Shape(1, ObservationEncoder.SPELL_ENTRIES, ROW_DIM),
                new Shape(1, ObservationEncoder.SPELL_ENTRIES));
        equipHead.initialize(m, dt, new Shape(1, EQUIP_SLOTS * ROW_DIM));

        statsNet.initialize(m, dt, new Shape(1, ObservationEncoder.STATS + 2 * CAT_DIM));
        fuseIn.initialize(m, dt, new Shape(1, 256 + 256 + 128 + (192 * 3 + 128) + 128));
        fuseRes.initialize(m, dt, new Shape(1, HIDDEN));
        fuseNorm.initialize(m, dt, new Shape(1, HIDDEN));

        lstmX.initialize(m, dt, new Shape(1, HIDDEN));
        lstmH.initialize(m, dt, new Shape(1, HIDDEN));

        ctxProj.initialize(m, dt, new Shape(1, HIDDEN));
        initProj.initialize(m, dt, new Shape(1, HIDDEN));
        decoder.initialize(m, dt, new Shape(1, 1, TOKEN_DIM + CTX_DIM));
        decQ.initialize(m, dt, new Shape(1, DECODER));
        decK.initialize(m, dt, new Shape(1, ROW_DIM));
        decV.initialize(m, dt, new Shape(1, ROW_DIM));
        out.initialize(m, dt, new Shape(1, DECODER + DEC_ATTN_DIM));
    }

    /** Pre-activation 2D residual block: {@code x + conv2(relu(conv1(relu(x))))}. */
    private static final class ResBlock extends AbstractBlock {
        private final Block c1, c2;

        ResBlock(int channels, int dilation) {
            Shape k = new Shape(3, 3);
            Shape pad = new Shape(dilation, dilation);
            Shape dil = new Shape(dilation, dilation);
            c1 = addChildBlock("c1", Conv2d.builder().setFilters(channels).setKernelShape(k)
                    .optPadding(pad).optDilation(dil).build());
            c2 = addChildBlock("c2", Conv2d.builder().setFilters(channels).setKernelShape(k)
                    .optPadding(pad).optDilation(dil).build());
        }

        @Override
        protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
            NDArray x = in.get(0);
            NDArray y = Activation.relu(x);
            y = fwd(c1, ps, y, training);
            y = Activation.relu(y);
            y = fwd(c2, ps, y, training);
            return new NDList(x.add(y));
        }

        @Override
        public Shape[] getOutputShapes(Shape[] inputs) {
            return new Shape[] {inputs[0]};
        }

        @Override
        protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
            c1.initialize(m, dt, inputShapes[0]);
            c2.initialize(m, dt, inputShapes[0]);
        }
    }

    /**
     * Permutation-invariant multi-query attention pooling + masked max pooling over {@code [N, M, D]}
     * tokens (with optional {@code [N, M]} mask where 1 = valid, 0 = blank). All-blank inputs cleanly
     * produce zeros with no NaNs.
     */
    private static final class QueryAttnPool extends AbstractBlock {
        private final int inDim, numQueries, outDim;
        private final Parameter queries;
        private final Block keyProj, valProj, outProj;

        QueryAttnPool(int inDim, int numQueries, int outDim) {
            this.inDim = inDim;
            this.numQueries = numQueries;
            this.outDim = outDim;
            queries = addParameter(Parameter.builder().setName("queries")
                    .setType(Parameter.Type.WEIGHT)
                    .optShape(new Shape(1, numQueries, inDim)).build());
            keyProj = addChildBlock("keyProj", Linear.builder().setUnits(inDim).build());
            valProj = addChildBlock("valProj", Linear.builder().setUnits(inDim).build());
            outProj = addChildBlock("outProj", linearLnRelu(outDim));
        }

        @Override
        protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
            NDArray tokens = in.get(0); // [N, M, D]
            NDArray mask = in.size() > 1 ? in.get(1) : null; // [N, M]
            long N = tokens.getShape().get(0), M = tokens.getShape().get(1);

            NDArray flat = tokens.reshape(N * M, inDim);
            NDArray k = fwd(keyProj, ps, flat, training).reshape(N, M, inDim);
            NDArray v = fwd(valProj, ps, flat, training).reshape(N, M, inDim);
            // Compute scores from k (owned by the batch sub-manager) rather than from the parameter
            // queries (owned by root), and attach the transposed view to tokens' manager so nothing
            // leaks onto root across batches.
            NDManager batchMgr = tokens.getManager();
            NDArray qT = ps.getValue(queries, tokens.getDevice(), training).transpose(0, 2, 1); // [1, D, Q]
            qT.attach(batchMgr);
            NDArray scores = k.matMul(qT).transpose(0, 2, 1).div((float) Math.sqrt(inDim)); // [N, Q, M]
            NDArray maxPool;
            if (mask != null) {
                NDArray inv = mask.mul(-1f).add(1f); // 1 where blank
                scores = scores.add(inv.mul(-1e4f).expandDims(1));
                v = v.mul(mask.expandDims(-1)); // zeroes blank values (prevents leakage when all blank)
                NDArray hasAny = mask.max(new int[] {1}).expandDims(-1); // [N, 1]
                maxPool = tokens.add(inv.mul(-1e4f).expandDims(-1)).max(new int[] {1}).mul(hasAny);
            } else {
                maxPool = tokens.max(new int[] {1});
            }
            NDArray attn = scores.softmax(-1); // [N, Q, M]
            NDArray pooled = attn.matMul(v).reshape(N, (long) numQueries * inDim);
            NDArray y = fwd(outProj, ps, NDArrays.concat(new NDList(pooled, maxPool), 1), training);
            return new NDList(y);
        }

        @Override
        public Shape[] getOutputShapes(Shape[] inputs) {
            return new Shape[] {new Shape(inputs[0].get(0), outDim)};
        }

        @Override
        protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
            keyProj.initialize(m, dt, new Shape(1, inDim));
            valProj.initialize(m, dt, new Shape(1, inDim));
            outProj.initialize(m, dt, new Shape(1, (long) numQueries * inDim + inDim));
        }
    }
}
