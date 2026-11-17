package angband.training.bc;

import angband.training.Snapshot;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import java.nio.ByteBuffer;

/**
 * Copies a {@link Batch} into DJL arrays on the manager's device. Id arrays become INT64 (what
 * embeddings and the loss expect); they are uploaded as INT8/INT32 and widened on the device.
 *
 * <p>Use {@code Device.of("mps", 0)} for the Apple GPU, not {@code Device.fromName("mps")}
 * (see HANDOVER.md).
 */
public final class BatchTensors {
    public static final String SCREEN_CHARS = "screenChars", SCREEN_ATTRS = "screenAttrs",
            PANEL_CHARS = "panelChars", PANEL_ATTRS = "panelAttrs", PANEL_INDEX = "panelIndex",
            CROP_CHARS = "cropChars", CROP_ATTRS = "cropAttrs", STATS = "stats", RACE = "race",
            CLASS = "class", ACTION_IN = "actionIn", ACTION_OUT = "actionOut",
            ACTION_MASK = "actionMask", RESET = "reset";

    /** The distinct panels are padded to a multiple of this. */
    public static final int PANEL_BUCKET = 64;

    private BatchTensors() {
    }

    /**
     * Returns, in this order: screenChars [B,T,24,80], screenAttrs, panelChars [U,24,80] (the
     * batch's distinct panels, padded to a multiple of {@link #PANEL_BUCKET}), panelAttrs,
     * panelIndex [B,T,P] (into panelChars), cropChars [B,T,C,C],
     * cropAttrs, stats [B,T,S] (float), race [B,T], class [B,T], actionIn [B,T,L],
     * actionOut [B,T,L], actionMask [B,T] (float), reset [B,T] (float). Arrays are named.
     */
    public static NDList toNDList(NDManager m, Batch b) {
        int B = b.lanes, T = b.steps, C = ObservationEncoder.CROP, L = ActionCodec.MAX_LEN;
        // Few distinct shapes, so MPS can reuse its compiled kernels.
        int u = Math.min(b.size() * Snapshot.PANELS, Math.max(1, (b.panelCount + PANEL_BUCKET - 1) / PANEL_BUCKET) * PANEL_BUCKET);
        NDList list = new NDList(
                ids(m, b.screenChars, new Shape(B, T, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.screenAttrs, new Shape(B, T, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.panelChars, u * Snapshot.CELLS, new Shape(u, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.panelAttrs, u * Snapshot.CELLS, new Shape(u, Snapshot.ROWS, Snapshot.COLS)),
                m.create(b.panelIndex, new Shape(B, T, Snapshot.PANELS)).toType(DataType.INT64, false),
                ids(m, b.cropChars, new Shape(B, T, C, C)),
                ids(m, b.cropAttrs, new Shape(B, T, C, C)),
                m.create(b.stats, new Shape(B, T, ObservationEncoder.STATS)),
                ids(m, b.race, new Shape(B, T)),
                ids(m, b.cls, new Shape(B, T)),
                m.create(b.actionIn, new Shape(B, T, L)).toType(DataType.INT64, false),
                m.create(b.actionOut, new Shape(B, T, L)).toType(DataType.INT64, false),
                m.create(b.actionMask, new Shape(B, T)),
                m.create(b.reset, new Shape(B, T)));
        String[] names = {SCREEN_CHARS, SCREEN_ATTRS, PANEL_CHARS, PANEL_ATTRS, PANEL_INDEX, CROP_CHARS, CROP_ATTRS, STATS, RACE, CLASS,
            ACTION_IN, ACTION_OUT, ACTION_MASK, RESET};
        for (int i = 0; i < names.length; i++) list.get(i).setName(names[i]);
        return list;
    }

    private static NDArray ids(NDManager m, byte[] data, Shape shape) {
        return ids(m, data, data.length, shape);
    }

    private static NDArray ids(NDManager m, byte[] data, int length, Shape shape) {
        ByteBuffer buf = ByteBuffer.allocateDirect(length);
        buf.put(data, 0, length).flip();
        return m.create(buf, shape, DataType.INT8).toType(DataType.INT64, false);
    }
}
