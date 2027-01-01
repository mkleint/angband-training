package angband.training.bc;

import angband.training.Snapshot;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;

import java.nio.ByteBuffer;
import java.util.Arrays;

/**
 * Copies a {@link Batch} into DJL arrays on the manager's device. Id arrays become INT64 (what
 * embeddings and the loss expect); they are uploaded as INT8/INT32 and widened on the device.
 *
 * <p>Use {@code Device.of("mps", 0)} for the Apple GPU, not {@code Device.fromName("mps")}
 * (see HANDOVER.md).
 */
public final class BatchTensors {
    public static final String SCREEN_CHARS = "screenChars", SCREEN_ATTRS = "screenAttrs",
            FULL_PANEL_CHARS = "fullPanelChars", FULL_PANEL_ATTRS = "fullPanelAttrs",
            FULL_PANEL_MASK = "fullPanelMask", FULL_PANEL_INDEX = "fullPanelIndex",
            SPELL_PANEL_CHARS = "spellPanelChars", SPELL_PANEL_ATTRS = "spellPanelAttrs",
            SPELL_PANEL_MASK = "spellPanelMask", SPELL_PANEL_INDEX = "spellPanelIndex",
            CROP_CHARS = "cropChars", CROP_ATTRS = "cropAttrs", MAP_META = "mapMeta",
            STATS = "stats", RACE = "race", CLASS = "class",
            ACTION_IN = "actionIn", ACTION_OUT = "actionOut",
            ACTION_MASK = "actionMask", ACTION_WEIGHT = "actionWeight", RESET = "reset";

    /** Minimum power-of-2 bucket for distinct full panels so MPS reuses compiled graphs & heaps. */
    public static final int FULL_PANEL_BUCKET = 64;
    /** Minimum power-of-2 bucket for distinct spell panels. */
    public static final int SPELL_PANEL_BUCKET = 16;

    private BatchTensors() {
    }

    /**
     * Rounds {@code count} up to the nearest power-of-2 multiple of {@code minBucket}, clamped to
     * {@code [1, maxCount]}. Using geometric buckets instead of linear increments keeps the number
     * of distinct MPS tensor shapes to {@code O(log N)} (~8 vs ~100+), preventing unbounded
     * {@code MPSGraphExecutable} cache growth and 1 GB {@code MTLHeap} fragmentation.
     */
    static int bucketSize(int count, int minBucket, int maxCount) {
        if (maxCount <= 0) return 0;
        if (count >= maxCount) return maxCount;
        int target = Math.max(count, minBucket);
        int b = minBucket;
        while (b < target && b < maxCount) {
            if (b > maxCount / 2) {
                return maxCount;
            }
            b <<= 1;
        }
        return Math.min(b, maxCount);
    }

    public static NDList toNDList(NDManager m, Batch b) {
        int B = b.lanes, T = b.steps, C = ObservationEncoder.CROP, L = ActionCodec.MAX_LEN;
        int uf = bucketSize(b.fullPanelCount, FULL_PANEL_BUCKET, b.size() * ObservationEncoder.FULL_PANELS);
        int us = bucketSize(b.spellPanelCount, SPELL_PANEL_BUCKET, b.size());
        int spellCells = ObservationEncoder.SPELL_ENTRIES * ObservationEncoder.SPELL_WIDTH;

        NDList list = new NDList(
                ids(m, b.screenChars, new Shape(B, T, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.screenAttrs, new Shape(B, T, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.fullPanelChars, uf * Snapshot.CELLS, new Shape(uf, Snapshot.ROWS, Snapshot.COLS)),
                ids(m, b.fullPanelAttrs, uf * Snapshot.CELLS, new Shape(uf, Snapshot.ROWS, Snapshot.COLS)),
                floats(m, b.fullPanelMask, uf * Snapshot.ROWS, new Shape(uf, Snapshot.ROWS)),
                m.create(b.fullPanelIndex, new Shape(B, T, ObservationEncoder.FULL_PANELS)).toType(DataType.INT64, false),
                ids(m, b.spellPanelChars, us * spellCells,
                        new Shape(us, ObservationEncoder.SPELL_ENTRIES, ObservationEncoder.SPELL_WIDTH)),
                ids(m, b.spellPanelAttrs, us * spellCells,
                        new Shape(us, ObservationEncoder.SPELL_ENTRIES, ObservationEncoder.SPELL_WIDTH)),
                floats(m, b.spellPanelMask, us * ObservationEncoder.SPELL_ENTRIES,
                        new Shape(us, ObservationEncoder.SPELL_ENTRIES)),
                m.create(b.spellPanelIndex, new Shape(B, T)).toType(DataType.INT64, false),
                ids(m, b.cropChars, new Shape(B, T, C, C)),
                ids(m, b.cropAttrs, new Shape(B, T, C, C)),
                m.create(b.mapMeta, new Shape(B, T, ObservationEncoder.MAP_META)),
                m.create(b.stats, new Shape(B, T, ObservationEncoder.STATS)),
                ids(m, b.race, new Shape(B, T)),
                ids(m, b.cls, new Shape(B, T)),
                m.create(b.actionIn, new Shape(B, T, L)).toType(DataType.INT64, false),
                m.create(b.actionOut, new Shape(B, T, L)).toType(DataType.INT64, false),
                m.create(b.actionMask, new Shape(B, T)),
                m.create(b.actionWeight, new Shape(B, T)),
                m.create(b.reset, new Shape(B, T)));
        String[] names = {
                SCREEN_CHARS, SCREEN_ATTRS,
                FULL_PANEL_CHARS, FULL_PANEL_ATTRS, FULL_PANEL_MASK, FULL_PANEL_INDEX,
                SPELL_PANEL_CHARS, SPELL_PANEL_ATTRS, SPELL_PANEL_MASK, SPELL_PANEL_INDEX,
                CROP_CHARS, CROP_ATTRS, MAP_META, STATS, RACE, CLASS,
                ACTION_IN, ACTION_OUT, ACTION_MASK, ACTION_WEIGHT, RESET
        };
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

    private static NDArray floats(NDManager m, float[] data, int length, Shape shape) {
        return m.create(length == data.length ? data : Arrays.copyOf(data, length), shape);
    }
}
