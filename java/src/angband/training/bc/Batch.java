package angband.training.bc;

import angband.training.Snapshot;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * One training batch as plain arrays, laid out [lanes, steps, ...] row-major; step i of the
 * flattened batch is lane * steps + t.
 *
 * <p>Each lane is a continuous stream of decisions: lane k of the next batch continues where
 * lane k of this batch ended, so a recurrent model can carry its state between batches.
 * {@link #reset} marks steps before which that state must be zeroed (new trace file or a new
 * character).
 */
public final class Batch {
    public final int lanes, steps;

    /** [B, T, 24, 80] char ids (see {@link ObservationEncoder}). */
    public final byte[] screenChars, screenAttrs;
    /**
     * [U, 24, 80] the distinct panels (inventory, equipment, monster list, spells) of this batch; only
     * the first {@link #panelCount} are used. Panels rarely change between decisions (~10% of
     * steps), so storing each once makes encoding them ~10x cheaper.
     */
    public final byte[] panelChars, panelAttrs;
    /** [B, T, PANELS] index of each step's panels into panelChars / panelAttrs. */
    public final int[] panelIndex;
    public int panelCount;
    private final Map<Integer, List<Integer>> panelsByHash = new HashMap<>();
    /** [B, T, CROP, CROP] map crop centred on the player. */
    public final byte[] cropChars, cropAttrs;
    /** [B, T, STATS] normalised status values. */
    public final float[] stats;
    /** [B, T] race and class ids. */
    public final byte[] race, cls;
    /** [B, T, MAX_LEN] decoder input: BOS followed by the action tokens (teacher forcing). */
    public final int[] actionIn;
    /** [B, T, MAX_LEN] decoder target: action tokens, EOS, then PAD. */
    public final int[] actionOut;
    /** [B, T] 1 if the step's action should be trained on. */
    public final float[] actionMask;
    /** [B, T] 1 if the recurrent state must be zeroed before this step. */
    public final float[] reset;
    /** [B, T] trace record sequence numbers, for debugging. */
    public final long[] seq;
    /** Trace file each lane was reading at the end of the batch, for debugging. */
    public final String[] laneFile;

    public Batch(int lanes, int steps) {
        this.lanes = lanes;
        this.steps = steps;
        int n = lanes * steps;
        screenChars = new byte[n * Snapshot.CELLS];
        screenAttrs = new byte[n * Snapshot.CELLS];
        panelChars = new byte[n * Snapshot.PANELS * Snapshot.CELLS];
        panelAttrs = new byte[n * Snapshot.PANELS * Snapshot.CELLS];
        panelIndex = new int[n * Snapshot.PANELS];
        cropChars = new byte[n * ObservationEncoder.CROP * ObservationEncoder.CROP];
        cropAttrs = new byte[n * ObservationEncoder.CROP * ObservationEncoder.CROP];
        stats = new float[n * ObservationEncoder.STATS];
        race = new byte[n];
        cls = new byte[n];
        actionIn = new int[n * ActionCodec.MAX_LEN];
        actionOut = new int[n * ActionCodec.MAX_LEN];
        actionMask = new float[n];
        reset = new float[n];
        seq = new long[n];
        laneFile = new String[lanes];
    }

    public int size() {
        return lanes * steps;
    }

    /** Returns the index of a panel equal to the given one, adding it if it is new. */
    int internPanel(byte[] chars, byte[] attrs) {
        int hash = 31 * Arrays.hashCode(chars) + Arrays.hashCode(attrs);
        List<Integer> same = panelsByHash.computeIfAbsent(hash, h -> new ArrayList<>(1));
        int cells = Snapshot.CELLS;
        for (int u : same) {
            if (Arrays.equals(panelChars, u * cells, (u + 1) * cells, chars, 0, cells)
                    && Arrays.equals(panelAttrs, u * cells, (u + 1) * cells, attrs, 0, cells)) {
                return u;
            }
        }
        int u = panelCount++;
        System.arraycopy(chars, 0, panelChars, u * cells, cells);
        System.arraycopy(attrs, 0, panelAttrs, u * cells, cells);
        same.add(u);
        return u;
    }
}
