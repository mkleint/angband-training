package angband.training.bc;

import angband.training.Snapshot;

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
}
