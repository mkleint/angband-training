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
 *
 * <p>Panels are split and deduplicated per batch:
 * <ul>
 *   <li>Full-width panels ({@code INVEN}, {@code EQUIP}, {@code MONLIST}): {@code [U_full, 24, 80]}
 *       plus {@code fullPanelMask [U_full, 24]} (1 if row non-blank).</li>
 *   <li>Spells panel ({@code SPELLS}): {@code [U_spell, 48, 40]} (two 40-char columns unpacked into
 *       48 spell entries) plus {@code spellPanelMask [U_spell, 48]}.</li>
 * </ul>
 */
public final class Batch {
    public final int lanes, steps;

    /** [B, T, 24, 80] char and attr ids (see {@link ObservationEncoder}). */
    public final byte[] screenChars, screenAttrs;

    /** [U_full, 24, 80] distinct full-width panels (INVEN, EQUIP, MONLIST); first fullPanelCount used. */
    public final byte[] fullPanelChars, fullPanelAttrs;
    /** [U_full, 24] 1.0 if row has any non-space char, else 0.0. */
    public final float[] fullPanelMask;
    /** [B, T, 3] index into fullPanelChars/Attrs/Mask for INVEN, EQUIP, MONLIST. */
    public final int[] fullPanelIndex;
    public int fullPanelCount;
    private final Map<Integer, List<Integer>> fullByHash = new HashMap<>();

    /** [U_spell, 48, 40] distinct spells panels; first spellPanelCount used. */
    public final byte[] spellPanelChars, spellPanelAttrs;
    /** [U_spell, 48] 1.0 if spell entry has any non-space char, else 0.0. */
    public final float[] spellPanelMask;
    /** [B, T] index into spellPanelChars/Attrs/Mask. */
    public final int[] spellPanelIndex;
    public int spellPanelCount;
    private final Map<Integer, List<Integer>> spellByHash = new HashMap<>();

    /** [B, T, CROP, CROP] map crop centred on the player. */
    public final byte[] cropChars, cropAttrs;
    /** [B, T, MAP_META] playerY, playerX, hasAt, cursorY, cursorX (in body coords y=0..21). */
    public final float[] mapMeta;
    /** [B, T, STATS] normalised status values (core + Row-23 status + sidebar + step deltas). */
    public final float[] stats;
    /** [B, T] race and class ids. */
    public final byte[] race, cls;
    /** [B, T, MAX_LEN] decoder input: BOS followed by the action tokens (teacher forcing). */
    public final int[] actionIn;
    /** [B, T, MAX_LEN] decoder target: action tokens, EOS, then PAD. */
    public final int[] actionOut;
    /** [B, T] 1 if the step's action should be trained on. */
    public final float[] actionMask;
    /** [B, T] per-decision loss importance weight (0 when actionMask == 0). */
    public final float[] actionWeight;
    /** [B, T] Phase 4B discounted return-to-go R_t on self-play steps (0 elsewhere). */
    public final float[] rlReturn;
    /** [B, T] 1 if rlReturn is a valid Phase 4B critic target, else 0. */
    public final float[] rlValueMask;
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

        int maxFull = n * ObservationEncoder.FULL_PANELS;
        fullPanelChars = new byte[maxFull * Snapshot.CELLS];
        fullPanelAttrs = new byte[maxFull * Snapshot.CELLS];
        fullPanelMask = new float[maxFull * Snapshot.ROWS];
        fullPanelIndex = new int[maxFull];

        int spellCells = ObservationEncoder.SPELL_ENTRIES * ObservationEncoder.SPELL_WIDTH;
        spellPanelChars = new byte[n * spellCells];
        spellPanelAttrs = new byte[n * spellCells];
        spellPanelMask = new float[n * ObservationEncoder.SPELL_ENTRIES];
        spellPanelIndex = new int[n];

        cropChars = new byte[n * ObservationEncoder.CROP * ObservationEncoder.CROP];
        cropAttrs = new byte[n * ObservationEncoder.CROP * ObservationEncoder.CROP];
        mapMeta = new float[n * ObservationEncoder.MAP_META];
        stats = new float[n * ObservationEncoder.STATS];
        race = new byte[n];
        cls = new byte[n];
        actionIn = new int[n * ActionCodec.MAX_LEN];
        actionOut = new int[n * ActionCodec.MAX_LEN];
        actionMask = new float[n];
        actionWeight = new float[n];
        rlReturn = new float[n];
        rlValueMask = new float[n];
        reset = new float[n];
        seq = new long[n];
        laneFile = new String[lanes];
    }

    public int size() {
        return lanes * steps;
    }

    /** Returns the index of a full-width panel equal to the given one, adding it if new. */
    int internFullPanel(byte[] chars, byte[] attrs, float[] rowMask) {
        int hash = 31 * Arrays.hashCode(chars) + Arrays.hashCode(attrs);
        List<Integer> same = fullByHash.computeIfAbsent(hash, h -> new ArrayList<>(1));
        int cells = Snapshot.CELLS;
        for (int u : same) {
            if (Arrays.equals(fullPanelChars, u * cells, (u + 1) * cells, chars, 0, cells)
                    && Arrays.equals(fullPanelAttrs, u * cells, (u + 1) * cells, attrs, 0, cells)) {
                return u;
            }
        }
        int u = fullPanelCount++;
        System.arraycopy(chars, 0, fullPanelChars, u * cells, cells);
        System.arraycopy(attrs, 0, fullPanelAttrs, u * cells, cells);
        System.arraycopy(rowMask, 0, fullPanelMask, u * Snapshot.ROWS, Snapshot.ROWS);
        same.add(u);
        return u;
    }

    /** Returns the index of a spells panel equal to the given one, adding it if new. */
    int internSpellPanel(byte[] chars, byte[] attrs, float[] entryMask) {
        int hash = 31 * Arrays.hashCode(chars) + Arrays.hashCode(attrs);
        List<Integer> same = spellByHash.computeIfAbsent(hash, h -> new ArrayList<>(1));
        int cells = ObservationEncoder.SPELL_ENTRIES * ObservationEncoder.SPELL_WIDTH;
        for (int u : same) {
            if (Arrays.equals(spellPanelChars, u * cells, (u + 1) * cells, chars, 0, cells)
                    && Arrays.equals(spellPanelAttrs, u * cells, (u + 1) * cells, attrs, 0, cells)) {
                return u;
            }
        }
        int u = spellPanelCount++;
        System.arraycopy(chars, 0, spellPanelChars, u * cells, cells);
        System.arraycopy(attrs, 0, spellPanelAttrs, u * cells, cells);
        System.arraycopy(entryMask, 0, spellPanelMask, u * ObservationEncoder.SPELL_ENTRIES,
                ObservationEncoder.SPELL_ENTRIES);
        same.add(u);
        return u;
    }
}
