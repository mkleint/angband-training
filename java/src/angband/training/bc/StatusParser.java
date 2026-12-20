package angband.training.bc;

import angband.training.Snapshot;

/**
 * Fast, allocation-minimal parser for Angband 4.2 status flags (Row 23) and sidebar combat cues
 * (AC, speed, tracked monster health bar in Cols 0..12).
 *
 * <p>All strings match {@code angband/lib/gamedata/player_timed.txt} and
 * {@code angband/src/ui-display.c}.
 */
public final class StatusParser {

    /** Number of parsed status/sidebar floats written by {@link #parse}. */
    public static final int COUNT = 19;

    public static final int IDX_POISONED = 0;
    public static final int IDX_CUT = 1;
    public static final int IDX_STUN = 2;
    public static final int IDX_BLIND = 3;
    public static final int IDX_CONFUSED = 4;
    public static final int IDX_AFRAID = 5;
    public static final int IDX_PARALYZED = 6;
    public static final int IDX_HALLUC = 7;
    public static final int IDX_AMNESIAC = 8;
    public static final int IDX_SPEED = 9;
    public static final int IDX_RECALL = 10;
    public static final int IDX_STUDY_READY = 11;
    public static final int IDX_DTRAP = 12;
    public static final int IDX_AC = 13;
    public static final int IDX_MON_HP = 14;
    public static final int IDX_HUNGER = 15;
    public static final int IDX_LF_KNOWN = 16;
    public static final int IDX_LF_DANGER = 17;
    public static final int IDX_LF_STUFF = 18;

    private static final int COLOUR_WHITE = 1;

    private StatusParser() {
    }

    /**
     * Parses Row 23 status flags and sidebar AC/speed/monster-health into
     * {@code out[off .. off + COUNT)}.
     *
     * @return true if the character currently has a dangerous status effect (poison, cut, stun,
     *         blind, confused, afraid, paralyzed, or hunger)
     */
    public static boolean parse(Snapshot s, float[] out, int off) {
        String bar = s.row(Snapshot.ROWS - 1);

        float poisoned = bar.contains("Poisoned") ? 1f : 0f;
        float cut = parseCut(bar);
        float stun = parseStun(bar);
        float blind = bar.contains("Blind") ? 1f : 0f;
        float confused = bar.contains("Confused") ? 1f : 0f;
        float afraid = (bar.contains("Afraid") || bar.contains("Terror")) ? 1f : 0f;
        float paralyzed = bar.contains("Paralyzed") ? 1f : 0f;
        float halluc = bar.contains("Halluc") ? 1f : 0f;
        float amnesiac = bar.contains("Amnesiac") ? 1f : 0f;
        float recall = bar.contains("Recall") ? 1f : 0f;
        float studyReady = parseStudyReady(s, bar);
        float dtrap = bar.contains("DTrap") ? 1f : 0f;
        float hunger = parseHunger(s, bar);

        float ac = 0f;
        float speed = 0f;
        boolean foundSpeed = false;
        float monHp = -1f;

        // Sidebar is in rows 12..22, cols 0..12.
        for (int y = 12; y <= 22; y++) {
            String row = s.row(y);
            if (ac == 0f && row.startsWith("Cur AC")) {
                ac = clamp(parseTrailingInt(row, 6, 12) / 100f, 0f, 3f);
            } else if (!foundSpeed && (row.startsWith("Fast (") || row.startsWith("Slow ("))) {
                int sp = parseSignedInt(row, 6, 12);
                speed = clamp(sp / 20f, -2f, 2f);
                foundSpeed = true;
            } else if (monHp < 0f && row.charAt(0) == '[' && row.charAt(11) == ']') {
                int filled = 0;
                boolean valid = true;
                for (int x = 1; x <= 10; x++) {
                    char ch = row.charAt(x);
                    if (ch == '*') {
                        filled++;
                    } else if (ch != '-') {
                        valid = false;
                        break;
                    }
                }
                if (valid) monHp = filled / 10f;
            }
        }
        if (!foundSpeed) {
            if (bar.contains("Haste")) speed = 0.5f;
            else if (bar.contains("Slow")) speed = -0.5f;
        }

        out[off + IDX_POISONED] = poisoned;
        out[off + IDX_CUT] = cut;
        out[off + IDX_STUN] = stun;
        out[off + IDX_BLIND] = blind;
        out[off + IDX_CONFUSED] = confused;
        out[off + IDX_AFRAID] = afraid;
        out[off + IDX_PARALYZED] = paralyzed;
        out[off + IDX_HALLUC] = halluc;
        out[off + IDX_AMNESIAC] = amnesiac;
        out[off + IDX_SPEED] = speed;
        out[off + IDX_RECALL] = recall;
        out[off + IDX_STUDY_READY] = studyReady;
        out[off + IDX_DTRAP] = dtrap;
        out[off + IDX_AC] = ac;
        out[off + IDX_MON_HP] = monHp;
        out[off + IDX_HUNGER] = hunger;
        parseLevelFeeling(bar, out, off + IDX_LF_KNOWN);

        return poisoned > 0f || cut >= 0.30f || stun > 0f || blind > 0f
                || confused > 0f || afraid > 0f || paralyzed > 0f || hunger > 0f;
    }

    /**
     * Parses Angband 4.2's persistent Row-23 level-feeling indicator {@code LF:<danger>-<stuff>}
     * (from {@code prt_level_feeling()} in {@code ui-display.c}) into three consecutive floats:
     * {@code [lf_known, lf_danger, lf_stuff]} at {@code out[off .. off + 3)}.
     *
     * <ul>
     *   <li>{@code lf_known}: {@code 1.0} once the danger digit is {@code 0..9}, else {@code 0.0}.</li>
     *   <li>{@code lf_danger}: {@code danger / 9.0f} ({@code 9/9} = "Omens of death",
     *       {@code 1/9} = "quiet, peaceful"), or {@code 0.0} when unknown.</li>
     *   <li>{@code lf_stuff}: {@code stuff / 9.0f} for {@code 0..9}, {@code 1.0} for {@code '$'}
     *       ("item of wondrous power" special feeling), or {@code 0.0} for {@code '?'} / {@code '*'}.</li>
     * </ul>
     *
     * @return true if a well-formed {@code LF:<d>-<s>} token was present on {@code bar}
     */
    public static boolean parseLevelFeeling(String bar, float[] out, int off) {
        int len = bar.length();
        int idx = -1;
        for (int from = 0; from < len; ) {
            int pos = bar.indexOf("LF:", from);
            if (pos < 0) break;
            if ((pos == 0 || bar.charAt(pos - 1) == ' ')
                    && pos + 5 < len && bar.charAt(pos + 4) == '-') {
                idx = pos;
                break;
            }
            from = pos + 3;
        }
        if (idx < 0) {
            out[off] = 0f;
            out[off + 1] = 0f;
            out[off + 2] = 0f;
            return false;
        }
        char d = bar.charAt(idx + 3);
        char st = bar.charAt(idx + 5);
        if (d >= '0' && d <= '9') {
            out[off] = 1f;
            out[off + 1] = (d - '0') / 9f;
        } else {
            out[off] = 0f;
            out[off + 1] = 0f;
        }
        if (st >= '0' && st <= '9') {
            out[off + 2] = (st - '0') / 9f;
        } else if (st == '$') {
            out[off + 2] = 1f;
        } else {
            out[off + 2] = 0f;
        }
        return true;
    }

    /**
     * Hunger severity in [0, 1]: 0 when Fed/Full, 0.40 Hungry (&lt; 1500), 0.65 Weak (&lt; 800),
     * 0.85 Faint (&lt; 400), 1.0 Starving (&lt; 100).
     *
     * <p>Uses {@link Snapshot#FOOD} when present ({@code food > 0}) so thresholds match the Borg's
     * {@code PY_FOOD_*} checks and stay visible on store/menu screens where Row 23 is hidden;
     * falls back to Row-23 text if {@code food <= 0}.
     */
    private static float parseHunger(Snapshot s, String bar) {
        int food = s.stat(Snapshot.FOOD);
        if (food > 0) {
            if (food < 100) return 1.0f;
            if (food < 400) return 0.85f;
            if (food < 800) return 0.65f;
            if (food < 1500) return 0.40f;
            return 0f;
        }
        if (bar.contains("Starving")) return 1.0f;
        if (bar.contains("Faint")) return 0.85f;
        if (bar.contains("Weak")) return 0.65f;
        if (bar.contains("Hungry")) return 0.40f;
        return 0f;
    }

    private static float parseCut(String bar) {
        if (bar.contains("Mortal Wound")) return 1.0f;
        if (bar.contains("Deep Gash")) return 0.90f;
        if (bar.contains("Severe Cut")) return 0.75f;
        if (bar.contains("Nasty Cut")) return 0.60f;
        if (bar.contains("Bad Cut")) return 0.45f;
        if (bar.contains("Light Cut")) return 0.30f;
        if (bar.contains("Graze")) return 0.15f;
        return 0f;
    }

    private static float parseStun(String bar) {
        if (bar.contains("Knocked Out")) return 1.0f;
        if (bar.contains("Heavy Stun")) return 0.75f;
        if (bar.contains("Stun")) return 0.40f;
        return 0f;
    }

    private static float parseStudyReady(Snapshot s, String bar) {
        int idx = bar.indexOf("Study (");
        if (idx < 0) return 0f;
        return s.attrAt(idx, Snapshot.ROWS - 1) == COLOUR_WHITE ? 1f : 0f;
    }

    private static int parseTrailingInt(String s, int from, int to) {
        int end = Math.min(to, s.length());
        int val = 0;
        boolean neg = false, seen = false;
        for (int i = from; i < end; i++) {
            char c = s.charAt(i);
            if (!seen && c == '-') {
                neg = true;
            } else if (c >= '0' && c <= '9') {
                val = val * 10 + (c - '0');
                seen = true;
            } else if (seen) {
                break;
            }
        }
        return neg ? -val : val;
    }

    private static int parseSignedInt(String s, int from, int to) {
        int end = Math.min(to, s.length());
        int val = 0;
        boolean neg = false, seen = false;
        for (int i = from; i < end; i++) {
            char c = s.charAt(i);
            if (!seen && c == '-') {
                neg = true;
            } else if (!seen && c == '+') {
                neg = false;
            } else if (c >= '0' && c <= '9') {
                val = val * 10 + (c - '0');
                seen = true;
            } else if (seen) {
                break;
            }
        }
        return neg ? -val : val;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
