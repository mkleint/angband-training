package angband.training.bc;

import angband.training.Snapshot;

/**
 * Turns a {@link Snapshot} into model inputs: the whole screen and the panels (inventory,
 * equipment, monster list, spells) as char/colour ids, a crop of the map centred on the player,
 * normalised status values and race/class ids.
 */
public final class ObservationEncoder {
    /** Char ids: printable ASCII 0x20..0x7E map to 0..94. */
    public static final int CHAR_OTHER = 95, CHAR_PAD = 96, CHAR_VOCAB = 97;
    /** Colour ids are Angband attrs (seen: 1..28). */
    public static final int ATTR_OTHER = 30, ATTR_PAD = 31, ATTR_VOCAB = 32;

    public static final int CROP = 21;
    private static final int HALF = CROP / 2;

    /** Map area of the 80x24 main screen (ROW_MAP = 1, bottom status line, COL_MAP = 13). */
    static final int MAP_TOP = 1, MAP_BOTTOM = Snapshot.ROWS - 2, MAP_LEFT = 13;

    public static final int STATS = 15;
    public static final int RACE_VOCAB = 16, CLASS_VOCAB = 16;

    private ObservationEncoder() {
    }

    static int charId(char c) {
        return c >= 0x20 && c <= 0x7E ? c - 0x20 : CHAR_OTHER;
    }

    static int attrId(int a) {
        return a < ATTR_OTHER ? a : ATTR_OTHER;
    }

    /** Encodes the snapshot into step i of the batch (i = lane * steps + t). */
    public static void encode(Snapshot s, Batch b, int i) {
        int screenOff = i * Snapshot.CELLS;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                int p = screenOff + y * Snapshot.COLS + x;
                b.screenChars[p] = (byte) charId(s.charAt(x, y));
                b.screenAttrs[p] = (byte) attrId(s.attrAt(x, y));
            }
        }

        byte[] pc = new byte[Snapshot.CELLS], pa = new byte[Snapshot.CELLS];
        for (int p = 0; p < Snapshot.PANELS; p++) {
            for (int y = 0; y < Snapshot.ROWS; y++) {
                for (int x = 0; x < Snapshot.COLS; x++) {
                    pc[y * Snapshot.COLS + x] = (byte) charId(s.panelCharAt(p, x, y));
                    pa[y * Snapshot.COLS + x] = (byte) attrId(s.panelAttrAt(p, x, y));
                }
            }
            b.panelIndex[i * Snapshot.PANELS + p] = b.internPanel(pc, pa);
        }

        int[] at = findPlayer(s);
        int cropOff = i * CROP * CROP;
        for (int dy = 0; dy < CROP; dy++) {
            for (int dx = 0; dx < CROP; dx++) {
                int p = cropOff + dy * CROP + dx;
                int x = at == null ? -1 : at[0] - HALF + dx;
                int y = at == null ? -1 : at[1] - HALF + dy;
                if (at != null && y >= MAP_TOP && y <= MAP_BOTTOM && x >= MAP_LEFT && x < Snapshot.COLS) {
                    b.cropChars[p] = (byte) charId(s.charAt(x, y));
                    b.cropAttrs[p] = (byte) attrId(s.attrAt(x, y));
                } else {
                    b.cropChars[p] = CHAR_PAD;
                    b.cropAttrs[p] = ATTR_PAD;
                }
            }
        }

        int mhp = s.stat(Snapshot.MHP), msp = s.stat(Snapshot.MSP);
        float[] f = b.stats;
        int o = i * STATS;
        f[o] = s.stat(Snapshot.DEPTH) / 50f;
        f[o + 1] = s.stat(Snapshot.MAX_DEPTH) / 50f;
        f[o + 2] = s.stat(Snapshot.LEV) / 50f;
        f[o + 3] = s.stat(Snapshot.MAX_LEV) / 50f;
        f[o + 4] = log(s.stat(Snapshot.EXP)) / 16f;
        f[o + 5] = log(s.stat(Snapshot.MAX_EXP)) / 16f;
        f[o + 6] = mhp > 0 ? clamp((float) s.stat(Snapshot.CHP) / mhp, -1, 1) : 0;
        f[o + 7] = log(mhp) / 8f;
        f[o + 8] = msp > 0 ? clamp((float) s.stat(Snapshot.CSP) / msp, 0, 1) : 0;
        f[o + 9] = log(msp) / 8f;
        f[o + 10] = log(s.stat(Snapshot.AU)) / 16f;
        f[o + 11] = clamp(s.stat(Snapshot.FOOD) / 20000f, 0, 2);
        f[o + 12] = s.isDead() ? 1 : 0;
        f[o + 13] = at != null ? 1 : 0;
        f[o + 14] = msp > 0 ? 1 : 0;

        b.race[i] = (byte) Math.min(Math.max(s.stat(Snapshot.RACE), 0), RACE_VOCAB - 1);
        b.cls[i] = (byte) Math.min(Math.max(s.stat(Snapshot.CLASS), 0), CLASS_VOCAB - 1);
    }

    /** Position {x, y} of the player's '@' in the map area, or null (menus, stores). */
    static int[] findPlayer(Snapshot s) {
        int fx = -1, fy = -1;
        for (int y = MAP_TOP; y <= MAP_BOTTOM; y++) {
            for (int x = MAP_LEFT; x < Snapshot.COLS; x++) {
                if (s.charAt(x, y) == '@') {
                    if (x == s.cursorX() && y == s.cursorY()) return new int[] {x, y};
                    if (fx < 0) {
                        fx = x;
                        fy = y;
                    }
                }
            }
        }
        return fx < 0 ? null : new int[] {fx, fy};
    }

    private static float log(int v) {
        return (float) Math.log1p(Math.max(v, 0));
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
