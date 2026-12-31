package angband.training.bc;

import angband.training.Snapshot;

/**
 * Turns a {@link Snapshot} (plus optional per-lane/per-game {@link StepState}) into model inputs:
 * the whole 24x80 screen, split deduplicated panels (full-width INVEN/EQUIP/MONLIST and 48-entry
 * half-width SPELLS with non-empty row masks), a 21x21 map crop centred on {@code @}, map/cursor
 * coordinates for CoordConv, 41 normalised stats (core + Row-23 status flags/level feeling +
 * sidebar + step deltas + breeder perception), and race/class ids.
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

    /** Spells panel packs two 40-char columns per 24 rows = 48 spell entries. */
    public static final int SPELL_ENTRIES = Snapshot.ROWS * 2; // 48
    public static final int SPELL_WIDTH = Snapshot.COLS / 2;   // 40
    public static final int FULL_PANELS = 3; // INVEN, EQUIP, MONLIST

    /** Number of map/cursor metadata floats: playerY, playerX, hasAt, cursorY, cursorX. */
    public static final int MAP_META = 5;

    /** 15 core + 19 StatusParser + 4 step-delta/prompt cues + 3 breeder features = 41. */
    public static final int CORE_STATS = 15;
    public static final int DELTA_OFFSET = CORE_STATS + StatusParser.COUNT; // 34
    /** First breeder feature: immediate in-LOS breeder count (stats[38]). */
    public static final int BREEDER_OFFSET = DELTA_OFFSET + 4; // 38
    public static final int STATS = BREEDER_OFFSET + 3; // 41

    public static final int RACE_VOCAB = 16, CLASS_VOCAB = 16;

    /** Per-lane (training) / per-game (live play) temporal state for safe delta and floor-level features. */
    public static final class StepState {
        boolean hasPrev;
        int prevChp, prevCsp, prevDepth;
        boolean hasLf;
        float lfKnown, lfDanger, lfStuff;
        /** Floor-persistent breeder memory: max {@code allDetectedTotal} seen on the current floor. */
        int floorMaxBreeders;
        /** Whether any poison breeder has been detected on the current floor. */
        boolean floorPoisonBreederSeen;
        private final float[] lfScratch = new float[3];

        public void reset() {
            hasPrev = false;
            prevChp = 0;
            prevCsp = 0;
            prevDepth = 0;
            hasLf = false;
            lfKnown = 0f;
            lfDanger = 0f;
            lfStuff = 0f;
            floorMaxBreeders = 0;
            floorPoisonBreederSeen = false;
        }

        /** Updates temporal state after observing {@code s}. */
        public void update(Snapshot s) {
            int depth = s.stat(Snapshot.DEPTH);
            if (!hasPrev || depth != prevDepth || depth <= 0) {
                hasLf = false;
                lfKnown = 0f;
                lfDanger = 0f;
                lfStuff = 0f;
                floorMaxBreeders = 0;
                floorPoisonBreederSeen = false;
            }
            if (depth > 0) {
                BreederCatalog.BreederStats br = BreederCatalog.parse(s);
                floorMaxBreeders = Math.max(floorMaxBreeders, br.allDetectedTotal());
                floorPoisonBreederSeen |= br.anyPoisonBreeder();
            }
            if (depth > 0 && StatusParser.parseLevelFeeling(s.row(Snapshot.ROWS - 1), lfScratch, 0)
                    && lfScratch[0] > 0f) {
                hasLf = true;
                lfKnown = lfScratch[0];
                lfDanger = lfScratch[1];
                lfStuff = lfScratch[2];
            }
            hasPrev = true;
            prevChp = s.stat(Snapshot.CHP);
            prevCsp = s.stat(Snapshot.CSP);
            prevDepth = depth;
        }
    }

    private ObservationEncoder() {
    }

    static int charId(char c) {
        return c >= 0x20 && c <= 0x7E ? c - 0x20 : CHAR_OTHER;
    }

    static int attrId(int a) {
        return a < ATTR_OTHER ? a : ATTR_OTHER;
    }

    /** Convenience overload without temporal state (e.g. single-frame examples). */
    public static boolean encode(Snapshot s, Batch b, int i) {
        return encode(s, null, true, b, i);
    }

    /**
     * Encodes the snapshot into step {@code i} of the batch ({@code i = lane * steps + t}).
     *
     * @return true if the character is currently in a dangerous state (low HP or bad status effect)
     */
    public static boolean encode(Snapshot s, StepState prev, boolean reset, Batch b, int i) {
        int screenOff = i * Snapshot.CELLS;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                int p = screenOff + y * Snapshot.COLS + x;
                b.screenChars[p] = (byte) charId(s.charAt(x, y));
                b.screenAttrs[p] = (byte) attrId(s.attrAt(x, y));
            }
        }

        // Full-width panels: INVEN (0), EQUIP (1), MONLIST (2)
        byte[] pc = new byte[Snapshot.CELLS], pa = new byte[Snapshot.CELLS];
        float[] rowMask = new float[Snapshot.ROWS];
        for (int p = 0; p < FULL_PANELS; p++) {
            for (int y = 0; y < Snapshot.ROWS; y++) {
                boolean nonBlank = false;
                for (int x = 0; x < Snapshot.COLS; x++) {
                    char ch = s.panelCharAt(p, x, y);
                    if (ch != ' ' && ch != 0) nonBlank = true;
                    pc[y * Snapshot.COLS + x] = (byte) charId(ch);
                    pa[y * Snapshot.COLS + x] = (byte) attrId(s.panelAttrAt(p, x, y));
                }
                rowMask[y] = nonBlank ? 1f : 0f;
            }
            b.fullPanelIndex[i * FULL_PANELS + p] = b.internFullPanel(pc, pa, rowMask);
        }

        // Spells panel (3): two 40-char columns per 24 rows -> 48 spell entries of width 40
        byte[] sc = new byte[SPELL_ENTRIES * SPELL_WIDTH];
        byte[] sa = new byte[SPELL_ENTRIES * SPELL_WIDTH];
        float[] spellMask = new float[SPELL_ENTRIES];
        for (int colHalf = 0; colHalf < 2; colHalf++) {
            int xBase = colHalf * SPELL_WIDTH;
            for (int y = 0; y < Snapshot.ROWS; y++) {
                int entry = colHalf * Snapshot.ROWS + y;
                boolean nonBlank = false;
                int base = entry * SPELL_WIDTH;
                for (int x = 0; x < SPELL_WIDTH; x++) {
                    char ch = s.panelCharAt(Snapshot.SPELLS, xBase + x, y);
                    if (ch != ' ' && ch != 0) nonBlank = true;
                    sc[base + x] = (byte) charId(ch);
                    sa[base + x] = (byte) attrId(s.panelAttrAt(Snapshot.SPELLS, xBase + x, y));
                }
                spellMask[entry] = nonBlank ? 1f : 0f;
            }
        }
        b.spellPanelIndex[i] = b.internSpellPanel(sc, sa, spellMask);

        // Player position & 21x21 tactical crop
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

        // Map/cursor metadata for GPU CoordConv over body rows 1..22 (bodyY = y - 1 in 0..21)
        int mo = i * MAP_META;
        b.mapMeta[mo] = at != null ? (at[1] - MAP_TOP) : -1f;
        b.mapMeta[mo + 1] = at != null ? at[0] : -1f;
        b.mapMeta[mo + 2] = at != null ? 1f : 0f;
        int cy = s.cursorY(), cx = s.cursorX();
        b.mapMeta[mo + 3] = (cy >= MAP_TOP && cy <= MAP_BOTTOM) ? (cy - MAP_TOP) : -1f;
        b.mapMeta[mo + 4] = (cy >= MAP_TOP && cy <= MAP_BOTTOM && cx >= 0 && cx < Snapshot.COLS) ? cx : -1f;

        // Core stats (0..14)
        int chp = s.stat(Snapshot.CHP), mhp = s.stat(Snapshot.MHP);
        int csp = s.stat(Snapshot.CSP), msp = s.stat(Snapshot.MSP);
        int depth = s.stat(Snapshot.DEPTH);
        float hpRatio = mhp > 0 ? clamp((float) chp / mhp, -1, 1) : 0;
        float[] f = b.stats;
        int o = i * STATS;
        f[o] = depth / 50f;
        f[o + 1] = s.stat(Snapshot.MAX_DEPTH) / 50f;
        f[o + 2] = s.stat(Snapshot.LEV) / 50f;
        f[o + 3] = s.stat(Snapshot.MAX_LEV) / 50f;
        f[o + 4] = log(s.stat(Snapshot.EXP)) / 16f;
        f[o + 5] = log(s.stat(Snapshot.MAX_EXP)) / 16f;
        f[o + 6] = hpRatio;
        f[o + 7] = log(mhp) / 8f;
        f[o + 8] = msp > 0 ? clamp((float) csp / msp, 0, 1) : 0;
        f[o + 9] = log(msp) / 8f;
        f[o + 10] = log(s.stat(Snapshot.AU)) / 16f;
        f[o + 11] = clamp(s.stat(Snapshot.FOOD) / 20000f, 0, 2);
        f[o + 12] = s.isDead() ? 1 : 0;
        f[o + 13] = at != null ? 1 : 0;
        f[o + 14] = msp > 0 ? 1 : 0;

        // Status, level-feeling & sidebar features (15..33)
        boolean badStatus = StatusParser.parse(s, f, o + CORE_STATS);

        // Step deltas & prompt cues (34..37)
        boolean hasPrev = !reset && prev != null && prev.hasPrev;
        // Carry the current floor's level feeling across momentary dungeon menus/overlays that hide Row 23.
        int lfOff = o + CORE_STATS + StatusParser.IDX_LF_KNOWN;
        if (depth > 0 && hasPrev && depth == prev.prevDepth && prev.hasLf && f[lfOff] == 0f) {
            f[lfOff] = prev.lfKnown;
            f[lfOff + 1] = prev.lfDanger;
            f[lfOff + 2] = prev.lfStuff;
        }
        float deltaHp = hasPrev && mhp > 0 ? clamp((float) (chp - prev.prevChp) / mhp, -1f, 1f) : 0f;
        float deltaSp = hasPrev && msp > 0 ? clamp((float) (csp - prev.prevCsp) / msp, -1f, 1f) : 0f;
        float deltaDepth = hasPrev ? clamp(depth - prev.prevDepth, -1f, 1f) : 0f;
        boolean cursorOnPlayer = at != null && cx == at[0] && cy == at[1];

        f[o + DELTA_OFFSET] = deltaHp;
        f[o + DELTA_OFFSET + 1] = deltaSp;
        f[o + DELTA_OFFSET + 2] = deltaDepth;
        f[o + DELTA_OFFSET + 3] = cursorOnPlayer ? 1f : 0f;

        // Breeder perception (38..40): current-frame LOS count plus floor-persistent outbreak
        // memory. Computed here, before stepState.update(s) runs in the caller, so the
        // floor-persistent features are lag-free: they fold the current frame's sighting
        // into prev's floor memory instead of waiting one step.
        BreederCatalog.BreederStats br = BreederCatalog.parse(s);
        boolean sameFloor = !reset && prev != null && prev.hasPrev && depth > 0 && depth == prev.prevDepth;
        int effFloorMax = depth > 0
                ? (sameFloor ? Math.max(br.allDetectedTotal(), prev.floorMaxBreeders) : br.allDetectedTotal())
                : 0;
        boolean effFloorPoison = depth > 0
                && (br.anyPoisonBreeder() || (sameFloor && prev.floorPoisonBreederSeen));
        f[o + BREEDER_OFFSET] = clamp(log(br.losTotal()) / log(12), 0f, 1.5f);
        f[o + BREEDER_OFFSET + 1] = clamp(log(effFloorMax) / log(12), 0f, 1.5f);
        f[o + BREEDER_OFFSET + 2] = effFloorPoison ? 1f : 0f;

        b.race[i] = (byte) Math.min(Math.max(s.stat(Snapshot.RACE), 0), RACE_VOCAB - 1);
        b.cls[i] = (byte) Math.min(Math.max(s.stat(Snapshot.CLASS), 0), CLASS_VOCAB - 1);

        return badStatus || (mhp > 0 && hpRatio < 0.5f) || deltaHp <= -0.15f;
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
