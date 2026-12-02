package angband.training.gear;

import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;

/**
 * Encodes {@link GearItem}, the 11 other equipped slots, kit aggregates, candidate-vs-kit
 * marginal coverage features, and {@link CharContext} into flat float/long arrays for
 * {@link GearScorer}.
 */
public final class GearFeatureEncoder {

    private GearFeatureEncoder() {
    }

    public static final int NUM_OTHER = GearProps.NUM_EQUIP - 1; // 11

    // Item feature layout:
    // 23 scalars + 11 slot + 17 tval + 39 resists (res/imm/vuln) + 16 mods + 32 flags + 5 brands + 8 slays = 151
    public static final int ITEM_DIM = 23 + GearProps.NUM_SLOTS + GearProps.NUM_TVALS
            + 3 * GearProps.NUM_ELEMENTS + GearProps.NUM_MODS + GearProps.NUM_FLAGS
            + GearProps.NUM_BRANDS + GearProps.NUM_SLAYS;

    // Kit aggregate over the 11 other equipped slots:
    // 13 resists + 13 immunities + 32 flags + 16 mod sums + 6 scalars = 80
    public static final int KIT_AGG_DIM = 2 * GearProps.NUM_ELEMENTS + GearProps.NUM_FLAGS
            + GearProps.NUM_MODS + 6;

    // Candidate-vs-kit marginal interaction features:
    // 13 newRes + 13 newImm + 13 dupRes + 32 newFlags + 32 dupFlags = 103
    public static final int INTERACT_DIM = 3 * GearProps.NUM_ELEMENTS + 2 * GearProps.NUM_FLAGS;

    // Character context continuous features:
    // 14 char stats + 11 target slot one-hot = 25
    public static final int CHAR_DIM = 14 + GearProps.NUM_SLOTS;

    public static final int RACE_VOCAB = 16;
    public static final int CLASS_VOCAB = 16;

    /** Writes ITEM_DIM floats for one GearItem into {@code out[off..off+ITEM_DIM)}. */
    public static void encodeItem(GearItem g, float[] out, int off) {
        int p = off;
        if (g == null || !g.present) {
            // Still encode target slot one-hot if g is an EMPTY sentinel
            if (g != null && g.slot >= 0 && g.slot < GearProps.NUM_SLOTS) {
                out[off + 23 + g.slot] = 1f;
            }
            return;
        }
        out[p++] = 1f; // present
        out[p++] = g.artId > 0 ? 1f : 0f;
        out[p++] = g.egoId > 0 ? 1f : 0f;
        out[p++] = g.unknown ? 1f : 0f;
        out[p++] = g.cursed ? 1f : 0f;
        out[p++] = g.charging ? 1f : 0f;
        out[p++] = g.hasAct ? 1f : 0f;
        out[p++] = g.dd / 6f;
        out[p++] = g.ds / 10f;
        out[p++] = (g.dd * (g.ds + 1f) * 0.5f) / 20f;
        out[p++] = g.bowMult / 5f;
        out[p++] = clamp(g.toHit / 20f, -2f, 2f);
        out[p++] = clamp(g.toDam / 20f, -2f, 2f);
        out[p++] = g.baseAc / 40f;
        out[p++] = clamp(g.toAc / 20f, -2f, 2f);
        out[p++] = clamp((g.baseAc + g.toAc) / 50f, -1f, 2f);
        out[p++] = Math.min(g.weightLb / 30f, 3f);
        out[p++] = (float) (Math.log1p(Math.max(0, g.cost)) / 12.0);
        out[p++] = g.level / 50f;
        out[p++] = Math.min(g.fuelTurns / 5000f, 3f);
        out[p++] = clamp(g.pvalFirst / 10f, -2f, 2f);
        out[p++] = clamp(g.pvalMax / 10f, -2f, 2f);
        out[p++] = clamp(g.pvalMin / 10f, -2f, 2f);

        if (g.slot >= 0 && g.slot < GearProps.NUM_SLOTS) out[p + g.slot] = 1f;
        p += GearProps.NUM_SLOTS;

        if (g.tvalIdx >= 0 && g.tvalIdx < GearProps.NUM_TVALS) out[p + g.tvalIdx] = 1f;
        p += GearProps.NUM_TVALS;

        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) out[p++] = g.resists[e] >= 1 ? 1f : 0f;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) out[p++] = g.resists[e] >= 3 ? 1f : 0f;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) out[p++] = g.resists[e] < 0 ? 1f : 0f;

        for (int m = 0; m < GearProps.NUM_MODS; m++) out[p++] = clamp(g.mods[m] / 5f, -3f, 3f);
        for (int f = 0; f < GearProps.NUM_FLAGS; f++) out[p++] = ((g.flags >>> f) & 1L) != 0 ? 1f : 0f;
        for (int b = 0; b < GearProps.NUM_BRANDS; b++) out[p++] = g.brands[b] / 3f;
        for (int s = 0; s < GearProps.NUM_SLAYS; s++) out[p++] = g.slays[s] / 5f;
    }

    /** Writes 3 IDs (kindId, egoId, artId) for one GearItem into {@code out[off..off+3)}. */
    public static void encodeItemIds(GearItem g, long[] out, int off) {
        if (g == null || !g.present) {
            out[off] = 0;
            out[off + 1] = 0;
            out[off + 2] = 0;
        } else {
            out[off] = g.kindId;
            out[off + 1] = g.egoId;
            out[off + 2] = g.artId;
        }
    }

    /**
     * Computes kit aggregate features over {@code other[0..10]} and writes KIT_AGG_DIM floats
     * into {@code kitOut[kitOff..kitOff+KIT_AGG_DIM)}. Also fills the raw kit resist/flag bitmasks
     * into {@code outKitState} ([0]=resMask, [1]=immMask, [2]=flagMask) for {@link #encodeInteract}.
     */
    public static void encodeKitAgg(GearItem[] other, float[] kitOut, int kitOff, long[] outKitState) {
        long resMask = 0, immMask = 0, flagMask = 0;
        float[] modSum = new float[GearProps.NUM_MODS];
        float totalAc = 0, totalWeight = 0, weaponAvg = 0, bowMult = 0;
        int filled = 0;
        boolean permLight = false;
        int noFuelBit = GearProps.flagIndex("NO_FUEL");

        for (GearItem g : other) {
            if (g == null || !g.present) continue;
            filled++;
            for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
                if (g.resists[e] >= 1) resMask |= 1L << e;
                if (g.resists[e] >= 3) immMask |= 1L << e;
            }
            flagMask |= g.flags;
            for (int m = 0; m < GearProps.NUM_MODS; m++) modSum[m] += g.mods[m];
            totalAc += g.baseAc + g.toAc;
            totalWeight += g.weightLb;
            if (g.slot == GearProps.SLOT_WEAPON) {
                weaponAvg = g.dd * (g.ds + 1f) * 0.5f + g.toDam;
            } else if (g.slot == GearProps.SLOT_BOW) {
                bowMult = g.bowMult;
            } else if (g.slot == GearProps.SLOT_LIGHT && ((g.flags >>> noFuelBit) & 1L) != 0) {
                permLight = true;
            }
        }

        int p = kitOff;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) kitOut[p++] = ((resMask >>> e) & 1L) != 0 ? 1f : 0f;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) kitOut[p++] = ((immMask >>> e) & 1L) != 0 ? 1f : 0f;
        for (int f = 0; f < GearProps.NUM_FLAGS; f++) kitOut[p++] = ((flagMask >>> f) & 1L) != 0 ? 1f : 0f;
        for (int m = 0; m < GearProps.NUM_MODS; m++) kitOut[p++] = clamp(modSum[m] / 10f, -3f, 3f);
        kitOut[p++] = clamp(totalAc / 100f, -1f, 3f);
        kitOut[p++] = Math.min(totalWeight / 100f, 3f);
        kitOut[p++] = filled / 11f;
        kitOut[p++] = clamp(weaponAvg / 25f, -1f, 3f);
        kitOut[p++] = bowMult / 5f;
        kitOut[p++] = permLight ? 1f : 0f;

        if (outKitState != null) {
            outKitState[0] = resMask;
            outKitState[1] = immMask;
            outKitState[2] = flagMask;
        }
    }

    /**
     * Writes INTERACT_DIM marginal interaction features between candidate {@code cand} and the
     * rest-of-kit bitmasks {@code kitState} ([0]=resMask, [1]=immMask, [2]=flagMask).
     */
    public static void encodeInteract(GearItem cand, long[] kitState, float[] out, int off) {
        if (cand == null || !cand.present) return;
        long resMask = kitState[0], immMask = kitState[1], flagMask = kitState[2];
        int p = off;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            boolean has = cand.resists[e] >= 1;
            boolean kit = ((resMask >>> e) & 1L) != 0;
            out[p++] = (has && !kit) ? 1f : 0f;
        }
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            boolean has = cand.resists[e] >= 3;
            boolean kit = ((immMask >>> e) & 1L) != 0;
            out[p++] = (has && !kit) ? 1f : 0f;
        }
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            boolean has = cand.resists[e] >= 1;
            boolean kit = ((resMask >>> e) & 1L) != 0;
            out[p++] = (has && kit) ? 1f : 0f;
        }
        for (int f = 0; f < GearProps.NUM_FLAGS; f++) {
            boolean has = ((cand.flags >>> f) & 1L) != 0;
            boolean kit = ((flagMask >>> f) & 1L) != 0;
            out[p++] = (has && !kit) ? 1f : 0f;
        }
        for (int f = 0; f < GearProps.NUM_FLAGS; f++) {
            boolean has = ((cand.flags >>> f) & 1L) != 0;
            boolean kit = ((flagMask >>> f) & 1L) != 0;
            out[p++] = (has && kit) ? 1f : 0f;
        }
    }

    /** Writes CHAR_DIM character + target-slot features into {@code out[off..off+CHAR_DIM)}. */
    public static void encodeChar(CharContext c, int slot, float[] out, int off) {
        int p = off;
        out[p++] = c.clvl() / 50f;
        out[p++] = c.depth() / 50f;
        out[p++] = c.maxDepth() / 50f;
        out[p++] = (float) (Math.log1p(Math.max(0, c.mhp())) / 8.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.msp())) / 7.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.au())) / 12.0);
        out[p++] = c.caster() ? 1f : 0f;
        out[p++] = c.hasSidebarStats() ? 1f : 0f;
        out[p++] = c.str() / 30f;
        out[p++] = c.intel() / 30f;
        out[p++] = c.wis() / 30f;
        out[p++] = c.dex() / 30f;
        out[p++] = c.con() / 30f;
        out[p++] = Math.min(c.burdenLb() / 150f, 3f);
        if (slot >= 0 && slot < GearProps.NUM_SLOTS) out[p + slot] = 1f;
    }

    /** Returns the 11 equipped items excluding physical slot {@code excludeEqSlot}. */
    public static GearItem[] otherEquip(GearItem[] equip12, int excludeEqSlot) {
        GearItem[] other = new GearItem[NUM_OTHER];
        int j = 0;
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            if (i != excludeEqSlot) other[j++] = equip12[i];
        }
        return other;
    }

    public static int clampRace(int r) {
        return r >= 0 && r < RACE_VOCAB ? r : RACE_VOCAB - 1;
    }

    public static int clampClass(int c) {
        return c >= 0 && c < CLASS_VOCAB ? c : CLASS_VOCAB - 1;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
