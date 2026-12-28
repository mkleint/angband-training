package angband.training.gear;

import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;

/**
 * Encodes {@link GearItem}, the 11 other equipped slots, kit aggregates (seeded with racial/class
 * intrinsics), candidate-vs-kit marginal interaction features (resists, flags, Angband 4.2 melee
 * blows/DPS, bow ammo matching, caster armor-weight mana encumbrance, Priest/Paladin blessed
 * weapon, burden speed penalty, and stat-cap headroom), and {@link CharContext} into flat
 * float/long arrays for {@link GearScorer}.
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

    // Kit aggregate over the 11 other equipped slots + racial/class intrinsics:
    // 13 resists + 13 immunities + 32 flags + 16 mod sums + 8 scalars = 82
    public static final int KIT_AGG_DIM = 2 * GearProps.NUM_ELEMENTS + GearProps.NUM_FLAGS
            + GearProps.NUM_MODS + 8;

    // Candidate-vs-kit marginal interaction features:
    // 103 resist/flag coverage bits + 22 combat/encumbrance/burden/stat-cap/ranged features = 125
    public static final int INTERACT_BASE_DIM = 3 * GearProps.NUM_ELEMENTS + 2 * GearProps.NUM_FLAGS; // 103
    public static final int INT_EST_BLOWS = INTERACT_BASE_DIM;                 // 103
    public static final int INT_HEAVY_WIELD = INTERACT_BASE_DIM + 1;           // 104
    public static final int INT_MELEE_DPS = INTERACT_BASE_DIM + 2;             // 105
    public static final int INT_DELTA_MELEE_DPS = INTERACT_BASE_DIM + 3;       // 106
    public static final int INT_HAS_MATCHING_AMMO = INTERACT_BASE_DIM + 4;     // 107
    public static final int INT_MISSING_MATCHING_AMMO = INTERACT_BASE_DIM + 5; // 108
    public static final int INT_ARMOR_WEIGHT_RATIO = INTERACT_BASE_DIM + 6;    // 109
    public static final int INT_ARMOR_MANA_LOSS_RATIO = INTERACT_BASE_DIM + 7; // 110
    public static final int INT_DELTA_MSP_RATIO = INTERACT_BASE_DIM + 8;       // 111
    public static final int INT_UNBLESSED_EDGED = INTERACT_BASE_DIM + 9;       // 112
    public static final int INT_BURDEN_RATIO = INTERACT_BASE_DIM + 10;         // 113
    public static final int INT_BURDEN_SPEED_PEN = INTERACT_BASE_DIM + 11;     // 114
    public static final int INT_EFF_STAT_DELTA = INTERACT_BASE_DIM + 12;       // 115..119 (STR..CON)
    public static final int INT_DELTA_BLOWS = INTERACT_BASE_DIM + 17;          // 120
    public static final int LEGACY_INTERACT_DIM_121 = INTERACT_BASE_DIM + 18;  // 121 (gear-20261219)
    public static final int INT_HEAVY_TO_HIT_PEN = INTERACT_BASE_DIM + 18;     // 121
    public static final int INT_USABLE_RANGED_DPS = INTERACT_BASE_DIM + 19;    // 122
    public static final int INT_RANGER_BOW_MATCH = INTERACT_BASE_DIM + 20;     // 123
    public static final int INT_CUMBER_ARMOR = INTERACT_BASE_DIM + 21;         // 124
    public static final int INTERACT_DIM = INTERACT_BASE_DIM + 22;             // 125

    // Character context continuous features:
    // 14 char stats + 11 target slot one-hot + 5 stat headroom-to-cap + 3 class combat/magic + 3 ammo flags = 36
    public static final int CHAR_DIM = 14 + GearProps.NUM_SLOTS + 5 + 3 + 3;

    public static final int RACE_VOCAB = 16;
    public static final int CLASS_VOCAB = 16;

    private static final int MOD_STR = CombatCalc.STAT_STR;
    private static final int MOD_INT = CombatCalc.STAT_INT;
    private static final int MOD_WIS = CombatCalc.STAT_WIS;
    private static final int MOD_DEX = CombatCalc.STAT_DEX;
    private static final int MOD_CON = CombatCalc.STAT_CON;
    private static final int MOD_BLOWS = GearProps.modIndex("BLOWS");
    private static final int MOD_SHOTS = GearProps.modIndex("SHOTS");
    private static final int MOD_MIGHT = GearProps.modIndex("MIGHT");
    private static final int NO_FUEL_BIT = GearProps.flagIndex("NO_FUEL");

    /**
     * Reusable per-slot kit summary populated by {@link #encodeKitAgg} and consumed by
     * {@link #encodeInteract} for every candidate scored in that slot.
     */
    public static final class KitState {
        public long resMask;
        public long immMask;
        public long flagMask;
        public int otherArmorWeightTenths;
        public int otherOffWeaponToDam;
        public float otherExtraBlows;
        public float otherExtraShots;
        public float otherExtraMight;
        public float otherTotalWeightLb;
        public GearItem kitWeapon;
        public int eqSlot;
        public CharContext baseCtx;
        public final float[] baseStats = new float[5];
        public final int[] baseStatInd = new int[5];
        public float baseMsp;
        public float baseNetMsp;
        public float baseBlows;
        public float baseMeleeDps;
    }

    /**
     * Returns a copy of {@code ctx} with the currently worn item's stat modifiers and weight
     * stripped (plus any optional extra weight already in {@code ctx.burdenLb()}, e.g. a pack
     * candidate's weight so steady-state burden is computed symmetrically for both candidates).
     */
    public static CharContext stripWornFromContext(CharContext ctx, GearItem worn, float extraBurdenSubtractLb) {
        float str = ctx.str(), intel = ctx.intel(), wis = ctx.wis(), dex = ctx.dex(), con = ctx.con();
        float burden = ctx.burdenLb();
        if (worn != null && worn.present) {
            if (ctx.hasSidebarStats()) {
                str = Math.max(3f, str - worn.mods[MOD_STR]);
                intel = Math.max(3f, intel - worn.mods[MOD_INT]);
                wis = Math.max(3f, wis - worn.mods[MOD_WIS]);
                dex = Math.max(3f, dex - worn.mods[MOD_DEX]);
                con = Math.max(3f, con - worn.mods[MOD_CON]);
            }
            burden = Math.max(0f, burden - worn.weightLb);
        }
        if (extraBurdenSubtractLb > 0f) {
            burden = Math.max(0f, burden - extraBurdenSubtractLb);
        }
        return new CharContext(ctx.race(), ctx.cls(), ctx.clvl(), ctx.depth(), ctx.maxDepth(),
                ctx.mhp(), ctx.msp(), ctx.au(), ctx.caster(),
                str, intel, wis, dex, con, ctx.hasSidebarStats(), burden, ctx.ammoMask());
    }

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
     * Computes kit aggregate features over {@code other[0..10]} seeded with racial and
     * {@code (class, clvl)} intrinsics, writes {@link #KIT_AGG_DIM} floats into
     * {@code kitOut[kitOff..kitOff+KIT_AGG_DIM)}, and fills {@code outState} for
     * {@link #encodeInteract}.
     */
    public static void encodeKitAgg(GearItem[] other, int eqSlot, CharContext baseCtx,
            float[] kitOut, int kitOff, KitState outState) {
        long resMask = CombatCalc.intrinsicResMask(baseCtx.race(), baseCtx.cls());
        long immMask = 0L;
        long flagMask = CombatCalc.intrinsicFlagMask(baseCtx.race(), baseCtx.cls(), baseCtx.clvl());
        float[] modSum = new float[GearProps.NUM_MODS];
        float totalAc = 0, totalWeight = 0, weaponAvg = 0, bowMult = 0;
        int filled = 0;
        boolean permLight = false;
        int armorWeightTenths = 0;
        int offWeaponToDam = 0;
        GearItem kitWeapon = null;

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
            if (CombatCalc.isArmorSlot(g.slot)) {
                armorWeightTenths += Math.max(0, Math.round(g.weightLb * 10f));
            }
            if (g.slot != GearProps.SLOT_WEAPON && g.slot != GearProps.SLOT_BOW) {
                offWeaponToDam += g.toDam;
            }
            if (g.slot == GearProps.SLOT_WEAPON) {
                weaponAvg = g.dd * (g.ds + 1f) * 0.5f + g.toDam;
                kitWeapon = g;
            } else if (g.slot == GearProps.SLOT_BOW) {
                bowMult = g.bowMult;
            } else if (g.slot == GearProps.SLOT_LIGHT && ((g.flags >>> NO_FUEL_BIT) & 1L) != 0) {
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
        kitOut[p++] = Math.min(armorWeightTenths / 600f, 3f);
        kitOut[p++] = clamp(offWeaponToDam / 20f, -2f, 3f);

        if (outState != null) {
            outState.resMask = resMask;
            outState.immMask = immMask;
            outState.flagMask = flagMask;
            outState.otherArmorWeightTenths = armorWeightTenths;
            outState.otherOffWeaponToDam = offWeaponToDam;
            outState.otherExtraBlows = modSum[MOD_BLOWS];
            outState.otherExtraShots = modSum[MOD_SHOTS];
            outState.otherExtraMight = modSum[MOD_MIGHT];
            outState.otherTotalWeightLb = totalWeight;
            outState.kitWeapon = (eqSlot == GearProps.EQ_WEAPON) ? null : kitWeapon;
            outState.eqSlot = eqSlot;
            outState.baseCtx = baseCtx;
            for (int s = 0; s < 5; s++) {
                outState.baseStats[s] = CombatCalc.baseStat(baseCtx, s);
                outState.baseStatInd[s] = CombatCalc.statIndex(outState.baseStats[s]);
            }
            int cls = baseCtx.cls();
            if (CombatCalc.isCaster(cls)) {
                int spellStat = CombatCalc.classSpellStat(cls);
                int spInd = outState.baseStatInd[spellStat];
                outState.baseMsp = CombatCalc.calcBaseMsp(cls, baseCtx.clvl(), spInd);
                outState.baseNetMsp = CombatCalc.calcNetMsp(cls, baseCtx.clvl(), spInd, armorWeightTenths);
            } else {
                outState.baseMsp = 0f;
                outState.baseNetMsp = 0f;
            }
            if (outState.kitWeapon != null) {
                int sInd = outState.baseStatInd[MOD_STR];
                int dInd = outState.baseStatInd[MOD_DEX];
                int extraBlows = Math.round(outState.otherExtraBlows);
                outState.baseBlows = CombatCalc.calcBlows(cls, sInd, dInd, outState.kitWeapon.weightLb, extraBlows);
                outState.baseMeleeDps = CombatCalc.calcMeleeDps(cls, outState.kitWeapon, sInd, dInd,
                        offWeaponToDam, extraBlows, flagMask);
            } else {
                outState.baseBlows = 0f;
                outState.baseMeleeDps = 0f;
            }
        }
    }

    /**
     * Writes {@link #INTERACT_DIM} marginal interaction features between candidate {@code cand}
     * (which may be an EMPTY sentinel) and the rest-of-kit state {@code ks}.
     */
    public static void encodeInteract(GearItem cand, KitState ks, float[] out, int off) {
        boolean present = cand != null && cand.present;
        long resMask = ks.resMask, immMask = ks.immMask, flagMask = ks.flagMask;

        if (present) {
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

        // Compute effective stats with candidate applied
        CharContext baseCtx = ks.baseCtx;
        int cls = baseCtx.cls();
        int effStrInd = CombatCalc.statIndex(ks.baseStats[MOD_STR] + (present ? cand.mods[MOD_STR] : 0f));
        int effIntInd = CombatCalc.statIndex(ks.baseStats[MOD_INT] + (present ? cand.mods[MOD_INT] : 0f));
        int effWisInd = CombatCalc.statIndex(ks.baseStats[MOD_WIS] + (present ? cand.mods[MOD_WIS] : 0f));
        int effDexInd = CombatCalc.statIndex(ks.baseStats[MOD_DEX] + (present ? cand.mods[MOD_DEX] : 0f));
        int effConInd = CombatCalc.statIndex(ks.baseStats[MOD_CON] + (present ? cand.mods[MOD_CON] : 0f));

        // P1: Melee blows, heavy wield/shoot, effective DPS, delta kit DPS, and bow matching ammo
        GearItem activeWeapon = (ks.eqSlot == GearProps.EQ_WEAPON) ? (present ? cand : null) : ks.kitWeapon;
        long allFlags = flagMask | (present ? cand.flags : 0L);
        int offToDam = ks.otherOffWeaponToDam
                + (present && ks.eqSlot != GearProps.EQ_WEAPON && ks.eqSlot != GearProps.EQ_BOW ? cand.toDam : 0);
        int extraBlows = Math.round(ks.otherExtraBlows + (present ? cand.mods[MOD_BLOWS] : 0f));

        float estBlows = 0f;
        float meleeDps = 0f;
        if (activeWeapon != null && activeWeapon.present) {
            estBlows = CombatCalc.calcBlows(cls, effStrInd, effDexInd, activeWeapon.weightLb, extraBlows);
            meleeDps = CombatCalc.calcMeleeDps(cls, activeWeapon, effStrInd, effDexInd, offToDam, extraBlows, allFlags);
        }
        boolean heavyFlag;
        int heavyToHitPen;
        if (ks.eqSlot == GearProps.EQ_BOW && present) {
            heavyFlag = CombatCalc.isHeavyShoot(effStrInd, cand.weightLb);
            heavyToHitPen = CombatCalc.heavyShootToHitPenalty(effStrInd, cand.weightLb);
        } else {
            heavyFlag = activeWeapon != null && activeWeapon.present
                    && CombatCalc.isHeavyWield(effStrInd, activeWeapon.weightLb);
            heavyToHitPen = (activeWeapon != null && activeWeapon.present)
                    ? CombatCalc.heavyWieldToHitPenalty(effStrInd, activeWeapon.weightLb) : 0;
        }

        float hasMatchingAmmo = 0f;
        float missingMatchingAmmo = 0f;
        float usableRangedDps = 0f;
        float rangerBowMatch = 0f;
        if (present && cand.slot == GearProps.SLOT_BOW) {
            int need = CombatCalc.bowAmmoBit(cand);
            if ((baseCtx.ammoMask() & CombatCalc.AMMO_KNOWN) != 0 && need != 0) {
                if ((baseCtx.ammoMask() & need) != 0) hasMatchingAmmo = 1f;
                else missingMatchingAmmo = 1f;
            }
            int extraShots = Math.round(ks.otherExtraShots + cand.mods[MOD_SHOTS]);
            int extraMight = Math.round(ks.otherExtraMight + cand.mods[MOD_MIGHT]);
            usableRangedDps = CombatCalc.calcRangedDps(cls, baseCtx.clvl(), cand, effStrInd,
                    extraShots, extraMight, true, baseCtx.ammoMask());
            if (CombatCalc.classFastShot(cls) && need == CombatCalc.AMMO_ARROW) {
                rangerBowMatch = 1f;
            }
        }

        out[off + INT_EST_BLOWS] = clamp(estBlows / 6.0f, 0f, 2f);
        out[off + INT_HEAVY_WIELD] = heavyFlag ? 1f : 0f;
        out[off + INT_MELEE_DPS] = clamp(meleeDps / 100.0f, 0f, 5f);
        out[off + INT_DELTA_MELEE_DPS] = clamp((meleeDps - ks.baseMeleeDps) / 50.0f, -3f, 3f);
        out[off + INT_HAS_MATCHING_AMMO] = hasMatchingAmmo;
        out[off + INT_MISSING_MATCHING_AMMO] = missingMatchingAmmo;

        // P2: Caster armor-weight mana encumbrance, Priest/Paladin unblessed edged, burden speed penalty
        int candWgtTenths = present ? Math.max(0, Math.round(cand.weightLb * 10f)) : 0;
        int spellWgt = CombatCalc.classSpellWeight(cls);
        boolean cumberArmor = false;
        if (spellWgt > 0) {
            int newArmorWgt = ks.otherArmorWeightTenths
                    + (present && CombatCalc.isArmorSlot(cand.slot) ? candWgtTenths : 0);
            int spellStat = CombatCalc.classSpellStat(cls);
            int effSpellInd = (spellStat == MOD_INT) ? effIntInd : effWisInd;
            float newBaseMsp = CombatCalc.calcBaseMsp(cls, baseCtx.clvl(), effSpellInd);
            int manaLoss = CombatCalc.calcArmorManaLoss(cls, newArmorWgt);
            cumberArmor = manaLoss > 0;
            float lossRatio = newBaseMsp > 0f ? Math.min(1f, manaLoss / newBaseMsp) : (manaLoss > 0 ? 1f : 0f);
            float newNetMsp = Math.max(0f, newBaseMsp - manaLoss);
            out[off + INT_ARMOR_WEIGHT_RATIO] = clamp((float) newArmorWgt / spellWgt, 0f, 2.5f);
            out[off + INT_ARMOR_MANA_LOSS_RATIO] = lossRatio;
            out[off + INT_DELTA_MSP_RATIO] = clamp((newNetMsp - ks.baseNetMsp) / Math.max(10f, ks.baseMsp), -1.5f, 1.5f);
        }
        out[off + INT_UNBLESSED_EDGED] = CombatCalc.isUnblessedEdged(cls, activeWeapon, allFlags) ? 1f : 0f;

        float baseBurdenLb = Math.max(baseCtx.burdenLb(), ks.otherTotalWeightLb);
        int totalWgtTenths = Math.max(0, Math.round(baseBurdenLb * 10f)) + candWgtTenths;
        int wgtLimitTenths = CombatCalc.weightLimitTenths(effStrInd);
        int speedPen = CombatCalc.burdenSpeedPenalty(totalWgtTenths, effStrInd);
        out[off + INT_BURDEN_RATIO] = clamp((float) totalWgtTenths / Math.max(1, wgtLimitTenths), 0f, 2.5f);
        out[off + INT_BURDEN_SPEED_PEN] = clamp(speedPen / 10.0f, 0f, 2f);

        // P3: Effective marginal stat deltas (post-18/*** cap) & marginal blows delta
        out[off + INT_EFF_STAT_DELTA] = clamp((effStrInd - ks.baseStatInd[MOD_STR]) / 5.0f, -3f, 3f);
        out[off + INT_EFF_STAT_DELTA + 1] = clamp((effIntInd - ks.baseStatInd[MOD_INT]) / 5.0f, -3f, 3f);
        out[off + INT_EFF_STAT_DELTA + 2] = clamp((effWisInd - ks.baseStatInd[MOD_WIS]) / 5.0f, -3f, 3f);
        out[off + INT_EFF_STAT_DELTA + 3] = clamp((effDexInd - ks.baseStatInd[MOD_DEX]) / 5.0f, -3f, 3f);
        out[off + INT_EFF_STAT_DELTA + 4] = clamp((effConInd - ks.baseStatInd[MOD_CON]) / 5.0f, -3f, 3f);
        out[off + INT_DELTA_BLOWS] = clamp((estBlows - ks.baseBlows) / 2.0f, -3f, 3f);

        // v2.2 additions (indices 121..124, zero-padded cleanly when loading legacy 121-dim checkpoints)
        out[off + INT_HEAVY_TO_HIT_PEN] = clamp(heavyToHitPen / 20.0f, -3f, 0f);
        out[off + INT_USABLE_RANGED_DPS] = clamp(usableRangedDps / 50.0f, 0f, 5f);
        out[off + INT_RANGER_BOW_MATCH] = rangerBowMatch;
        out[off + INT_CUMBER_ARMOR] = cumberArmor ? 1f : 0f;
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
        p += GearProps.NUM_SLOTS;

        // P3: Normalized headroom to 18/*** stat cap (0.0 = already capped, 1.0 = <= 18)
        for (int s = 0; s < 5; s++) {
            float st = CombatCalc.baseStat(c, s);
            out[p++] = clamp((CombatCalc.STAT_CAP - st) / 22f, 0f, 1f);
        }
        // P1/P2: Class combat/magic profile
        out[p++] = CombatCalc.classMaxAttacks(c.cls()) / 6f;
        out[p++] = CombatCalc.classSpellWeight(c.cls()) / 600f;
        out[p++] = CombatCalc.classBlessWeapon(c.cls()) ? 1f : 0f;
        // P1.3: Ammo availability flags
        int ammo = c.ammoMask();
        out[p++] = (ammo & CombatCalc.AMMO_SHOT) != 0 ? 1f : 0f;
        out[p++] = (ammo & CombatCalc.AMMO_ARROW) != 0 ? 1f : 0f;
        out[p++] = (ammo & CombatCalc.AMMO_BOLT) != 0 ? 1f : 0f;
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
