package angband.training.skill;

import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.nav.FloorSummary;
import angband.training.nav.NavContext;
import angband.training.nav.NavSkill;
import angband.training.nav.PackInfo;
import angband.training.store.StoreScreen;

/**
 * Encodes a safe-frame {@link NavContext} into a fixed-width dense readiness &amp; floor-state
 * feature vector {@code float[FEAT_DIM]} plus categorical {@code (raceId, classId)} and
 * {@code boolean[NavSkill.NUM_SKILLS]} legal-skill mask for {@link SkillPolicy}.
 *
 * <p>Used identically by {@link SkillExampleExtractor} (offline hindsight extraction) and
 * {@link LearnedNavPlanner} (live {@code BcPlay} inference) so train and serve features are
 * bit-identical.
 */
public final class SkillFeatureEncoder {

    public static final int RACE_VOCAB = 16;
    public static final int CLASS_VOCAB = 16;

    // Group offsets
    public static final int OFF_CHAR = 0;           // 16 floats: character & progression readiness
    public static final int OFF_FOOD_LIGHT = 16;    //  8 floats: food & light reserves
    public static final int OFF_SURVIVAL = 24;      // 10 floats: healing, cures, escapes, recall
    public static final int OFF_PACK = 34;          //  6 floats: pack slots, sellables, burden
    public static final int OFF_COMBAT = 40;        // 10 floats: equip, AC, melee DPS, resists/flags
    public static final int OFF_FLOOR = 50;         // 18 floats: FloorSummary, level feeling, rest cue
    public static final int OFF_TOWN = 68;          // 30 floats: 7*4 per-store + townActions + needsSupplies
    /** Legacy v1 feature count (indices 0..97 preserved bit-identically). */
    public static final int FEAT_DIM_V1 = 98;
    public static final int OFF_PHASE31 = 98;       // 20 floats: smooth rest cues, spell portfolio, DiveReadiness
    /** Legacy v2 feature count (indices 0..117 preserved bit-identically). */
    public static final int FEAT_DIM_V2 = 118;
    public static final int OFF_BREEDER = 118;      // 2 floats: floor breeder memory & outbreak flag
    public static final int FEAT_DIM = 120;

    private static final int MOD_BLOWS = GearProps.modIndex("BLOWS");
    private static final int MOD_SHOTS = GearProps.modIndex("SHOTS");
    private static final int MOD_MIGHT = GearProps.modIndex("MIGHT");
    private static final long FLAG_FREE_ACT = 1L << GearProps.flagIndex("FREE_ACT");
    private static final long FLAG_SEE_INVIS = 1L << GearProps.flagIndex("SEE_INVIS");
    private static final long FLAG_PROT_CONF = 1L << GearProps.flagIndex("PROT_CONF");
    private static final long FLAG_PROT_BLIND = 1L << GearProps.flagIndex("PROT_BLIND");
    private static final long FLAG_HOLD_LIFE = 1L << GearProps.flagIndex("HOLD_LIFE");

    private static final long RES_ACID = 1L << GearProps.elemIndex("ACID");
    private static final long RES_ELEC = 1L << GearProps.elemIndex("ELEC");
    private static final long RES_FIRE = 1L << GearProps.elemIndex("FIRE");
    private static final long RES_COLD = 1L << GearProps.elemIndex("COLD");
    private static final long RES_POIS = 1L << GearProps.elemIndex("POIS");

    private SkillFeatureEncoder() {
    }

    /** Encoded model input bundle for a single navigation planning decision. */
    public record EncodedInput(float[] feats, int raceId, int classId, boolean[] legalMask) {}

    /** Pre-parsed equipment metrics that can be cached across unchanged EQUIP panels during extraction. */
    public record EquipCombatStats(
            int filledEquipSlots,
            int equipAc,
            int equipWeightTenths,
            int offWeaponToDam,
            int extraBlows,
            int extraShots,
            int extraMight,
            long resMask,
            long flagMask,
            GearItem weapon,
            GearItem bow) {

        public static EquipCombatStats fromSnapshot(Snapshot sc, CharContext cc) {
            GearItem[] eq = GearCatalog.get().parseEquipment(sc);
            EquipSummary eqSum = InvenCatalog.summarizeEquip(eq, cc);
            int filledEquipSlots = 0;
            int equipAc = 0;
            int equipWeightTenths = 0;
            int offWeaponToDam = 0;
            int extraBlows = 0;
            int extraShots = 0;
            int extraMight = 0;
            for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
                GearItem g = eq[i];
                if (g == null || !g.present) continue;
                filledEquipSlots++;
                equipAc += g.baseAc + g.toAc;
                equipWeightTenths += Math.max(0, Math.round(g.weightLb * 10f));
                if (i != GearProps.EQ_WEAPON && i != GearProps.EQ_BOW) {
                    offWeaponToDam += g.toDam;
                }
                if (MOD_BLOWS >= 0) {
                    extraBlows += Math.round(g.mods[MOD_BLOWS]);
                }
                if (MOD_SHOTS >= 0) {
                    extraShots += Math.round(g.mods[MOD_SHOTS]);
                }
                if (MOD_MIGHT >= 0) {
                    extraMight += Math.round(g.mods[MOD_MIGHT]);
                }
            }
            return new EquipCombatStats(filledEquipSlots, equipAc, equipWeightTenths,
                    offWeaponToDam, extraBlows, extraShots, extraMight,
                    eqSum.resMask(), eqSum.flagMask(), eq[GearProps.EQ_WEAPON], eq[GearProps.EQ_BOW]);
        }
    }

    /** Encodes a live or replayed {@link NavContext} into {@link EncodedInput}. */
    public static EncodedInput encode(NavContext ctx) {
        return encode(ctx, ctx.legalMask(), null);
    }

    /** Encodes a {@link NavContext} using an explicit {@code legalMask} override. */
    public static EncodedInput encode(NavContext ctx, boolean[] legalMask) {
        return encode(ctx, legalMask, null);
    }

    /** Encodes a {@link NavContext} with optional pre-parsed {@link EquipCombatStats} cache. */
    public static EncodedInput encode(NavContext ctx, boolean[] legalMask, EquipCombatStats cachedEquip) {
        float[] out = new float[FEAT_DIM];
        encodeInto(ctx, out, 0, cachedEquip);
        Snapshot sc = ctx.snapshot();
        int raceId = clampRace(sc.stat(Snapshot.RACE));
        int classId = clampClass(sc.stat(Snapshot.CLASS));
        boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
        if (legalMask != null) {
            System.arraycopy(legalMask, 0, mask, 0, Math.min(legalMask.length, mask.length));
        }
        return new EncodedInput(out, raceId, classId, mask);
    }

    /** Writes {@link #FEAT_DIM} normalized floats into {@code out[off .. off + FEAT_DIM)}. */
    public static void encodeInto(NavContext ctx, float[] out, int off) {
        encodeInto(ctx, out, off, null);
    }

    /** Writes {@link #FEAT_DIM} normalized floats using optional cached {@link EquipCombatStats}. */
    public static void encodeInto(NavContext ctx, float[] out, int off, EquipCombatStats cachedEquip) {
        Snapshot sc = ctx.snapshot();
        FloorSummary sum = ctx.summary();
        PackInfo pack = ctx.pack();
        CharContext cc = ctx.charContext() != null ? ctx.charContext() : GearCatalog.parseCharContext(sc);

        int depth = Math.max(0, sc.stat(Snapshot.DEPTH));
        int maxDepth = Math.max(depth, sc.stat(Snapshot.MAX_DEPTH));
        int clvl = Math.max(1, sc.stat(Snapshot.LEV));
        int exp = Math.max(0, sc.stat(Snapshot.EXP));
        int chp = Math.max(0, sc.stat(Snapshot.CHP));
        int mhp = Math.max(0, sc.stat(Snapshot.MHP));
        int csp = Math.max(0, sc.stat(Snapshot.CSP));
        int msp = Math.max(0, sc.stat(Snapshot.MSP));
        int au = Math.max(0, sc.stat(Snapshot.AU));
        int food = Math.max(0, sc.stat(Snapshot.FOOD));
        int cls = sc.stat(Snapshot.CLASS);

        // --- Group A: Character & Progression Readiness (16 floats) ---
        int p = off + OFF_CHAR;
        out[p++] = clamp(depth / 50f, 0f, 3f);
        out[p++] = clamp(maxDepth / 50f, 0f, 3f);
        out[p++] = clamp(clvl / 50f, 0f, 2f);
        out[p++] = clamp((clvl - depth) / 10f, -2f, 3f);
        out[p++] = clamp((clvl - maxDepth) / 10f, -2f, 3f);
        out[p++] = clamp((maxDepth - depth) / 10f, 0f, 3f);
        out[p++] = depth == 0 ? 1f : 0f;
        out[p++] = depth == 1 ? 1f : 0f;
        out[p++] = depth >= maxDepth ? 1f : 0f;
        out[p++] = (float) Math.log1p(exp) / 16f;
        out[p++] = mhp > 0 ? clamp((float) chp / mhp, 0f, 1.5f) : 1f;
        out[p++] = (float) Math.log1p(mhp) / 8f;
        out[p++] = msp > 0 ? clamp((float) csp / msp, 0f, 1.5f) : 0f;
        out[p++] = (float) Math.log1p(msp) / 8f;
        out[p++] = msp > 0 ? 1f : 0f;
        out[p++] = (float) Math.log1p(au) / 12f;

        // --- Group B: Food & Light (8 floats) ---
        p = off + OFF_FOOD_LIGHT;
        boolean outOfFood = !pack.hasFoodSpell() && pack.foodItems() == 0 && food < 5000;
        boolean lowLight = !pack.isNecromancer() && !pack.permLight() && pack.totalLightTurns() < 500;
        out[p++] = clamp(food / 15000f, 0f, 2f);
        out[p++] = clamp(pack.foodItems() / 5f, 0f, 2f);
        out[p++] = pack.hasFoodSpell() ? 1f : 0f;
        out[p++] = outOfFood ? 1f : 0f;
        out[p++] = pack.permLight() ? 2f : clamp(pack.totalLightTurns() / 10000f, 0f, 2f);
        out[p++] = pack.permLight() ? 1f : 0f;
        out[p++] = pack.isNecromancer() ? 1f : 0f;
        out[p++] = lowLight ? 1f : 0f;

        // --- Group C: Healing, Cures & Escapes (10 floats) ---
        p = off + OFF_SURVIVAL;
        out[p++] = clamp(pack.healItems() / 10f, 0f, 2f);
        out[p++] = pack.hasHealSpell() ? 1f : 0f;
        out[p++] = clamp(pack.curePoisonItems() / 5f, 0f, 2f);
        out[p++] = pack.hasCurePoisonSpell() ? 1f : 0f;
        out[p++] = clamp(pack.phaseItems() / 10f, 0f, 2f);
        out[p++] = clamp(pack.teleportItems() / 5f, 0f, 2f);
        out[p++] = pack.hasEscapeSpell() ? 1f : 0f;
        out[p++] = clamp(pack.recallItems() / 3f, 0f, 2f);
        out[p++] = pack.hasRecallSpell() ? 1f : 0f;
        out[p++] = pack.isRecalling() ? 1f : 0f;

        // --- Parse equipment & combat readiness via GearCatalog + CombatCalc ---
        EquipCombatStats eqStats = cachedEquip != null ? cachedEquip : EquipCombatStats.fromSnapshot(sc, cc);
        int strInd = CombatCalc.statIndex(CombatCalc.baseStat(cc, CombatCalc.STAT_STR));
        int dexInd = CombatCalc.statIndex(CombatCalc.baseStat(cc, CombatCalc.STAT_DEX));
        int totalWeightTenths = eqStats.equipWeightTenths() + pack.totalPackWeightTenths();
        int burdenPenalty = CombatCalc.burdenSpeedPenalty(totalWeightTenths, strInd);
        float totalAc = pack.sidebarAc() > 0f ? pack.sidebarAc() : Math.max(0, eqStats.equipAc());
        float meleeDps = CombatCalc.calcMeleeDps(cls, eqStats.weapon(), strInd, dexInd,
                eqStats.offWeaponToDam(), eqStats.extraBlows(), eqStats.flagMask());

        // --- Group D: Pack & Burden (6 floats) ---
        p = off + OFF_PACK;
        out[p++] = pack.usedPackSlots() / 23f;
        out[p++] = pack.freePackSlots() / 23f;
        out[p++] = pack.usedPackSlots() >= 20 ? 1f : 0f;
        out[p++] = pack.usedPackSlots() >= 22 ? 1f : 0f;
        out[p++] = clamp(pack.sellableItems() / 10f, 0f, 2f);
        out[p++] = clamp(burdenPenalty / 10f, 0f, 2f);

        // --- Group E: Combat & Resistance Readiness (10 floats) ---
        p = off + OFF_COMBAT;
        long flags = eqStats.flagMask();
        long res = eqStats.resMask();
        int base4 = 0;
        if ((res & RES_ACID) != 0L) base4++;
        if ((res & RES_ELEC) != 0L) base4++;
        if ((res & RES_FIRE) != 0L) base4++;
        if ((res & RES_COLD) != 0L) base4++;

        out[p++] = eqStats.filledEquipSlots() / 12f;
        out[p++] = clamp(totalAc / 100f, 0f, 2f);
        out[p++] = clamp(meleeDps / 100f, 0f, 3f);
        out[p++] = (flags & FLAG_FREE_ACT) != 0L ? 1f : 0f;
        out[p++] = (flags & FLAG_SEE_INVIS) != 0L ? 1f : 0f;
        out[p++] = (flags & FLAG_PROT_CONF) != 0L ? 1f : 0f;
        out[p++] = (flags & FLAG_PROT_BLIND) != 0L ? 1f : 0f;
        out[p++] = (flags & FLAG_HOLD_LIFE) != 0L ? 1f : 0f;
        out[p++] = (res & RES_POIS) != 0L ? 1f : 0f;
        out[p++] = base4 / 4f;

        // --- Group F: Global Floor State & Level Feeling (18 floats) ---
        p = off + OFF_FLOOR;
        out[p++] = clamp(sum.exploredTiles() / 1500f, 0f, 2f);
        out[p++] = clamp(sum.frontierTiles() / 100f, 0f, 2f);
        out[p++] = sum.frontierTiles() == 0 ? 1f : 0f;
        out[p++] = sum.distNearestFrontier() >= 0 ? clamp(sum.distNearestFrontier() / 100f, 0f, 2f) : -0.1f;
        out[p++] = sum.knownUpStairs() > 0 ? 1f : 0f;
        out[p++] = sum.distUpStairs() == 0 ? 1f : 0f;
        out[p++] = sum.distUpStairs() >= 0 ? clamp(sum.distUpStairs() / 100f, 0f, 2f) : -0.1f;
        out[p++] = sum.knownDownStairs() > 0 ? 1f : 0f;
        out[p++] = sum.distDownStairs() == 0 ? 1f : 0f;
        out[p++] = sum.distDownStairs() >= 0 ? clamp(sum.distDownStairs() / 100f, 0f, 2f) : -0.1f;
        out[p++] = clamp(sum.reachableLoot() / 10f, 0f, 2f);
        out[p++] = sum.distNearestLoot() >= 0 ? clamp(sum.distNearestLoot() / 50f, 0f, 2f) : -0.1f;
        out[p++] = clamp(sum.turnsOnFloor() / 5000f, 0f, 3f);
        out[p++] = clamp(sum.currentTileVisits() / 10f, 0f, 2f);
        out[p++] = pack.lfKnown() ? 1f : 0f;
        out[p++] = pack.lfDanger();
        out[p++] = pack.lfStuff();
        out[p++] = ((mhp > 0 && chp < mhp) || (msp > 0 && csp < msp)) ? 1f : 0f;

        // --- Group G: Town Per-Store & Town Context (30 floats) ---
        p = off + OFF_TOWN;
        if (depth == 0) {
            for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                out[p++] = ctx.isStoreKnown(st) ? 1f : 0f;
                out[p++] = ctx.isStoreVisited(st) ? 1f : 0f;
                out[p++] = ctx.isStoreBlocked(st) ? 1f : 0f;
                out[p++] = pack.hasSellableForStore(st) ? 1f : 0f;
            }
            out[p++] = clamp(ctx.townActions() / 100f, 0f, 2f);
        } else {
            for (int k = 0; k < StoreScreen.NUM_STORES * 4 + 1; k++) {
                out[p++] = 0f;
            }
        }
        out[p++] = pack.needsTownSupplies() ? 1f : 0f;

        // --- Group H: Phase 3.1 Smooth Rest, Spell Portfolio & DiveReadiness (20 floats, indices 98..117) ---
        p = off + OFF_PHASE31;
        float hpDeficit = mhp > 0 ? clamp(1f - (float) chp / mhp, 0f, 1f) : 0f;
        float mpDeficit = msp > 0 ? clamp(1f - (float) csp / msp, 0f, 1f) : 0f;
        boolean woundedAndStocked = mhp > 0 && chp < 0.80f * mhp && ctx.restEligible();
        boolean lowMpAndStocked = msp > 0 && csp < 0.60f * msp && ctx.restEligible();
        out[p++] = hpDeficit;
        out[p++] = hpDeficit * hpDeficit;
        out[p++] = mpDeficit;
        out[p++] = woundedAndStocked ? 1f : 0f;
        out[p++] = lowMpAndStocked ? 1f : 0f;

        out[p++] = clamp(pack.learnedSpellCount() / 10f, 0f, 2f);
        out[p++] = pack.hasAttackSpell() ? 1f : 0f;
        out[p++] = pack.hasDetectSpell() ? 1f : 0f;

        // Deterministic DiveReadiness (gearKitSurplus = NaN) keeps offline train and live serve features bit-identical.
        DiveReadiness.Assessment nextReady = DiveReadiness.assess(sc, cc, pack, eqStats, depth + 1, Float.NaN);
        out[p++] = nextReady.levelDeficit();
        out[p++] = nextReady.levelWeight();
        out[p++] = nextReady.mhpRatioVsReq();
        out[p++] = nextReady.spellKitScore();
        out[p++] = nextReady.equipPowerScore();
        out[p++] = nextReady.resistReadyScore();
        out[p++] = nextReady.supplyReadyScore();
        out[p++] = nextReady.dangerPenalty();
        out[p++] = nextReady.compositeMargin();

        if (depth > 0) {
            DiveReadiness.Assessment curReady = DiveReadiness.assess(sc, cc, pack, eqStats, depth, Float.NaN);
            out[p++] = curReady.compositeMargin();
            out[p++] = curReady.levelDeficit();
            out[p++] = (sum.frontierTiles() == 0 && sum.reachableLoot() == 0) ? 1f : 0f;
        } else {
            out[p++] = 0f;
            out[p++] = 0f;
            out[p++] = 0f;
        }

        // --- Group I: Breeder memory (2 floats, indices 118..119) ---
        // Floor-persistent MONLIST breeder peak (legal perception only); the outbreak
        // flag mirrors LearnedNavPlanner.isBreederOutbreak so feature and unmask agree.
        p = off + OFF_BREEDER;
        out[p++] = clamp((float) Math.log1p(sum.maxBreedersOnFloor()) / (float) Math.log1p(12), 0f, 1.5f);
        out[p++] = LearnedNavPlanner.isBreederOutbreak(sc, sum) ? 1f : 0f;
    }

    public static int clampRace(int race) {
        return Math.max(0, Math.min(RACE_VOCAB - 1, race));
    }

    public static int clampClass(int cls) {
        return Math.max(0, Math.min(CLASS_VOCAB - 1, cls));
    }

    public static int packLegalMask(boolean[] legal) {
        int bits = 0;
        if (legal == null) return 0;
        for (int i = 0; i < NavSkill.NUM_SKILLS && i < legal.length; i++) {
            if (legal[i]) bits |= (1 << i);
        }
        return bits;
    }

    public static void unpackLegalMask(int bits, float[] out, int off) {
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            out[off + i] = ((bits >>> i) & 1) != 0 ? 1f : 0f;
        }
    }

    public static boolean[] unpackLegalMaskBool(int bits) {
        boolean[] out = new boolean[NavSkill.NUM_SKILLS];
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            out[i] = ((bits >>> i) & 1) != 0;
        }
        return out;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
