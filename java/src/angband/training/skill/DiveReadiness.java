package angband.training.skill;

import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearProps;
import angband.training.nav.NavContext;
import angband.training.nav.PackInfo;

/**
 * Continuous multi-factor dungeon dive-readiness assessment (Phase 3.1).
 *
 * <p>Shared identically by {@link SkillFeatureEncoder} (with deterministic equipment stats for fast
 * offline extraction and bit-identical train/serve features) and {@link LearnedNavPlanner} (which
 * optionally blends cached live {@link angband.training.gear.GearEvaluator#evaluateKitSurplus} when
 * {@code GearEvaluator} is active).
 *
 * <p>Design properties across depths 1..50+:
 * <ul>
 *   <li><b>Non-linear early level + class fragility curve:</b> early {@code clvl} and hit-die/spell
 *       buffers dominate on L1–L12 via {@code w_lvl(d) = 1 / (1 + (d / 18)^2)} so fragile casters
 *       and under-leveled starters do not dive prematurely into Depth-2 uniques, while deep depth
 *       compression above {@code d = 25} and decaying {@code w_lvl(d)} shift control to kit,
 *       resistances, and floor danger by {@code clvl 35–45}.</li>
 *   <li><b>MHP burst survivability &amp; caster spell portfolio:</b> compares {@code MHP} against
 *       {@code 14 + 8.5 * d^0.85} and evaluates book-class spell unlocks (attack, escape, detect,
 *       heal/cure, mana pool, learned breadth).</li>
 *   <li><b>Equipment &amp; depth-ramped resistance milestones:</b> combines {@link CombatCalc}
 *       melee + ranged DPS, AC, filled slots, optional cached neural kit surplus, and ramped
 *       {@code FREE_ACT} (d=12..20), {@code SEE_INVIS} (d=15..25), {@code rPois} &amp;
 *       {@code rBase4} (d=18..35) readiness plus consumable survival stocks.</li>
 *   <li><b>Dungeon danger feeling ({@code lfDanger}):</b> weights {@code pack.lfDanger()} for
 *       {@code d >= 15} so dangerous/vault floors discourage blind diving when under-geared while
 *       calm feelings permit smooth progression.</li>
 * </ul>
 */
public final class DiveReadiness {

    private static final long FLAG_FREE_ACT = 1L << GearProps.flagIndex("FREE_ACT");
    private static final long FLAG_SEE_INVIS = 1L << GearProps.flagIndex("SEE_INVIS");

    private static final long RES_ACID = 1L << GearProps.elemIndex("ACID");
    private static final long RES_ELEC = 1L << GearProps.elemIndex("ELEC");
    private static final long RES_FIRE = 1L << GearProps.elemIndex("FIRE");
    private static final long RES_COLD = 1L << GearProps.elemIndex("COLD");
    private static final long RES_POIS = 1L << GearProps.elemIndex("POIS");

    private DiveReadiness() {
    }

    /** Continuous dive-readiness breakdown for a given {@code targetDepth}. */
    public record Assessment(
            int targetDepth,
            float requiredLevel,
            float levelWeight,
            float levelDeficit,
            float mhpReq,
            float mhpRatioVsReq,
            float spellKitScore,
            float equipPowerScore,
            float resistReadyScore,
            float supplyReadyScore,
            float dangerPenalty,
            float compositeMargin) {
    }

    /** Deep depth compression: linear up to d=25, smooth asymptotic compression above d=25. */
    public static float compressedDepth(int d) {
        if (d <= 0) return 0f;
        if (d <= 25) return (float) d;
        return 25.0f + 25.0f * (d - 25.0f) / (d + 10.0f);
    }

    /** Early-floor class fragility buffer {@code B_cls} reflecting hit-die &amp; spell-tier reliance. */
    public static float classLevelBuffer(int cls) {
        return switch (cls) {
            case CombatCalc.CLASS_WARRIOR -> 1.0f;
            case CombatCalc.CLASS_PALADIN, CombatCalc.CLASS_BLACKGUARD, CombatCalc.CLASS_RANGER -> 2.0f;
            case CombatCalc.CLASS_ROGUE -> 2.5f;
            case CombatCalc.CLASS_PRIEST, CombatCalc.CLASS_DRUID -> 3.0f;
            case CombatCalc.CLASS_MAGE, CombatCalc.CLASS_NECROMANCER -> 3.8f;
            default -> 2.5f;
        };
    }

    /** Non-linear required character level {@code L_req(d, cls)} for safely entering {@code targetDepth}. */
    public static float requiredLevel(int targetDepth, int cls) {
        int d = Math.max(1, targetDepth);
        float dComp = compressedDepth(d);
        float buf = classLevelBuffer(cls) * (float) Math.exp(-(d - 1.0) / 8.0);
        return Math.min(50.0f, dComp + buf);
    }

    /**
     * Minimum integer character level required to intentionally descend into {@code targetDepth}
     * ({@code targetDepth >= 2}), derived directly from the smooth non-linear
     * {@link #requiredLevel(int, int)} curve:
     * <ul>
     *   <li>Town→L1 ({@code targetDepth <= 1}) always returns {@code 1}.</li>
     *   <li>The class fragility buffer decays smoothly with depth (e.g. Mage/Necro: clvl 5 for d=2,
     *       7 for d=5, 10 for d=9, 12 for d=12; Priest/Druid: 4/6/10; Rogue: 4/6/9;
     *       Paladin/Ranger/Blackguard: 3/6/9; Warrior: 2/5/9).</li>
     *   <li>Above {@code d = 25}, {@link #compressedDepth(int)} smoothly compresses the floor below
     *       dungeon depth (d=30 → 28, d=40 → 32, d=50 → 35).</li>
     * </ul>
     */
    public static int minDescentLevel(int targetDepth, int cls) {
        if (targetDepth <= 1) return 1;
        return Math.max(1, (int) Math.floor(requiredLevel(targetDepth, cls)));
    }

    /**
     * Per-level action safety cap for the descent-level guardrail so a stalled character can never
     * loop indefinitely without leveling up into {@code --max-actions}.
     */
    public static int descentGuardActionCap(int clvl) {
        return Math.min(35_000, Math.max(1, clvl) * 4_000);
    }

    /**
     * True when the character is in the dungeon ({@code depth >= 1}) and below
     * {@link #minDescentLevel(int, int)} for {@code depth + 1}, within the action safety cap.
     */
    public static boolean isUnderLeveledForDescent(Snapshot sc, int actions) {
        if (sc == null) return false;
        int depth = sc.stat(Snapshot.DEPTH);
        if (depth <= 0) return false;
        int cls = sc.stat(Snapshot.CLASS);
        int clvl = Math.max(1, sc.stat(Snapshot.LEV));
        if (actions >= descentGuardActionCap(clvl)) return false;
        return clvl < minDescentLevel(depth + 1, cls);
    }

    /** Smoothly decaying level weight {@code w_lvl(d) = 1 / (1 + (d / 18)^2)}. */
    public static float levelWeight(int targetDepth) {
        double r = Math.max(1, targetDepth) / 18.0;
        return (float) (1.0 / (1.0 + r * r));
    }

    /** Smooth burst-survivability MHP baseline {@code MHP_req(d) = 14 + 8.5 * d^0.85}. */
    public static float requiredMhp(int targetDepth) {
        int d = Math.max(1, targetDepth);
        return 14.0f + 8.5f * (float) Math.pow(d, 0.85);
    }

    /** True for pure spellcaster classes (Mage, Necromancer, Druid, Priest). */
    public static boolean isPureCaster(int cls) {
        return cls == CombatCalc.CLASS_MAGE
                || cls == CombatCalc.CLASS_NECROMANCER
                || cls == CombatCalc.CLASS_DRUID
                || cls == CombatCalc.CLASS_PRIEST;
    }

    /** Convenience overload reading fields from {@link NavContext}. */
    public static Assessment assess(NavContext ctx, SkillFeatureEncoder.EquipCombatStats eqStats,
            int targetDepth, boolean includeNeuralKitSurplus) {
        float kitSurplus = includeNeuralKitSurplus ? ctx.gearKitSurplus() : Float.NaN;
        return assess(ctx.snapshot(), ctx.charContext(), ctx.pack(), eqStats, targetDepth, kitSurplus);
    }

    /**
     * Computes a full continuous dive-readiness {@link Assessment} for {@code targetDepth}.
     * Pass {@link Float#NaN} for {@code gearKitSurplus} when offline or when no live
     * {@code GearEvaluator} is active.
     */
    public static Assessment assess(
            Snapshot sc,
            CharContext charCtx,
            PackInfo pack,
            SkillFeatureEncoder.EquipCombatStats cachedEquip,
            int targetDepth,
            float gearKitSurplus) {
        int d = Math.max(1, targetDepth);
        CharContext cc = charCtx != null ? charCtx : GearCatalog.parseCharContext(sc);
        SkillFeatureEncoder.EquipCombatStats eq = cachedEquip != null
                ? cachedEquip : SkillFeatureEncoder.EquipCombatStats.fromSnapshot(sc, cc);

        int cls = sc.stat(Snapshot.CLASS);
        int clvl = Math.max(1, sc.stat(Snapshot.LEV));
        int mhp = Math.max(1, sc.stat(Snapshot.MHP));
        int msp = Math.max(0, sc.stat(Snapshot.MSP));
        boolean pureCaster = isPureCaster(cls);
        boolean bookClass = CombatCalc.isCaster(cls);

        // 1. Non-linear early level + class fragility curve
        float lReq = requiredLevel(d, cls);
        float wLvl = levelWeight(d);
        float dComp = compressedDepth(d);
        float levelDeficit = clamp((lReq - clvl) / 5.0f, -2.0f, 2.0f);
        float levelScale = 2.0f + 0.10f * dComp;
        float levelMargin = clamp((clvl - lReq) / levelScale, -2.0f, 1.5f);

        // 2. Survivability MHP & Caster Spell-Kit readiness
        float mhpReq = requiredMhp(d);
        float mhpRatio = clamp(mhp / mhpReq, 0f, 3.0f);
        float mhpTerm = clamp((mhpRatio - 1.0f) * 1.2f, -1.5f, 1.0f);

        float spellKitScore = computeSpellKitScore(cls, bookClass, pureCaster, d, msp, pack);
        float spellTarget = 0.45f + 0.25f * ramp(d, 1, 12);
        float spellWeight = pureCaster ? 0.50f : (bookClass ? 0.15f : 0.0f);
        float spellTerm = spellWeight * clamp((spellKitScore - spellTarget) * 1.8f, -1.0f, 0.8f);

        // 3. Equipment power (melee + ranged DPS, AC, filled slots + optional cached GearEvaluator surplus)
        int strInd = CombatCalc.statIndex(CombatCalc.baseStat(cc, CombatCalc.STAT_STR));
        int dexInd = CombatCalc.statIndex(CombatCalc.baseStat(cc, CombatCalc.STAT_DEX));
        float meleeDps = CombatCalc.calcMeleeDps(cls, eq.weapon(), strInd, dexInd,
                eq.offWeaponToDam(), eq.extraBlows(), eq.flagMask());
        float rangedDps = CombatCalc.calcRangedDps(cls, clvl, eq.bow(), strInd,
                eq.extraShots(), eq.extraMight(), true, cc.ammoMask());
        float effectiveDps = Math.max(meleeDps, 0.85f * rangedDps) + 0.30f * Math.min(meleeDps, rangedDps);
        float totalAc = pack.sidebarAc() > 0f ? pack.sidebarAc() : Math.max(0, eq.equipAc());

        float dpsReq = 5.0f + 2.8f * (float) Math.pow(d, 0.92);
        float acReq = 8.0f + 2.6f * (float) Math.pow(d, 0.90);
        float slotReq = Math.min(11.0f, 3.0f + 0.35f * d);
        float dpsRatio = clamp(effectiveDps / dpsReq, 0f, 1.5f);
        float acRatio = clamp(totalAc / acReq, 0f, 1.5f);
        float slotRatio = clamp(eq.filledEquipSlots() / slotReq, 0f, 1.25f);

        float detEquipScore = pureCaster
                ? (0.25f * dpsRatio + 0.45f * acRatio + 0.30f * slotRatio)
                : (0.45f * dpsRatio + 0.35f * acRatio + 0.20f * slotRatio);

        float equipPowerScore = detEquipScore;
        if (Float.isFinite(gearKitSurplus) && gearKitSurplus >= 0f) {
            float surplusReq = 4.0f + 1.0f * dComp;
            float neuralScore = clamp(gearKitSurplus / surplusReq, 0f, 1.5f);
            equipPowerScore = 0.75f * detEquipScore + 0.25f * neuralScore;
        }

        float equipWeight = 0.35f + 0.65f * (1.0f - wLvl);
        float equipTerm = equipWeight * clamp((equipPowerScore - 0.85f) * 1.4f, -1.2f, 1.0f);

        // 4. Depth-ramped survival resistance & flag milestones
        long flags = eq.flagMask();
        long res = eq.resMask();
        float hasFa = (flags & FLAG_FREE_ACT) != 0L ? 1f : 0f;
        float hasSi = (flags & FLAG_SEE_INVIS) != 0L ? 1f : 0f;
        float hasPois = (res & RES_POIS) != 0L ? 1f : 0f;
        int base4 = 0;
        if ((res & RES_ACID) != 0L) base4++;
        if ((res & RES_ELEC) != 0L) base4++;
        if ((res & RES_FIRE) != 0L) base4++;
        if ((res & RES_COLD) != 0L) base4++;

        float wFa = ramp(d, 12, 20);
        float wSi = ramp(d, 15, 25);
        float wPois = ramp(d, 18, 35);
        float wBase4 = 1.5f * ramp(d, 18, 35);
        float wResTot = wFa + wSi + wPois + wBase4;
        float resistReadyScore = wResTot <= 1e-4f
                ? 1.0f
                : (wFa * hasFa + wSi * hasSi + wPois * hasPois + wBase4 * (base4 / 4.0f)) / wResTot;
        float resistGateWeight = Math.min(1.0f, wResTot / 2.5f);
        float resistTerm = 1.10f * resistGateWeight * clamp((resistReadyScore - 0.80f) * 1.8f, -1.5f, 0.5f);

        // 5. Consumable survival stock
        float healStock = clamp((pack.healItems() + (pack.hasHealSpell() ? 4.0f : 0.0f))
                / Math.min(8.0f, 1.5f + 0.25f * d), 0f, 1f);
        float escapeStock = clamp((pack.phaseItems() + 2.0f * pack.teleportItems()
                + (pack.hasEscapeSpell() ? 5.0f : 0.0f))
                / Math.min(6.0f, 1.0f + 0.20f * d), 0f, 1f);
        float foodOk = (pack.hasFoodSpell() || pack.foodItems() >= 1) ? 1f : 0f;
        float lightOk = (pack.permLight() || pack.isNecromancer() || pack.totalLightTurns() >= 1000)
                ? 1f : clamp(pack.totalLightTurns() / 1000f, 0f, 1f);
        float recallOk = (d < 5) ? 1f : ((pack.recallItems() > 0 || pack.hasRecallSpell()) ? 1f : 0f);
        float supplyReadyScore = (d < 5)
                ? (0.30f * foodOk + 0.25f * lightOk + 0.25f * healStock + 0.20f * escapeStock)
                : (0.25f * foodOk + 0.20f * lightOk + 0.20f * healStock + 0.20f * escapeStock + 0.15f * recallOk);
        float supplyTerm = 0.45f * clamp((supplyReadyScore - 0.60f) * 2.0f, -1.2f, 0.6f);

        // 6. Dungeon danger feeling (lfDanger weighted increasingly for d >= 15)
        float dangerPenalty = 0f;
        float calmBonus = 0f;
        if (d >= 15 && pack.lfKnown()) {
            float dangerWeight = 0.15f + 0.85f * ramp(d, 15, 35);
            if (pack.lfDanger() > 0.35f) {
                float excess = clamp((pack.lfDanger() - 0.35f) / 0.65f, 0f, 1f);
                float kitDeficitAmp = 1.0f + 0.50f * Math.max(0f, 1.0f - Math.min(equipPowerScore, resistReadyScore));
                dangerPenalty = clamp(dangerWeight * excess * kitDeficitAmp, 0f, 1.5f);
            } else if (pack.lfDanger() <= 0.25f) {
                calmBonus = 0.10f * dangerWeight;
            }
        }
        float dangerTerm = -0.85f * dangerPenalty + calmBonus;

        float composite = clamp(
                1.15f * wLvl * levelMargin
                        + 0.65f * mhpTerm
                        + spellTerm
                        + equipTerm
                        + resistTerm
                        + supplyTerm
                        + dangerTerm,
                -2.5f, 2.5f);

        return new Assessment(
                d,
                lReq,
                wLvl,
                levelDeficit,
                mhpReq,
                mhpRatio,
                spellKitScore,
                equipPowerScore,
                resistReadyScore,
                supplyReadyScore,
                clamp(dangerPenalty, 0f, 1f),
                composite);
    }

    private static float computeSpellKitScore(int cls, boolean bookClass, boolean pureCaster,
            int d, int msp, PackInfo pack) {
        if (!bookClass) return 1.0f;
        int spellFirst = Math.max(1, CombatCalc.classSpellFirst(cls));
        if (!pureCaster && d < spellFirst) {
            return 0.75f;
        }
        float attack = pack.hasAttackSpell() ? 1f : 0f;
        float escape = pack.hasEscapeSpell() ? 1f : 0f;
        float detect = pack.hasDetectSpell() ? 1f : 0f;
        float healOrCure = (pack.hasHealSpell() || pack.hasCurePoisonSpell()) ? 1f : 0f;
        float manaPool = clamp((float) (Math.log1p(msp) / Math.log1p(4.0 + 2.5 * d)), 0f, 1f);
        float breadth = clamp(pack.learnedSpellCount() / Math.min(8.0f, 1.5f + 0.35f * d), 0f, 1f);
        if (pureCaster) {
            return clamp(0.30f * attack + 0.15f * escape + 0.15f * detect
                    + 0.15f * healOrCure + 0.15f * manaPool + 0.10f * breadth, 0f, 1f);
        }
        return clamp(0.20f * detect + 0.20f * escape + 0.20f * healOrCure
                + 0.20f * manaPool + 0.20f * breadth + 0.15f * attack, 0f, 1f);
    }

    private static float ramp(int d, int lo, int hi) {
        if (d <= lo) return 0f;
        if (d >= hi) return 1f;
        return (d - lo) / (float) (hi - lo);
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
