package angband.training.skill;

import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.nav.FloorSummary;
import angband.training.nav.NavContext;
import angband.training.nav.NavExecutor;
import angband.training.nav.NavPlanner;
import angband.training.nav.NavSkill;
import angband.training.nav.PackInfo;
import angband.training.nav.RuleNavPlanner;
import angband.training.store.StoreScreen;

import java.util.Random;

/**
 * Learned {@link NavPlanner} backed by {@link SkillEvaluator} with hard town-safety,
 * anti-stair-scum, and Phase 3.1 {@link DiveReadiness} guardrails:
 * <ul>
 *   <li>Masks {@link NavSkill#TACTICAL} out so {@code SkillPolicy} focuses strictly on the 14
 *       navigation macro-skills (combat/panic/self-care interrupts are handled upstream by
 *       {@link angband.training.nav.NavExecutor}).</li>
 *   <li>Never violates {@code blockTownDive} (Town food/light supply guard when {@code AU >= 6}
 *       and {@code townActions < 80}).</li>
 *   <li>In Town, masks out {@code TOWN_SHOP_k} if store {@code k} was already visited this trip
 *       (with unchanged gold/pack) or is on {@code recentStoreDoors} cooldown, and enforces the
 *       {@code townActions >= 100} town-exit cap so store re-entry loops are impossible.</li>
 *   <li>In Dungeon, prevents Borg {@code munchkin_mode} immediate {@code <} stair-scumming on
 *       freshly entered floors ({@code turnsOnFloor < 600 && exploredTiles < 350}) when healthy,
 *       supplied, and holding free pack slots, while keeping {@code GOTO_UP_STAIRS} 100% legal for
 *       all genuine retreats (low food/light, low HP, full pack, or explored floor).</li>
 *   <li>Modulates dungeon stair logits via continuous {@link DiveReadiness} (scaled by
 *       {@code readinessScale}), suppresses premature early-floor diving when severely under-ready
 *       and floor work remains, never descends below 65% HP when {@code SAFE_REST} is legal and
 *       supplied, and preserves an anti-stall escape valve whenever a floor is exhausted
 *       ({@code frontierTiles == 0 && reachableLoot == 0}).</li>
 * </ul>
 */
public final class LearnedNavPlanner implements NavPlanner {

    public static final int TOWN_CAP_ACTIONS = 100;
    public static final int MIN_FLOOR_TURNS_BEFORE_UP = 600;
    public static final int MIN_FLOOR_TILES_BEFORE_UP = 350;
    /** Maximum dungeon depth for hard premature-dive suppression when floor work remains. */
    public static final int EARLY_SUPPRESS_MAX_DEPTH = 4;
    /** Composite readiness margin threshold below which early-floor diving is suppressed while work remains. */
    public static final float EARLY_SUPPRESS_MARGIN = -0.90f;

    @FunctionalInterface
    public interface LogitScorer {
        float[] score(float[] feats, int raceId, int classId, boolean[] legalMask);
    }

    private final LogitScorer scorer;
    private final double temperature;
    private final float downBias;
    private final float upBias;
    private final float readinessScale;
    private final Random rng;

    public LearnedNavPlanner(SkillEvaluator evaluator) {
        this(evaluator, 0.0, 0.0f, 0.0f, 1.0f, new Random(1L));
    }

    public LearnedNavPlanner(SkillEvaluator evaluator, double temperature, Random rng) {
        this(evaluator::predictLogits, temperature, 0.0f, 0.0f, 1.0f, rng);
    }

    public LearnedNavPlanner(SkillEvaluator evaluator, double temperature, float downBias, float upBias, Random rng) {
        this(evaluator::predictLogits, temperature, downBias, upBias, 1.0f, rng);
    }

    public LearnedNavPlanner(SkillEvaluator evaluator, double temperature, float downBias, float upBias,
            float readinessScale, Random rng) {
        this(evaluator::predictLogits, temperature, downBias, upBias, readinessScale, rng);
    }

    public LearnedNavPlanner(LogitScorer scorer, double temperature, Random rng) {
        this(scorer, temperature, 0.0f, 0.0f, 1.0f, rng);
    }

    public LearnedNavPlanner(LogitScorer scorer, double temperature, float downBias, float upBias, Random rng) {
        this(scorer, temperature, downBias, upBias, 1.0f, rng);
    }

    public LearnedNavPlanner(LogitScorer scorer, double temperature, float downBias, float upBias,
            float readinessScale, Random rng) {
        if (scorer == null) {
            throw new IllegalArgumentException("scorer must not be null");
        }
        this.scorer = scorer;
        this.temperature = Math.max(0.0, temperature);
        this.downBias = downBias;
        this.upBias = upBias;
        this.readinessScale = Math.max(0.0f, readinessScale);
        this.rng = rng != null ? rng : new Random(1L);
    }

    public double temperature() {
        return temperature;
    }

    public float downBias() {
        return downBias;
    }

    public float upBias() {
        return upBias;
    }

    public float readinessScale() {
        return readinessScale;
    }

    /**
     * Computes the effective navigation legal-skill mask after applying hard safety guardrails
     * (disabling {@code TACTICAL}, enforcing {@code blockTownDive}, deduplicating visited or
     * cooldown-blocked Town stores, preventing fresh-floor healthy stair-scumming, and blocking
     * wounded {@code >} descent when {@code SAFE_REST} is immediately legal and supplied).
     */
    public static boolean[] effectiveLegalMask(NavContext ctx) {
        boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
        if (ctx.legalMask() != null) {
            System.arraycopy(ctx.legalMask(), 0, mask, 0, Math.min(ctx.legalMask().length, mask.length));
        }
        mask[NavSkill.TACTICAL.ordinal()] = false;

        Snapshot sc = ctx.snapshot();
        FloorSummary sum = ctx.summary();
        PackInfo pack = ctx.pack();
        int depth = sc.stat(Snapshot.DEPTH);
        if (depth > 0) {
            if (sum.frontierTiles() > 0) {
                // Only allow wall-searching when no unexplored frontiers remain (matches §4.1 contract & extraction).
                mask[NavSkill.SEARCH_DEAD_END.ordinal()] = false;
            }
            // Narrow descent-only guard: never descend onto depth+1 below 65% HP when SAFE_REST is legal & supplied.
            if (mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] && mask[NavSkill.SAFE_REST.ordinal()]) {
                int chp = sc.stat(Snapshot.CHP);
                int mhp = sc.stat(Snapshot.MHP);
                int food = sc.stat(Snapshot.FOOD);
                boolean ampleSupplies = !RuleNavPlanner.isOutOfFood(sc, pack)
                        && !RuleNavPlanner.isOutOfLight(pack)
                        && (food <= 0 || food >= 3000);
                if (mhp > 0 && chp * 100 < mhp * 65 && ampleSupplies) {
                    mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = false;
                }
            }
            // Anti-munchkin guard: block immediate '<' bounce on freshly entered floors when healthy & supplied.
            // A breeder outbreak is a genuine retreat, never stair-scumming: keep '<' legal.
            if (mask[NavSkill.GOTO_UP_STAIRS.ordinal()]
                    && mask[NavSkill.EXPLORE.ordinal()]
                    && sum.turnsOnFloor() < MIN_FLOOR_TURNS_BEFORE_UP
                    && sum.exploredTiles() < MIN_FLOOR_TILES_BEFORE_UP) {
                if (!needsDungeonRetreat(sc, pack, sum)) {
                    mask[NavSkill.GOTO_UP_STAIRS.ordinal()] = false;
                }
            }
            // Smooth depth-vs-clvl descent guard: enforce DiveReadiness.minDescentLevel(depth + 1, cls)
            // (class fragility buffer decaying smoothly with depth, compressed above d=25). When below
            // the required level, prefer leveling on the current floor or ascending '<' to reset it,
            // keeping GOTO_DOWN_STAIRS only as a last-resort anti-stall valve when no alternative exists.
            if (mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()]
                    && DiveReadiness.isUnderLeveledForDescent(sc, ctx.actions())) {
                boolean hasAlternative = mask[NavSkill.EXPLORE.ordinal()]
                        || mask[NavSkill.FETCH_LOOT.ordinal()]
                        || mask[NavSkill.SAFE_REST.ordinal()]
                        || mask[NavSkill.SEARCH_DEAD_END.ordinal()]
                        || mask[NavSkill.GOTO_UP_STAIRS.ordinal()];
                // Breeder outbreak with '<' unknown/unreachable: '>' stays as the
                // anti-stall escape valve instead of trapping the character in place.
                if (hasAlternative && !(isBreederOutbreak(sc, sum)
                        && !mask[NavSkill.GOTO_UP_STAIRS.ordinal()])) {
                    mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = false;
                }
            }
        }
        if (depth == 0) {
            if (ctx.blockTownDive()) {
                mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = false;
            }
            for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                if (ctx.isStoreVisited(st) || ctx.isStoreBlocked(st)) {
                    mask[NavSkill.townShop(st).ordinal()] = false;
                }
            }
            // Phase 3.3: at maxDepth >= 2, visit Alchemy Shop to stock 2 Word of Recalls before
            // diving/recalling back down (bounded by townActions < 80 anti-stall cap).
            if (mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()]
                    && ctx.townActions() < 80
                    && NavExecutor.needsTownRecallStock(sc, pack)
                    && !ctx.isStoreVisited(StoreScreen.STORE_ALCHEMY)
                    && !ctx.isStoreBlocked(StoreScreen.STORE_ALCHEMY)) {
                boolean canReachOrFindAlchemy = mask[NavSkill.TOWN_SHOP_4.ordinal()]
                        || (!ctx.isStoreKnown(StoreScreen.STORE_ALCHEMY) && mask[NavSkill.EXPLORE.ordinal()]);
                if (canReachOrFindAlchemy) {
                    mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = false;
                }
            }
        }
        return mask;
    }

    /**
     * True when the current floor's remembered MONLIST breeder peak signals an
     * outbreak: {@code >= 3} breeders at clvl {@code < 15}, or {@code >= 5} at any
     * level. Shared with {@link SkillFeatureEncoder} so the neural feature and the
     * runtime unmasking can never drift apart.
     */
    public static boolean isBreederOutbreak(Snapshot sc, FloorSummary sum) {
        if (sc == null || sum == null) return false;
        int breeders = sum.maxBreedersOnFloor();
        return (breeders >= 3 && sc.stat(Snapshot.LEV) < 15) || breeders >= 5;
    }

    private static boolean needsDungeonRetreat(Snapshot sc, PackInfo pack, FloorSummary sum) {
        int chp = sc.stat(Snapshot.CHP);
        int mhp = sc.stat(Snapshot.MHP);
        boolean lowHp = mhp > 0 && chp * 100 < mhp * 60;
        return lowHp
                || RuleNavPlanner.isOutOfFood(sc, pack)
                || RuleNavPlanner.isOutOfLight(pack)
                || pack.freePackSlots() < 4
                || pack.isRecalling()
                || isBreederOutbreak(sc, sum);
    }

    @Override
    public NavSkill choose(NavContext ctx) {
        Snapshot sc = ctx.snapshot();
        FloorSummary sum = ctx.summary();
        PackInfo pack = ctx.pack();
        int depth = sc.stat(Snapshot.DEPTH);

        // Hard Town exit cap so learned navigation can never wander indefinitely in Town.
        if (depth == 0 && ctx.townActions() >= TOWN_CAP_ACTIONS) {
            if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
            if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
            return NavSkill.TACTICAL;
        }

        boolean[] mask = effectiveLegalMask(ctx);
        boolean floorHasWork = sum.frontierTiles() > 0 || sum.reachableLoot() > 0;
        SkillFeatureEncoder.EquipCombatStats eqStats = null;
        DiveReadiness.Assessment nextReady = null;

        if (depth > 0 && readinessScale > 0f) {
            CharContext cc = ctx.charContext() != null ? ctx.charContext() : GearCatalog.parseCharContext(sc);
            eqStats = SkillFeatureEncoder.EquipCombatStats.fromSnapshot(sc, cc);
            nextReady = DiveReadiness.assess(sc, cc, pack, eqStats, depth + 1, ctx.gearKitSurplus());

            // Early-floor premature-dive suppression (NEVER active once floor is exhausted: anti-stall valve).
            // A breeder outbreak keeps '>' legal as the anti-stall escape valve when '<' is unavailable.
            if (depth <= EARLY_SUPPRESS_MAX_DEPTH
                    && floorHasWork
                    && mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()]
                    && (mask[NavSkill.EXPLORE.ordinal()] || mask[NavSkill.FETCH_LOOT.ordinal()])
                    && nextReady.compositeMargin() <= EARLY_SUPPRESS_MARGIN
                    && !(isBreederOutbreak(sc, sum) && !mask[NavSkill.GOTO_UP_STAIRS.ordinal()])) {
                mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = false;
            }
        }

        int legalCount = 0;
        int onlyLegal = -1;
        for (int i = 1; i < NavSkill.NUM_SKILLS; i++) {
            if (mask[i]) {
                legalCount++;
                onlyLegal = i;
            }
        }
        if (legalCount == 0) {
            // No legal navigation skill left after town guardrails.
            if (depth == 0 && !ctx.blockTownDive() && ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) {
                return NavSkill.GOTO_DOWN_STAIRS;
            }
            if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
            return NavSkill.TACTICAL;
        }
        if (legalCount == 1) {
            return NavSkill.values()[onlyLegal];
        }

        SkillFeatureEncoder.EncodedInput encoded = SkillFeatureEncoder.encode(ctx, mask, eqStats);
        float[] logits = scorer.score(encoded.feats(), encoded.raceId(), encoded.classId(), mask);
        if (depth > 0) {
            float totalDownBias = downBias;
            float totalUpBias = upBias;
            if (readinessScale > 0f && nextReady != null) {
                float r = nextReady.compositeMargin();
                boolean needRetreat = needsDungeonRetreat(sc, pack, sum);
                boolean breederDownEscape = isBreederOutbreak(sc, sum) && !mask[NavSkill.GOTO_UP_STAIRS.ordinal()];
                if (r < 0f) {
                    if (floorHasWork && !breederDownEscape) {
                        totalDownBias += Math.max(-2.5f, r * 1.15f) * readinessScale;
                    } else if (depth == 1 && !needRetreat
                            && !DiveReadiness.isUnderLeveledForDescent(sc, ctx.actions())
                            && r > EARLY_SUPPRESS_MARGIN) {
                        // Exhausted L1 escape valve: nudge near-ready chars down rather than bouncing back to Town.
                        totalDownBias += 0.50f * readinessScale;
                    }
                } else if (r > 0f) {
                    totalDownBias += Math.min(1.5f, r * 0.85f) * readinessScale;
                    if (!needRetreat) {
                        totalUpBias -= Math.min(0.60f, r * 0.35f) * readinessScale;
                    }
                }
            }
            if (totalDownBias != 0f || totalUpBias != 0f) {
                logits = logits.clone();
                if (totalDownBias != 0f && mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()]) {
                    logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] += totalDownBias;
                }
                if (totalUpBias != 0f && mask[NavSkill.GOTO_UP_STAIRS.ordinal()]) {
                    logits[NavSkill.GOTO_UP_STAIRS.ordinal()] += totalUpBias;
                }
            }
        }
        int picked = selectIndex(logits, mask);
        return picked > 0 ? NavSkill.values()[picked] : NavSkill.TACTICAL;
    }

    private int selectIndex(float[] logits, boolean[] mask) {
        if (temperature <= 0.0) {
            int bestIdx = -1;
            float bestVal = Float.NEGATIVE_INFINITY;
            for (int i = 1; i < NavSkill.NUM_SKILLS; i++) {
                if (mask[i] && Float.isFinite(logits[i]) && logits[i] > bestVal) {
                    bestVal = logits[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }

        float[] probs = SkillEvaluator.maskedSoftmax(logits, mask, temperature);
        double u;
        synchronized (rng) {
            u = rng.nextDouble();
        }
        double acc = 0.0;
        int lastLegal = -1;
        for (int i = 1; i < NavSkill.NUM_SKILLS; i++) {
            if (!mask[i]) continue;
            lastLegal = i;
            acc += probs[i];
            if (u <= acc) return i;
        }
        return lastLegal;
    }
}
