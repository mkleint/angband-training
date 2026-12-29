package angband.training.skill;

import angband.training.Snapshot;
import angband.training.nav.FloorSummary;
import angband.training.nav.NavContext;
import angband.training.nav.NavPlanner;
import angband.training.nav.NavSkill;
import angband.training.nav.PackInfo;
import angband.training.nav.RuleNavPlanner;
import angband.training.store.StoreScreen;

import java.util.Random;

/**
 * Learned {@link NavPlanner} backed by {@link SkillEvaluator} with hard town-safety and
 * anti-stair-scum guardrails:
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
 * </ul>
 */
public final class LearnedNavPlanner implements NavPlanner {

    public static final int TOWN_CAP_ACTIONS = 100;
    public static final int MIN_FLOOR_TURNS_BEFORE_UP = 600;
    public static final int MIN_FLOOR_TILES_BEFORE_UP = 350;

    @FunctionalInterface
    public interface LogitScorer {
        float[] score(float[] feats, int raceId, int classId, boolean[] legalMask);
    }

    private final LogitScorer scorer;
    private final double temperature;
    private final float downBias;
    private final float upBias;
    private final Random rng;

    public LearnedNavPlanner(SkillEvaluator evaluator) {
        this(evaluator, 0.0, 0.0f, 0.0f, new Random(1L));
    }

    public LearnedNavPlanner(SkillEvaluator evaluator, double temperature, Random rng) {
        this(evaluator::predictLogits, temperature, 0.0f, 0.0f, rng);
    }

    public LearnedNavPlanner(SkillEvaluator evaluator, double temperature, float downBias, float upBias, Random rng) {
        this(evaluator::predictLogits, temperature, downBias, upBias, rng);
    }

    public LearnedNavPlanner(LogitScorer scorer, double temperature, Random rng) {
        this(scorer, temperature, 0.0f, 0.0f, rng);
    }

    public LearnedNavPlanner(LogitScorer scorer, double temperature, float downBias, float upBias, Random rng) {
        if (scorer == null) {
            throw new IllegalArgumentException("scorer must not be null");
        }
        this.scorer = scorer;
        this.temperature = Math.max(0.0, temperature);
        this.downBias = downBias;
        this.upBias = upBias;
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

    /**
     * Computes the effective navigation legal-skill mask after applying hard safety guardrails
     * (disabling {@code TACTICAL}, enforcing {@code blockTownDive}, deduplicating visited or
     * cooldown-blocked Town stores, and preventing fresh-floor healthy stair-scumming).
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
            // Anti-munchkin guard: block immediate '<' bounce on freshly entered floors when healthy & supplied.
            if (mask[NavSkill.GOTO_UP_STAIRS.ordinal()]
                    && mask[NavSkill.EXPLORE.ordinal()]
                    && sum.turnsOnFloor() < MIN_FLOOR_TURNS_BEFORE_UP
                    && sum.exploredTiles() < MIN_FLOOR_TILES_BEFORE_UP) {
                int chp = sc.stat(Snapshot.CHP);
                int mhp = sc.stat(Snapshot.MHP);
                boolean lowHp = mhp > 0 && chp * 100 < mhp * 60;
                boolean needRetreat = lowHp
                        || RuleNavPlanner.isOutOfFood(sc, pack)
                        || RuleNavPlanner.isOutOfLight(pack)
                        || pack.freePackSlots() < 4
                        || pack.isRecalling();
                if (!needRetreat) {
                    mask[NavSkill.GOTO_UP_STAIRS.ordinal()] = false;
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
        }
        return mask;
    }

    @Override
    public NavSkill choose(NavContext ctx) {
        int depth = ctx.snapshot().stat(Snapshot.DEPTH);

        // Hard Town exit cap so learned navigation can never wander indefinitely in Town.
        if (depth == 0 && ctx.townActions() >= TOWN_CAP_ACTIONS) {
            if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
            if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
            return NavSkill.TACTICAL;
        }

        boolean[] mask = effectiveLegalMask(ctx);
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

        SkillFeatureEncoder.EncodedInput encoded = SkillFeatureEncoder.encode(ctx, mask);
        float[] logits = scorer.score(encoded.feats(), encoded.raceId(), encoded.classId(), mask);
        if (depth > 0 && (downBias != 0f || upBias != 0f)) {
            logits = logits.clone();
            if (downBias != 0f && mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()]) {
                logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] += downBias;
            }
            if (upBias != 0f && mask[NavSkill.GOTO_UP_STAIRS.ordinal()]) {
                logits[NavSkill.GOTO_UP_STAIRS.ordinal()] += upBias;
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
