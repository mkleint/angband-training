package angband.training.nav;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.bc.BcPlay;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.inven.InvenCatalog;
import angband.training.items.ItemActions;
import angband.training.skill.DiveReadiness;
import angband.training.skill.LearnedNavPlanner;
import angband.training.spells.SpellPanel;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;

import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Stateful per-game macro-skill executor with 1-tick deterministic panic interrupts and anti-stall
 * guards.
 *
 * <p>Returns {@code null} whenever {@code BcPolicyV2} should handle the frame as {@code TACTICAL},
 * or a {@link Decision} containing the chosen {@link NavSkill} and deterministic keypress sequence.
 */
public final class NavExecutor {

    public static final int UNSTICK_BURST_STEPS = 12;
    public static final int LEARNED_EXPLORE_REPLAN_STEPS = 8;
    public static final int LEARNED_SEARCH_REPLAN_STEPS = 4;
    public static final int LEARNED_GOAL_MAX_STEPS = 60;
    public static final int LEARNED_LOOT_MAX_STEPS = 40;
    public static final int LEARNED_SHOP_MAX_STEPS = 50;
    public static final int UNSEEN_THREAT_COOLDOWN = 3;
    public static final int REPEAT_INTERRUPT_COOLDOWN = 4;
    public static final int REPEAT_INTERRUPT_WINDOW = 12;
    public static final int MAX_MOVE_FAILS = 2;
    public static final int MAX_DOOR_FAILS = 6;
    /** 15 player turns = 150 Angband game-turn units (10 units per normal-speed turn). */
    public static final int REST_COOLDOWN_TURNS = 150;
    public static final int REST_COOLDOWN_ACTIONS = 10;
    public static final int MAX_SEARCHES_PER_TILE = 2;
    public static final int MAX_SEARCHES_PER_FLOOR = 20;
    /** Minimum dungeon depth / maxDepth at which bidirectional Word of Recall navigation activates. */
    public static final int MIN_RECALL_DEPTH = TownMemory.MIN_RECALL_DEPTH;
    /** Cooldown in actions after emitting Recall so we never double-activate and cancel it. */
    public static final int RECALL_COOLDOWN_ACTIONS = 40;

    /** Aggressive town enemies that trigger immediate 1-tick handoff when adjacent (Chebyshev <= 1). */
    private static final String[] AGGRESSIVE_TOWN_ENEMIES = {
            "fang",
            "grip",
            "cutpurse",
            "soldier",
            "acolyte",
            "apprentice",
            "squint-eyed rogue",
            "filthy street urchin",
            "battle-scarred veteran",
            "mean-looking mercenar",
            "wild cat",
            "scrawny cat",
            "scruffy little dog",
            "bullroarer"
    };

    /** Row-0 combat / invisible-entity hit or bump messages that trigger unseen-threat interrupt. */
    private static final String[] UNSEEN_THREAT_MESSAGES = {
            "hits you",
            "bites you",
            "touches you",
            "stings you",
            "claws you",
            "breathes",
            "gazes",
            "beneath your feet",
            "feel something",
            "misses you"
    };

    /** Matches Angband MONLIST single-monster location suffix: e.g. "1 N 0 E". */
    private static final Pattern MONLIST_LOC = Pattern.compile("(\\d+)\\s+[NS]\\s+(\\d+)\\s+[EW]\\s*$");

    /** Deterministic navigation decision returned when navigation handles the frame. */
    public record Decision(NavSkill skill, int[] keys, NavStep step) {}

    private final NavMode mode;
    private final NavPlanner planner;

    // Cross-step tracking
    private boolean hasPrevState = false;
    private int prevDepth = Integer.MIN_VALUE;
    private int prevChartEpoch = -1;
    private int prevTurn = Integer.MIN_VALUE;
    private int prevChp = Integer.MIN_VALUE;
    private GridPos prevPlayerPos = null;

    // Active macro-skill & burst state
    private NavSkill activeSkill = null;
    private NavStep lastEmittedStep = null;
    private GridPos lastEmittedAdjCell = null;
    private GridPos activeLootTarget = null;
    private GridPos activeExploreTarget = null;
    private boolean storeEnteredSinceLastStep = false;
    private int unstickBurstRemaining = 0;
    private int activeSkillSteps = 0;
    private int lastLearnedLegalBits = 0;
    private int tacticalCooldown = 0;

    // Anti-stall guards (floor-scoped)
    private GridPos failedMoveCell = null;
    private int failedMoveAttempts = 0;
    private GridPos failedDoorCell = null;
    private int failedDoorAttempts = 0;
    private int stairFailCount = 0;
    private int lastRestTurn = Integer.MIN_VALUE;
    private int lastRestAction = Integer.MIN_VALUE;
    private int lastRecallAction = Integer.MIN_VALUE;
    private int lastRecallWaitTurn = Integer.MIN_VALUE;
    private GridPos lastInterruptPos = null;
    private int lastInterruptAction = Integer.MIN_VALUE;

    // Town shopping trip tracking (reset when depth > 0)
    private int visitedStoresThisTripMask = 0;
    private final int[] storeVisitsThisTrip = new int[StoreScreen.NUM_STORES];
    private int auOnTownExit = 0;

    // Per-game telemetry counters
    private int interruptCount = 0;
    private int blockedCount = 0;

    public NavExecutor(NavMode mode) {
        this(mode, new RuleNavPlanner(mode));
    }

    public NavExecutor(NavMode mode, NavPlanner planner) {
        this.mode = mode;
        this.planner = planner;
    }

    public void reset() {
        hasPrevState = false;
        prevDepth = Integer.MIN_VALUE;
        prevChartEpoch = -1;
        prevTurn = Integer.MIN_VALUE;
        prevChp = Integer.MIN_VALUE;
        prevPlayerPos = null;
        clearFloorState();
        visitedStoresThisTripMask = 0;
        Arrays.fill(storeVisitsThisTrip, 0);
        auOnTownExit = 0;
        tacticalCooldown = 0;
        interruptCount = 0;
        blockedCount = 0;
    }

    private void clearFloorState() {
        activeSkill = null;
        lastEmittedStep = null;
        lastEmittedAdjCell = null;
        activeLootTarget = null;
        activeExploreTarget = null;
        storeEnteredSinceLastStep = false;
        unstickBurstRemaining = 0;
        activeSkillSteps = 0;
        lastLearnedLegalBits = 0;
        failedMoveCell = null;
        failedMoveAttempts = 0;
        failedDoorCell = null;
        failedDoorAttempts = 0;
        stairFailCount = 0;
        lastRestTurn = Integer.MIN_VALUE;
        lastRestAction = Integer.MIN_VALUE;
        lastRecallAction = Integer.MIN_VALUE;
        lastRecallWaitTurn = Integer.MIN_VALUE;
        lastInterruptPos = null;
        lastInterruptAction = Integer.MIN_VALUE;
    }

    /** Called by {@code BcPlay.handleStore} when a store visit completes. */
    public void onStoreVisited(int storeType, int goldBefore, int goldAfter, int actions) {
        storeEnteredSinceLastStep = true;
        if (storeType < 0 || storeType >= StoreScreen.NUM_STORES) return;
        visitedStoresThisTripMask |= (1 << storeType);
        storeVisitsThisTrip[storeType]++;
        // Cancel active town-shop skill since we reached and finished the store.
        if (activeSkill != null && activeSkill.townStoreType() == storeType) {
            activeSkill = null;
            unstickBurstRemaining = 0;
        }
        // If gold increased from selling, allow revisiting General / Bookseller / Alchemy / Magic once to spend proceeds.
        if (goldAfter > goldBefore) {
            int[] spendStores = {
                    StoreScreen.STORE_GENERAL,
                    StoreScreen.STORE_BOOK,
                    StoreScreen.STORE_ALCHEMY,
                    StoreScreen.STORE_MAGIC
            };
            for (int st : spendStores) {
                if (st != storeType && storeVisitsThisTrip[st] < 2) {
                    visitedStoresThisTripMask &= ~(1 << st);
                }
            }
        }
    }

    public NavMode mode() { return mode; }
    public NavSkill activeSkill() { return activeSkill; }
    public int visitedStoresThisTripMask() { return visitedStoresThisTripMask; }
    public int interruptCount() { return interruptCount; }
    public int blockedCount() { return blockedCount; }

    /**
     * Evaluates 1-tick panic interrupts, anti-stall guards, and the {@link NavPlanner} for the
     * current snapshot.
     *
     * @return a deterministic {@link Decision} to execute, or {@code null} to hand the frame to
     *         {@code BcPolicyV2} as {@code TACTICAL}
     */
    public Decision decide(
            Snapshot sc,
            FloorMemory floor,
            TownMemory townMemory,
            CharContext charContext,
            int actions,
            int townActions,
            int frozen,
            boolean oscillating,
            boolean autoInvenEnabled,
            boolean blockTownDive,
            int blockedStoresMask) {
        return decide(sc, floor, townMemory, charContext, actions, townActions, frozen, oscillating,
                autoInvenEnabled, blockTownDive, blockedStoresMask, Float.NaN);
    }

    /**
     * Evaluates 1-tick panic interrupts, anti-stall guards, and the {@link NavPlanner} for the
     * current snapshot, optionally supplying a cached live {@code GearEvaluator} kit surplus.
     */
    public Decision decide(
            Snapshot sc,
            FloorMemory floor,
            TownMemory townMemory,
            CharContext charContext,
            int actions,
            int townActions,
            int frozen,
            boolean oscillating,
            boolean autoInvenEnabled,
            boolean blockTownDive,
            int blockedStoresMask,
            float gearKitSurplus) {
        if (mode == NavMode.OFF || sc == null || floor == null) {
            return null;
        }

        int depth = sc.stat(Snapshot.DEPTH);
        int turn = sc.stat(Snapshot.TURN);
        int chp = sc.stat(Snapshot.CHP);
        int mhp = sc.stat(Snapshot.MHP);
        int chartEpoch = floor.chartEpoch();

        if (depth > 0) {
            if (hasPrevState && prevDepth == 0) {
                auOnTownExit = sc.stat(Snapshot.AU);
            }
            if (visitedStoresThisTripMask != 0) {
                visitedStoresThisTripMask = 0;
                Arrays.fill(storeVisitsThisTrip, 0);
            }
        }

        boolean floorChanged = !hasPrevState || depth != prevDepth || chartEpoch != prevChartEpoch || turn < prevTurn;
        boolean enteredStore = depth == 0 && storeEnteredSinceLastStep;
        boolean hpDropped = hasPrevState && chp < prevChp;
        boolean unseenMsg = hasUnseenThreatMessage(sc);

        if (floorChanged) {
            clearFloorState();
        }

        // Deterministic Word of Recall confirmation prompt handling (before Guard 1's !waitsForCommand exit):
        // - "Set recall depth to current depth?" occurs whenever recalling from 0 < depth < maxDepth.
        // - "Word of Recall is already active. Do you want to cancel it?" -> always 'n'.
        if (!sc.isDead() && !StoreScreen.isRealStore(sc) && !ItemActions.inStore(sc)) {
            String r0Low = sc.row(0).toLowerCase(Locale.ROOT);
            if (r0Low.contains("set recall depth to current depth")) {
                int maxDepth = sc.stat(Snapshot.MAX_DEPTH);
                int clvl = Math.max(1, sc.stat(Snapshot.LEV));
                int minForMax = DiveReadiness.minDescentLevel(maxDepth, sc.stat(Snapshot.CLASS));
                int ans = (depth > 0 && maxDepth > depth && clvl < minForMax - 1) ? 'y' : 'n';
                recordFrameState(depth, chartEpoch, turn, chp, floor.hasPlayerPos() ? floor.playerPos() : prevPlayerPos);
                return new Decision(NavSkill.GOTO_UP_STAIRS, new int[] {ans}, NavStep.NONE);
            }
            if (r0Low.contains("word of recall is already active")) {
                NavSkill sk = depth == 0 ? NavSkill.GOTO_DOWN_STAIRS : NavSkill.GOTO_UP_STAIRS;
                recordFrameState(depth, chartEpoch, turn, chp, floor.hasPlayerPos() ? floor.playerPos() : prevPlayerPos);
                return new Decision(sk, new int[] {'n'}, NavStep.NONE);
            }
        }

        // Guard 1: Non-map / prompt / store / dead screens
        if (sc.isDead()
                || !ItemActions.waitsForCommand(sc)
                || StoreScreen.isRealStore(sc)
                || ItemActions.inStore(sc)
                || BcPlay.isHome(sc)
                || BcPlay.isFloorListOverlay(sc)
                || !floor.isMapVisible()
                || !floor.hasPlayerPos()) {
            cancelForInterrupt(false);
            recordFrameState(depth, chartEpoch, turn, chp, floor.playerPos());
            return null;
        }

        GridPos playerPos = floor.playerPos();
        PackInfo pack = PackInfo.fromSnapshot(sc);

        // Guard 2: Damage / unseen-threat interrupt (depth >= 0) with 3-action cooldown.
        // Ignore pure starvation HP-drain ticks (0 food, no visible threats, not poisoned/cut)
        // so NavExecutor can immediately read Word of Recall or sprint to '<' / General Store.
        boolean visibleThreatForGuard2 = depth > 0
                ? BcPlay.hasVisibleMonsters(sc)
                : hasAdjacentAggressiveTownEnemy(sc, floor, playerPos);
        boolean pureStarvationDrain = hpDropped
                && isPureStarvationDrain(sc, pack, prevChp, chp, unseenMsg, visibleThreatForGuard2);
        if ((hpDropped && !pureStarvationDrain) || unseenMsg) {
            tacticalCooldown = UNSEEN_THREAT_COOLDOWN;
            cancelForInterrupt(true);
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }
        if (tacticalCooldown > 0) {
            tacticalCooldown--;
            cancelForInterrupt(false);
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }

        // Evaluate outcomes of the previous navigation step (anti-stall & arrival guards) before BFS queries.
        if (!floorChanged) {
            reconcilePreviousStep(floor, playerPos, turn);
        }

        FloorSummary summary = floor.summary(true);

        // Guard 3: Dungeon Monster Interrupt (depth > 0) — 100% of visible-monster frames go to BcPolicyV2
        if (depth > 0 && (BcPlay.hasVisibleMonsters(sc) || summary.visibleMonsters() > 0)) {
            handleThreatInterrupt(floor, playerPos, actions);
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }

        // Guard 4: Town Threat Interrupt (depth == 0)
        // Allow starving characters with gold to sprint directly to General Store instead of yielding on townLowHp.
        if (depth == 0) {
            boolean townLowHp = mhp > 0 && chp * 2 < mhp;
            boolean townStarvingSprint = isStarvingWithoutFood(sc, pack) && sc.stat(Snapshot.AU) >= 5;
            if ((townLowHp && !townStarvingSprint) || pack.anyBadStatus()
                    || hasAdjacentAggressiveTownEnemy(sc, floor, playerPos)) {
                handleThreatInterrupt(floor, playerPos, actions);
                recordFrameState(depth, chartEpoch, turn, chp, playerPos);
                return null;
            }
        }

        // Guard 5: Acute Self-Care Handoff (depth > 0)
        if (depth > 0 && needsAcuteSelfCareHandoff(sc, pack)) {
            cancelForInterrupt(true);
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }

        // Safe Recall Countdown Wait: while Word of Recall is ticking and no threats/self-care fired,
        // wait 1 turn ('5') so Recall fires cleanly without walking down '>' or cancelling Recall.
        // CRITICAL: In Angband, CMD_HOLD ('5') while standing on a shop/Home door re-enters the store
        // with 0 elapsed game time! Step 1 tile off any shop tile (or if a prior '5' failed to advance
        // time / entered a store) onto adjacent traversable street floor first.
        if (pack.isRecalling()) {
            boolean onShop = depth == 0 && FloorTile.isAnyShop(floor.terrainAt(playerPos.x(), playerPos.y()));
            boolean waitFailed = enteredStore
                    || (lastRecallWaitTurn != Integer.MIN_VALUE && turn == lastRecallWaitTurn)
                    || (depth == 0 && frozen > 0);
            int[] waitKeys = (onShop || waitFailed) ? findSafeStepOffShop(floor, playerPos) : null;
            if (waitKeys == null) {
                waitKeys = new int[] {'5'};
                lastRecallWaitTurn = turn;
            } else {
                lastRecallWaitTurn = Integer.MIN_VALUE;
            }
            cancelForInterrupt(false);
            NavSkill recallSkill = depth == 0 ? NavSkill.GOTO_DOWN_STAIRS : NavSkill.GOTO_UP_STAIRS;
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return new Decision(recallSkill, waitKeys, NavStep.NONE);
        }
        lastRecallWaitTurn = Integer.MIN_VALUE;

        // Build legal-skill mask and NavContext
        boolean restOnCooldown = (lastRestTurn != Integer.MIN_VALUE && (turn - lastRestTurn) < REST_COOLDOWN_TURNS)
                || (lastRestAction != Integer.MIN_VALUE && (actions - lastRestAction) < REST_COOLDOWN_ACTIONS);
        boolean restEligible = isRestEligible(sc, pack);
        int searchesThisFloor = floor.totalSearchesOnFloor();

        NavStep exploreStep = floor.routeToExplore(true);
        NavStep downStep = (depth == 0 && blockTownDive) ? NavStep.NONE : floor.routeToDownStairs(true);
        NavStep upStep = depth > 0 ? floor.routeToUpStairs(true) : NavStep.NONE;
        NavStep lootStep = depth > 0 ? floor.routeToNearestLoot() : NavStep.NONE;
        NavStep searchStep = (depth > 0 && searchesThisFloor < MAX_SEARCHES_PER_FLOOR)
                ? floor.routeToDeadEndSearch(MAX_SEARCHES_PER_TILE, true)
                : NavStep.NONE;

        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.TACTICAL.ordinal()] = true;
        legal[NavSkill.EXPLORE.ordinal()] = exploreStep.isFound();
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = downStep.isFound();
        legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = upStep.isFound();
        legal[NavSkill.STAGE_AT_UP_STAIRS.ordinal()] = upStep.isFound()
                && upStep.kind() != NavStep.ActionKind.ASCEND;
        legal[NavSkill.FETCH_LOOT.ordinal()] = lootStep.isFound();
        legal[NavSkill.SAFE_REST.ordinal()] = depth > 0 && restEligible && !restOnCooldown;
        legal[NavSkill.SEARCH_DEAD_END.ordinal()] = searchStep.isFound();
        if (depth == 0) {
            for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                boolean blocked = ((blockedStoresMask >>> st) & 1) != 0;
                legal[NavSkill.townShop(st).ordinal()] = !blocked && floor.routeToTownStore(st, true).isFound();
            }
        }

        NavContext ctx = new NavContext(
                sc,
                floor,
                summary,
                townMemory,
                charContext,
                pack,
                legal,
                actions,
                townActions,
                frozen,
                oscillating,
                autoInvenEnabled,
                blockTownDive,
                visitedStoresThisTripMask,
                blockedStoresMask,
                searchesThisFloor,
                restEligible,
                restOnCooldown,
                lootStep.isFound() ? lootStep.distance() : -1,
                gearKitSurplus);

        NavSkill chosen;
        int navLegalBits = navLegalMaskBits(legal);
        if (mode == NavMode.UNSTICK && unstickBurstRemaining > 0 && activeSkill != null && activeSkill.isNavigation()) {
            if (ctx.isLegal(activeSkill)) {
                chosen = activeSkill;
            } else {
                // Active unstick skill completed or became illegal; end burst cleanly.
                activeSkill = null;
                unstickBurstRemaining = 0;
                chosen = NavSkill.TACTICAL;
            }
        } else if (mode == NavMode.LEARNED && shouldContinueLearnedSkill(ctx, activeSkill, navLegalBits)) {
            chosen = activeSkill;
            activeSkillSteps++;
        } else {
            chosen = planner.choose(ctx);
            if (chosen == null || !ctx.isLegal(chosen)) {
                chosen = NavSkill.TACTICAL;
            }
            activeSkillSteps = 0;
            lastLearnedLegalBits = navLegalBits;
            if (mode == NavMode.UNSTICK) {
                if (chosen.isNavigation()) {
                    unstickBurstRemaining = UNSTICK_BURST_STEPS;
                } else {
                    unstickBurstRemaining = 0;
                }
            }
        }

        // Bidirectional Word of Recall (Phase 3.3, depth/maxDepth >= 2):
        // - Dungeon -> Town on emergencies, finished floors when stocked/rich/under-ready/carrying loot,
        //   or as a viable alternative to climbing '<' when essential stocks are low or carrying loot/gold.
        // - Town -> Deep Dungeon once shopping finishes, holding a round-trip Recall pair.
        boolean recallOnCooldown = lastRecallAction != Integer.MIN_VALUE
                && (actions - lastRecallAction) < RECALL_COOLDOWN_ACTIONS;
        if (!recallOnCooldown && pack.canActivateRecallNow()) {
            boolean triggerDungeonRecall = depth >= MIN_RECALL_DEPTH && shouldRecallFromDungeon(ctx, chosen);
            boolean triggerTownRecall = !triggerDungeonRecall && depth == 0 && shouldRecallFromTown(ctx, chosen);
            if (triggerDungeonRecall || triggerTownRecall) {
                int[] recallKeys = findRecallKeys(sc, pack);
                if (recallKeys != null) {
                    lastRecallAction = actions;
                    cancelForInterrupt(false);
                    NavSkill recallSkill = triggerTownRecall ? NavSkill.GOTO_DOWN_STAIRS : NavSkill.GOTO_UP_STAIRS;
                    recordFrameState(depth, chartEpoch, turn, chp, playerPos);
                    return new Decision(recallSkill, recallKeys, NavStep.NONE);
                }
            }
        }

        if (chosen == NavSkill.TACTICAL) {
            activeSkill = null;
            lastEmittedStep = null;
            lastEmittedAdjCell = null;
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }

        Decision decision = executeSkill(chosen, floor, playerPos, turn, actions,
                exploreStep, downStep, upStep, lootStep, searchStep);
        if (decision == null) {
            activeSkill = null;
            unstickBurstRemaining = 0;
            lastEmittedStep = null;
            lastEmittedAdjCell = null;
            recordFrameState(depth, chartEpoch, turn, chp, playerPos);
            return null;
        }

        if (mode == NavMode.UNSTICK && unstickBurstRemaining > 0) {
            unstickBurstRemaining--;
        }
        recordFrameState(depth, chartEpoch, turn, chp, playerPos);
        return decision;
    }

    private Decision executeSkill(
            NavSkill skill,
            FloorMemory floor,
            GridPos playerPos,
            int turn,
            int actions,
            NavStep exploreStep,
            NavStep downStep,
            NavStep upStep,
            NavStep lootStep,
            NavStep searchStep) {
        if (skill == NavSkill.SAFE_REST) {
            lastRestTurn = turn;
            lastRestAction = actions;
            activeSkill = null; // 1-shot skill
            lastEmittedStep = null;
            lastEmittedAdjCell = null;
            activeLootTarget = null;
            activeExploreTarget = null;
            return new Decision(NavSkill.SAFE_REST, new int[] {'R', Keys.ENTER}, NavStep.NONE);
        }

        NavStep step;
        if (skill == NavSkill.EXPLORE) {
            step = exploreStep;
        } else if (skill == NavSkill.GOTO_DOWN_STAIRS) {
            step = downStep;
        } else if (skill == NavSkill.GOTO_UP_STAIRS) {
            step = upStep;
        } else if (skill == NavSkill.STAGE_AT_UP_STAIRS) {
            step = (upStep.isFound() && upStep.kind() != NavStep.ActionKind.ASCEND) ? upStep : NavStep.NONE;
        } else if (skill == NavSkill.FETCH_LOOT) {
            step = lootStep;
        } else if (skill == NavSkill.SEARCH_DEAD_END) {
            step = searchStep;
        } else if (skill.isTownShop()) {
            step = floor.routeToTownStore(skill.townStoreType(), true);
        } else {
            return null;
        }

        if (!step.isFound()) {
            return null;
        }

        int[] keys = step.toKeys();
        if (keys.length == 0) {
            return null;
        }

        if (skill == NavSkill.SEARCH_DEAD_END && step.kind() == NavStep.ActionKind.SEARCH) {
            floor.recordSearch(playerPos);
        }

        activeSkill = skill;
        lastEmittedStep = step;
        lastEmittedAdjCell = (step.kind() == NavStep.ActionKind.MOVE || step.kind() == NavStep.ActionKind.OPEN_DOOR)
                ? new GridPos(playerPos.x() + FloorMemory.DIR_DX[step.dir()],
                              playerPos.y() + FloorMemory.DIR_DY[step.dir()])
                : null;
        activeLootTarget = (skill == NavSkill.FETCH_LOOT) ? step.target() : null;
        activeExploreTarget = (skill == NavSkill.EXPLORE && step.target() != null
                && floor.terrainAt(step.target().x(), step.target().y()) != FloorTile.DOOR_CLOSED)
                ? step.target()
                : null;
        storeEnteredSinceLastStep = false;

        return new Decision(skill, keys, step);
    }

    private void reconcilePreviousStep(FloorMemory floor, GridPos playerPos, int turn) {
        if (lastEmittedStep == null || prevPlayerPos == null) {
            storeEnteredSinceLastStep = false;
            return;
        }

        NavStep.ActionKind prevKind = lastEmittedStep.kind();
        boolean moved = !playerPos.equals(prevPlayerPos);

        // Arrival at FETCH_LOOT target: ignore coordinate so unwanted / full-pack items never loop.
        if (activeLootTarget != null && playerPos.equals(activeLootTarget)) {
            floor.ignoreLoot(activeLootTarget);
            activeLootTarget = null;
            if (activeSkill == NavSkill.FETCH_LOOT) {
                activeSkill = null;
                unstickBurstRemaining = 0;
            }
        }

        // Arrival at EXPLORE frontier target: mark exhausted so dark corners never ping-pong.
        if (activeExploreTarget != null && playerPos.equals(activeExploreTarget)) {
            if (floor.terrainAt(activeExploreTarget.x(), activeExploreTarget.y()) != FloorTile.DOOR_CLOSED) {
                floor.markFrontierExhausted(activeExploreTarget.x(), activeExploreTarget.y());
            }
            activeExploreTarget = null;
            if (mode == NavMode.UNSTICK && activeSkill == NavSkill.EXPLORE) {
                // Keep burst going if steps remain (explore toward next frontier)
            }
        }

        if (prevKind == NavStep.ActionKind.MOVE) {
            if (moved || storeEnteredSinceLastStep) {
                failedMoveCell = null;
                failedMoveAttempts = 0;
            } else if (lastEmittedAdjCell != null) {
                if (lastEmittedAdjCell.equals(failedMoveCell)) {
                    failedMoveAttempts++;
                } else {
                    failedMoveCell = lastEmittedAdjCell;
                    failedMoveAttempts = 1;
                }
                if (failedMoveAttempts >= MAX_MOVE_FAILS) {
                    floor.markBlocked(lastEmittedAdjCell);
                    blockedCount++;
                    failedMoveCell = null;
                    failedMoveAttempts = 0;
                    activeSkill = null;
                    unstickBurstRemaining = 0;
                }
            }
        } else if (prevKind == NavStep.ActionKind.OPEN_DOOR && lastEmittedAdjCell != null) {
            byte curTerrain = floor.terrainAt(lastEmittedAdjCell.x(), lastEmittedAdjCell.y());
            if (curTerrain != FloorTile.DOOR_CLOSED) {
                failedDoorCell = null;
                failedDoorAttempts = 0;
            } else if (turn == prevTurn) {
                // Turnless no-op on OPEN_DOOR: mark blocked immediately.
                floor.markBlocked(lastEmittedAdjCell);
                blockedCount++;
                failedDoorCell = null;
                failedDoorAttempts = 0;
                activeSkill = null;
                unstickBurstRemaining = 0;
            } else {
                // Locked door: turn advanced ("appears to be stuck"); allow up to MAX_DOOR_FAILS attempts.
                if (lastEmittedAdjCell.equals(failedDoorCell)) {
                    failedDoorAttempts++;
                } else {
                    failedDoorCell = lastEmittedAdjCell;
                    failedDoorAttempts = 1;
                }
                if (failedDoorAttempts >= MAX_DOOR_FAILS) {
                    floor.markBlocked(lastEmittedAdjCell);
                    blockedCount++;
                    failedDoorCell = null;
                    failedDoorAttempts = 0;
                    activeSkill = null;
                    unstickBurstRemaining = 0;
                }
            }
        } else if ((prevKind == NavStep.ActionKind.ASCEND || prevKind == NavStep.ActionKind.DESCEND)
                && turn == prevTurn) {
            stairFailCount++;
            if (stairFailCount >= 2) {
                floor.markBlocked(playerPos);
                blockedCount++;
                stairFailCount = 0;
                activeSkill = null;
                unstickBurstRemaining = 0;
            }
        } else {
            stairFailCount = 0;
        }

        storeEnteredSinceLastStep = false;
        lastEmittedStep = null;
        lastEmittedAdjCell = null;
    }

    /**
     * Cancels an active navigation skill on monster/town-threat interrupt and breaks corner
     * peek-a-boo oscillation (where nav steps into LOS, {@code BcPolicyV2} retreats 1 tile out of
     * LOS, and nav immediately steps back onto the same tile).
     */
    private void handleThreatInterrupt(FloorMemory floor, GridPos playerPos, int actions) {
        boolean wasNav = activeSkill != null && activeSkill.isNavigation();
        if (wasNav && playerPos != null) {
            if (playerPos.equals(lastInterruptPos)
                    && lastInterruptAction != Integer.MIN_VALUE
                    && (actions - lastInterruptAction) <= REPEAT_INTERRUPT_WINDOW) {
                if (activeSkill == NavSkill.FETCH_LOOT && activeLootTarget != null) {
                    floor.ignoreLoot(activeLootTarget);
                }
                tacticalCooldown = Math.max(tacticalCooldown, REPEAT_INTERRUPT_COOLDOWN);
            }
            lastInterruptPos = playerPos;
            lastInterruptAction = actions;
        }
        cancelForInterrupt(true);
    }

    private void cancelForInterrupt(boolean countIfActive) {
        if (countIfActive && activeSkill != null && activeSkill.isNavigation()) {
            interruptCount++;
        }
        activeSkill = null;
        lastEmittedStep = null;
        lastEmittedAdjCell = null;
        activeLootTarget = null;
        activeExploreTarget = null;
        unstickBurstRemaining = 0;
        activeSkillSteps = 0;
        lastLearnedLegalBits = 0;
    }

    private boolean shouldContinueLearnedSkill(NavContext ctx, NavSkill active, int navLegalBits) {
        if (active == null || !active.isNavigation() || active == NavSkill.SAFE_REST) {
            return false;
        }
        if (!ctx.isLegal(active)) {
            return false;
        }
        int depth = ctx.snapshot().stat(Snapshot.DEPTH);
        if (depth == 0) {
            if (ctx.townActions() >= 100 && active != NavSkill.GOTO_DOWN_STAIRS) {
                return false;
            }
            if (active == NavSkill.GOTO_DOWN_STAIRS) {
                if (ctx.blockTownDive()) {
                    return false;
                }
                if (ctx.townActions() < 80
                        && needsTownRecallStock(ctx.snapshot(), ctx.pack())
                        && !ctx.isStoreVisited(StoreScreen.STORE_ALCHEMY)
                        && !ctx.isStoreBlocked(StoreScreen.STORE_ALCHEMY)
                        && (ctx.isLegal(NavSkill.TOWN_SHOP_4)
                                || (!ctx.isStoreKnown(StoreScreen.STORE_ALCHEMY) && ctx.isLegal(NavSkill.EXPLORE)))) {
                    return false;
                }
            }
            if (active.isTownShop()) {
                int st = active.townStoreType();
                if (ctx.isStoreVisited(st) || ctx.isStoreBlocked(st)) {
                    return false;
                }
                return activeSkillSteps < LEARNED_SHOP_MAX_STEPS;
            }
        }
        if (active == NavSkill.EXPLORE) {
            if (depth > 0 && (RuleNavPlanner.isOutOfFood(ctx.snapshot(), ctx.pack())
                    || RuleNavPlanner.isOutOfLight(ctx.pack()))) {
                return false;
            }
            boolean gainedNewOption = (navLegalBits & ~lastLearnedLegalBits) != 0;
            return !gainedNewOption && activeSkillSteps < LEARNED_EXPLORE_REPLAN_STEPS;
        }
        if (active == NavSkill.SEARCH_DEAD_END) {
            if (ctx.isLegal(NavSkill.EXPLORE) || ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) {
                return false;
            }
            return activeSkillSteps < LEARNED_SEARCH_REPLAN_STEPS;
        }
        if (active == NavSkill.FETCH_LOOT) {
            return activeSkillSteps < LEARNED_LOOT_MAX_STEPS;
        }
        if (active == NavSkill.GOTO_DOWN_STAIRS && depth > 0) {
            int chp = ctx.snapshot().stat(Snapshot.CHP);
            int mhp = ctx.snapshot().stat(Snapshot.MHP);
            boolean lowHpCanRest = ctx.isLegal(NavSkill.SAFE_REST) && mhp > 0 && chp * 100 < mhp * 65;
            boolean breederDownEscape = LearnedNavPlanner.isBreederOutbreak(ctx.snapshot(), ctx.summary())
                    && !ctx.isLegal(NavSkill.GOTO_UP_STAIRS);
            boolean underLeveled = !breederDownEscape
                    && DiveReadiness.isUnderLeveledForDescent(ctx.snapshot(), ctx.actions())
                    && (ctx.isLegal(NavSkill.EXPLORE)
                            || ctx.isLegal(NavSkill.FETCH_LOOT)
                            || ctx.isLegal(NavSkill.GOTO_UP_STAIRS));
            if (lowHpCanRest
                    || underLeveled
                    || RuleNavPlanner.isOutOfFood(ctx.snapshot(), ctx.pack())
                    || RuleNavPlanner.isOutOfLight(ctx.pack())) {
                return false;
            }
        }
        return activeSkillSteps < LEARNED_GOAL_MAX_STEPS;
    }

    private static int navLegalMaskBits(boolean[] legal) {
        int bits = 0;
        for (int i = 1; i < NavSkill.NUM_SKILLS && i < legal.length; i++) {
            if (legal[i]) bits |= (1 << i);
        }
        return bits;
    }

    private void recordFrameState(int depth, int chartEpoch, int turn, int chp, GridPos playerPos) {
        hasPrevState = true;
        prevDepth = depth;
        prevChartEpoch = chartEpoch;
        prevTurn = turn;
        prevChp = chp;
        prevPlayerPos = playerPos;
    }

    // =========================================================================
    // Bidirectional Word of Recall & Starvation-Tick Helpers (Phase 3.3)
    // =========================================================================

    /**
     * Finds a 1-tile move off a Town shop/Home door onto an adjacent traversable non-shop tile.
     * In Angband ({@code do_cmd_hold}), pressing {@code '5'} while standing on {@code square_isshop}
     * re-enters the store with 0 elapsed game time instead of advancing a turn.
     */
    static int[] findSafeStepOffShop(FloorMemory floor, GridPos playerPos) {
        if (floor == null || playerPos == null) return null;
        int px = playerPos.x();
        int py = playerPos.y();
        int bestDir = -1;
        int bestScore = Integer.MIN_VALUE;
        for (int d = 1; d <= 9; d++) {
            if (d == 5) continue;
            int nx = px + FloorMemory.DIR_DX[d];
            int ny = py + FloorMemory.DIR_DY[d];
            if (floor.isBlocked(nx, ny) || floor.visibleMonsterAt(nx, ny)) {
                continue;
            }
            byte t = floor.terrainAt(nx, ny);
            if (!FloorTile.isTraversable(t)) {
                continue;
            }
            int score = (t == FloorTile.FLOOR) ? 10 : (t == FloorTile.DOOR_OPEN ? 5 : 1);
            if (d == 2 || d == 4 || d == 6 || d == 8) {
                score++;
            }
            if (score > bestScore) {
                bestScore = score;
                bestDir = d;
            }
        }
        return bestDir > 0 ? new int[] {'0' + bestDir} : null;
    }

    /**
     * True in Town when {@code maxDepth >= 2}, the character lacks a round-trip Recall pair
     * (no Recall spell, no Rod of Recall, fewer than 2 Recall scrolls), and has enough gold to
     * buy at least one Scroll of Word of Recall at the Alchemy Shop.
     */
    public static boolean needsTownRecallStock(Snapshot sc, PackInfo pack) {
        if (sc == null || pack == null) return false;
        return sc.stat(Snapshot.MAX_DEPTH) >= MIN_RECALL_DEPTH
                && pack.recallItems() < 2
                && !pack.hasRecallSpell()
                && !pack.hasRodRecall()
                && sc.stat(Snapshot.AU) >= 125;
    }

    /**
     * Returns the exact Angband keypress sequence to activate Word of Recall right now
     * (preferring reusable {@code Word of Recall} spell, then ready {@code Rod of Recall},
     * then {@code Scroll of Word of Recall}), or {@code null} if Recall cannot be activated.
     */
    public static int[] findRecallKeys(Snapshot sc, PackInfo pack) {
        if (sc == null || pack == null) return null;
        if (!pack.canActivateRecallNow()) return null;

        if (pack.canCastRecallSpellNow()) {
            SpellPanel.Spell sp = SpellPanel.spells(sc).substitute("Word of Recall");
            if (sp != null) {
                return sp.castKeys();
            }
        }

        InvenCatalog ic = InvenCatalog.get();
        List<InvenCatalog.PackSlot> slots = ic.parsePackSlots(sc);

        if (pack.hasReadyRodRecall()) {
            for (InvenCatalog.PackSlot slot : slots) {
                if (slot.item().itemId == ic.idRodRecall
                        && slot.item().stackCount > slot.item().chargingCount) {
                    return new int[] {'z', slot.letter()};
                }
            }
        }

        if (pack.scrollRecallItems() > 0) {
            for (InvenCatalog.PackSlot slot : slots) {
                if (slot.item().itemId == ic.idScrollRecall && !slot.item().unknown) {
                    return new int[] {'r', slot.letter()};
                }
            }
        }
        return null;
    }

    /**
     * True when the character is actively starving ({@code food < 100} or Row 23 shows
     * {@code "Starving"}) with no food in pack and no castable Remove Hunger spell.
     */
    public static boolean isStarvingWithoutFood(Snapshot sc, PackInfo pack) {
        if (sc == null || pack == null) return false;
        int food = sc.stat(Snapshot.FOOD);
        boolean starving = (food >= 0 && food < 100)
                || sc.row(Snapshot.ROWS - 1).contains("Starving");
        return starving && pack.foodItems() == 0 && !pack.canCastFoodSpellNow();
    }

    /**
     * True when a small CHP drop is purely starvation HP drain ({@code food < 100}, 0 food and
     * no castable Remove Hunger spell, no visible threats, no unseen-threat combat message, not
     * poisoned/cut, and drop within Angband's {@code (100 - food)/10} starvation tick range).
     */
    public static boolean isPureStarvationDrain(
            Snapshot sc,
            PackInfo pack,
            int prevChp,
            int chp,
            boolean unseenMsg,
            boolean visibleThreat) {
        if (sc == null || pack == null || unseenMsg || visibleThreat) return false;
        int drop = prevChp - chp;
        if (drop <= 0) return false;
        if (!isStarvingWithoutFood(sc, pack)) return false;
        if (pack.poisoned() || pack.cut()) return false;
        int food = Math.max(0, Math.min(100, sc.stat(Snapshot.FOOD)));
        int maxDrain = Math.max(6, (100 - food) / 10 + 1);
        return drop <= maxDrain;
    }

    /**
     * Decides whether to activate Word of Recall from the dungeon ({@code depth >= 2}) to Town.
     *
     * <p>Triggers on:
     * <ol>
     *   <li>Emergencies anytime on the floor (out of food/light, full sellable pack, depleted heals,
     *       or 2+ low essential stock categories with gold/loot to restock).</li>
     *   <li>Finished floors ({@code frontierTiles == 0 && reachableLoot == 0}) when essential stocks
     *       are low, when we should not descend and have money or unknown/valuable loot to sell, or
     *       when carrying meaningful unknown/valuable loot or newly earned gold.</li>
     *   <li>Planner-chosen {@code GOTO_UP_STAIRS} on a meaningfully explored floor as a viable
     *       alternative to climbing {@code <} when essential stocks are low or carrying loot/gold,
     *       while preserving {@code <} for poor / well-stocked XP-reset ascents.</li>
     * </ol>
     */
    private boolean shouldRecallFromDungeon(NavContext ctx, NavSkill chosen) {
        Snapshot sc = ctx.snapshot();
        PackInfo pack = ctx.pack();
        FloorSummary sum = ctx.summary();
        int depth = sc.stat(Snapshot.DEPTH);
        if (depth < MIN_RECALL_DEPTH || !pack.canActivateRecallNow()) {
            return false;
        }

        int au = sc.stat(Snapshot.AU);
        boolean freeRecall = pack.hasFreeRecall();
        int lowStocks = pack.lowEssentialStockCount();
        boolean hasUnknownLoot = pack.unknownSellableItems() > 0;
        boolean hasValuableLoot = pack.sellableLootValue() >= 300;
        boolean hasLootToSell = hasUnknownLoot || hasValuableLoot;
        int estTripGold = au + pack.sellableLootValue() / 3;

        boolean hasEnoughMoneyForTown = freeRecall
                ? (au >= 150 || estTripGold >= 200)
                : (au >= 300
                        || (pack.recallItems() >= 2 && au >= 180)
                        || estTripGold >= 350);

        // 1. Urgent / emergency Recall (anytime on floor, depth >= 2)
        if (RuleNavPlanner.isOutOfFood(sc, pack) || RuleNavPlanner.isOutOfLight(pack)) {
            return true;
        }
        if (pack.usedPackSlots() >= 22
                && (pack.sellableLootValue() > 0 || pack.unknownSellableItems() > 0 || pack.hasSellableGeneralClutter())) {
            return true;
        }
        if (depth >= 3 && pack.healItems() == 0 && !pack.hasHealSpell()
                && (au >= 100 || hasLootToSell)) {
            return true;
        }
        if (lowStocks >= 2 && (au >= 150 || hasLootToSell || freeRecall)) {
            return true;
        }
        // Breeder outbreak with neither stair known/reachable (e.g. right after
        // recalling into a deep breeder floor): Recall is the only escape valve,
        // even on a fresh floor with no meaningful progress yet.
        if (LearnedNavPlanner.isBreederOutbreak(sc, sum)
                && !ctx.isLegal(NavSkill.GOTO_UP_STAIRS)
                && !ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) {
            return true;
        }

        // Proactive Town trips apply in RULE_HYBRID and LEARNED (not UNSTICK).
        if (mode == NavMode.UNSTICK || chosen == NavSkill.SAFE_REST) {
            return false;
        }

        boolean floorFinished = sum.frontierTiles() == 0 && sum.reachableLoot() == 0;
        boolean meaningfulProgress = floorFinished
                || sum.exploredTiles() >= LearnedNavPlanner.MIN_FLOOR_TILES_BEFORE_UP
                || sum.turnsOnFloor() >= LearnedNavPlanner.MIN_FLOOR_TURNS_BEFORE_UP;
        if (!meaningfulProgress) {
            return false;
        }

        boolean underLeveled = DiveReadiness.isUnderLeveledForDescent(sc, ctx.actions());
        boolean earnedNewGold = au >= auOnTownExit + 250;

        // 2. Finished floor (all frontiers & reachable loot cleared)
        if (floorFinished) {
            if (lowStocks >= 1 && (hasEnoughMoneyForTown || au >= 150 || hasLootToSell)) {
                return true;
            }
            boolean shouldNotGoDown = underLeveled
                    || !ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)
                    || chosen == NavSkill.GOTO_UP_STAIRS
                    || DiveReadiness.assess(ctx, null, depth + 1, false).compositeMargin() < -0.25f;
            if (shouldNotGoDown && (hasLootToSell || (hasEnoughMoneyForTown && (earnedNewGold || au >= 450)))) {
                return true;
            }
            boolean strongLoot = pack.unknownSellableItems() >= 2
                    || pack.sellableLootValue() >= 450
                    || (pack.usedPackSlots() >= 16 && hasLootToSell);
            if (strongLoot && (hasEnoughMoneyForTown || freeRecall || estTripGold >= 300)) {
                return true;
            }
            if (earnedNewGold && au >= 500) {
                return true;
            }
        }

        // 3. Planner chose GOTO_UP_STAIRS on a meaningfully explored floor: viable alternative to '<'
        // when essential stocks are low or carrying loot/gold, while keeping '<' for XP-reset ascents.
        if (chosen == NavSkill.GOTO_UP_STAIRS) {
            if (lowStocks >= 1 && (au >= 150 || hasLootToSell || freeRecall)) {
                return true;
            }
            if (depth >= 3 && hasLootToSell && (hasEnoughMoneyForTown || freeRecall)) {
                return true;
            }
            if (depth >= 3 && earnedNewGold && au >= 450) {
                return true;
            }
        }

        return false;
    }

    /**
     * Decides whether to activate Word of Recall from Town ({@code depth == 0}) straight back to
     * {@code maxDepth >= 2} once shopping finishes, requiring a round-trip Recall capability and
     * verifying the character is reasonably leveled for {@code maxDepth}.
     */
    private boolean shouldRecallFromTown(NavContext ctx, NavSkill chosen) {
        if (chosen != NavSkill.GOTO_DOWN_STAIRS) return false;
        Snapshot sc = ctx.snapshot();
        if (sc.stat(Snapshot.DEPTH) != 0) return false;
        if (ctx.blockTownDive()) return false;
        PackInfo pack = ctx.pack();
        if (!pack.canActivateRecallNow()) return false;

        int maxDepth = sc.stat(Snapshot.MAX_DEPTH);
        if (maxDepth < MIN_RECALL_DEPTH) return false;

        // Require round-trip Recall capability so we never strand the character deep with 0 recalls.
        boolean hasRoundTrip = pack.canCastRecallSpellNow()
                || pack.hasReadyRodRecall()
                || pack.scrollRecallItems() >= 2
                || (pack.scrollRecallItems() >= 1 && (pack.hasRodRecall() || pack.hasRecallSpell()));
        if (!hasRoundTrip) return false;

        // Guard against recalling straight back into a Deep-Descent level far above character level.
        int clvl = Math.max(1, sc.stat(Snapshot.LEV));
        int minForMax = DiveReadiness.minDescentLevel(maxDepth, sc.stat(Snapshot.CLASS));
        return clvl >= minForMax - 1;
    }

    // =========================================================================
    // Interrupt Predicates (package-private / public static for unit testing)
    // =========================================================================

    public static boolean hasUnseenThreatMessage(Snapshot sc) {
        String r0 = sc.row(0).toLowerCase(Locale.ROOT);
        if (r0.isBlank()) return false;
        for (String pat : UNSEEN_THREAT_MESSAGES) {
            if (r0.contains(pat)) return true;
        }
        return false;
    }

    public static boolean needsAcuteSelfCareHandoff(Snapshot sc, PackInfo pack) {
        // 1. Hunger: yield ONLY if carrying food or able to cast Remove Hunger right now.
        if (pack.hungryOrWorse() && (pack.foodItems() > 0 || pack.canCastFoodSpellNow())) {
            return true;
        }
        // 2. Curable status effects
        if (pack.blind() && pack.hasCureBlindItem()) return true;
        if (pack.confused() && pack.hasCureConfItem()) return true;
        if (pack.poisoned() && (pack.hasCurePoisonItem() || pack.canCastCurePoisonNow())) return true;
        if (pack.afraid() && pack.hasCureFearItem()) return true;
        if (pack.halluc() && pack.hasCureHallucItem()) return true;
        if (pack.cut() && pack.hasCureCutItem()) return true;

        // 3. Low HP (< 55%) with heal potion or castable heal spell
        int mhp = sc.stat(Snapshot.MHP);
        int chp = sc.stat(Snapshot.CHP);
        if (mhp > 0 && chp * 100 < mhp * 55 && (pack.hasHealItem() || pack.canCastHealSpellNow())) {
            return true;
        }

        // 4. Zero-fuel equipped light with matching fuel in pack
        if (!pack.isNecromancer() && !pack.permLight() && pack.equippedLightTurns() <= 0
                && pack.hasMatchingFuelInPack()) {
            return true;
        }
        return false;
    }

    public static boolean isRestEligible(Snapshot sc, PackInfo pack) {
        int food = sc.stat(Snapshot.FOOD);
        if ((food > 0 && food < 2500) || pack.hungryOrWorse()) return false;
        if (pack.poisoned() || pack.cut()) return false;
        int chp = sc.stat(Snapshot.CHP);
        int mhp = sc.stat(Snapshot.MHP);
        int csp = sc.stat(Snapshot.CSP);
        int msp = sc.stat(Snapshot.MSP);
        boolean needHp = mhp > 0 && chp < mhp;
        boolean needMp = msp > 0 && csp < msp;
        return needHp || needMp;
    }

    /**
     * Checks whether any aggressive town enemy is adjacent (Chebyshev distance {@code <= 1}) to
     * {@code @}. Uses exact {@code MONLIST} offsets when available (single-monster rows) and falls
     * back to checking adjacent map glyphs for multi-monster stacks or synthetic snapshots.
     */
    public static boolean hasAdjacentAggressiveTownEnemy(Snapshot sc, FloorMemory floor, GridPos playerPos) {
        if (playerPos == null) return false;
        int px = playerPos.x();
        int py = playerPos.y();
        int pvx = px - floor.panelX();
        int pvy = py - floor.panelY();

        for (int y = 0; y < Snapshot.ROWS; y++) {
            String row = sc.panelRow(Snapshot.MONLIST, y);
            if (row.isBlank()) {
                if (y > 1) break;
                continue;
            }
            String trimmed = row.strip();
            if (trimmed.startsWith("You can see") || trimmed.startsWith("You can sense")) {
                continue;
            }
            String low = trimmed.toLowerCase(Locale.ROOT);
            if (!matchesAggressiveTownEnemy(low)) {
                continue;
            }

            // Case A: Single-monster MONLIST entry with exact "dy N/S dx E/W" coordinates
            Matcher m = MONLIST_LOC.matcher(trimmed);
            if (m.find()) {
                int dy = Integer.parseInt(m.group(1));
                int dx = Integer.parseInt(m.group(2));
                if (Math.max(dy, dx) <= 1) {
                    return true;
                }
                continue;
            }

            // Case B: Multi-monster stack (no location suffix) or synthetic entry: check 8 adjacent cells.
            char expectedGlyph = 0;
            if (trimmed.length() >= 3 && Character.isLetter(trimmed.charAt(0)) && trimmed.charAt(1) == ' ') {
                expectedGlyph = trimmed.charAt(0);
            }
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    int gx = px + dx;
                    int gy = py + dy;
                    if (expectedGlyph != 0) {
                        int vx = pvx + dx;
                        int vy = pvy + dy;
                        if (vx >= 0 && vx < FloorMemory.VIEW_WID && vy >= 0 && vy < FloorMemory.VIEW_HGT) {
                            char mapCh = sc.charAt(FloorMemory.COL_MAP + vx, FloorMemory.ROW_MAP + vy);
                            if (mapCh == expectedGlyph) return true;
                        }
                    } else if (floor.visibleMonsterAt(gx, gy)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static boolean matchesAggressiveTownEnemy(String lowerRow) {
        for (String name : AGGRESSIVE_TOWN_ENEMIES) {
            if (lowerRow.contains(name)) return true;
        }
        return false;
    }
}
