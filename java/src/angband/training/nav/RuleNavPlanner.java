package angband.training.nav;

import angband.training.Snapshot;
import angband.training.items.ItemCatalog;
import angband.training.skill.DiveReadiness;
import angband.training.store.StoreScreen;

/**
 * Phase 2 transparent rule-based {@link NavPlanner} supporting {@link NavMode#UNSTICK} and
 * {@link NavMode#RULE_HYBRID}.
 *
 * <p>All safety/combat interrupts are enforced unconditionally upstream by {@link NavExecutor}
 * before {@link #choose(NavContext)} is ever invoked.
 */
public final class RuleNavPlanner implements NavPlanner {

    private static final int TOWN_CAP_ACTIONS = 100;
    private static final int TOWN_EXPLORE_CAP_ACTIONS = 40;
    private static final int MAX_FETCH_LOOT_DIST = 16;
    /** 700 normal-speed player turns = 7,000 Angband game-turn units (10 units per turn). */
    public static final int FLOOR_TURN_BUDGET = 7000;

    private final NavMode mode;

    public RuleNavPlanner(NavMode mode) {
        if (mode == null) {
            throw new IllegalArgumentException("mode must not be null");
        }
        this.mode = mode;
    }

    public NavMode mode() {
        return mode;
    }

    @Override
    public NavSkill choose(NavContext ctx) {
        return switch (mode) {
            case OFF, LEARNED -> NavSkill.TACTICAL;
            case UNSTICK -> chooseUnstick(ctx);
            case RULE_HYBRID -> chooseRuleHybrid(ctx);
        };
    }

    // =========================================================================
    // UNSTICK mode: bounded recovery trigger when BcPolicyV2 stalls/oscillates
    // =========================================================================

    private NavSkill chooseUnstick(NavContext ctx) {
        Snapshot sc = ctx.snapshot();
        int depth = sc.stat(Snapshot.DEPTH);
        PackInfo pack = ctx.pack();

        if (depth == 0) {
            int au = sc.stat(Snapshot.AU);
            if (pack.needsTownSupplies() && au >= 6 && ctx.townActions() >= 12) {
                if (ctx.isLegal(NavSkill.TOWN_SHOP_0)) return NavSkill.TOWN_SHOP_0;
                if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
                return NavSkill.TACTICAL;
            }
            if (!pack.needsTownSupplies() && ctx.townActions() >= 35) {
                if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
                if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
                return NavSkill.TACTICAL;
            }
            return NavSkill.TACTICAL;
        }

        // Dungeon (depth > 0): only trigger on oscillation, repeated visits, or frozen streak.
        boolean stuckOrOscillating = ctx.oscillating()
                || ctx.summary().currentTileVisits() >= 5
                || ctx.frozen() >= 6;
        if (!stuckOrOscillating) {
            return NavSkill.TACTICAL;
        }

        if ((isOutOfFood(sc, pack) || isOutOfLight(pack)) && ctx.isLegal(NavSkill.GOTO_UP_STAIRS)) {
            return NavSkill.GOTO_UP_STAIRS;
        }
        if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
        if (DiveReadiness.isUnderLeveledForDescent(sc, ctx.actions())
                && ctx.isLegal(NavSkill.GOTO_UP_STAIRS)) {
            return NavSkill.GOTO_UP_STAIRS;
        }
        if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
        if (ctx.isLegal(NavSkill.SEARCH_DEAD_END)) return NavSkill.SEARCH_DEAD_END;
        return NavSkill.TACTICAL;
    }

    // =========================================================================
    // RULE_HYBRID mode: full out-of-combat Town + Dungeon navigation planner
    // =========================================================================

    private NavSkill chooseRuleHybrid(NavContext ctx) {
        int depth = ctx.snapshot().stat(Snapshot.DEPTH);
        return depth == 0 ? chooseTownHybrid(ctx) : chooseDungeonHybrid(ctx);
    }

    private NavSkill chooseTownHybrid(NavContext ctx) {
        Snapshot sc = ctx.snapshot();
        PackInfo pack = ctx.pack();
        int au = sc.stat(Snapshot.AU);

        // Hard cap on town wandering: dive immediately once townActions >= 100.
        if (ctx.townActions() >= TOWN_CAP_ACTIONS) {
            if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
            if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
            return NavSkill.TACTICAL;
        }

        // 1. General Store (0): mandatory food/fuel resupply or general clutter selling.
        boolean needGeneralBuy = (pack.needsTownSupplies()
                || (!pack.hasFoodSpell() && pack.foodItems() < 3)
                || (!pack.permLight() && pack.totalLightTurns() < 3000))
                && au >= 5;
        if (needGeneralBuy || pack.hasSellableGeneralClutter()) {
            NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_GENERAL, true);
            if (pick != null) return pick;
        }

        // 2. Sell/resupply circuit when carrying gold or loot.
        // Prioritize Alchemy (escapes/heals) before Armor/Weapon so fragile L1 characters secure survival gear first.
        if (au >= 25 || pack.usedPackSlots() >= 12) {
            int clvl = sc.stat(Snapshot.LEV);
            boolean hasClassBooks = ItemCatalog.get().classBook(sc.stat(Snapshot.CLASS), 0) >= 0;

            boolean needRecallBuy = NavExecutor.needsTownRecallStock(sc, pack);
            if (needRecallBuy || au >= 25 || pack.hasSellableForStore(StoreScreen.STORE_ALCHEMY)) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_ALCHEMY, needRecallBuy);
                if (pick != null) return pick;
            }
            if (au >= 25 || pack.hasSellableForStore(StoreScreen.STORE_ARMOR)) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_ARMOR, false);
                if (pick != null) return pick;
            }
            if (au >= 25 || pack.hasSellableForStore(StoreScreen.STORE_WEAPON)) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_WEAPON, false);
                if (pick != null) return pick;
            }
            if ((hasClassBooks && (au >= 100 || clvl >= 4)) || pack.hasSellableForStore(StoreScreen.STORE_BOOK)) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_BOOK, false);
                if (pick != null) return pick;
            }
            if (au >= 100 || pack.hasSellableForStore(StoreScreen.STORE_MAGIC)) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_MAGIC, false);
                if (pick != null) return pick;
            }
            if (au >= 200 || (pack.usedPackSlots() >= 12 && pack.hasSellableForStore(StoreScreen.STORE_BLACK))) {
                NavSkill pick = tryTownStore(ctx, StoreScreen.STORE_BLACK, false);
                if (pick != null) return pick;
            }
        }

        // 3. All needed/affordable stores visited (or poor with nothing to sell): dive!
        if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
        if (!ctx.blockTownDive() && ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
        return NavSkill.TACTICAL;
    }

    private NavSkill tryTownStore(NavContext ctx, int storeType, boolean exploreIfUnseen) {
        if (ctx.isStoreVisited(storeType) || ctx.isStoreBlocked(storeType)) {
            return null;
        }
        NavSkill shopSkill = NavSkill.townShop(storeType);
        if (ctx.isLegal(shopSkill)) {
            return shopSkill;
        }
        if (!ctx.isStoreKnown(storeType) && (exploreIfUnseen || ctx.townActions() < TOWN_EXPLORE_CAP_ACTIONS)
                && ctx.isLegal(NavSkill.EXPLORE)) {
            return NavSkill.EXPLORE;
        }
        return null;
    }

    private NavSkill chooseDungeonHybrid(NavContext ctx) {
        Snapshot sc = ctx.snapshot();
        FloorSummary sum = ctx.summary();
        PackInfo pack = ctx.pack();
        int depth = sc.stat(Snapshot.DEPTH);
        int clvl = sc.stat(Snapshot.LEV);
        int chp = sc.stat(Snapshot.CHP);
        int mhp = sc.stat(Snapshot.MHP);
        int csp = sc.stat(Snapshot.CSP);
        int msp = sc.stat(Snapshot.MSP);
        int au = sc.stat(Snapshot.AU);

        // 1. Urgent Retreat (GOTO_UP_STAIRS)
        boolean packFullEarly = pack.usedPackSlots() >= 22 && depth <= 3 && (au >= 50 || pack.hasAnySellable());
        if (ctx.isLegal(NavSkill.GOTO_UP_STAIRS)
                && (isOutOfFood(sc, pack) || isOutOfLight(pack) || packFullEarly)) {
            return NavSkill.GOTO_UP_STAIRS;
        }

        // 2. Safe Recovery (SAFE_REST)
        boolean lowHp = mhp > 0 && chp * 100 < mhp * 75;
        boolean lowMp = msp > 0 && csp * 100 < msp * 60;
        if (ctx.isLegal(NavSkill.SAFE_REST)
                && pack.totalLightTurns() >= 500
                && (lowHp || lowMp)) {
            return NavSkill.SAFE_REST;
        }

        // 3. Nearby Loot (FETCH_LOOT)
        if (ctx.isLegal(NavSkill.FETCH_LOOT)
                && ctx.nearestLootDist() >= 0
                && ctx.nearestLootDist() <= MAX_FETCH_LOOT_DIST
                && (pack.freePackSlots() >= 2 || ctx.autoInvenEnabled())) {
            return NavSkill.FETCH_LOOT;
        }

        // 4. Exploration & Progression
        boolean healthySupplies = (pack.foodItems() > 0 || pack.hasFoodSpell())
                && (pack.permLight() || pack.totalLightTurns() >= 1000);
        boolean underLeveled = DiveReadiness.isUnderLeveledForDescent(sc, ctx.actions());
        boolean readyToDescend = !underLeveled
                && (sum.turnsOnFloor() >= FLOOR_TURN_BUDGET
                        || (sum.exploredTiles() >= 900 && clvl >= depth + 2));
        if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS) && readyToDescend && healthySupplies) {
            return NavSkill.GOTO_DOWN_STAIRS;
        }
        if (ctx.isLegal(NavSkill.EXPLORE)) return NavSkill.EXPLORE;
        if (underLeveled) {
            if (ctx.isLegal(NavSkill.GOTO_UP_STAIRS)) return NavSkill.GOTO_UP_STAIRS;
            if (ctx.isLegal(NavSkill.SEARCH_DEAD_END)) return NavSkill.SEARCH_DEAD_END;
        }
        if (ctx.isLegal(NavSkill.GOTO_DOWN_STAIRS)) return NavSkill.GOTO_DOWN_STAIRS;
        if (ctx.isLegal(NavSkill.SEARCH_DEAD_END)) return NavSkill.SEARCH_DEAD_END;
        if (ctx.isLegal(NavSkill.GOTO_UP_STAIRS)) return NavSkill.GOTO_UP_STAIRS;
        return NavSkill.TACTICAL;
    }

    public static boolean isOutOfFood(Snapshot sc, PackInfo pack) {
        if (pack.foodItems() > 0 || pack.hasFoodSpell()) return false;
        int food = sc.stat(Snapshot.FOOD);
        return food < 5000;
    }

    public static boolean isOutOfLight(PackInfo pack) {
        return !pack.isNecromancer() && !pack.permLight() && pack.totalLightTurns() < 400;
    }
}
