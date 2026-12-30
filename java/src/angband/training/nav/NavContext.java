package angband.training.nav;

import angband.training.Snapshot;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.store.TownMemory;

/**
 * Immutable per-decision context passed to {@link NavPlanner#choose(NavContext)}.
 * Designed so both Phase 2 rule planners ({@link RuleNavPlanner}) and Phase 3 learned
 * {@code SkillPolicy} planners consume the exact same contract.
 */
public record NavContext(
        Snapshot snapshot,
        FloorMemory floor,
        FloorSummary summary,
        TownMemory townMemory,
        CharContext charContext,
        PackInfo pack,
        boolean[] legalMask,
        int actions,
        int townActions,
        int frozen,
        boolean oscillating,
        boolean autoInvenEnabled,
        boolean blockTownDive,
        int visitedStoresThisTripMask,
        int blockedStoresMask,
        int searchesThisFloor,
        boolean restEligible,
        boolean restOnCooldown,
        int nearestLootDist,
        float gearKitSurplus) {

    /** Backward-compatible constructor when neural {@code GearEvaluator} kit surplus is unavailable. */
    public NavContext(
            Snapshot snapshot,
            FloorMemory floor,
            FloorSummary summary,
            TownMemory townMemory,
            CharContext charContext,
            PackInfo pack,
            boolean[] legalMask,
            int actions,
            int townActions,
            int frozen,
            boolean oscillating,
            boolean autoInvenEnabled,
            boolean blockTownDive,
            int visitedStoresThisTripMask,
            int blockedStoresMask,
            int searchesThisFloor,
            boolean restEligible,
            boolean restOnCooldown,
            int nearestLootDist) {
        this(snapshot, floor, summary, townMemory, charContext, pack, legalMask,
                actions, townActions, frozen, oscillating, autoInvenEnabled, blockTownDive,
                visitedStoresThisTripMask, blockedStoresMask, searchesThisFloor,
                restEligible, restOnCooldown, nearestLootDist, Float.NaN);
    }

    public boolean isLegal(NavSkill skill) {
        return skill != null && legalMask != null && skill.ordinal() < legalMask.length && legalMask[skill.ordinal()];
    }

    public boolean isStoreVisited(int storeType) {
        return storeType >= 0 && ((visitedStoresThisTripMask >>> storeType) & 1) != 0;
    }

    public boolean isStoreBlocked(int storeType) {
        return storeType >= 0 && ((blockedStoresMask >>> storeType) & 1) != 0;
    }

    public boolean isStoreKnown(int storeType) {
        return storeType >= 0 && ((summary.knownShopsMask() >>> storeType) & 1) != 0;
    }
}
