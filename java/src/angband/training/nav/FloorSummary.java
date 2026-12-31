package angband.training.nav;

/**
 * Compact floor-level summary computed from {@link FloorMemory} and its cached BFS distance
 * field, ready for Phase 2 rule-gated navigation ({@code BcPlay}) and Phase 3 {@code SkillPolicy}.
 */
public record FloorSummary(
        int depth,
        int exploredTiles,
        int frontierTiles,
        int distNearestFrontier,
        int knownUpStairs,
        int distUpStairs,
        int knownDownStairs,
        int distDownStairs,
        int reachableLoot,
        int distNearestLoot,
        int visibleMonsters,
        int currentTileVisits,
        int turnsOnFloor,
        int knownShopsMask,
        int chartEpoch,
        boolean exactCoords,
        int maxBreedersOnFloor) {
}
