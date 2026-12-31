package angband.training.nav;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BreederCatalog;
import angband.training.items.ItemActions;
import angband.training.store.StoreScreen;

import java.util.Arrays;
import java.util.function.IntPredicate;
import java.util.function.Predicate;

/**
 * Persistent per-floor map memory ({@code 198 × 66} max Angband cave) and single-/multi-source
 * shortest-path router.
 *
 * <h2>Dual Coordinate Alignment</h2>
 * <ul>
 *   <li><b>Exact mode</b> ({@link PanelOffset#valid()} / {@link TraceReader.Record#hasPanelOffset()}):
 *       viewport cell {@code (vx, vy)} maps directly to canonical Angband cave coordinate
 *       {@code (offsetX + vx, offsetY + vy)} inside {@code [0..197] × [0..65]}. Exact even across
 *       long-range blind Teleportation.</li>
 *   <li><b>Stitcher fallback mode</b> (legacy {@code BTRC v3} traces with {@code reserved == 0}):
 *       uses a centered {@code 396 × 132} virtual canvas with initial dungeon panel anchored at
 *       {@code (132, 44)} (Town at {@code (0, 0)}), so negative and positive scrolls across a full
 *       {@code 198 × 66} dungeon never clip out of bounds. Recovers panel shifts via static-terrain
 *       overlap registration with {@code @}-continuity tie-breaking, and performs a clean
 *       disconnected chart reset ({@link #chartEpoch()}) on blind teleports into unmapped areas.</li>
 * </ul>
 */
public final class FloorMemory {

    /** Angband 4.2.6 maximum dungeon dimensions ({@code lib/gamedata/constants.txt}). */
    public static final int DUNGEON_WID = 198;
    public static final int DUNGEON_HGT = 66;

    /** Standard 80×24 left-sidebar map viewport ({@code ui-term.h}: COL_MAP=13, ROW_MAP=1, SCREEN_WID=66, SCREEN_HGT=22). */
    public static final int COL_MAP = 13;
    public static final int ROW_MAP = 1;
    public static final int VIEW_WID = 66;
    public static final int VIEW_HGT = 22;

    /** Virtual backing canvas: 2× max dungeon size so stitcher scrolls in any direction never clip. */
    public static final int CANVAS_WID = DUNGEON_WID * 2; // 396
    public static final int CANVAS_HGT = DUNGEON_HGT * 2; // 132
    public static final int CANVAS_SIZE = CANVAS_WID * CANVAS_HGT; // 52,272

    /** Initial dungeon panel anchor in stitcher mode (allows -132..+197 in X and -44..+65 in Y). */
    public static final int STITCH_ANCHOR_X = DUNGEON_WID - VIEW_WID; // 132
    public static final int STITCH_ANCHOR_Y = DUNGEON_HGT - VIEW_HGT; // 44

    /** Angband numpad direction deltas indexed by digit 1..9 (0 unused). */
    public static final int[] DIR_DX = {0, -1, 0, 1, -1, 0, 1, -1, 0, 1};
    public static final int[] DIR_DY = {0,  1, 1, 1,  0, 0, 0, -1,-1,-1};

    /** Neighbor iteration order: cardinals first, then diagonals, for clean tie-breaking. */
    private static final int[] EXPAND_DIRS = {8, 2, 4, 6, 7, 9, 1, 3};

    // Static-view feature classes for fast stitcher registration
    private static final byte SV_BLANK = 0;
    private static final byte SV_DYNAMIC = 1;
    private static final byte SV_FLOOR = 2;
    private static final byte SV_WALL = 3;
    private static final byte SV_VEIN = 4;
    private static final byte SV_RUBBLE = 5;
    private static final byte SV_DOOR_CLOSED = 6;
    private static final byte SV_DOOR_OPEN = 7;
    private static final byte SV_STAIR_UP = 8;
    private static final byte SV_STAIR_DOWN = 9;
    private static final byte SV_TRAP = 10;
    private static final byte SV_GLYPH = 11;
    private static final byte SV_SHOP = 12;

    private static final int COST_NORMAL = 1;
    private static final int COST_CLOSED_DOOR = 2;
    private static final int COST_TRAP = 4;
    /** High finite BFS edge cost for a door the player deliberately closed on a breeder floor. */
    public static final int COST_QUARANTINED_DOOR = 500;

    // Per-tile floor arrays (size = CANVAS_SIZE)
    private final byte[] terrain = new byte[CANVAS_SIZE];
    private final boolean[] everSeen = new boolean[CANVAS_SIZE];
    private final int[] visitCount = new int[CANVAS_SIZE];
    private final int[] lastSeenTurn = new int[CANVAS_SIZE];
    private final int[] searchCount = new int[CANVAS_SIZE];
    private final boolean[] rememberedItem = new boolean[CANVAS_SIZE];
    private final boolean[] ignoredLoot = new boolean[CANVAS_SIZE];
    private final boolean[] exhaustedFrontier = new boolean[CANVAS_SIZE];
    private final boolean[] playerClosedDoor = new boolean[CANVAS_SIZE];
    private final boolean[] blocked = new boolean[CANVAS_SIZE];
    private final int[] monsterSeenStamp = new int[CANVAS_SIZE];
    private final int[] viewportStamp = new int[CANVAS_SIZE];
    private int totalSearchesOnFloor = 0;
    private int exploredTileCount = 0;
    private int visibleMonsterCount = 0;
    private int featureChangeEpoch = 0;
    /** Max MONLIST-detected breeders ever seen on this floor (persists across chartReset). */
    private int floorMaxBreeders = 0;

    // Reusable viewport buffer for stitcher
    private final byte[] viewStatic = new byte[VIEW_WID * VIEW_HGT];

    // Reusable BFS scratch buffers (cached per updateStamp & avoidMonsters mode)
    private final int[] bfsDist = new int[CANVAS_SIZE];
    private final boolean[] bfsCrossedQuarantine = new boolean[CANVAS_SIZE];
    private final byte[] bfsFirstDir = new byte[CANVAS_SIZE];
    private final byte[] bfsFirstAction = new byte[CANVAS_SIZE]; // 1 = MOVE, 2 = OPEN_DOOR
    private final int[] bfsStampArr = new int[CANVAS_SIZE];
    private int bfsRunStamp = 0;
    private int bfsCacheUpdateStamp = -1;
    private boolean bfsCacheAvoidMonsters = true;
    private int[] heap = new int[4096];

    // Floor lifecycle & coordinate state
    private boolean initialized = false;
    private long prevLife = -1;
    private int prevDepth = Integer.MIN_VALUE;
    private int prevTurn = Integer.MIN_VALUE;
    private int floorStartTurn = 0;
    private int currentTurn = 0;
    private int currentDepth = 0;

    private boolean exactMode = false;
    private boolean mapVisible = false;
    private boolean hasPlayerPos = false;
    private boolean hasPanel = false;
    private int panelX = 0;
    private int panelY = 0;
    private int playerX = -1;
    private int playerY = -1;
    private int prevViewX = -1;
    private int prevViewY = -1;
    private int lastDeltaPanelX = 0;
    private int lastDeltaPanelY = 0;
    private int updateStamp = 0;
    private int chartEpoch = 0;

    // Active explored bounding box (inclusive; minX > maxX when empty)
    private int minKnownX = CANVAS_WID;
    private int maxKnownX = -1;
    private int minKnownY = CANVAS_HGT;
    private int maxKnownY = -1;

    // Diagnostic counters (cumulative across resetFloor, cleared only on full reset())
    private long exactUpdates = 0;
    private long stitchedStaticFrames = 0;
    private long stitchedScrollFrames = 0;
    private long chartResets = 0;
    private long skippedOverlayFrames = 0;

    /** Resets all state including life/depth history and diagnostic counters. */
    public void reset() {
        clearFloorGrid();
        initialized = false;
        prevLife = -1;
        prevDepth = Integer.MIN_VALUE;
        prevTurn = Integer.MIN_VALUE;
        floorStartTurn = 0;
        currentTurn = 0;
        currentDepth = 0;
        exactMode = false;
        mapVisible = false;
        hasPlayerPos = false;
        hasPanel = false;
        panelX = 0;
        panelY = 0;
        playerX = -1;
        playerY = -1;
        prevViewX = -1;
        prevViewY = -1;
        lastDeltaPanelX = 0;
        lastDeltaPanelY = 0;
        chartEpoch = 0;
        floorMaxBreeders = 0;
        exactUpdates = 0;
        stitchedStaticFrames = 0;
        stitchedScrollFrames = 0;
        chartResets = 0;
        skippedOverlayFrames = 0;
        invalidateBfsCache();
    }

    /** Updates memory from a trace record (automatically uses exact C panel offset if packed). */
    public boolean update(TraceReader.Record rec) {
        PanelOffset panel = rec.hasPanelOffset()
                ? new PanelOffset(true, rec.panelOffsetX(), rec.panelOffsetY())
                : PanelOffset.INVALID;
        return update(rec.life(), rec.snapshot(), panel);
    }

    /** Updates memory in stitcher fallback mode (no explicit C panel offset). */
    public boolean update(Snapshot s) {
        return update(-1L, s, PanelOffset.INVALID);
    }

    /** Updates memory with an optional exact C {@link PanelOffset}. */
    public boolean update(Snapshot s, PanelOffset panel) {
        return update(-1L, s, panel);
    }

    /**
     * Ingests one {@link Snapshot}, resetting the floor automatically on new life, turn rollback,
     * or depth change, and skipping non-map screens / overlays without corrupting memory.
     *
     * @return true if the map was visible and floor memory was updated on this snapshot
     */
    public boolean update(long life, Snapshot s, PanelOffset panel) {
        if (s == null) {
            mapVisible = false;
            return false;
        }
        int depth = s.stat(Snapshot.DEPTH);
        int turn = s.stat(Snapshot.TURN);

        boolean lifeChanged = initialized && life >= 0 && prevLife >= 0 && life != prevLife;
        boolean turnRollback = initialized && turn < prevTurn;
        boolean depthChanged = initialized && depth != prevDepth;

        if (!initialized || lifeChanged || turnRollback || depthChanged) {
            startNewFloor(depth, turn);
            initialized = true;
        }

        if (life >= 0) prevLife = life;
        prevDepth = depth;
        int turnDelta = (prevTurn == Integer.MIN_VALUE) ? 0 : Math.max(0, turn - prevTurn);
        prevTurn = turn;
        currentTurn = turn;
        currentDepth = depth;

        // Breeder perception is legal MONLIST info and must be captured even on
        // overlay/menu screens that never reach viewport ingestion below.
        int prevMaxBreeders = floorMaxBreeders;
        floorMaxBreeders = Math.max(floorMaxBreeders, BreederCatalog.parse(s).allDetectedTotal());
        if (prevMaxBreeders < 2 && floorMaxBreeders >= 2) {
            // Quarantine status flipped: any BFS cached from the pre-breeder
            // state must not be reused by the early returns below.
            invalidateBfsCache();
        }

        if (s.isDead() || isOverlayScreen(s)) {
            mapVisible = false;
            skippedOverlayFrames++;
            return false;
        }

        int[] at = findPlayerInViewport(s);
        if (at == null) {
            mapVisible = false;
            skippedOverlayFrames++;
            return false;
        }
        int curViewX = at[0];
        int curViewY = at[1];

        boolean hasValidPanel = panel != null && panel.valid()
                && panel.offsetX() >= 0 && panel.offsetX() + VIEW_WID <= CANVAS_WID
                && panel.offsetY() >= 0 && panel.offsetY() + VIEW_HGT <= CANVAS_HGT;

        int oldPanelX = panelX;
        int oldPanelY = panelY;
        boolean hadPanelBefore = hasPanel;

        if (hasValidPanel) {
            // If we previously started this floor in stitcher mode and suddenly got exact coords, re-anchor cleanly.
            if (hadPanelBefore && !exactMode) {
                clearFloorGrid();
                chartEpoch++;
                hadPanelBefore = false;
            }
            exactMode = true;
            panelX = panel.offsetX();
            panelY = panel.offsetY();
            hasPanel = true;
            exactUpdates++;
            lastDeltaPanelX = hadPanelBefore ? (panelX - oldPanelX) : 0;
            lastDeltaPanelY = hadPanelBefore ? (panelY - oldPanelY) : 0;
        } else {
            // Stitcher fallback mode
            if (hadPanelBefore && exactMode) {
                // Keep current panelX/panelY as stitcher starting point if panel query was transiently unavailable
                exactMode = false;
            }
            extractViewStatic(s, depth);
            if (!hadPanelBefore) {
                exactMode = false;
                panelX = (depth == 0) ? 0 : STITCH_ANCHOR_X;
                panelY = (depth == 0) ? 0 : STITCH_ANCHOR_Y;
                hasPanel = true;
                lastDeltaPanelX = 0;
                lastDeltaPanelY = 0;
                stitchedStaticFrames++;
            } else if (depth == 0) {
                // Town never scrolls in Angband (66x22 fixed panel at 0,0)
                panelX = 0;
                panelY = 0;
                lastDeltaPanelX = 0;
                lastDeltaPanelY = 0;
                stitchedStaticFrames++;
            } else {
                registerStitchedPanel(curViewX, curViewY, turnDelta);
            }
        }

        int newPlayerX = panelX + curViewX;
        int newPlayerY = panelY + curViewY;
        boolean playerMoved = !hasPlayerPos || newPlayerX != playerX || newPlayerY != playerY;
        playerX = newPlayerX;
        playerY = newPlayerY;
        prevViewX = curViewX;
        prevViewY = curViewY;
        hasPlayerPos = true;
        mapVisible = true;

        updateStamp++;
        ingestViewport(s, depth, turn, curViewX, curViewY);

        if (playerMoved && inCanvas(playerX, playerY)) {
            visitCount[idx(playerX, playerY)]++;
        }
        invalidateBfsCache();
        return true;
    }

    private void startNewFloor(int depth, int turn) {
        clearFloorGrid();
        floorMaxBreeders = 0;
        floorStartTurn = turn;
        currentDepth = depth;
        currentTurn = turn;
        exactMode = false;
        mapVisible = false;
        hasPlayerPos = false;
        hasPanel = false;
        panelX = 0;
        panelY = 0;
        playerX = -1;
        playerY = -1;
        prevViewX = -1;
        prevViewY = -1;
        lastDeltaPanelX = 0;
        lastDeltaPanelY = 0;
        chartEpoch = 0;
        invalidateBfsCache();
    }

    private void clearFloorGrid() {
        Arrays.fill(terrain, FloorTile.UNKNOWN);
        Arrays.fill(everSeen, false);
        Arrays.fill(visitCount, 0);
        Arrays.fill(lastSeenTurn, 0);
        Arrays.fill(searchCount, 0);
        Arrays.fill(rememberedItem, false);
        Arrays.fill(ignoredLoot, false);
        Arrays.fill(exhaustedFrontier, false);
        Arrays.fill(playerClosedDoor, false);
        Arrays.fill(blocked, false);
        Arrays.fill(monsterSeenStamp, 0);
        Arrays.fill(viewportStamp, 0);
        totalSearchesOnFloor = 0;
        exploredTileCount = 0;
        visibleMonsterCount = 0;
        featureChangeEpoch++;
        minKnownX = CANVAS_WID;
        maxKnownX = -1;
        minKnownY = CANVAS_HGT;
        maxKnownY = -1;
    }

    // =========================================================================
    // Overlay Detection & Viewport Parsing
    // =========================================================================

    /**
     * Detects stores, Home, full-screen menus, overhead minimap ({@code M}), and inventory/spell
     * dropdown overlays covering map rows {@code 1..22} so floor memory is never overwritten by
     * non-map text.
     */
    public static boolean isOverlayScreen(Snapshot s) {
        if (s.isDead()) return true;
        if (StoreScreen.isRealStore(s)) return true;

        for (int y = 0; y < 5; y++) {
            String r = s.row(y);
            if (r.contains("Home Inventory") || r.contains("Your Home") || r.contains("Lv Mana Fail")) {
                return true;
            }
        }

        String row0 = s.row(0);
        if (row0.contains("Character Sheet") || row0.contains("Previous Messages")
                || row0.contains("Borg command") || row0.contains("Knowledge")
                || row0.contains("Interact with Options") || row0.contains("Choose a command")) {
            return true;
        }

        String row23 = s.row(Snapshot.ROWS - 1);
        if (row23.contains("Hit any key") || row23.contains("Press any key") || row23.contains("ESC to")) {
            return true;
        }

        // Check for dropdown item/equipment/spell menus or table borders drawn inside the map viewport.
        for (int y = ROW_MAP; y < ROW_MAP + VIEW_HGT; y++) {
            if (hasMenuOverlayInMapRow(s, y)) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasMenuOverlayInMapRow(Snapshot s, int y) {
        int dashRun = 0;
        int eqRun = 0;
        int xEnd = COL_MAP + VIEW_WID;
        for (int x = COL_MAP; x < xEnd; x++) {
            char c = s.charAt(x, y);
            if (c == '-') {
                if (++dashRun >= 4) return true;
                eqRun = 0;
            } else if (c == '=') {
                if (++eqRun >= 4) return true;
                dashRun = 0;
            } else {
                dashRun = 0;
                eqRun = 0;
            }

            // Detect Angband item/spell list entries: " a) a Scroll..." or "a) 3 Rations..."
            if (y <= ROW_MAP + 10 && c == ')' && x > COL_MAP && x + 4 < xEnd) {
                char prev = s.charAt(x - 1, y);
                char beforePrev = (x - 2 >= COL_MAP) ? s.charAt(x - 2, y) : ' ';
                if (isAsciiLetter(prev) && beforePrev == ' ' && s.charAt(x + 1, y) == ' ') {
                    // Confirm English text (a run of >= 3 lowercase letters) later on the same row.
                    int lowerRun = 0;
                    for (int k = x + 2; k < xEnd; k++) {
                        char ck = s.charAt(k, y);
                        if (ck >= 'a' && ck <= 'z') {
                            if (++lowerRun >= 3) return true;
                        } else {
                            lowerRun = 0;
                        }
                    }
                }
            }
        }
        return false;
    }

    /**
     * Finds {@code @} inside the map viewport ({@code cols 13..78, rows 1..22}), returning viewport
     * coordinates {@code {vx, vy}} in {@code [0..65] × [0..21]}, or {@code null} if absent.
     * Prefers the {@code @} matching the terminal cursor when present.
     */
    private static int[] findPlayerInViewport(Snapshot s) {
        int fx = -1, fy = -1;
        int cx = s.cursorX(), cy = s.cursorY();
        for (int vy = 0; vy < VIEW_HGT; vy++) {
            int sy = ROW_MAP + vy;
            for (int vx = 0; vx < VIEW_WID; vx++) {
                int sx = COL_MAP + vx;
                if (s.charAt(sx, sy) == '@') {
                    if (sx == cx && sy == cy) {
                        return new int[] {vx, vy};
                    }
                    if (fx < 0) {
                        fx = vx;
                        fy = vy;
                    }
                }
            }
        }
        return fx < 0 ? null : new int[] {fx, fy};
    }

    private void extractViewStatic(Snapshot s, int depth) {
        for (int vy = 0; vy < VIEW_HGT; vy++) {
            int sy = ROW_MAP + vy;
            int rowOff = vy * VIEW_WID;
            for (int vx = 0; vx < VIEW_WID; vx++) {
                char ch = s.charAt(COL_MAP + vx, sy);
                viewStatic[rowOff + vx] = classifyStaticView(ch, depth);
            }
        }
    }

    private static byte classifyStaticView(char ch, int depth) {
        return switch (ch) {
            case ' ', 0 -> SV_BLANK;
            case '.' -> SV_FLOOR;
            case '#' -> SV_WALL;
            case '%' -> SV_VEIN;
            case ':' -> SV_RUBBLE;
            case '+' -> SV_DOOR_CLOSED;
            case '\'' -> SV_DOOR_OPEN;
            case '<' -> SV_STAIR_UP;
            case '>' -> SV_STAIR_DOWN;
            case '^' -> SV_TRAP;
            case ';' -> SV_GLYPH;
            case '1', '2', '3', '4', '5', '6', '7', '8' -> (depth == 0) ? SV_SHOP : SV_DYNAMIC;
            default -> SV_DYNAMIC;
        };
    }

    private static byte terrainToStaticClass(byte t) {
        return switch (t) {
            case FloorTile.UNKNOWN -> SV_BLANK;
            case FloorTile.FLOOR -> SV_FLOOR;
            case FloorTile.WALL, FloorTile.PERM_WALL -> SV_WALL;
            case FloorTile.VEIN -> SV_VEIN;
            case FloorTile.RUBBLE -> SV_RUBBLE;
            case FloorTile.DOOR_CLOSED -> SV_DOOR_CLOSED;
            case FloorTile.DOOR_OPEN -> SV_DOOR_OPEN;
            case FloorTile.STAIR_UP -> SV_STAIR_UP;
            case FloorTile.STAIR_DOWN -> SV_STAIR_DOWN;
            case FloorTile.TRAP -> SV_TRAP;
            case FloorTile.GLYPH -> SV_GLYPH;
            case FloorTile.SHOP_1, FloorTile.SHOP_2, FloorTile.SHOP_3, FloorTile.SHOP_4,
                 FloorTile.SHOP_5, FloorTile.SHOP_6, FloorTile.SHOP_7, FloorTile.SHOP_HOME -> SV_SHOP;
            default -> SV_BLANK;
        };
    }

    private void ingestViewport(Snapshot s, int depth, int turn, int playerVx, int playerVy) {
        visibleMonsterCount = 0;
        boolean halluc = s.row(Snapshot.ROWS - 1).contains("Halluc");

        // Quick scan of MONLIST panel to disambiguate rare monster symbols (',', '$', '?').
        boolean monMushroomPatch = false;
        boolean monCreepingCoins = false;
        boolean monMimic = false;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String row = s.panelRow(Snapshot.MONLIST, y);
            if (row.isBlank()) {
                if (y > 1) break;
                continue;
            }
            String low = row.toLowerCase();
            if (low.contains("mushroom patch")) monMushroomPatch = true;
            if (low.contains("creeping ")) monCreepingCoins = true;
            if (low.contains("mimic")) monMimic = true;
        }

        for (int vy = 0; vy < VIEW_HGT; vy++) {
            int gy = panelY + vy;
            if (gy < 0 || gy >= CANVAS_HGT) continue;
            int sy = ROW_MAP + vy;
            for (int vx = 0; vx < VIEW_WID; vx++) {
                int gx = panelX + vx;
                if (gx < 0 || gx >= CANVAS_WID) continue;
                int sx = COL_MAP + vx;
                int id = idx(gx, gy);
                viewportStamp[id] = updateStamp;

                char ch = s.charAt(sx, sy);
                int attr = s.attrAt(sx, sy);
                if (ch == ' ' || ch == 0) {
                    continue;
                }

                markSeen(gx, gy, id, turn);

                if (vx == playerVx && vy == playerVy && ch == '@') {
                    byte prev = terrain[id];
                    if (!FloorTile.isPersistentFeature(prev)) {
                        terrain[id] = FloorTile.FLOOR;
                    }
                    rememberedItem[id] = false;
                    continue;
                }

                // Pure terrain symbols
                switch (ch) {
                    case '.' -> {
                        terrain[id] = FloorTile.FLOOR;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '#' -> {
                        terrain[id] = (attr == FloorTile.COLOUR_BLUE_SLATE)
                                ? FloorTile.PERM_WALL : FloorTile.WALL;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '%' -> {
                        terrain[id] = FloorTile.VEIN;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case ':' -> {
                        terrain[id] = FloorTile.RUBBLE;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '+' -> {
                        terrain[id] = FloorTile.DOOR_CLOSED;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '\'' -> {
                        terrain[id] = FloorTile.DOOR_OPEN;
                        rememberedItem[id] = false;
                        // Observed open again: no longer a player-closed quarantine door.
                        playerClosedDoor[id] = false;
                        continue;
                    }
                    case '<' -> {
                        if (terrain[id] != FloorTile.STAIR_UP) {
                            terrain[id] = FloorTile.STAIR_UP;
                            featureChangeEpoch++;
                        }
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '>' -> {
                        if (terrain[id] != FloorTile.STAIR_DOWN) {
                            terrain[id] = FloorTile.STAIR_DOWN;
                            featureChangeEpoch++;
                        }
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '^' -> {
                        terrain[id] = FloorTile.TRAP;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case ';' -> {
                        terrain[id] = FloorTile.GLYPH;
                        rememberedItem[id] = false;
                        continue;
                    }
                    case '*' -> {
                        // '*' is either a treasure vein (MAGMA_K/QUARTZ_K) or an unknown item/gold on floor.
                        byte prev = terrain[id];
                        if (prev == FloorTile.FLOOR || FloorTile.isPersistentFeature(prev)) {
                            if (!halluc && !rememberedItem[id]) {
                                rememberedItem[id] = true;
                                featureChangeEpoch++;
                            }
                        } else {
                            terrain[id] = FloorTile.VEIN;
                            rememberedItem[id] = false;
                        }
                        continue;
                    }
                    default -> {
                        if (depth == 0 && ch >= '1' && ch <= '8') {
                            byte st = (ch == '8')
                                    ? FloorTile.SHOP_HOME
                                    : (byte) (FloorTile.SHOP_1 + (ch - '1'));
                            if (terrain[id] != st) {
                                terrain[id] = st;
                                featureChangeEpoch++;
                            }
                            rememberedItem[id] = false;
                            continue;
                        }
                    }
                }

                // Monster vs Item disentanglement
                boolean isMonster = isAsciiLetter(ch)
                        || (ch == ',' && monMushroomPatch)
                        || (ch == '$' && monCreepingCoins)
                        || (ch == '?' && monMimic);

                if (isMonster) {
                    monsterSeenStamp[id] = updateStamp;
                    visibleMonsterCount++;
                    byte prev = terrain[id];
                    if (prev == FloorTile.UNKNOWN || prev == FloorTile.DOOR_CLOSED) {
                        terrain[id] = FloorTile.FLOOR;
                    }
                } else if (FloorTile.isItemGlyph(ch)) {
                    byte prev = terrain[id];
                    if (!FloorTile.isPersistentFeature(prev)) {
                        terrain[id] = FloorTile.FLOOR;
                    }
                    if (!halluc && !rememberedItem[id]) {
                        rememberedItem[id] = true;
                        featureChangeEpoch++;
                    }
                } else {
                    // Fallback for any unexpected non-blank symbol: keep persistent terrain or mark floor.
                    byte prev = terrain[id];
                    if (prev == FloorTile.UNKNOWN) {
                        terrain[id] = FloorTile.FLOOR;
                    }
                }
            }
        }
    }

    private void markSeen(int gx, int gy, int id, int turn) {
        if (!everSeen[id]) {
            everSeen[id] = true;
            exploredTileCount++;
        }
        lastSeenTurn[id] = turn;
        if (gx < minKnownX) minKnownX = gx;
        if (gx > maxKnownX) maxKnownX = gx;
        if (gy < minKnownY) minKnownY = gy;
        if (gy > maxKnownY) maxKnownY = gy;
    }

    // =========================================================================
    // Panel-Overlap Stitcher (Legacy BTRC v3 Fallback)
    // =========================================================================

    private static final class MatchScore {
        int dx, dy;
        int score;
        int matches;
        int distinctMatches; // walls, doors, stairs, veins, rubble, shops (non-plain-floor)
        int hardMismatches;
        int blankMismatches;
        int gDist;

        void reset() {
            dx = 0;
            dy = 0;
            score = Integer.MIN_VALUE;
            matches = 0;
            distinctMatches = 0;
            hardMismatches = 0;
            blankMismatches = 0;
            gDist = Integer.MAX_VALUE;
        }

        void copyFrom(MatchScore o) {
            this.dx = o.dx;
            this.dy = o.dy;
            this.score = o.score;
            this.matches = o.matches;
            this.distinctMatches = o.distinctMatches;
            this.hardMismatches = o.hardMismatches;
            this.blankMismatches = o.blankMismatches;
            this.gDist = o.gDist;
        }

        int totalMismatches() {
            return hardMismatches + blankMismatches;
        }
    }

    private final MatchScore tmpScore = new MatchScore();
    private final MatchScore bestScore = new MatchScore();
    private final MatchScore secondScore = new MatchScore();

    private void registerStitchedPanel(int curViewX, int curViewY, int turnDelta) {
        // Compute current viewport non-blank bounding box for physical dungeon-span checks.
        int vMinX = VIEW_WID, vMaxX = -1, vMinY = VIEW_HGT, vMaxY = -1;
        for (int vy = 0; vy < VIEW_HGT; vy++) {
            int rowOff = vy * VIEW_WID;
            for (int vx = 0; vx < VIEW_WID; vx++) {
                if (viewStatic[rowOff + vx] != SV_BLANK) {
                    if (vx < vMinX) vMinX = vx;
                    if (vx > vMaxX) vMaxX = vx;
                    if (vy < vMinY) vMinY = vy;
                    if (vy > vMaxY) vMaxY = vy;
                }
            }
        }
        if (vMinX > vMaxX) {
            lastDeltaPanelX = 0;
            lastDeltaPanelY = 0;
            stitchedStaticFrames++;
            return;
        }

        // Fast path: evaluate (dx = 0, dy = 0).
        evalCandidate(0, 0, curViewX, curViewY, turnDelta, tmpScore);
        int viewJump = Math.max(Math.abs(curViewX - prevViewX), Math.abs(curViewY - prevViewY));
        int tot0 = tmpScore.totalMismatches();
        boolean fastStatic = (tot0 == 0 && (tmpScore.matches >= 4 || viewJump <= 1))
                || (viewJump <= 1 && tmpScore.hardMismatches <= 1 && tmpScore.blankMismatches <= 1
                    && tmpScore.matches >= 4)
                || (viewJump <= 1 && tmpScore.hardMismatches <= 2 && tmpScore.blankMismatches <= 2
                    && tmpScore.matches >= 8 && tot0 * 15 <= tmpScore.matches)
                || (tmpScore.hardMismatches <= 1 && tmpScore.blankMismatches <= 1 && tmpScore.matches >= 12);
        if (fastStatic) {
            lastDeltaPanelX = 0;
            lastDeltaPanelY = 0;
            stitchedStaticFrames++;
            return;
        }

        // Tier 1: 1-step player-continuity scroll neighborhood around (prevViewX - curViewX, prevViewY - curViewY).
        int baseDx = prevViewX - curViewX;
        int baseDy = prevViewY - curViewY;
        bestScore.reset();
        secondScore.reset();

        // Include (0, 0) and the 3x3 player-continuity neighborhood.
        considerCandidate(0, 0, curViewX, curViewY, turnDelta, vMinX, vMaxX, vMinY, vMaxY);
        for (int sy = -1; sy <= 1; sy++) {
            for (int sx = -1; sx <= 1; sx++) {
                int dx = baseDx + sx;
                int dy = baseDy + sy;
                if (dx == 0 && dy == 0) continue;
                considerCandidate(dx, dy, curViewX, curViewY, turnDelta, vMinX, vMaxX, vMinY, vMaxY);
            }
        }

        if (isCleanScrollMatch(bestScore, 10, 20, 20)
                && (bestScore.score > secondScore.score || bestScore.gDist <= 1)) {
            applyStitchedShift(bestScore.dx, bestScore.dy);
            return;
        }

        // Tier 2: Wide local scroll window (covers multi-step running + scroll, Phase Door + scroll, edge clamps).
        bestScore.reset();
        secondScore.reset();
        int maxDx = 48;
        int maxDy = 20;
        for (int dy = -maxDy; dy <= maxDy; dy++) {
            int cy = panelY + dy;
            if (cy < 0 || cy + VIEW_HGT > CANVAS_HGT) continue;
            if (cy + vMaxY < minKnownY || cy + vMinY > maxKnownY) continue;
            for (int dx = -maxDx; dx <= maxDx; dx++) {
                int cx = panelX + dx;
                if (cx < 0 || cx + VIEW_WID > CANVAS_WID) continue;
                if (cx + vMaxX < minKnownX || cx + vMinX > maxKnownX) continue;
                considerCandidate(dx, dy, curViewX, curViewY, turnDelta, vMinX, vMaxX, vMinY, vMaxY);
            }
        }

        if (isCleanScrollMatch(bestScore, 12, 15, 25)
                || (bestScore.matches >= 6 && bestScore.totalMismatches() == 0 && bestScore.gDist <= 2)) {
            applyStitchedShift(bestScore.dx, bestScore.dy);
            return;
        }

        // Tier 3: Global known-region search (e.g. Teleport back into already-mapped region of the same floor).
        bestScore.reset();
        secondScore.reset();
        int minCandX = Math.max(0, minKnownX - VIEW_WID + 6);
        int maxCandX = Math.min(CANVAS_WID - VIEW_WID, maxKnownX - 5);
        int minCandY = Math.max(0, minKnownY - VIEW_HGT + 4);
        int maxCandY = Math.min(CANVAS_HGT - VIEW_HGT, maxKnownY - 3);
        for (int cy = minCandY; cy <= maxCandY; cy++) {
            int dy = cy - panelY;
            for (int cx = minCandX; cx <= maxCandX; cx++) {
                int dx = cx - panelX;
                considerCandidate(dx, dy, curViewX, curViewY, turnDelta, vMinX, vMaxX, vMinY, vMaxY);
            }
        }

        if (bestScore.matches >= 35
                && bestScore.distinctMatches >= 12
                && bestScore.totalMismatches() <= Math.max(2, bestScore.matches / 25)
                && bestScore.score >= 80
                && bestScore.score >= secondScore.score + 15) {
            applyStitchedShift(bestScore.dx, bestScore.dy);
            return;
        }

        // Blind teleport or disconnected chart: reset floor grid cleanly instead of corrupting memory.
        clearFloorGrid();
        panelX = STITCH_ANCHOR_X;
        panelY = STITCH_ANCHOR_Y;
        lastDeltaPanelX = 0;
        lastDeltaPanelY = 0;
        chartEpoch++;
        chartResets++;
    }

    private void applyStitchedShift(int dx, int dy) {
        panelX += dx;
        panelY += dy;
        lastDeltaPanelX = dx;
        lastDeltaPanelY = dy;
        if (dx == 0 && dy == 0) {
            stitchedStaticFrames++;
        } else {
            stitchedScrollFrames++;
        }
    }

    private static boolean isCleanScrollMatch(MatchScore s, int minMatches, int maxMismatchDenom, int minScore) {
        if (s.score < minScore || s.matches < minMatches) return false;
        int allowed = Math.max(2, s.matches / maxMismatchDenom);
        return s.totalMismatches() <= allowed && s.hardMismatches <= Math.max(2, s.matches / (maxMismatchDenom * 2));
    }

    private void considerCandidate(int dx, int dy, int curViewX, int curViewY, int turnDelta,
            int vMinX, int vMaxX, int vMinY, int vMaxY) {
        int candX = panelX + dx;
        int candY = panelY + dy;
        if (candX < 0 || candX + VIEW_WID > CANVAS_WID || candY < 0 || candY + VIEW_HGT > CANVAS_HGT) {
            return;
        }
        // Physical Angband cave span bound: total seen span can never exceed 198 x 66.
        if (minKnownX <= maxKnownX) {
            int spanX = Math.max(maxKnownX, candX + vMaxX) - Math.min(minKnownX, candX + vMinX) + 1;
            int spanY = Math.max(maxKnownY, candY + vMaxY) - Math.min(minKnownY, candY + vMinY) + 1;
            if (spanX > DUNGEON_WID || spanY > DUNGEON_HGT) {
                return;
            }
        }

        evalCandidate(dx, dy, curViewX, curViewY, turnDelta, tmpScore);
        if (tmpScore.score > bestScore.score
                || (tmpScore.score == bestScore.score && tmpScore.gDist < bestScore.gDist)) {
            secondScore.copyFrom(bestScore);
            bestScore.copyFrom(tmpScore);
        } else if (tmpScore.score > secondScore.score) {
            secondScore.copyFrom(tmpScore);
        }
    }

    private void evalCandidate(int dx, int dy, int curViewX, int curViewY, int turnDelta, MatchScore out) {
        int candX = panelX + dx;
        int candY = panelY + dy;
        int vyStart = Math.max(0, minKnownY - candY);
        int vyEnd = Math.min(VIEW_HGT - 1, maxKnownY - candY);
        int vxStart = Math.max(0, minKnownX - candX);
        int vxEnd = Math.min(VIEW_WID - 1, maxKnownX - candX);

        int score = 0;
        int matches = 0;
        int distinct = 0;
        int hardMis = 0;
        int blankMis = 0;

        if (vyStart <= vyEnd && vxStart <= vxEnd) {
            for (int vy = vyStart; vy <= vyEnd; vy++) {
                int vRow = vy * VIEW_WID;
                int gRow = (candY + vy) * CANVAS_WID + candX;
                for (int vx = vxStart; vx <= vxEnd; vx++) {
                    byte memT = terrain[gRow + vx];
                    if (memT == FloorTile.UNKNOWN) continue;

                    byte memC = terrainToStaticClass(memT);
                    byte curC = viewStatic[vRow + vx];

                    if (curC == SV_DYNAMIC) {
                        if (FloorTile.isPassable(memT)) {
                            score += 1;
                        } else if (FloorTile.isBlockingWall(memT)) {
                            score -= 2;
                        }
                    } else if (curC == SV_BLANK) {
                        // In Angband 4.2, unlit FLOOR grids revert to ' ' once torchlight moves away,
                        // whereas walls, doors, stairs, veins, rubble, traps, and shops stay memorized.
                        if (memT != FloorTile.FLOOR) {
                            blankMis++;
                            score -= 6;
                        }
                    } else if (curC == memC) {
                        matches++;
                        switch (curC) {
                            case SV_STAIR_UP, SV_STAIR_DOWN, SV_SHOP -> {
                                score += 10;
                                distinct++;
                            }
                            case SV_DOOR_CLOSED, SV_DOOR_OPEN, SV_RUBBLE, SV_TRAP, SV_GLYPH -> {
                                score += 6;
                                distinct++;
                            }
                            case SV_WALL, SV_VEIN -> {
                                score += 3;
                                distinct++;
                            }
                            default -> score += 2;
                        }
                    } else if ((curC == SV_DOOR_OPEN && memC == SV_DOOR_CLOSED)
                            || (curC == SV_DOOR_CLOSED && memC == SV_DOOR_OPEN)) {
                        matches++;
                        distinct++;
                        score += 2;
                    } else if (memC == SV_FLOOR && (curC == SV_STAIR_UP || curC == SV_STAIR_DOWN
                            || curC == SV_DOOR_OPEN || curC == SV_TRAP || curC == SV_GLYPH
                            || curC == SV_SHOP)) {
                        // Feature revealed once '@' / monster / item stepped off it (e.g. first step off spawn '<' / '>').
                        matches++;
                        score += 2;
                    } else if (curC == SV_FLOOR && (memC == SV_WALL || memC == SV_VEIN || memC == SV_RUBBLE)) {
                        // Dug wall / dissolved rubble (possible, small penalty)
                        score -= 2;
                        hardMis++;
                    } else {
                        hardMis++;
                        score -= 10;
                    }
                }
            }
        }

        // Player global-position continuity prior (essential tie-breaker in straight symmetric corridors).
        int gDx = (candX + curViewX) - playerX;
        int gDy = (candY + curViewY) - playerY;
        int gDist = Math.max(Math.abs(gDx), Math.abs(gDy));

        if (turnDelta <= 1) {
            if (dx != 0 || dy != 0) {
                if (gDist == 1) score += 16;
                else if (gDist == 0) score += 6;
                else if (gDist <= 10) score -= 2;
                else score -= 10;
            } else {
                if (gDist <= 1) score += 12;
                else if (gDist <= 10) score += 0;
                else score -= 8;
            }
        } else {
            // Multi-turn gap (e.g. Borg queued multiple steps / ran / rested).
            if (gDist <= Math.min(12, turnDelta + 1)) score += 6;
            else if (gDist > 20) score -= 6;
        }

        out.dx = dx;
        out.dy = dy;
        out.score = score;
        out.matches = matches;
        out.distinctMatches = distinct;
        out.hardMismatches = hardMis;
        out.blankMismatches = blankMis;
        out.gDist = gDist;
    }

    // =========================================================================
    // Single-Source & Multi-Source Shortest-Path BFS
    // =========================================================================

    /**
     * Ensures the cached shortest-path field from {@code (playerX, playerY)} is up to date.
     * Uses a compact reusable binary min-heap (edge weights: 1 normal, 2 closed door, 4 trap).
     */
    private boolean ensureBfs(boolean avoidMonsters) {
        if (!hasPlayerPos || !inCanvas(playerX, playerY)) return false;
        if (bfsCacheUpdateStamp == updateStamp && bfsCacheAvoidMonsters == avoidMonsters) {
            return true;
        }
        bfsCacheUpdateStamp = updateStamp;
        bfsCacheAvoidMonsters = avoidMonsters;
        bfsRunStamp++;
        if (bfsRunStamp == Integer.MAX_VALUE) {
            Arrays.fill(bfsStampArr, 0);
            bfsRunStamp = 1;
        }

        int start = idx(playerX, playerY);
        int run = bfsRunStamp;
        int minX = exactMode ? 0 : Math.max(0, minKnownX);
        int maxX = exactMode ? (DUNGEON_WID - 1) : Math.min(CANVAS_WID - 1, maxKnownX);
        int minY = exactMode ? 0 : Math.max(0, minKnownY);
        int maxY = exactMode ? (DUNGEON_HGT - 1) : Math.min(CANVAS_HGT - 1, maxKnownY);

        Arrays.fill(bfsCrossedQuarantine, false);
        bfsStampArr[start] = run;
        bfsDist[start] = 0;
        bfsCrossedQuarantine[start] = false;
        bfsFirstDir[start] = 0;
        bfsFirstAction[start] = 0;

        int heapSize = 0;
        heapSize = heapPush(heapSize, start); // dist=0

        while (heapSize > 0) {
            int entry = heap[0];
            heapSize = heapPop(heapSize);
            int d = entry >>> 16;
            int u = entry & 0xFFFF;
            if (d > bfsDist[u]) continue;

            // Town shop entrances are terminal destinations: stepping onto '1'..'8' enters the store.
            if (u != start && FloorTile.isAnyShop(terrain[u])) {
                continue;
            }

            int ux = u % CANVAS_WID;
            int uy = u / CANVAS_WID;

            for (int dir : EXPAND_DIRS) {
                int nx = ux + DIR_DX[dir];
                int ny = uy + DIR_DY[dir];
                if (nx < minX || nx > maxX || ny < minY || ny > maxY) continue;
                int v = ny * CANVAS_WID + nx;
                if (blocked[v]) continue;
                byte vt = terrain[v];

                boolean quarantinedEdge = (vt == FloorTile.DOOR_CLOSED
                        && playerClosedDoor[v] && floorMaxBreeders >= 2);
                int edgeCost;
                byte stepAction;
                if (vt == FloorTile.DOOR_CLOSED) {
                    // Quarantine a door the player deliberately closed on a breeder
                    // floor: Dijkstra routes around it unless it is the only path.
                    edgeCost = quarantinedEdge ? COST_QUARANTINED_DOOR : COST_CLOSED_DOOR;
                    stepAction = 2; // OPEN_DOOR
                } else if (vt == FloorTile.TRAP) {
                    edgeCost = COST_TRAP;
                    stepAction = 1; // MOVE
                } else if (FloorTile.isPassable(vt)) {
                    edgeCost = COST_NORMAL;
                    stepAction = 1; // MOVE
                } else {
                    continue;
                }

                if (avoidMonsters && monsterSeenStamp[v] == updateStamp) {
                    continue;
                }

                int nd = d + edgeCost;
                if (nd > 30000) continue;
                if (bfsStampArr[v] != run || nd < bfsDist[v]) {
                    bfsStampArr[v] = run;
                    bfsDist[v] = nd;
                    bfsCrossedQuarantine[v] = (u == start) ? quarantinedEdge
                            : (bfsCrossedQuarantine[u] || quarantinedEdge);
                    if (u == start) {
                        bfsFirstDir[v] = (byte) dir;
                        bfsFirstAction[v] = stepAction;
                    } else {
                        bfsFirstDir[v] = bfsFirstDir[u];
                        bfsFirstAction[v] = bfsFirstAction[u];
                    }
                    heapSize = heapPush(heapSize, (nd << 16) | v);
                }
            }
        }
        return true;
    }

    /**
     * Runs a reverse multi-source Dijkstra/BFS seeded from every tile matching {@code isSource}
     * (with {@code dist = 0}) over known passable tiles (and closed doors at cost 2), writing
     * distances into {@code outDist} ({@link Integer#MAX_VALUE} for unreachable tiles).
     */
    public int[] multiSourceDistanceField(IntPredicate isSource, boolean avoidMonsters) {
        int[] out = new int[CANVAS_SIZE];
        Arrays.fill(out, Integer.MAX_VALUE);
        if (minKnownX > maxKnownX) return out;

        int minX = exactMode ? 0 : Math.max(0, minKnownX);
        int maxX = exactMode ? (DUNGEON_WID - 1) : Math.min(CANVAS_WID - 1, maxKnownX);
        int minY = exactMode ? 0 : Math.max(0, minKnownY);
        int maxY = exactMode ? (DUNGEON_HGT - 1) : Math.min(CANVAS_HGT - 1, maxKnownY);

        int heapSize = 0;
        for (int y = minY; y <= maxY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minX; x <= maxX; x++) {
                int id = row + x;
                if (!everSeen[id]) continue;
                if (isSource.test(id)) {
                    out[id] = 0;
                    heapSize = heapPush(heapSize, id);
                }
            }
        }

        while (heapSize > 0) {
            int entry = heap[0];
            heapSize = heapPop(heapSize);
            int d = entry >>> 16;
            int u = entry & 0xFFFF;
            if (d > out[u]) continue;

            // Cost to step INTO u from neighbor v determines reverse edge cost.
            byte ut = terrain[u];
            int enterCost = (ut == FloorTile.DOOR_CLOSED)
                    ? ((playerClosedDoor[u] && floorMaxBreeders >= 2)
                            ? COST_QUARANTINED_DOOR : COST_CLOSED_DOOR)
                    : (ut == FloorTile.TRAP) ? COST_TRAP : COST_NORMAL;

            int ux = u % CANVAS_WID;
            int uy = u / CANVAS_WID;
            for (int dir : EXPAND_DIRS) {
                int nx = ux + DIR_DX[dir];
                int ny = uy + DIR_DY[dir];
                if (nx < minX || nx > maxX || ny < minY || ny > maxY) continue;
                int v = ny * CANVAS_WID + nx;
                if (blocked[v]) continue;
                byte vt = terrain[v];
                if (!FloorTile.isTraversable(vt) && vt != FloorTile.DOOR_CLOSED) continue;
                if (avoidMonsters && monsterSeenStamp[v] == updateStamp) continue;
                int nd = d + enterCost;
                if (nd < out[v] && nd <= 30000) {
                    out[v] = nd;
                    heapSize = heapPush(heapSize, (nd << 16) | v);
                }
            }
        }
        return out;
    }

    private int heapPush(int size, int value) {
        if (size >= heap.length) {
            heap = Arrays.copyOf(heap, heap.length * 2);
        }
        int i = size;
        heap[i] = value;
        while (i > 0) {
            int p = (i - 1) >>> 1;
            if (heap[p] <= heap[i]) break;
            int tmp = heap[p];
            heap[p] = heap[i];
            heap[i] = tmp;
            i = p;
        }
        return size + 1;
    }

    private int heapPop(int size) {
        int last = size - 1;
        heap[0] = heap[last];
        int i = 0;
        while (true) {
            int l = (i << 1) + 1;
            if (l >= last) break;
            int r = l + 1;
            int smallest = (r < last && heap[r] < heap[l]) ? r : l;
            if (heap[i] <= heap[smallest]) break;
            int tmp = heap[i];
            heap[i] = heap[smallest];
            heap[smallest] = tmp;
            i = smallest;
        }
        return last;
    }

    // =========================================================================
    // Navigation Queries
    // =========================================================================

    /** Routes to the nearest reachable exploration frontier (passable tile adjacent to unpinched UNKNOWN, or a closed door). */
    public NavStep routeToExplore() {
        return routeToExplore(true);
    }

    public NavStep routeToExplore(boolean avoidMonsters) {
        if (!ensureBfs(avoidMonsters)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        int run = bfsRunStamp;
        int bestIdx = -1;
        int bestDist = Integer.MAX_VALUE;
        int bestVisits = Integer.MAX_VALUE;

        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (id == start || bfsStampArr[id] != run) continue;
                if (bfsCrossedQuarantine[id]) continue;
                if (exhaustedFrontier[id]) continue;
                if (!isFrontierCell(x, y, id)) continue;

                int d = bfsDist[id];
                int vis = visitCount[id];
                if (d < bestDist || (d == bestDist && vis < bestVisits)) {
                    bestDist = d;
                    bestVisits = vis;
                    bestIdx = id;
                }
            }
        }
        return stepTo(bestIdx);
    }

    /** Routes to the nearest reachable remembered {@code <} up-staircase (returns {@link NavStep.ActionKind#ASCEND} if standing on {@code <}). */
    public NavStep routeToUpStairs() {
        return routeToUpStairs(true);
    }

    public NavStep routeToUpStairs(boolean avoidMonsters) {
        if (!hasPlayerPos || !inCanvas(playerX, playerY)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        if (terrain[start] == FloorTile.STAIR_UP) {
            return new NavStep(NavStep.ActionKind.ASCEND, 0, 0, new GridPos(playerX, playerY));
        }
        return routeToTerrain(FloorTile.STAIR_UP, avoidMonsters);
    }

    /** Routes to the nearest reachable remembered {@code >} down-staircase (returns {@link NavStep.ActionKind#DESCEND} if standing on {@code >}). */
    public NavStep routeToDownStairs() {
        return routeToDownStairs(true);
    }

    public NavStep routeToDownStairs(boolean avoidMonsters) {
        if (!hasPlayerPos || !inCanvas(playerX, playerY)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        if (terrain[start] == FloorTile.STAIR_DOWN) {
            return new NavStep(NavStep.ActionKind.DESCEND, 0, 0, new GridPos(playerX, playerY));
        }
        return routeToTerrain(FloorTile.STAIR_DOWN, avoidMonsters);
    }

    /** Routes to the nearest reachable remembered floor item (skipping ignored coordinates). */
    public NavStep routeToNearestLoot() {
        return routeToLoot(null, true);
    }

    /** Routes to the nearest reachable remembered floor item satisfying {@code filter}. */
    public NavStep routeToLoot(Predicate<GridPos> filter) {
        return routeToLoot(filter, true);
    }

    public NavStep routeToLoot(Predicate<GridPos> filter, boolean avoidMonsters) {
        if (!ensureBfs(avoidMonsters)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        int run = bfsRunStamp;
        int bestIdx = -1;
        int bestDist = Integer.MAX_VALUE;

        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (id == start || bfsStampArr[id] != run) continue;
                if (bfsCrossedQuarantine[id]) continue;
                if (!rememberedItem[id] || ignoredLoot[id]) continue;
                int d = bfsDist[id];
                if (d >= bestDist) continue;
                if (filter != null && !filter.test(new GridPos(x, y))) continue;
                bestDist = d;
                bestIdx = id;
            }
        }
        return stepTo(bestIdx);
    }

    /**
     * Routes to Town store entrance {@code storeType} ({@code 0..6}, matching
     * {@link StoreScreen#STORE_GENERAL}..{@link StoreScreen#STORE_BLACK}).
     * Stepping onto the store digit enters the store directly via {@link NavStep.ActionKind#MOVE}.
     */
    public NavStep routeToTownStore(int storeType) {
        return routeToTownStore(storeType, true);
    }

    public NavStep routeToTownStore(int storeType, boolean avoidMonsters) {
        if (storeType < 0 || storeType >= StoreScreen.NUM_STORES) return NavStep.NONE;
        return routeToTerrain(FloorTile.shopTerrain(storeType), avoidMonsters);
    }

    /**
     * Routes to the best reachable passable tile adjacent to a searchable wall ({@code WALL}/{@code VEIN},
     * excluding {@code PERM_WALL}) with fewer than {@code maxSearchesPerTile} searches.
     * Returns {@link NavStep.ActionKind#SEARCH} when {@code @} is already on the chosen tile.
     */
    public NavStep routeToDeadEndSearch(int maxSearchesPerTile) {
        return routeToDeadEndSearch(maxSearchesPerTile, true);
    }

    public NavStep routeToDeadEndSearch(int maxSearchesPerTile, boolean avoidMonsters) {
        if (maxSearchesPerTile <= 0 || !ensureBfs(avoidMonsters)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        int run = bfsRunStamp;
        int bestIdx = -1;
        int bestPriority = Integer.MAX_VALUE;

        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (bfsStampArr[id] != run) continue;
                if (!FloorTile.isTraversable(terrain[id])) continue;
                int sc = searchCount[id];
                if (sc >= maxSearchesPerTile) continue;

                int adjSearchable = 0;
                int adjWalls = 0;
                for (int dir : EXPAND_DIRS) {
                    int nx = x + DIR_DX[dir];
                    int ny = y + DIR_DY[dir];
                    if (!inActiveBounds(nx, ny)) continue;
                    byte nt = terrain[idx(nx, ny)];
                    if (FloorTile.isSearchableWall(nt)) adjSearchable++;
                    if (FloorTile.isBlockingWall(nt)) adjWalls++;
                }
                if (adjSearchable == 0) continue;

                // Prioritize lower searchCount, then shorter distance, with a mild dead-end bonus (>=5 adjacent walls).
                int deadEndBonus = (adjWalls >= 5) ? -4 : 0;
                int prio = sc * 100 + bfsDist[id] + deadEndBonus;
                if (prio < bestPriority) {
                    bestPriority = prio;
                    bestIdx = id;
                }
            }
        }
        if (bestIdx < 0) return NavStep.NONE;
        if (bestIdx == start) {
            return new NavStep(NavStep.ActionKind.SEARCH, 0, 0, new GridPos(playerX, playerY));
        }
        return stepTo(bestIdx);
    }

    private NavStep routeToTerrain(byte targetTerrain, boolean avoidMonsters) {
        if (!ensureBfs(avoidMonsters)) return NavStep.NONE;
        int start = idx(playerX, playerY);
        int run = bfsRunStamp;
        int bestIdx = -1;
        int bestDist = Integer.MAX_VALUE;

        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (id == start || bfsStampArr[id] != run) continue;
                if (terrain[id] != targetTerrain) continue;
                int d = bfsDist[id];
                if (d < bestDist) {
                    bestDist = d;
                    bestIdx = id;
                }
            }
        }
        return stepTo(bestIdx);
    }

    private NavStep stepTo(int targetIdx) {
        if (targetIdx < 0) return NavStep.NONE;
        NavStep.ActionKind kind = (bfsFirstAction[targetIdx] == 2)
                ? NavStep.ActionKind.OPEN_DOOR
                : NavStep.ActionKind.MOVE;
        int dir = bfsFirstDir[targetIdx];
        if (dir < 1 || dir > 9) return NavStep.NONE;
        return new NavStep(kind, dir, bfsDist[targetIdx], new GridPos(targetIdx % CANVAS_WID, targetIdx / CANVAS_WID));
    }

    /**
     * True if {@code (x, y)} is a valid exploration frontier: either a closed door, or a
     * traversable tile 8-adjacent to an unpinched {@link FloorTile#UNKNOWN} tile within valid bounds.
     */
    private boolean isFrontierCell(int x, int y, int id) {
        if (blocked[id]) return false;
        byte t = terrain[id];
        if (t == FloorTile.DOOR_CLOSED) {
            // Never immediately re-open a door the player closed on a breeder floor.
            if (playerClosedDoor[id] && floorMaxBreeders >= 2) return false;
            return true;
        }
        if (!FloorTile.isTraversable(t)) return false;

        int loX = exactMode ? 0 : 0;
        int hiX = exactMode ? (DUNGEON_WID - 1) : (CANVAS_WID - 1);
        int loY = exactMode ? 0 : 0;
        int hiY = exactMode ? (DUNGEON_HGT - 1) : (CANVAS_HGT - 1);

        for (int dir : EXPAND_DIRS) {
            int dx = DIR_DX[dir];
            int dy = DIR_DY[dir];
            int nx = x + dx;
            int ny = y + dy;
            if (nx < loX || nx > hiX || ny < loY || ny > hiY) continue;
            if (terrain[idx(nx, ny)] != FloorTile.UNKNOWN) continue;

            // Ignore diagonally pinched unknown corners behind two solid walls/doors.
            if (dx != 0 && dy != 0) {
                byte tA = terrain[idx(x + dx, y)];
                byte tB = terrain[idx(x, y + dy)];
                boolean blockedA = FloorTile.isBlockingWall(tA) || tA == FloorTile.DOOR_CLOSED;
                boolean blockedB = FloorTile.isBlockingWall(tB) || tB == FloorTile.DOOR_CLOSED;
                if (blockedA && blockedB) continue;
            }
            return true;
        }
        return false;
    }

    /** Computes a compact {@link FloorSummary} over the current floor & cached BFS field. */
    public FloorSummary summary() {
        return summary(true);
    }

    public FloorSummary summary(boolean avoidMonsters) {
        boolean haveBfs = ensureBfs(avoidMonsters);
        int run = bfsRunStamp;
        int start = (hasPlayerPos && inCanvas(playerX, playerY)) ? idx(playerX, playerY) : -1;

        int explored = 0;
        int frontiers = 0;
        int distFrontier = Integer.MAX_VALUE;
        int upStairs = 0;
        int distUp = Integer.MAX_VALUE;
        int downStairs = 0;
        int distDown = Integer.MAX_VALUE;
        int loot = 0;
        int distLoot = Integer.MAX_VALUE;
        int visMons = 0;
        int shopsMask = 0;

        if (minKnownX <= maxKnownX) {
            for (int y = minKnownY; y <= maxKnownY; y++) {
                int row = y * CANVAS_WID;
                for (int x = minKnownX; x <= maxKnownX; x++) {
                    int id = row + x;
                    if (!everSeen[id]) continue;
                    explored++;
                    if (monsterSeenStamp[id] == updateStamp) visMons++;

                    byte t = terrain[id];
                    if (FloorTile.isRealShop(t)) {
                        shopsMask |= (1 << FloorTile.shopType(t));
                    }

                    boolean reachable = haveBfs && bfsStampArr[id] == run;
                    int d = reachable ? bfsDist[id] : Integer.MAX_VALUE;

                    if (t == FloorTile.STAIR_UP) {
                        upStairs++;
                        if (d < distUp) distUp = d;
                    } else if (t == FloorTile.STAIR_DOWN) {
                        downStairs++;
                        if (d < distDown) distDown = d;
                    }

                    if (reachable && id != start && !bfsCrossedQuarantine[id]) {
                        if (!exhaustedFrontier[id] && isFrontierCell(x, y, id)) {
                            frontiers++;
                            if (d < distFrontier) distFrontier = d;
                        }
                        if (rememberedItem[id] && !ignoredLoot[id]) {
                            loot++;
                            if (d < distLoot) distLoot = d;
                        }
                    }
                }
            }
        }

        int curVisits = (start >= 0) ? visitCount[start] : 0;
        return new FloorSummary(
                currentDepth,
                explored,
                frontiers,
                distFrontier == Integer.MAX_VALUE ? -1 : distFrontier,
                upStairs,
                distUp == Integer.MAX_VALUE ? -1 : distUp,
                downStairs,
                distDown == Integer.MAX_VALUE ? -1 : distDown,
                loot,
                distLoot == Integer.MAX_VALUE ? -1 : distLoot,
                visMons,
                curVisits,
                Math.max(0, currentTurn - floorStartTurn),
                shopsMask,
                chartEpoch,
                exactMode,
                floorMaxBreeders
        );
    }

    // =========================================================================
    // Mutations & Accessors
    // =========================================================================

    /** Max MONLIST-detected breeders ever seen on the current floor (0 on a fresh floor). */
    public int maxBreedersOnFloor() {
        return floorMaxBreeders;
    }

    /** Marks {@code (gx, gy)} as a door deliberately closed by the player ({@code c<dir>}). */
    public void markPlayerClosedDoor(int gx, int gy) {
        if (inCanvas(gx, gy)) {
            playerClosedDoor[idx(gx, gy)] = true;
            invalidateBfsCache();
        }
    }

    public void markPlayerClosedDoor(GridPos pos) {
        if (pos != null) {
            markPlayerClosedDoor(pos.x(), pos.y());
        }
    }

    public boolean isPlayerClosedDoor(int gx, int gy) {
        return inCanvas(gx, gy) && playerClosedDoor[idx(gx, gy)];
    }

    public boolean isPlayerClosedDoor(GridPos pos) {
        return pos != null && isPlayerClosedDoor(pos.x(), pos.y());
    }

    /**
     * Extracts the direction of a {@code c<dir>} close-door command, or {@code 0} if
     * {@code keys} is not a close-door command issued from a main command prompt.
     *
     * <p>Only a leading {@code 'c'} (after any {@code ESC}/{@code ENTER} prefixes) counts:
     * a {@code 'c'} appearing as an item/spell letter in a directional command such as
     * {@code {'m', 'a', 'c', '6'}} is not a close-door. The direction comes either from a
     * single trailing key ({@code {'c', dir}}) or, when {@code 'c'} is the last key, from
     * {@code queuedDirection}; never from both, and never when extra keys follow. {@code '5'}
     * ({@code DIR_NONE}) is rejected.
     */
    public static int extractCloseDoorDir(Snapshot preSnap, int[] keys, int queuedDirection) {
        if (preSnap == null || keys == null || keys.length == 0) {
            return 0;
        }
        if (preSnap.isDead() || !ItemActions.waitsForCommand(preSnap)
                || StoreScreen.isRealStore(preSnap) || ItemActions.inStore(preSnap)) {
            return 0;
        }
        int i = 0;
        while (i < keys.length && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) {
            i++;
        }
        if (i >= keys.length || keys[i] != 'c') {
            return 0;
        }
        int dir;
        if (i + 1 == keys.length) {
            dir = queuedDirection;
        } else if (i + 2 == keys.length && queuedDirection == 0) {
            dir = keys[i + 1];
        } else {
            return 0;
        }
        if ((dir >= '1' && dir <= '4') || (dir >= '6' && dir <= '9')) {
            return dir;
        }
        return 0;
    }

    /**
     * Records a {@code c<dir>} close-door command issued from the current player position.
     * Only marks the adjacent tile when it is currently observed as {@link FloorTile#DOOR_OPEN},
     * so failed / mistargeted close attempts never quarantine a tile. Call this while
     * {@link #update} still reflects the pre-action screen (i.e. before {@code updateNavState}).
     */
    public void recordCloseDoor(int dir) {
        if (!hasPlayerPos || !((dir >= '1' && dir <= '4') || (dir >= '6' && dir <= '9'))) return;
        int gx = playerX + DIR_DX[dir - '0'];
        int gy = playerY + DIR_DY[dir - '0'];
        if (inCanvas(gx, gy) && terrain[idx(gx, gy)] == FloorTile.DOOR_OPEN) {
            playerClosedDoor[idx(gx, gy)] = true;
            invalidateBfsCache();
        }
    }

    public void ignoreLoot(int gx, int gy) {
        if (inCanvas(gx, gy)) {
            ignoredLoot[idx(gx, gy)] = true;
        }
    }

    public void ignoreLoot(GridPos pos) {
        if (pos != null) {
            ignoreLoot(pos.x(), pos.y());
        }
    }

    public boolean isLootIgnored(int gx, int gy) {
        return inCanvas(gx, gy) && ignoredLoot[idx(gx, gy)];
    }

    public void markBlocked(int gx, int gy) {
        if (inCanvas(gx, gy)) {
            blocked[idx(gx, gy)] = true;
            invalidateBfsCache();
        }
    }

    public void markBlocked(GridPos pos) {
        if (pos != null) {
            markBlocked(pos.x(), pos.y());
        }
    }

    public boolean isBlocked(int gx, int gy) {
        return inCanvas(gx, gy) && blocked[idx(gx, gy)];
    }

    public boolean isBlocked(GridPos pos) {
        return pos != null && isBlocked(pos.x(), pos.y());
    }

    public void markFrontierExhausted(int gx, int gy) {
        if (inCanvas(gx, gy)) {
            exhaustedFrontier[idx(gx, gy)] = true;
        }
    }

    public boolean isFrontierExhausted(int gx, int gy) {
        return inCanvas(gx, gy) && exhaustedFrontier[idx(gx, gy)];
    }

    public void recordSearchAt(int gx, int gy) {
        if (inCanvas(gx, gy)) {
            searchCount[idx(gx, gy)]++;
            totalSearchesOnFloor++;
        }
    }

    public void recordSearch(GridPos pos) {
        if (pos != null) {
            recordSearchAt(pos.x(), pos.y());
        }
    }

    public void recordSearchAtPlayer() {
        if (hasPlayerPos) {
            recordSearchAt(playerX, playerY);
        }
    }

    public int totalSearchesOnFloor() {
        return totalSearchesOnFloor;
    }

    /** O(1) count of {@code everSeen} tiles on the current floor (no BFS required). */
    public int exploredTileCount() {
        return exploredTileCount;
    }

    /** O(1) count of visible monster glyphs observed in the most recent viewport update. */
    public int visibleMonsterCount() {
        return visibleMonsterCount;
    }

    /** Monotonic counter incremented whenever a new stair, town store, or remembered item enters memory. */
    public int featureChangeEpoch() {
        return featureChangeEpoch;
    }

    public byte terrainAt(int gx, int gy) {
        return inCanvas(gx, gy) ? terrain[idx(gx, gy)] : FloorTile.UNKNOWN;
    }

    public boolean everSeenAt(int gx, int gy) {
        return inCanvas(gx, gy) && everSeen[idx(gx, gy)];
    }

    public boolean inCurrentViewport(int gx, int gy) {
        return inCanvas(gx, gy) && updateStamp > 0 && viewportStamp[idx(gx, gy)] == updateStamp;
    }

    public int visitCountAt(int gx, int gy) {
        return inCanvas(gx, gy) ? visitCount[idx(gx, gy)] : 0;
    }

    public int lastSeenTurnAt(int gx, int gy) {
        return inCanvas(gx, gy) ? lastSeenTurn[idx(gx, gy)] : 0;
    }

    public int searchCountAt(int gx, int gy) {
        return inCanvas(gx, gy) ? searchCount[idx(gx, gy)] : 0;
    }

    private static final int[] EMPTY_INTS = new int[0];

    /** Packs a global canvas coordinate {@code (gx, gy)} into a single int for compact tracking. */
    public static int packPos(int gx, int gy) {
        return (gy << 10) | (gx & 0x3FF);
    }

    /** Returns packed {@code (gy << 10) | gx} coordinates of all currently remembered non-ignored floor items. */
    public int[] rememberedLootPacked() {
        if (minKnownX > maxKnownX) return EMPTY_INTS;
        int count = 0;
        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (rememberedItem[id] && !ignoredLoot[id]) count++;
            }
        }
        if (count == 0) return EMPTY_INTS;
        int[] out = new int[count];
        int k = 0;
        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                int id = row + x;
                if (rememberedItem[id] && !ignoredLoot[id]) {
                    out[k++] = packPos(x, y);
                }
            }
        }
        return out;
    }

    public boolean rememberedItemAt(int gx, int gy) {
        return inCanvas(gx, gy) && rememberedItem[idx(gx, gy)];
    }

    public boolean visibleMonsterAt(int gx, int gy) {
        return inCanvas(gx, gy) && updateStamp > 0 && monsterSeenStamp[idx(gx, gy)] == updateStamp;
    }

    public GridPos findTownStorePos(int storeType) {
        if (storeType < 0 || storeType >= StoreScreen.NUM_STORES || minKnownX > maxKnownX) return null;
        byte target = FloorTile.shopTerrain(storeType);
        for (int y = minKnownY; y <= maxKnownY; y++) {
            int row = y * CANVAS_WID;
            for (int x = minKnownX; x <= maxKnownX; x++) {
                if (terrain[row + x] == target) {
                    return new GridPos(x, y);
                }
            }
        }
        return null;
    }

    public boolean isMapVisible() { return mapVisible; }
    public boolean hasPlayerPos() { return hasPlayerPos; }
    public boolean isExactMode() { return exactMode; }
    public int panelX() { return panelX; }
    public int panelY() { return panelY; }
    public int playerX() { return playerX; }
    public int playerY() { return playerY; }
    public GridPos playerPos() { return hasPlayerPos ? new GridPos(playerX, playerY) : null; }
    public int lastDeltaPanelX() { return lastDeltaPanelX; }
    public int lastDeltaPanelY() { return lastDeltaPanelY; }
    public int currentDepth() { return currentDepth; }
    public int chartEpoch() { return chartEpoch; }

    public long exactUpdates() { return exactUpdates; }
    public long stitchedStaticFrames() { return stitchedStaticFrames; }
    public long stitchedScrollFrames() { return stitchedScrollFrames; }
    public long chartResets() { return chartResets; }
    public long skippedOverlayFrames() { return skippedOverlayFrames; }

    public static int idx(int gx, int gy) {
        return gy * CANVAS_WID + gx;
    }

    private static boolean inCanvas(int gx, int gy) {
        return gx >= 0 && gx < CANVAS_WID && gy >= 0 && gy < CANVAS_HGT;
    }

    private boolean inActiveBounds(int gx, int gy) {
        if (exactMode) {
            return gx >= 0 && gx < DUNGEON_WID && gy >= 0 && gy < DUNGEON_HGT;
        }
        return inCanvas(gx, gy);
    }

    private void invalidateBfsCache() {
        bfsCacheUpdateStamp = -1;
    }

    private static boolean isAsciiLetter(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
}
