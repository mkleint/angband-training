package angband.training.nav;

import angband.training.AngbandEnv;
import angband.training.AngbandEnv.PanelOffset;
import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.store.StoreScreen;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FloorMemoryTest {

    private static final Path ANGBAND_DIR = Path.of("../angband");
    private static final Path CORPUS_DIR = Path.of("data/20261119-213357");

    // =========================================================================
    // Synthetic Snapshot Builder Helpers
    // =========================================================================

    private static final class SnapBuilder {
        final int[] stats = new int[Snapshot.NSTATS];
        int cx = 0, cy = 0;
        final char[] chars = new char[Snapshot.CELLS];
        final byte[] attrs = new byte[Snapshot.CELLS];
        final char[] panelChars = new char[Snapshot.PANELS * Snapshot.CELLS];
        final byte[] panelAttrs = new byte[Snapshot.PANELS * Snapshot.CELLS];

        SnapBuilder(int depth, int turn) {
            stats[Snapshot.DEPTH] = depth;
            stats[Snapshot.MAX_DEPTH] = Math.max(depth, 0);
            stats[Snapshot.LEV] = 1;
            stats[Snapshot.MAX_LEV] = 1;
            stats[Snapshot.CHP] = 30;
            stats[Snapshot.MHP] = 30;
            stats[Snapshot.TURN] = turn;
            stats[Snapshot.FOOD] = 8000;
            Arrays.fill(chars, ' ');
            Arrays.fill(attrs, (byte) 1);
            Arrays.fill(panelChars, ' ');
            Arrays.fill(panelAttrs, (byte) 1);
        }

        SnapBuilder putRow(int y, String text) {
            for (int x = 0; x < Math.min(text.length(), Snapshot.COLS); x++) {
                chars[y * Snapshot.COLS + x] = text.charAt(x);
            }
            return this;
        }

        SnapBuilder putMap(int vx, int vy, char ch) {
            return putMap(vx, vy, ch, 1);
        }

        SnapBuilder putMap(int vx, int vy, char ch, int attr) {
            int sx = FloorMemory.COL_MAP + vx;
            int sy = FloorMemory.ROW_MAP + vy;
            chars[sy * Snapshot.COLS + sx] = ch;
            attrs[sy * Snapshot.COLS + sx] = (byte) attr;
            if (ch == '@') {
                cx = sx;
                cy = sy;
            }
            return this;
        }

        SnapBuilder putScreen(int sx, int sy, char ch, int attr) {
            chars[sy * Snapshot.COLS + sx] = ch;
            attrs[sy * Snapshot.COLS + sx] = (byte) attr;
            return this;
        }

        SnapBuilder putMonlistRow(int y, String text) {
            int base = Snapshot.MONLIST * Snapshot.CELLS + y * Snapshot.COLS;
            for (int x = 0; x < Math.min(text.length(), Snapshot.COLS); x++) {
                panelChars[base + x] = text.charAt(x);
            }
            return this;
        }

        SnapBuilder putMapLines(int startVx, int startVy, String... lines) {
            for (int dy = 0; dy < lines.length; dy++) {
                String line = lines[dy];
                for (int dx = 0; dx < line.length(); dx++) {
                    putMap(startVx + dx, startVy + dy, line.charAt(dx));
                }
            }
            return this;
        }

        SnapBuilder dead() {
            stats[Snapshot.IS_DEAD] = 1;
            return this;
        }

        Snapshot build() {
            ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (int s : stats) b.putInt(s);
            b.putShort((short) cx);
            b.putShort((short) cy);
            for (char c : chars) b.putChar(c);
            b.put(attrs);
            for (char c : panelChars) b.putChar(c);
            b.put(panelAttrs);
            b.flip();
            return Snapshot.read(b);
        }
    }

    /** Slices a 66x22 viewport from a 198x66 synthetic world map with player at (px, py). */
    private static Snapshot sliceWorld(char[][] world, int depth, int turn, int ox, int oy, int px, int py) {
        SnapBuilder sb = new SnapBuilder(depth, turn);
        for (int vy = 0; vy < FloorMemory.VIEW_HGT; vy++) {
            int wy = oy + vy;
            for (int vx = 0; vx < FloorMemory.VIEW_WID; vx++) {
                int wx = ox + vx;
                if (wy >= 0 && wy < world.length && wx >= 0 && wx < world[0].length) {
                    char ch = (wx == px && wy == py) ? '@' : world[wy][wx];
                    sb.putMap(vx, vy, ch);
                }
            }
        }
        return sb.build();
    }

    // =========================================================================
    // 1. Synthetic Unit Tests
    // =========================================================================

    @Test
    void parsesTerrainPreservesStairsUnderPlayerAndMonstersAndExcludesCol79() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@.<..>#",
                        "#..k..+#",
                        "########")
                // Column 79 is outside SCREEN_WID=66 (cols 13..78) and must NOT be ingested.
                .putScreen(79, FloorMemory.ROW_MAP + 1, '<', 1);

        assertTrue(mem.update(s0.build(), new PanelOffset(true, 10, 5)));
        assertTrue(mem.isMapVisible());
        assertTrue(mem.hasPlayerPos());
        assertEquals(11, mem.playerX());
        assertEquals(6, mem.playerY());
        assertEquals(FloorTile.STAIR_UP, mem.terrainAt(13, 6));
        assertEquals(FloorTile.STAIR_DOWN, mem.terrainAt(16, 6));
        assertEquals(FloorTile.DOOR_CLOSED, mem.terrainAt(16, 7));
        assertTrue(mem.visibleMonsterAt(13, 7));
        assertEquals(FloorTile.FLOOR, mem.terrainAt(13, 7));
        // Col 79 -> gx = 10 + 66 = 76 must remain UNKNOWN
        assertEquals(FloorTile.UNKNOWN, mem.terrainAt(10 + 66, 6));

        // Next turn: kobold 'k' steps onto '<' at (13, 6) and player steps right onto (12, 6).
        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "########",
                        "#.@k..>#",
                        "#.....+#",
                        "########");
        assertTrue(mem.update(s1.build(), new PanelOffset(true, 10, 5)));
        assertEquals(FloorTile.STAIR_UP, mem.terrainAt(13, 6), "monster on '<' must not erase STAIR_UP");
        assertTrue(mem.visibleMonsterAt(13, 6));
        assertFalse(mem.visibleMonsterAt(13, 7), "old monster tile must clear when monster moves away");

        // Next turn: kobold dies, player steps onto '<' at (13, 6).
        SnapBuilder s2 = new SnapBuilder(1, 12)
                .putMapLines(0, 0,
                        "########",
                        "#..@..>#",
                        "#.....+#",
                        "########");
        assertTrue(mem.update(s2.build(), new PanelOffset(true, 10, 5)));
        assertEquals(FloorTile.STAIR_UP, mem.terrainAt(13, 6), "player '@' on '<' must not erase STAIR_UP");
        NavStep up = mem.routeToUpStairs();
        assertEquals(NavStep.ActionKind.ASCEND, up.kind());
        assertEquals(0, up.distance());
        assertArrayEquals(new int[] {'<'}, up.toKeys());
    }

    @Test
    void closedDoorEmitsOpenDoorAndTrapDetourPreferred() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "#########",
                        "#@+....>#",
                        "#########");
        mem.update(s0.build(), new PanelOffset(true, 0, 0));

        NavStep down = mem.routeToDownStairs();
        assertEquals(NavStep.ActionKind.OPEN_DOOR, down.kind());
        assertEquals(6, down.dir());
        assertArrayEquals(new int[] {'o', '6'}, down.toKeys());
        // Cost: +2 (closed door) + 5 (steps) = 7
        assertEquals(7, down.distance());

        // Once door is opened ('), step becomes normal MOVE.
        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "#########",
                        "#@'....>#",
                        "#########");
        mem.update(s1.build(), new PanelOffset(true, 0, 0));
        NavStep downOpen = mem.routeToDownStairs();
        assertEquals(NavStep.ActionKind.MOVE, downOpen.kind());
        assertEquals(6, downOpen.dir());
        assertArrayEquals(new int[] {'6'}, downOpen.toKeys());
        assertEquals(6, downOpen.distance());

        // Trap avoidance: walking diagonally around '^' (cost 2) beats stepping on '^' (cost 4).
        FloorMemory trapMem = new FloorMemory();
        SnapBuilder ts = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "#######",
                        "#.....#",
                        "#@^>..#",
                        "#.....#",
                        "#######");
        trapMem.update(ts.build(), new PanelOffset(true, 0, 0));
        NavStep aroundTrap = trapMem.routeToDownStairs();
        assertEquals(NavStep.ActionKind.MOVE, aroundTrap.kind());
        assertTrue(aroundTrap.dir() == 9 || aroundTrap.dir() == 3,
                "expected diagonal detour around trap, got dir=" + aroundTrap.dir());
        assertEquals(2, aroundTrap.distance());
    }

    @Test
    void townStoreRoutingTreatsShopEntrancesAsTerminal() {
        FloorMemory mem = new FloorMemory();
        // Shop '1' sits directly between '@' and Shop '2' in a 2-row corridor:
        // BFS must route around '1' (not through '1') to reach '2'.
        SnapBuilder town = new SnapBuilder(0, 1)
                .putMapLines(0, 0,
                        "#########",
                        "#@12....#",
                        "#.......#",
                        "#########");
        mem.update(town.build(), new PanelOffset(true, 0, 0));

        NavStep toGeneral = mem.routeToTownStore(StoreScreen.STORE_GENERAL);
        assertEquals(NavStep.ActionKind.MOVE, toGeneral.kind());
        assertEquals(6, toGeneral.dir());
        assertEquals(1, toGeneral.distance());

        NavStep toArmor = mem.routeToTownStore(StoreScreen.STORE_ARMOR);
        assertEquals(NavStep.ActionKind.MOVE, toArmor.kind());
        assertEquals(3, toArmor.dir(), "must step diagonally around '1' to avoid entering General Store");
        assertEquals(2, toArmor.distance());

        FloorSummary sum = mem.summary();
        assertEquals((1 << StoreScreen.STORE_GENERAL) | (1 << StoreScreen.STORE_ARMOR), sum.knownShopsMask());
    }

    @Test
    void lootMemoryIgnoreLootAndDeadEndSearchRespectPermWalls() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@.!..?#",
                        "########");
        // Mark top wall row as PERM_WALL (COLOUR_BLUE_SLATE) and bottom wall row as normal granite WALL.
        for (int x = 0; x < 8; x++) {
            s0.putMap(x, 0, '#', FloorTile.COLOUR_BLUE_SLATE);
        }
        mem.update(s0.build(), new PanelOffset(true, 0, 0));

        NavStep loot1 = mem.routeToNearestLoot();
        assertEquals(NavStep.ActionKind.MOVE, loot1.kind());
        assertEquals(new GridPos(3, 1), loot1.target());

        // Ignore the potion at (3, 1): router should now target scroll '?' at (6, 1).
        mem.ignoreLoot(3, 1);
        NavStep loot2 = mem.routeToNearestLoot();
        assertEquals(new GridPos(6, 1), loot2.target());

        // Stepping onto (6, 1) clears rememberedItem.
        SnapBuilder s1 = new SnapBuilder(1, 15)
                .putMapLines(0, 0,
                        "########",
                        "#..!..@#",
                        "########");
        for (int x = 0; x < 8; x++) s1.putMap(x, 0, '#', FloorTile.COLOUR_BLUE_SLATE);
        mem.update(s1.build(), new PanelOffset(true, 0, 0));
        assertFalse(mem.rememberedItemAt(6, 1));
        assertEquals(NavStep.NONE, mem.routeToNearestLoot());

        // Dead-end search: player is in a dead-end adjacent to granite walls -> SEARCH immediately!
        NavStep search = mem.routeToDeadEndSearch(2);
        assertEquals(NavStep.ActionKind.SEARCH, search.kind());
        assertArrayEquals(new int[] {'s'}, search.toKeys());
        mem.recordSearchAtPlayer();
        mem.recordSearchAtPlayer();
        assertEquals(2, mem.searchCountAt(6, 1));

        // After exhausting maxSearchesPerTile=2 at (6, 1), it moves west to search (5, 1).
        NavStep nextSearch = mem.routeToDeadEndSearch(2);
        assertEquals(NavStep.ActionKind.MOVE, nextSearch.kind());
        assertEquals(4, nextSearch.dir());
    }

    @Test
    void overlaysAndDeathDoNotCorruptFloorMemoryAndDepthResetWorks() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@..>#",
                        "######");
        assertTrue(mem.update(0L, s0.build(), new PanelOffset(true, 0, 0)));
        assertEquals(FloorTile.STAIR_DOWN, mem.terrainAt(4, 1));

        // Store screen overlay
        SnapBuilder store = new SnapBuilder(1, 11)
                .putRow(1, "General Store")
                .putRow(3, "Store Inventory                                     Weight      Price")
                .putMap(1, 1, '@');
        assertFalse(mem.update(0L, store.build(), new PanelOffset(true, 0, 0)));
        assertFalse(mem.isMapVisible());
        assertEquals(FloorTile.STAIR_DOWN, mem.terrainAt(4, 1));

        // Inventory dropdown menu overlay drawn on top of map rows 1..5
        SnapBuilder invOverlay = new SnapBuilder(1, 12)
                .putRow(0, "Drop which item?")
                .putMapLines(0, 0,
                        " a) a Scroll of Phase Door          0.5 lb",
                        " b) 3 Rations of Food               3.0 lb",
                        "######",
                        "#@..>#");
        assertFalse(mem.update(0L, invOverlay.build(), new PanelOffset(true, 0, 0)));
        assertFalse(mem.isMapVisible());
        assertEquals(FloorTile.STAIR_DOWN, mem.terrainAt(4, 1));

        // Depth change resets floor memory cleanly
        SnapBuilder d2 = new SnapBuilder(2, 13)
                .putMapLines(0, 0,
                        "#####",
                        "#@.<#",
                        "#####");
        assertTrue(mem.update(0L, d2.build(), new PanelOffset(true, 0, 0)));
        assertEquals(FloorTile.STAIR_UP, mem.terrainAt(3, 1));
        assertEquals(FloorTile.WALL, mem.terrainAt(4, 1), "old floor '>' must be replaced on depth change");
        assertEquals(FloorTile.UNKNOWN, mem.terrainAt(5, 1), "tiles outside new floor must be cleared");

        // Dead screen must not overwrite
        SnapBuilder dead = new SnapBuilder(2, 14).dead().putMap(1, 1, '@');
        assertFalse(mem.update(0L, dead.build(), new PanelOffset(true, 0, 0)));
        assertEquals(FloorTile.STAIR_UP, mem.terrainAt(3, 1));
    }

    @Test
    void syntheticMultiPanelScrollStitchingAndBlindTeleportChartReset() {
        // Build a rich 198x66 synthetic dungeon with rooms, doors, pillars, and corridors
        // so panel overlaps have realistic non-degenerate terrain features.
        char[][] world = new char[FloorMemory.DUNGEON_HGT][FloorMemory.DUNGEON_WID];
        for (char[] row : world) Arrays.fill(row, '#');

        // Carve rooms and connecting corridors with varied geometry across the 198x66 dungeon
        for (int ry = 0; ry < 4; ry++) {
            for (int rx = 0; rx < 8; rx++) {
                int x0 = 4 + rx * 23 + ((ry * 3) % 5);
                int y0 = 3 + ry * 15 + ((rx * 2) % 3);
                int w = 11 + ((rx + ry) % 5);
                int h = 6 + ((rx * 3 + ry) % 4);
                for (int y = y0; y < Math.min(y0 + h, 64); y++) {
                    for (int x = x0; x < Math.min(x0 + w, 195); x++) {
                        world[y][x] = '.';
                    }
                }
                // Add an interior pillar/rubble/door unique per room
                if (x0 + 3 < 195 && y0 + 2 < 64) world[y0 + 2][x0 + 3] = ((rx + ry) % 2 == 0) ? '#' : ':';
                if (x0 + w < 195 && y0 + 2 < 64) {
                    world[y0 + 2][x0 + w] = '+';
                    for (int x = x0 + w + 1; x < Math.min(x0 + 25, 195); x++) world[y0 + 2][x] = '.';
                }
                if (y0 + h < 64 && x0 + 4 < 195) {
                    world[y0 + h][x0 + 4] = '\'';
                    for (int y = y0 + h + 1; y < Math.min(y0 + 17, 64); y++) world[y][x0 + 4] = '.';
                }
            }
        }
        // Place '<' near (50, 22) and '>' near (160, 48)
        world[22][50] = '<';
        world[48][160] = '>';

        FloorMemory exact = new FloorMemory();
        FloorMemory stitch = new FloorMemory();

        // Sequence of (offsetX, offsetY, px, py) simulating realistic walking & scrolling:
        // start at (66, 22), walk west triggering -33 X (negative relative to initial!),
        // walk north triggering -11 Y (negative!), walk east across panels (+33 X, +33 X,
        // edge-clamped +17 X), walk south (+11 Y, +11 Y).
        int[][] path = {
                {66, 22, 70, 25},  // initial panel
                {66, 22, 69, 25},  // static step west
                {33, 22, 68, 25},  // -33 X scroll (negative!)
                {33, 11, 68, 24},  // -11 Y scroll (negative!)
                {33, 11, 95, 24},  // walk/run east inside panel
                {66, 11, 96, 24},  // +33 X scroll
                {66, 11, 128, 24}, // walk/run east inside panel
                {99, 11, 129, 24}, // +33 X scroll
                {99, 11, 161, 24}, // walk/run east inside panel
                {116, 11, 162, 24}, // edge-clamped +17 X scroll
                {116, 11, 162, 30}, // walk/run south inside panel
                {116, 22, 162, 31}, // +11 Y scroll
                {116, 22, 162, 41}, // walk/run south inside panel
                {116, 33, 162, 42}, // +11 Y scroll
        };

        int turn = 100;
        for (int i = 0; i < path.length; i++) {
            int ox = path[i][0], oy = path[i][1], px = path[i][2], py = path[i][3];
            Snapshot snap = sliceWorld(world, 1, turn + i, ox, oy, px, py);
            assertTrue(exact.update(snap, new PanelOffset(true, ox, oy)));
            assertTrue(stitch.update(snap));
            if (i > 0) {
                assertEquals(exact.lastDeltaPanelX(), stitch.lastDeltaPanelX(),
                        "panel delta X mismatch at step " + i);
                assertEquals(exact.lastDeltaPanelY(), stitch.lastDeltaPanelY(),
                        "panel delta Y mismatch at step " + i);
            }
            assertEquals(0, stitch.chartEpoch(), "no chart reset expected during overlapping scrolls at step " + i);
        }
        assertTrue(stitch.stitchedScrollFrames() >= 6);

        // Verify reverse multi-source BFS agrees with single-source BFS distance to '<'
        NavStep exactUp = exact.routeToUpStairs();
        NavStep stitchUp = stitch.routeToUpStairs();
        assertEquals(exactUp.isFound(), stitchUp.isFound());
        assertEquals(exactUp.distance(), stitchUp.distance(), "BFS distance to remembered '<' must match exactly");
        assertEquals(exactUp.dir(), stitchUp.dir());

        int[] distField = exact.multiSourceDistanceField(id -> exact.terrainAt(id % FloorMemory.CANVAS_WID,
                id / FloorMemory.CANVAS_WID) == FloorTile.STAIR_UP, true);
        if (exactUp.isFound()) {
            assertEquals(exactUp.distance(), distField[FloorMemory.idx(exact.playerX(), exact.playerY())]);
        }

        // Now simulate a blind teleport into a completely unmapped region with totally distinct terrain.
        char[][] alienPanel = new char[FloorMemory.DUNGEON_HGT][FloorMemory.DUNGEON_WID];
        for (char[] row : alienPanel) Arrays.fill(row, ' ');
        for (int y = 5; y < 18; y++) {
            for (int x = 10; x < 55; x++) {
                alienPanel[y][x] = (y == 5 || y == 17 || x == 10 || x == 54) ? '#' : '.';
            }
        }
        alienPanel[11][30] = '>';
        Snapshot teleportSnap = sliceWorld(alienPanel, 1, turn + 50, 0, 0, 20, 11);
        assertTrue(stitch.update(teleportSnap));
        assertEquals(1, stitch.chartEpoch(), "blind teleport into unmapped area must increment chartEpoch");
        assertEquals(1, stitch.chartResets());
        // Old '<' from pre-teleport chart must be cleared, new '>' must be routable cleanly.
        assertEquals(NavStep.NONE, stitch.routeToUpStairs());
        assertEquals(10, stitch.routeToDownStairs().distance());
    }

    @Test
    void floorMaxBreedersTracksMonlistPeaksAndResetsOnDepthChange() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@..>#",
                        "######")
                .putMonlistRow(0, "You can see 3 monsters:")
                .putMonlistRow(1, "w   3 white worm masses");
        assertTrue(mem.update(s0.build(), new PanelOffset(true, 0, 0)));
        assertEquals(3, mem.maxBreedersOnFloor());
        assertEquals(3, mem.summary().maxBreedersOnFloor());

        // A quieter frame never lowers the floor peak.
        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "######",
                        "#@..>#",
                        "######")
                .putMonlistRow(0, "You can see 1 monster:")
                .putMonlistRow(1, "k   1 kobold  1 N 1 E");
        assertTrue(mem.update(s1.build(), new PanelOffset(true, 0, 0)));
        assertEquals(3, mem.maxBreedersOnFloor());

        // Overlay screens still record breeder sightings (parsed before the overlay return).
        SnapBuilder overlay = new SnapBuilder(1, 12)
                .putRow(0, "Drop which item?")
                .putMapLines(0, 0,
                        " a) a Scroll of Phase Door          0.5 lb",
                        " b) 3 Rations of Food               3.0 lb",
                        "######",
                        "#@..>#")
                .putMonlistRow(0, "You can see 5 monsters:")
                .putMonlistRow(1, "w   5 white worm masses");
        assertFalse(mem.update(overlay.build(), new PanelOffset(true, 0, 0)));
        assertEquals(5, mem.maxBreedersOnFloor());

        // Depth change starts a fresh floor: breeder memory resets.
        SnapBuilder d2 = new SnapBuilder(2, 13)
                .putMapLines(0, 0,
                        "#####",
                        "#@.<#",
                        "#####")
                .putMonlistRow(0, "You can see no monsters.");
        assertTrue(mem.update(d2.build(), new PanelOffset(true, 0, 0)));
        assertEquals(0, mem.maxBreedersOnFloor());
    }

    @Test
    void playerClosedDoorQuarantinesFrontierAndRoutingOnBreederFloors() {
        FloorMemory mem = new FloorMemory();
        // Player at (1,1), open door at (2,1), no other frontier.
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        assertTrue(mem.update(s0.build(), new PanelOffset(true, 0, 0)));
        mem.recordCloseDoor('6');
        assertTrue(mem.isPlayerClosedDoor(2, 1), "c6 from (1,1) must mark (2,1)");

        // Door now observed closed, but with <2 breeders the door stays an explore frontier.
        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "######",
                        "#@+..#",
                        "######")
                .putMonlistRow(0, "You can see no monsters.");
        assertTrue(mem.update(s1.build(), new PanelOffset(true, 0, 0)));
        assertTrue(mem.isPlayerClosedDoor(2, 1));
        NavStep explore = mem.routeToExplore();
        assertEquals(NavStep.ActionKind.OPEN_DOOR, explore.kind(),
                "quarantine only applies once floorMaxBreeders >= 2");

        // With a breeder peak, the player-closed door is no longer a frontier at all.
        SnapBuilder s2 = new SnapBuilder(1, 12)
                .putMapLines(0, 0,
                        "######",
                        "#@+..#",
                        "######")
                .putMonlistRow(0, "You can see 3 monsters:")
                .putMonlistRow(1, "w   3 white worm masses");
        assertTrue(mem.update(s2.build(), new PanelOffset(true, 0, 0)));
        assertEquals(3, mem.maxBreedersOnFloor());
        assertEquals(NavStep.NONE, mem.routeToExplore(),
                "player-closed door must not be re-opened on a breeder floor");

        // Observing the door open again clears the quarantine mark.
        SnapBuilder s3 = new SnapBuilder(1, 13)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        assertTrue(mem.update(s3.build(), new PanelOffset(true, 0, 0)));
        assertFalse(mem.isPlayerClosedDoor(2, 1));
    }

    @Test
    void quarantinedDoorHidesFrontierAndLootBehindItButKeepsStairsAndPrefersDetour() {
        // --- Sealed room: the only way in is through the player-closed door. ---
        // Row 2 is deliberately not rendered, so every glimpsed interior tile
        // (3..6, 1) is adjacent to UNKNOWN and would otherwise be a frontier.
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@'.!.<#");
        assertTrue(mem.update(s0.build(), new PanelOffset(true, 0, 0)));
        mem.recordCloseDoor('6');
        assertTrue(mem.isPlayerClosedDoor(2, 1));

        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "########",
                        "#@+.!.<#")
                .putMonlistRow(0, "You can see 3 monsters:")
                .putMonlistRow(1, "w   3 white worm masses");
        assertTrue(mem.update(s1.build(), new PanelOffset(true, 0, 0)));
        assertEquals(3, mem.maxBreedersOnFloor());

        assertEquals(NavStep.NONE, mem.routeToExplore(),
                "frontiers behind a quarantined door must not re-open it");
        assertEquals(NavStep.NONE, mem.routeToNearestLoot(),
                "loot behind a quarantined door must not re-open it");
        FloorSummary sealed = mem.summary();
        assertEquals(0, sealed.frontierTiles());
        assertEquals(-1, sealed.distNearestFrontier());
        assertEquals(0, sealed.reachableLoot());
        assertEquals(-1, sealed.distNearestLoot());

        // Stairs behind the door remain an escape valve at quarantine cost.
        assertEquals(1, sealed.knownUpStairs());
        assertTrue(sealed.distUpStairs() >= FloorMemory.COST_QUARANTINED_DOOR,
                "up-stairs distance must carry quarantine cost, got " + sealed.distUpStairs());
        NavStep up = mem.routeToUpStairs();
        assertEquals(NavStep.ActionKind.OPEN_DOOR, up.kind());
        assertEquals(6, up.dir());
        assertArrayEquals(new int[] {'o', '6'}, up.toKeys());
        assertEquals(504, up.distance(), "500 (door) + 4 steps to '<'");
        assertEquals(new GridPos(6, 1), up.target());

        int[] sealedField = mem.multiSourceDistanceField(
                id -> mem.terrainAt(id % FloorMemory.CANVAS_WID, id / FloorMemory.CANVAS_WID)
                        == FloorTile.STAIR_UP, true);
        assertEquals(504, sealedField[FloorMemory.idx(mem.playerX(), mem.playerY())],
                "multi-source field must also charge COST_QUARANTINED_DOOR");

        // --- Alternate path: a southern corridor bypasses the quarantined door. ---
        FloorMemory detour = new FloorMemory();
        SnapBuilder d0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@'.!.<#",
                        "#......#",
                        "########");
        assertTrue(detour.update(d0.build(), new PanelOffset(true, 0, 0)));
        detour.recordCloseDoor('6');

        SnapBuilder d1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "########",
                        "#@+.!.<#",
                        "#......#",
                        "########")
                .putMonlistRow(0, "You can see 3 monsters:")
                .putMonlistRow(1, "w   3 white worm masses");
        assertTrue(detour.update(d1.build(), new PanelOffset(true, 0, 0)));

        NavStep detourUp = detour.routeToUpStairs();
        assertEquals(NavStep.ActionKind.MOVE, detourUp.kind(),
                "detour must be preferred over opening the quarantined door");
        assertEquals(3, detourUp.dir(), "first step must go diagonally south-east around the door");
        assertEquals(5, detourUp.distance());
        assertEquals(new GridPos(6, 1), detourUp.target());

        NavStep detourLoot = detour.routeToNearestLoot();
        assertEquals(NavStep.ActionKind.MOVE, detourLoot.kind());
        assertEquals(3, detourLoot.dir());
        assertEquals(3, detourLoot.distance());
        assertEquals(new GridPos(4, 1), detourLoot.target());
        assertEquals(1, detour.summary().reachableLoot());
        assertEquals(3, detour.summary().distNearestLoot());

        int[] detourField = detour.multiSourceDistanceField(
                id -> detour.terrainAt(id % FloorMemory.CANVAS_WID, id / FloorMemory.CANVAS_WID)
                        == FloorTile.STAIR_UP, true);
        assertEquals(5, detourField[FloorMemory.idx(detour.playerX(), detour.playerY())]);
    }

    @Test
    void overlayRaisingBreedersInvalidatesBfsCacheImmediately() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@'.!.<#");
        assertTrue(mem.update(s0.build(), new PanelOffset(true, 0, 0)));
        mem.recordCloseDoor('6');

        SnapBuilder s1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "########",
                        "#@+.!.<#")
                .putMonlistRow(0, "You can see no monsters.");
        assertTrue(mem.update(s1.build(), new PanelOffset(true, 0, 0)));
        assertEquals(0, mem.maxBreedersOnFloor());

        // Prime the BFS cache in the unquarantined state.
        NavStep before = mem.routeToExplore();
        assertEquals(NavStep.ActionKind.OPEN_DOOR, before.kind());
        assertEquals(6, before.dir());
        assertEquals(new GridPos(2, 1), before.target());
        assertTrue(mem.summary().frontierTiles() > 0);
        assertEquals(1, mem.summary().reachableLoot());
        assertEquals(new GridPos(4, 1), mem.routeToNearestLoot().target());

        // An overlay frame (no map ingestion) raises the breeder peak 0 -> 3.
        SnapBuilder overlay = new SnapBuilder(1, 12)
                .putRow(0, "Drop which item?")
                .putMapLines(0, 0,
                        " a) a Scroll of Phase Door          0.5 lb",
                        " b) 3 Rations of Food               3.0 lb",
                        "######",
                        "#@+.!.<#")
                .putMonlistRow(0, "You can see 3 monsters:")
                .putMonlistRow(1, "w   3 white worm masses");
        assertFalse(mem.update(overlay.build(), new PanelOffset(true, 0, 0)));
        assertEquals(3, mem.maxBreedersOnFloor());

        // No further map frame: queries must already reflect quarantine.
        assertEquals(NavStep.NONE, mem.routeToExplore());
        assertEquals(NavStep.NONE, mem.routeToNearestLoot());
        assertEquals(0, mem.summary().frontierTiles());
        assertEquals(0, mem.summary().reachableLoot());
        NavStep up = mem.routeToUpStairs();
        assertEquals(NavStep.ActionKind.OPEN_DOOR, up.kind());
        assertTrue(up.distance() >= FloorMemory.COST_QUARANTINED_DOOR,
                "up-stairs must still be reachable at quarantine cost, got " + up.distance());
    }

    // =========================================================================
    // extractCloseDoorDir / recordCloseDoor('5')
    // =========================================================================

    /** Command-prompt snapshot: cursor on '@', row 4 LEVEL, no prompt/store markers. */
    private static Snapshot commandSnap() {
        SnapBuilder sb = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        sb.putRow(4, "LEVEL 1");
        return sb.build();
    }

    /** Prompt snapshot: cursor off '@' so row-0 prompt text makes waitsForCommand false. */
    private static Snapshot promptSnap(String row0) {
        SnapBuilder sb = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        sb.putRow(0, row0);
        sb.putRow(4, "LEVEL 1");
        sb.cx = 13;
        sb.cy = 1;
        return sb.build();
    }

    private static Snapshot storeSnap() {
        SnapBuilder sb = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        sb.putRow(1, "General Store");
        sb.putRow(3, "Store Inventory");
        sb.putRow(4, "LEVEL 1");
        return sb.build();
    }

    @Test
    void extractCloseDoorDirAcceptsValidCloseDoorForms() {
        Snapshot snap = commandSnap();
        assertEquals('6', FloorMemory.extractCloseDoorDir(snap, new int[] {'c', '6'}, 0));
        assertEquals('4', FloorMemory.extractCloseDoorDir(snap, new int[] {Keys.ESCAPE, 'c', '4'}, 0));
        assertEquals('9', FloorMemory.extractCloseDoorDir(snap, new int[] {Keys.ENTER, 'c', '9'}, 0));
        assertEquals('8', FloorMemory.extractCloseDoorDir(snap, new int[] {'c'}, '8'));
        assertEquals('2', FloorMemory.extractCloseDoorDir(snap,
                new int[] {Keys.ESCAPE, Keys.ESCAPE, 'c'}, '2'));
    }

    @Test
    void extractCloseDoorDirRejectsDirectionalCommandsContainingC() {
        Snapshot snap = commandSnap();
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'m', 'a', 'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'p', 'a', 'c', '4'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'z', 'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'v', 'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'f', 'c', '6'}, 0));
        // Even with a queued direction, a non-leading 'c' is not a close-door.
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'m', 'a', 'c'}, '6'));
    }

    @Test
    void extractCloseDoorDirRejectsFiveExtraKeysAndBothDirections() {
        Snapshot snap = commandSnap();
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'c', '5'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'c'}, '5'));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'c', '6', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'c', '6'}, '4'));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'c'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, null, '6'));
        assertEquals(0, FloorMemory.extractCloseDoorDir(null, new int[] {'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(snap, new int[] {'o', '6'}, 0));
    }

    @Test
    void extractCloseDoorDirRejectsNonCommandAndStoreScreens() {
        assertEquals(0, FloorMemory.extractCloseDoorDir(promptSnap("Direction?"),
                new int[] {'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(promptSnap("Cast which spell?"),
                new int[] {'c'}, '6'));
        assertEquals(0, FloorMemory.extractCloseDoorDir(storeSnap(), new int[] {'c', '6'}, 0));
        assertEquals(0, FloorMemory.extractCloseDoorDir(storeSnap(), new int[] {'c'}, '6'));
        SnapBuilder dead = new SnapBuilder(1, 10).dead()
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        dead.putRow(4, "LEVEL 1");
        assertEquals(0, FloorMemory.extractCloseDoorDir(dead.build(), new int[] {'c', '6'}, 0));
    }

    @Test
    void recordCloseDoorFiveIsNoOp() {
        FloorMemory mem = new FloorMemory();
        SnapBuilder s0 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@'..#",
                        "######");
        assertTrue(mem.update(s0.build(), new PanelOffset(true, 0, 0)));
        mem.recordCloseDoor('5');
        assertFalse(mem.isPlayerClosedDoor(2, 1), "'5' must not quarantine the door east of '@'");
        assertFalse(mem.isPlayerClosedDoor(1, 1), "'5' must not mark the player's own tile");
        // Sanity: a real direction still quarantines the observed open door.
        mem.recordCloseDoor('6');
        assertTrue(mem.isPlayerClosedDoor(2, 1));
    }

    // =========================================================================
    // 2. Live Headless Ground-Truth Stitcher & Zero-RNG Determinism Test
    // =========================================================================

    @Test
    void liveQueryPanelZeroRngPerturbationAndGroundTruthStitcherAccuracy() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        // Part A: Zero RNG / screen perturbation check comparing plain vs queryPanel()-queried env.
        int[] moves = {'4', '4', '6', '2', '8', '6', '2', '1', '3', '7', '9', '5', '4', '2', '6', '8'};
        try (AngbandEnv plain = new AngbandEnv(ANGBAND_DIR, "paneldet1", false, true, true);
             AngbandEnv queried = new AngbandEnv(ANGBAND_DIR, "paneldet2", false, true, true)) {
            for (long seed : new long[] {42L, 999L}) {
                Snapshot s1 = plain.reset(seed);
                Snapshot s2 = queried.reset(seed);
                PanelOffset p0 = queried.queryPanel();
                assertTrue(p0.valid(), "initial town panel offset must be valid");
                assertEquals(0, p0.offsetX());
                assertEquals(0, p0.offsetY());
                assertArrayEquals(s1.chars(), s2.chars());

                for (int i = 0; i < moves.length; i++) {
                    PanelOffset po = queried.queryPanel();
                    assertTrue(po.valid(), "panel offset must stay valid at step " + i);
                    s1 = plain.step(moves[i]);
                    s2 = queried.step(moves[i]);
                    assertArrayEquals(s1.chars(), s2.chars(), "screen mismatch after queryPanel at step " + i);
                    assertArrayEquals(s1.attrs(), s2.attrs(), "attr mismatch after queryPanel at step " + i);
                    assertArrayEquals(s1.stats(), s2.stats(), "stats mismatch after queryPanel at step " + i);
                }
            }
        }

        // Part B: Drive a real game down into dungeon level 1+ using the Borg oracle so real panel
        // scrolls occur, and verify stitcher-only FloorMemory matches exact queryPanel() ground truth.
        int totalDungeonSteps = 0;
        int totalExactScrolls = 0;
        int matchedScrolls = 0;
        int checkedBfsSteps = 0;
        int matchedBfsSteps = 0;
        long totalStitchChartResets = 0;

        try (AngbandEnv env = new AngbandEnv(ANGBAND_DIR, "panelgt", true, true, true)) {
            for (long seed : new long[] {101L, 202L, 303L}) {
                Snapshot snap = env.reset(seed);
                FloorMemory exactMem = new FloorMemory();
                FloorMemory stitchMem = new FloorMemory();

                int prevExactPx = -1, prevExactPy = -1;
                int prevDepth = -1;

                for (int step = 0; step < 500 && !snap.isDead(); step++) {
                    PanelOffset panel = env.queryPanel();
                    assertTrue(panel.valid() || snap.isDead(), "expected valid panel on live frame");

                    boolean exactVis = exactMem.update(snap, panel);
                    boolean stitchVis = stitchMem.update(snap);
                    assertEquals(exactVis, stitchVis, "map visibility must match between exact and stitcher");

                    int depth = snap.stat(Snapshot.DEPTH);
                    if (exactVis && depth > 0) {
                        totalDungeonSteps++;
                        boolean sameFloor = (depth == prevDepth && prevExactPx >= 0);
                        int trueJump = sameFloor
                                ? Math.max(Math.abs(exactMem.playerX() - prevExactPx),
                                           Math.abs(exactMem.playerY() - prevExactPy))
                                : 0;

                        if (sameFloor && trueJump <= 10 && stitchMem.chartEpoch() == 0) {
                            boolean scrolled = (exactMem.lastDeltaPanelX() != 0 || exactMem.lastDeltaPanelY() != 0);
                            if (scrolled) {
                                totalExactScrolls++;
                                if (exactMem.lastDeltaPanelX() == stitchMem.lastDeltaPanelX()
                                        && exactMem.lastDeltaPanelY() == stitchMem.lastDeltaPanelY()) {
                                    matchedScrolls++;
                                }
                            }
                            checkedBfsSteps++;
                            NavStep eUp = exactMem.routeToUpStairs();
                            NavStep sUp = stitchMem.routeToUpStairs();
                            NavStep eDown = exactMem.routeToDownStairs();
                            NavStep sDown = stitchMem.routeToDownStairs();
                            NavStep eExp = exactMem.routeToExplore();
                            NavStep sExp = stitchMem.routeToExplore();
                            if (eUp.distance() == sUp.distance()
                                    && eDown.distance() == sDown.distance()
                                    && eExp.distance() == sExp.distance()) {
                                matchedBfsSteps++;
                            }
                        }
                        prevExactPx = exactMem.playerX();
                        prevExactPy = exactMem.playerY();
                        prevDepth = depth;
                    } else if (depth != prevDepth) {
                        prevExactPx = -1;
                        prevExactPy = -1;
                        prevDepth = depth;
                    }

                    // Let the built-in Borg oracle drive the character so it quickly descends to d1 and explores.
                    AngbandEnv.OracleResult or = env.queryOracle();
                    if (or.keys().length > 0) {
                        snap = env.step(or.keys());
                        if (or.queuedDirection() != 0 && !snap.isDead()
                                && snap.row(0).toLowerCase().contains("direction")) {
                            snap = env.step(or.queuedDirection());
                        }
                    } else {
                        snap = env.step(Keys.ESCAPE);
                    }

                    if (totalExactScrolls >= 6 && totalDungeonSteps >= 400) break;
                }
                totalStitchChartResets += stitchMem.chartResets();
                if (totalExactScrolls >= 6 && totalDungeonSteps >= 400) break;
            }
        }

        System.out.printf(
                "[FloorMemoryTest live ground-truth] dungeonSteps=%d exactScrolls=%d matchedScrolls=%d bfsMatch=%d/%d chartResets=%d%n",
                totalDungeonSteps, totalExactScrolls, matchedScrolls, matchedBfsSteps, checkedBfsSteps,
                totalStitchChartResets);

        assertTrue(totalDungeonSteps >= 100, "expected >= 100 live dungeon steps, got " + totalDungeonSteps);
        assertTrue(totalExactScrolls >= 2, "expected >= 2 real dungeon panel scrolls, got " + totalExactScrolls);
        assertEquals(0, totalStitchChartResets, "expected zero false chart resets on live non-teleport exploration");
        assertEquals(totalExactScrolls, matchedScrolls,
                "stitcher must recover exact panel scroll deltas on live Angband scrolls");
        assertEquals(checkedBfsSteps, matchedBfsSteps,
                "stitcher BFS stair/frontier distances must exactly match exact-offset FloorMemory");
    }

    // =========================================================================
    // 3. Real BTRC v3 Corpus Smoke & Stitch-Coherence Test (>= 100,000 records)
    // =========================================================================

    @Test
    void corpusStitchCoherenceOver100kRealBorgRecords() throws Exception {
        Assumptions.assumeTrue(Files.isDirectory(CORPUS_DIR),
                "real BTRC v3 corpus not present at " + CORPUS_DIR.toAbsolutePath());

        List<Path> traceFiles;
        try (Stream<Path> s = Files.walk(CORPUS_DIR, 2)) {
            traceFiles = s.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(".btr.zst"))
                    .sorted()
                    .toList();
        }
        Assumptions.assumeTrue(!traceFiles.isEmpty(), "no .btr.zst files in " + CORPUS_DIR);

        final int targetRecords = 120_000;
        final int maxPerFile = 20_000; // sample across multiple files & distinct Borg lives/classes
        FloorMemory mem = new FloorMemory();

        long records = 0;
        long lives = 0;
        long floorTransitions = 0;
        long stairsRememberedOffPanel = 0;
        long summaryChecks = 0;

        for (Path f : traceFiles) {
            if (records >= targetRecords) break;
            long prevLife = -1;
            int prevDepth = -1;
            long fileRecs = 0;
            // New file -> start cleanly (life IDs restart at 0 per file)
            long lifeBase = lives * 1000L;
            try (TraceReader reader = new TraceReader(f)) {
                for (TraceReader.Record rec : reader) {
                    if (rec.life() != prevLife) {
                        lives++;
                        prevLife = rec.life();
                        prevDepth = -1;
                    }
                    int d = rec.snapshot().stat(Snapshot.DEPTH);
                    if (prevDepth >= 0 && d != prevDepth) {
                        floorTransitions++;
                    }
                    prevDepth = d;

                    boolean vis = mem.update(lifeBase + rec.life(), rec.snapshot(),
                            PanelOffset.fromPackedShort(rec.packedPanelOffset()));
                    records++;
                    fileRecs++;

                    if (vis && d > 0 && (records % 250 == 0)) {
                        FloorSummary sum = mem.summary();
                        summaryChecks++;
                        if (sum.knownUpStairs() > 0) {
                            NavStep up = mem.routeToUpStairs();
                            if (up.isFound() && up.target() != null
                                    && !mem.inCurrentViewport(up.target().x(), up.target().y())) {
                                stairsRememberedOffPanel++;
                            }
                        }
                        if (sum.knownDownStairs() > 0) {
                            NavStep dn = mem.routeToDownStairs();
                            if (dn.isFound() && dn.target() != null
                                    && !mem.inCurrentViewport(dn.target().x(), dn.target().y())) {
                                stairsRememberedOffPanel++;
                            }
                        }
                    }

                    if (records >= targetRecords || fileRecs >= maxPerFile) break;
                }
            }
        }

        long visibleFrames = mem.stitchedStaticFrames() + mem.stitchedScrollFrames() + mem.chartResets();
        double coherencePct = visibleFrames > 0
                ? 100.0 * (mem.stitchedStaticFrames() + mem.stitchedScrollFrames()) / visibleFrames
                : 0.0;

        System.out.printf(
                "[FloorMemoryTest corpus] records=%d lives=%d floorTransitions=%d static=%d scrolls=%d chartResets=%d overlays=%d coherence=%.3f%% offPanelStairsSeen=%d/%d%n",
                records, lives, floorTransitions, mem.stitchedStaticFrames(), mem.stitchedScrollFrames(),
                mem.chartResets(), mem.skippedOverlayFrames(), coherencePct,
                stairsRememberedOffPanel, summaryChecks);

        assertTrue(records >= 100_000, "expected >= 100,000 corpus records, got " + records);
        assertTrue(lives >= 6, "expected multiple distinct Borg lives, got " + lives);
        assertTrue(mem.stitchedScrollFrames() >= 100,
                "expected >= 100 stitched panel scrolls across 100k+ records, got " + mem.stitchedScrollFrames());
        assertTrue(coherencePct >= 99.5,
                String.format("expected >= 99.5%% stitch coherence across real Borg corpus, got %.3f%%", coherencePct));
        assertTrue(stairsRememberedOffPanel > 0,
                "expected remembered stairs to persist off-panel across panel scrolls");
    }
}
