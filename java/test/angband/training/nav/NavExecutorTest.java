package angband.training.nav;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NavExecutorTest {

    static final class SnapBuilder {
        final int[] stats = new int[Snapshot.NSTATS];
        int cx = 0, cy = 0;
        final char[] chars = new char[Snapshot.CELLS];
        final byte[] attrs = new byte[Snapshot.CELLS];
        final char[] panelChars = new char[Snapshot.PANELS * Snapshot.CELLS];
        final byte[] panelAttrs = new byte[Snapshot.PANELS * Snapshot.CELLS];

        SnapBuilder(int depth, int turn) {
            stats[Snapshot.DEPTH] = depth;
            stats[Snapshot.MAX_DEPTH] = Math.max(depth, 0);
            stats[Snapshot.LEV] = 3;
            stats[Snapshot.MAX_LEV] = 3;
            stats[Snapshot.CHP] = 40;
            stats[Snapshot.MHP] = 40;
            stats[Snapshot.CSP] = 0;
            stats[Snapshot.MSP] = 0;
            stats[Snapshot.AU] = 100;
            stats[Snapshot.TURN] = turn;
            stats[Snapshot.FOOD] = 8000;
            stats[Snapshot.CLASS] = 0; // Warrior
            Arrays.fill(chars, ' ');
            Arrays.fill(attrs, (byte) 1);
            Arrays.fill(panelChars, ' ');
            Arrays.fill(panelAttrs, (byte) 1);
            // Standard Angband sidebar so ItemActions.waitsForCommand(s) is true
            putRow(1, "Human       ");
            putRow(3, "Warrior     ");
            putRow(4, "LEVEL      3");
            // Default: no visible monsters in MONLIST
            putPanelRow(Snapshot.MONLIST, 0, "You can see no monsters.");
            // Default: fueled torch equipped (Angband 4.2 exact 17-char label prefix)
            putPanelRow(Snapshot.EQUIP, 0, "a) Wielding      a Dagger (1d4) (+0,+0)");
            putPanelRow(Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (3500 turns)");
            // Default: 2 rations of food in pack
            putPanelRow(Snapshot.INVEN, 1, "a) 2 Rations of Food                                  1.6 lb");
        }

        SnapBuilder stat(int idx, int val) {
            stats[idx] = val;
            return this;
        }

        SnapBuilder putRow(int y, String text) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                chars[y * Snapshot.COLS + x] = x < text.length() ? text.charAt(x) : ' ';
            }
            return this;
        }

        SnapBuilder putPanelRow(int panel, int y, String text) {
            int base = panel * Snapshot.CELLS + y * Snapshot.COLS;
            for (int x = 0; x < Snapshot.COLS; x++) {
                panelChars[base + x] = x < text.length() ? text.charAt(x) : ' ';
            }
            return this;
        }

        SnapBuilder clearPanel(int panel) {
            int base = panel * Snapshot.CELLS;
            Arrays.fill(panelChars, base, base + Snapshot.CELLS, ' ');
            return this;
        }

        SnapBuilder putMap(int vx, int vy, char ch) {
            int sx = FloorMemory.COL_MAP + vx;
            int sy = FloorMemory.ROW_MAP + vy;
            chars[sy * Snapshot.COLS + sx] = ch;
            attrs[sy * Snapshot.COLS + sx] = 1;
            if (ch == '@') {
                cx = sx;
                cy = sy;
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

    private static NavExecutor.Decision decide(NavExecutor exec, FloorMemory mem, Snapshot sc, int actions, int townActions) {
        return exec.decide(sc, mem, new TownMemory(), GearCatalog.parseCharContext(sc),
                actions, townActions, 0, false, true, false, 0);
    }

    @Test
    void dungeonMonsterInterruptCancelsExploreOnFirstTick() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Turn 10: safe corridor with unexplored frontier to the east
        Snapshot s1 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@..... ",
                        "########")
                .build();
        mem.update(s1, off);
        NavExecutor.Decision d1 = decide(exec, mem, s1, 1, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.EXPLORE, d1.skill());
        assertArrayEquals(new int[] {'6'}, d1.keys());
        assertEquals(0, exec.interruptCount());

        // Turn 11: monster appears in MONLIST and viewport -> immediate 1-tick interrupt!
        Snapshot s2 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "########",
                        "#.@...k ",
                        "########")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "k Small kobold                                                 0 N 4 E")
                .build();
        mem.update(s2, off);
        NavExecutor.Decision d2 = decide(exec, mem, s2, 2, 0);
        assertNull(d2, "Visible dungeon monster must immediately hand control to BcPolicyV2");
        assertNull(exec.activeSkill());
        assertEquals(1, exec.interruptCount());
    }

    @Test
    void townPassiveTownsfolkDoNotInterruptButAdjacentCutpurseOrHpDropDoes() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 0, 0);

        // Town with General Store '1' and distant Aimless merchant at distance 5 (0 food -> wants General Store)
        Snapshot s1 = new SnapBuilder(0, 1)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.AU, 50)
                .putMapLines(0, 0,
                        "############",
                        "#@....t...1#",
                        "#..........#",
                        "############")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "t Aimless merchant                                             0 N 5 E")
                .build();
        mem.update(s1, off);
        NavExecutor.Decision d1 = decide(exec, mem, s1, 1, 1);
        assertNotNull(d1, "Distant passive townsfolk must NOT interrupt town shopping");
        assertEquals(NavSkill.TOWN_SHOP_0, d1.skill());

        // Distant Cutpurse at distance 4 -> still does NOT interrupt (BFS routes around it)
        Snapshot s2 = new SnapBuilder(0, 2)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.AU, 50)
                .putMapLines(0, 0,
                        "############",
                        "#.@...t...1#",
                        "#..........#",
                        "############")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "t Cutpurse                                                     0 N 4 E")
                .build();
        mem.update(s2, off);
        NavExecutor.Decision d2 = decide(exec, mem, s2, 2, 2);
        assertNotNull(d2, "Non-adjacent town enemy should not interrupt");
        assertEquals(NavSkill.TOWN_SHOP_0, d2.skill());

        // Adjacent Cutpurse (distance 1) -> immediate 1-tick interrupt!
        Snapshot s3 = new SnapBuilder(0, 3)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.AU, 50)
                .putMapLines(0, 0,
                        "############",
                        "#..@t.....1#",
                        "#..........#",
                        "############")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "t Cutpurse                                                     0 N 1 E")
                .build();
        mem.update(s3, off);
        NavExecutor.Decision d3 = decide(exec, mem, s3, 3, 3);
        assertNull(d3, "Adjacent aggressive town enemy must immediately interrupt to BcPolicyV2");
        assertEquals(1, exec.interruptCount());

        // Town CHP drop (even with only passive merchant) -> immediate interrupt + 3-action cooldown
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        FloorMemory mem2 = new FloorMemory();
        mem2.update(s1, off);
        assertNotNull(decide(exec2, mem2, s1, 1, 1));

        Snapshot sDrop = new SnapBuilder(0, 2)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.AU, 50)
                .stat(Snapshot.CHP, 35)
                .stat(Snapshot.MHP, 40)
                .putMapLines(0, 0,
                        "############",
                        "#.@...t...1#",
                        "#..........#",
                        "############")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "t Aimless merchant                                             0 N 4 E")
                .build();
        mem2.update(sDrop, off);
        assertNull(decide(exec2, mem2, sDrop, 2, 2), "CHP drop in town must interrupt immediately");
        // Cooldown holds tactical for 3 subsequent frames
        for (int k = 0; k < NavExecutor.UNSEEN_THREAT_COOLDOWN; k++) {
            Snapshot sCool = new SnapBuilder(0, 3 + k)
                    .clearPanel(Snapshot.INVEN)
                    .stat(Snapshot.AU, 50)
                    .stat(Snapshot.CHP, 35)
                    .stat(Snapshot.MHP, 40)
                    .putMapLines(0, 0,
                            "############",
                            "#.@...t...1#",
                            "#..........#",
                            "############")
                    .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                    .putPanelRow(Snapshot.MONLIST, 1, "t Aimless merchant                                             0 N 4 E")
                    .build();
            mem2.update(sCool, off);
            assertNull(decide(exec2, mem2, sCool, 3 + k, 3 + k));
        }
    }

    @Test
    void zeroFoodHungryRoutesToUpStairsWhereasWithFoodYieldsToEat() {
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Case 1: 0 food + Hungry + known '<' -> must NOT yield to BcPolicyV2; must route GOTO_UP_STAIRS
        FloorMemory mem0 = new FloorMemory();
        NavExecutor exec0 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot s0 = new SnapBuilder(2, 50)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 1200)
                .putRow(Snapshot.ROWS - 1, "Hungry                                        100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem0.update(s0, off);
        NavExecutor.Decision d0 = decide(exec0, mem0, s0, 10, 0);
        assertNotNull(d0, "0 food + Hungry must NOT yield to BcPolicyV2 to starve");
        assertEquals(NavSkill.GOTO_UP_STAIRS, d0.skill());
        assertArrayEquals(new int[] {'4'}, d0.keys());

        // Case 2: 1 Ration of Food + Hungry -> must yield to BcPolicyV2 so it eats!
        FloorMemory mem1 = new FloorMemory();
        NavExecutor exec1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot s1 = new SnapBuilder(2, 50)
                .clearPanel(Snapshot.INVEN)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Ration of Food                                   0.8 lb")
                .stat(Snapshot.FOOD, 1200)
                .putRow(Snapshot.ROWS - 1, "Hungry                                        100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem1.update(s1, off);
        NavExecutor.Decision d1 = decide(exec1, mem1, s1, 10, 0);
        assertNull(d1, "1 Ration + Hungry must yield to BcPolicyV2 to eat");
    }

    @Test
    void failedMoveMarksCellBlockedAfterTwoAttemptsAndRoutesAround() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Two routes to '>': short upper route (x=2,y=1) and lower detour (y=2)
        Snapshot s = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@.>.#",
                        "#....#",
                        "######")
                .build();
        // Force '>' directly east at (13,11), '@' at (11,11), step east is (12,11)
        mem.update(s, off);
        NavExecutor.Decision d1 = decide(exec, mem, s, 1, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, d1.skill());
        assertArrayEquals(new int[] {'6'}, d1.keys()); // tries moving to (12,11)

        // Attempt 1 failed (player stayed at 11,11, turn advanced)
        Snapshot sFail1 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "######",
                        "#@.>.#",
                        "#....#",
                        "######")
                .build();
        mem.update(sFail1, off);
        NavExecutor.Decision d2 = decide(exec, mem, sFail1, 2, 0);
        assertNotNull(d2);
        assertFalse(mem.isBlocked(12, 11), "Should allow 2nd attempt before marking blocked");
        assertArrayEquals(new int[] {'6'}, d2.keys());

        // Attempt 2 failed -> (12,11) marked blocked, BFS detours south-east ('3' or '2') around it!
        Snapshot sFail2 = new SnapBuilder(1, 12)
                .putMapLines(0, 0,
                        "######",
                        "#@.>.#",
                        "#....#",
                        "######")
                .build();
        mem.update(sFail2, off);
        NavExecutor.Decision d3 = decide(exec, mem, sFail2, 3, 0);
        assertNotNull(d3);
        assertTrue(mem.isBlocked(12, 11), "Cell must be marked blocked after 2 failed MOVE attempts");
        assertEquals(1, exec.blockedCount());
        assertTrue(d3.keys()[0] == '2' || d3.keys()[0] == '3',
                "Should detour around blocked (12,11), got key=" + (char) d3.keys()[0]);
    }

    @Test
    void lockedOpenDoorAllowsSixTurnAdvancingTriesThenBlocksAndTurnlessNoOpBlocksImmediately() {
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Case 1: Turn-advancing stuck door -> 6 attempts then blocked
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        for (int t = 0; t < NavExecutor.MAX_DOOR_FAILS; t++) {
            Snapshot s = new SnapBuilder(1, 10 + t)
                    .putMapLines(0, 0,
                            "######",
                            "#@+.. ",
                            "#.#..#",
                            "######")
                    .build();
            mem.update(s, off);
            NavExecutor.Decision d = decide(exec, mem, s, 1 + t, 0);
            assertNotNull(d);
            assertEquals(NavSkill.EXPLORE, d.skill());
            assertArrayEquals(new int[] {'o', '6'}, d.keys());
            assertFalse(mem.isBlocked(12, 11));
        }
        // After 6th attempt still closed at turn 16 -> mark blocked!
        Snapshot sAfter6 = new SnapBuilder(1, 10 + NavExecutor.MAX_DOOR_FAILS)
                .putMapLines(0, 0,
                        "######",
                        "#@+.. ",
                        "#.#..#",
                        "######")
                .build();
        mem.update(sAfter6, off);
        decide(exec, mem, sAfter6, 20, 0);
        assertTrue(mem.isBlocked(12, 11), "Locked door must be marked blocked after 6 failed turn-advancing attempts");
        assertEquals(1, exec.blockedCount());

        // Case 2: Turnless no-op on OPEN_DOOR -> marked blocked immediately on next frame
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot st1 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@+.. ",
                        "######")
                .build();
        mem2.update(st1, off);
        NavExecutor.Decision dt1 = decide(exec2, mem2, st1, 1, 0);
        assertArrayEquals(new int[] {'o', '6'}, dt1.keys());

        // Same turn (turnless no-op)
        mem2.update(st1, off);
        decide(exec2, mem2, st1, 2, 0);
        assertTrue(mem2.isBlocked(12, 11), "Turnless OPEN_DOOR no-op must mark door blocked immediately");
    }

    @Test
    void fetchLootIgnoresTileOnArrival() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Potion '!' at (12, 11), player at (11, 11)
        Snapshot s1 = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "######",
                        "#@!..#",
                        "######")
                .build();
        mem.update(s1, off);
        NavExecutor.Decision d1 = decide(exec, mem, s1, 1, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.FETCH_LOOT, d1.skill());
        assertArrayEquals(new int[] {'6'}, d1.keys());

        // Next turn: '@' arrived on (12, 11)
        Snapshot s2 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "######",
                        "#.@..#",
                        "######")
                .build();
        mem.update(s2, off);
        decide(exec, mem, s2, 2, 0);
        assertTrue(mem.isLootIgnored(12, 11), "Loot tile must be marked ignored on arrival to prevent loops");
    }

    @Test
    void safeRestEmitsREnterAndRespectsCooldown() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Low HP (25/40 = 62.5% -> above 55% heal-potion handoff, below 75% rest threshold), plenty of food/light
        Snapshot s1 = new SnapBuilder(1, 100)
                .stat(Snapshot.CHP, 25)
                .stat(Snapshot.MHP, 40)
                .stat(Snapshot.FOOD, 6000)
                .putMapLines(0, 0,
                        "######",
                        "#@... ",
                        "######")
                .build();
        mem.update(s1, off);
        NavExecutor.Decision d1 = decide(exec, mem, s1, 10, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.SAFE_REST, d1.skill());
        assertArrayEquals(new int[] {'R', Keys.ENTER}, d1.keys());

        // 50 game-turn units (5 player turns) / 2 actions later, still 25/40 HP -> rest on cooldown, falls through to EXPLORE
        Snapshot s2 = new SnapBuilder(1, 150)
                .stat(Snapshot.CHP, 25)
                .stat(Snapshot.MHP, 40)
                .stat(Snapshot.FOOD, 5990)
                .putMapLines(0, 0,
                        "######",
                        "#@... ",
                        "######")
                .build();
        mem.update(s2, off);
        NavExecutor.Decision d2 = decide(exec, mem, s2, 12, 0);
        assertNotNull(d2);
        assertEquals(NavSkill.EXPLORE, d2.skill(), "SAFE_REST must respect cooldown");

        // After >= 150 game-turn units (15 player turns) and >= 10 actions -> rest allowed again
        Snapshot s3 = new SnapBuilder(1, 260)
                .stat(Snapshot.CHP, 25)
                .stat(Snapshot.MHP, 40)
                .stat(Snapshot.FOOD, 5950)
                .putMapLines(0, 0,
                        "######",
                        "#@... ",
                        "######")
                .build();
        mem.update(s3, off);
        NavExecutor.Decision d3 = decide(exec, mem, s3, 25, 0);
        assertNotNull(d3);
        assertEquals(NavSkill.SAFE_REST, d3.skill());
    }

    @Test
    void searchDeadEndRespectsPerTileAndPerFloorCaps() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Sealed 1-tile room with no frontiers and no stairs
        Snapshot s = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "###",
                        "#@#",
                        "###")
                .build();
        mem.update(s, off);

        // Search 1 & Search 2 succeed on tile (11, 11)
        NavExecutor.Decision d1 = decide(exec, mem, s, 1, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.SEARCH_DEAD_END, d1.skill());
        assertArrayEquals(new int[] {'s'}, d1.keys());
        assertEquals(1, mem.searchCountAt(11, 11));

        Snapshot s2 = new SnapBuilder(1, 11)
                .putMapLines(0, 0,
                        "###",
                        "#@#",
                        "###")
                .build();
        mem.update(s2, off);
        NavExecutor.Decision d2 = decide(exec, mem, s2, 2, 0);
        assertNotNull(d2);
        assertEquals(NavSkill.SEARCH_DEAD_END, d2.skill());
        assertEquals(2, mem.searchCountAt(11, 11));

        // 3rd call on same tile: per-tile cap (2) reached -> falls back to TACTICAL (null)
        Snapshot s3 = new SnapBuilder(1, 12)
                .putMapLines(0, 0,
                        "###",
                        "#@#",
                        "###")
                .build();
        mem.update(s3, off);
        assertNull(decide(exec, mem, s3, 3, 0), "Per-tile search cap (2) must stop repeated searching");

        // Per-floor cap (20) test in a long sealed corridor
        FloorMemory memLong = new FloorMemory();
        NavExecutor execLong = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sLong = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "################",
                        "#@.............#",
                        "################")
                .build();
        memLong.update(sLong, off);
        // Simulate 20 searches already recorded on floor
        for (int i = 0; i < NavExecutor.MAX_SEARCHES_PER_FLOOR; i++) {
            memLong.recordSearch(new GridPos(11 + (i % 10), 11));
        }
        assertNull(decide(execLong, memLong, sLong, 30, 0),
                "Per-floor search cap (20) must disable SEARCH_DEAD_END");
    }

    @Test
    void navSkillAndNavModeHelpers() {
        assertEquals(NavMode.OFF, NavMode.parse("off"));
        assertEquals(NavMode.UNSTICK, NavMode.parse("unstick"));
        assertEquals(NavMode.RULE_HYBRID, NavMode.parse("rule-hybrid"));
        for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
            NavSkill sk = NavSkill.townShop(st);
            assertTrue(sk.isTownShop());
            assertEquals(st, sk.townStoreType());
        }
        assertEquals(-1, NavSkill.EXPLORE.townStoreType());
        assertFalse(NavSkill.TACTICAL.isNavigation());
    }

    @Test
    void acuteSelfCareHandoffForFuelAndPoison() {
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Zero-fuel torch + spare Wooden Torch in pack -> yields to BcPolicyV2 to refuel/swap
        FloorMemory mem1 = new FloorMemory();
        NavExecutor exec1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sFuel = new SnapBuilder(1, 50)
                .putPanelRow(Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (0 turns)")
                .putPanelRow(Snapshot.INVEN, 2, "b) a Wooden Torch (5000 turns)                        2.2 lb")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem1.update(sFuel, off);
        assertNull(decide(exec1, mem1, sFuel, 10, 0),
                "0-fuel light with matching fuel in pack must yield to BcPolicyV2");

        // Poisoned + Neutralize Poison in pack -> yields to BcPolicyV2
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sPoisWithCure = new SnapBuilder(1, 50)
                .putPanelRow(Snapshot.INVEN, 2, "b) a Potion of Neutralize Poison                      0.4 lb")
                .putRow(Snapshot.ROWS - 1, "Poisoned                                      50 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem2.update(sPoisWithCure, off);
        assertNull(decide(exec2, mem2, sPoisWithCure, 10, 0),
                "Poisoned with Neutralize Poison in pack must yield to BcPolicyV2");

        // Prompt open (Row 0 asks "Direction?") -> waitsForCommand false -> returns null
        FloorMemory mem3 = new FloorMemory();
        NavExecutor exec3 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sPrompt = new SnapBuilder(1, 50)
                .putRow(0, "Direction (Escape to cancel)?")
                .putRow(4, "             ") // no sidebar -> waitsForCommand false
                .putMapLines(0, 0,
                        "########",
                        "#@..... ",
                        "########")
                .build();
        mem3.update(sPrompt, off);
        assertNull(decide(exec3, mem3, sPrompt, 10, 0),
                "Prompt screen must hand off immediately to BcPolicyV2");
    }

    @Test
    void repeatMonsterInterruptOnSameTileBreaksFetchLootPeekABooLoop() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Action 1: FETCH_LOOT steps east toward '!' at (14, 11)
        Snapshot sSafe1 = new SnapBuilder(1, 100)
                .putMapLines(0, 0,
                        "########",
                        "#@..!..#",
                        "########")
                .build();
        mem.update(sSafe1, off);
        NavExecutor.Decision d1 = decide(exec, mem, sSafe1, 1, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.FETCH_LOOT, d1.skill());

        // Action 2: Monster appears at (12, 11) -> 1st interrupt
        Snapshot sMon1 = new SnapBuilder(1, 110)
                .putMapLines(0, 0,
                        "########",
                        "#.@.!k.#",
                        "########")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "k Small kobold                                                 0 N 3 E")
                .build();
        mem.update(sMon1, off);
        assertNull(decide(exec, mem, sMon1, 2, 0));
        assertFalse(mem.isLootIgnored(14, 11), "1st interrupt should not ignore loot yet");

        // Action 3: BcPolicyV2 stepped back to (11, 11), monster out of LOS -> FETCH_LOOT steps back east
        Snapshot sSafe2 = new SnapBuilder(1, 120)
                .putMapLines(0, 0,
                        "########",
                        "#@..!..#",
                        "########")
                .build();
        mem.update(sSafe2, off);
        NavExecutor.Decision d3 = decide(exec, mem, sSafe2, 3, 0);
        assertNotNull(d3);
        assertEquals(NavSkill.FETCH_LOOT, d3.skill());

        // Action 4: Stepped back onto (12, 11) and hit 2nd monster interrupt on same tile -> ignores loot + cooldown!
        Snapshot sMon2 = new SnapBuilder(1, 130)
                .putMapLines(0, 0,
                        "########",
                        "#.@.!k.#",
                        "########")
                .putPanelRow(Snapshot.MONLIST, 0, "You can see 1 monster:")
                .putPanelRow(Snapshot.MONLIST, 1, "k Small kobold                                                 0 N 3 E")
                .build();
        mem.update(sMon2, off);
        assertNull(decide(exec, mem, sMon2, 4, 0));
        assertTrue(mem.isLootIgnored(14, 11), "Repeated monster interrupt on same tile must ignore contested loot");
    }

    @Test
    void starvationHpDrainTicksDoNotParalyzeGuard2AndAllowRecallUpStairsAndTownShop() {
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Case 1: Starving (food=60, 0 food items) on depth=2 with Recall scroll -> reads Recall immediately,
        // and subsequent starvation HP-drain tick (40 -> 36) while Recall ticks does NOT trigger Guard 2!
        FloorMemory mem1 = new FloorMemory();
        NavExecutor exec1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sStarve1 = new SnapBuilder(2, 100)
                .clearPanel(Snapshot.INVEN)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Scroll of Word of Recall                         0.5 lb")
                .stat(Snapshot.FOOD, 60)
                .stat(Snapshot.CHP, 40)
                .stat(Snapshot.MHP, 40)
                .putRow(Snapshot.ROWS - 1, "Starving                                      100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem1.update(sStarve1, off);
        NavExecutor.Decision d1 = decide(exec1, mem1, sStarve1, 10, 0);
        assertNotNull(d1, "Starving on depth=2 with Recall must immediately activate Recall");
        assertEquals(NavSkill.GOTO_UP_STAIRS, d1.skill());
        assertArrayEquals(new int[] {'r', 'a'}, d1.keys());

        // Next turn: starvation drains 4 HP (40 -> 36), Recall status is active -> must wait '5', NOT interrupt!
        Snapshot sStarve2 = new SnapBuilder(2, 110)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 50)
                .stat(Snapshot.CHP, 36)
                .stat(Snapshot.MHP, 40)
                .putRow(Snapshot.ROWS - 1, "Starving Recall                               100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem1.update(sStarve2, off);
        NavExecutor.Decision d2 = decide(exec1, mem1, sStarve2, 11, 0);
        assertNotNull(d2, "Pure starvation HP drain while Recalling must NOT trigger Guard 2 paralysis");
        assertEquals(NavSkill.GOTO_UP_STAIRS, d2.skill());
        assertArrayEquals(new int[] {'5'}, d2.keys());

        // Case 2: Starving on depth=2 with NO Recall scroll -> starvation HP drain does NOT stop GOTO_UP_STAIRS!
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sWalk1 = new SnapBuilder(2, 100)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 60)
                .stat(Snapshot.CHP, 40)
                .stat(Snapshot.MHP, 40)
                .putRow(Snapshot.ROWS - 1, "Starving                                      100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<..@.. ",
                        "########")
                .build();
        mem2.update(sWalk1, off);
        NavExecutor.Decision w1 = decide(exec2, mem2, sWalk1, 10, 0);
        assertNotNull(w1);
        assertEquals(NavSkill.GOTO_UP_STAIRS, w1.skill());
        assertArrayEquals(new int[] {'4'}, w1.keys());

        Snapshot sWalk2 = new SnapBuilder(2, 110)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 50)
                .stat(Snapshot.CHP, 35)
                .stat(Snapshot.MHP, 40)
                .putRow(Snapshot.ROWS - 1, "Starving                                      100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<.@... ",
                        "########")
                .build();
        mem2.update(sWalk2, off);
        NavExecutor.Decision w2 = decide(exec2, mem2, sWalk2, 11, 0);
        assertNotNull(w2, "Starvation HP drain must NOT paralyze sprint to '<'");
        assertEquals(NavSkill.GOTO_UP_STAIRS, w2.skill());
        assertArrayEquals(new int[] {'4'}, w2.keys());

        // Case 3: Starving + unseen-threat message ("It hits you.") -> Guard 2 MUST still interrupt!
        Snapshot sUnseenHit = new SnapBuilder(2, 120)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 45)
                .stat(Snapshot.CHP, 32)
                .stat(Snapshot.MHP, 40)
                .putRow(0, "It hits you.")
                .putRow(Snapshot.ROWS - 1, "Starving                                      100 ft")
                .putMapLines(0, 0,
                        "########",
                        "#<.@... ",
                        "########")
                .build();
        mem2.update(sUnseenHit, off);
        assertNull(decide(exec2, mem2, sUnseenHit, 12, 0),
                "Unseen monster hit while starving must still immediately interrupt Guard 2");

        // Case 4: Starving with low HP (12/40) just arrived in Town with 50 AU -> sprints straight to General Store!
        FloorMemory memTown = new FloorMemory();
        NavExecutor execTown = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sTownStarve = new SnapBuilder(0, 200)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 30)
                .stat(Snapshot.CHP, 12)
                .stat(Snapshot.MHP, 40)
                .stat(Snapshot.AU, 50)
                .putRow(Snapshot.ROWS - 1, "Starving                                      Town")
                .putMapLines(0, 0,
                        "##########",
                        "#@..1...>#",
                        "##########")
                .build();
        memTown.update(sTownStarve, new PanelOffset(true, 0, 0));
        NavExecutor.Decision dTown = decide(execTown, memTown, sTownStarve, 20, 1);
        assertNotNull(dTown, "Starving in Town with gold must sprint to General Store even below 50% HP");
        assertEquals(NavSkill.TOWN_SHOP_0, dTown.skill());
    }

    @Test
    void bidirectionalWordOfRecallCoversFinishedFloorsLootLowStockTownReturnAndPrompts() {
        PanelOffset off = new PanelOffset(true, 10, 10);

        // 1. Finished depth=2 floor, under-leveled Mage (clvl 4 < minDescentLevel 5 for d=3) with 400 AU
        //    and 1 Scroll of Word of Recall -> Recalls to Town (instead of walking '<')
        FloorMemory mem1 = new FloorMemory();
        NavExecutor exec1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sMageRich = new SnapBuilder(2, 500)
                .stat(Snapshot.CLASS, 1) // Mage
                .stat(Snapshot.LEV, 4)
                .stat(Snapshot.AU, 400)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 3 Potions of Cure Light Wounds                     1.2 lb")
                .putPanelRow(Snapshot.INVEN, 3, "c) 3 Scrolls of Phase Door                            1.5 lb")
                .putPanelRow(Snapshot.INVEN, 4, "d) a Scroll of Word of Recall                         0.5 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem1.update(sMageRich, off);
        NavExecutor.Decision dRich = decide(exec1, mem1, sMageRich, 100, 0);
        assertNotNull(dRich);
        assertEquals(NavSkill.GOTO_UP_STAIRS, dRich.skill());
        assertArrayEquals(new int[] {'r', 'd'}, dRich.keys(),
                "Finished floor + should not descend + enough money must use Word of Recall");

        // Cooldown prevents double-reading Recall on the immediately following frame even if Recall status absent
        Snapshot sMageCooldown = new SnapBuilder(2, 510)
                .stat(Snapshot.CLASS, 1)
                .stat(Snapshot.LEV, 4)
                .stat(Snapshot.AU, 400)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 3 Potions of Cure Light Wounds                     1.2 lb")
                .putPanelRow(Snapshot.INVEN, 3, "c) 3 Scrolls of Phase Door                            1.5 lb")
                .putPanelRow(Snapshot.INVEN, 4, "d) a Scroll of Word of Recall                         0.5 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem1.update(sMageCooldown, off);
        NavExecutor.Decision dCool = decide(exec1, mem1, sMageCooldown, 101, 0);
        assertNotNull(dCool);
        assertFalse(dCool.keys().length == 2 && dCool.keys()[0] == 'r',
                "Recall cooldown must prevent double-reading and cancelling Recall");

        // 2. Same finished depth=2 floor, under-leveled Mage, POOR (60 AU), healthy stocks, 0 sellable loot
        //    -> preserves '<' (GOTO_UP_STAIRS) to farm L1 instead of wasting Recall!
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sMagePoor = new SnapBuilder(2, 500)
                .stat(Snapshot.CLASS, 1) // Mage
                .stat(Snapshot.LEV, 4)
                .stat(Snapshot.AU, 60)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 3 Potions of Cure Light Wounds                     1.2 lb")
                .putPanelRow(Snapshot.INVEN, 3, "c) 3 Scrolls of Phase Door                            1.5 lb")
                .putPanelRow(Snapshot.INVEN, 4, "d) a Scroll of Word of Recall                         0.5 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem2.update(sMagePoor, off);
        NavExecutor.Decision dPoor = decide(exec2, mem2, sMagePoor, 100, 0);
        assertNotNull(dPoor);
        assertEquals(NavSkill.GOTO_UP_STAIRS, dPoor.skill());
        assertArrayEquals(new int[] {'4'}, dPoor.keys(),
                "Poor, well-stocked under-leveled char with no loot should climb '<' rather than waste Recall");

        // 3. Finished depth=2 floor, ready Warrior carrying 2 unknown {??} items + 250 AU -> uses Recall to sell/ID!
        FloorMemory mem3 = new FloorMemory();
        NavExecutor exec3 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sLoot = new SnapBuilder(2, 500)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.LEV, 5)
                .stat(Snapshot.AU, 250)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 3 Potions of Cure Light Wounds                     1.2 lb")
                .putPanelRow(Snapshot.INVEN, 3, "c) 3 Scrolls of Phase Door                            1.5 lb")
                .putPanelRow(Snapshot.INVEN, 4, "d) a Scroll of Word of Recall                         0.5 lb")
                .putPanelRow(Snapshot.INVEN, 5, "e) a Long Sword (2d5) {??}                           13.0 lb")
                .putPanelRow(Snapshot.INVEN, 6, "f) Chain Mail (-2) [32] {??}                         22.0 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem3.update(sLoot, off);
        NavExecutor.Decision dLoot = decide(exec3, mem3, sLoot, 100, 0);
        assertNotNull(dLoot);
        assertArrayEquals(new int[] {'r', 'd'}, dLoot.keys(),
                "Finished floor with unknown/valuable loot to sell must use Word of Recall");

        // 4. Finished depth=2 floor, ready Warrior with low essential stock (1 ration) + 200 AU -> uses Recall!
        FloorMemory mem4 = new FloorMemory();
        NavExecutor exec4 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sLowStock = new SnapBuilder(2, 500)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.LEV, 5)
                .stat(Snapshot.AU, 200)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Ration of Food                                   0.8 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 3 Potions of Cure Light Wounds                     1.2 lb")
                .putPanelRow(Snapshot.INVEN, 3, "c) 3 Scrolls of Phase Door                            1.5 lb")
                .putPanelRow(Snapshot.INVEN, 4, "d) a Scroll of Word of Recall                         0.5 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem4.update(sLowStock, off);
        NavExecutor.Decision dLow = decide(exec4, mem4, sLowStock, 100, 0);
        assertNotNull(dLow);
        assertArrayEquals(new int[] {'r', 'd'}, dLow.keys(),
                "Finished floor with low essential stocks + gold must use Word of Recall");

        // 5. Depth 1 NEVER uses Word of Recall (walks '<' to Town for free)
        FloorMemory memD1 = new FloorMemory();
        NavExecutor execD1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sDepth1 = new SnapBuilder(1, 500)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.FOOD, 1200)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Scroll of Word of Recall                         0.5 lb")
                .putRow(Snapshot.ROWS - 1, "Hungry                                         50 ft")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        memD1.update(sDepth1, off);
        NavExecutor.Decision dD1 = decide(execD1, memD1, sDepth1, 100, 0);
        assertNotNull(dD1);
        assertArrayEquals(new int[] {'4'}, dD1.keys(), "Depth 1 must climb '<' for free instead of wasting Recall");

        // 6. Town -> Deep Dungeon Recall at maxDepth=2 once shopping finishes:
        //    - With 2 Recall scrolls -> reads Recall ('r'), then waits '5' while Recall ticks!
        //    - With only 1 Recall scroll -> walks to '>' instead (never strands agent deep with 0 recalls!)
        FloorMemory memTown = new FloorMemory();
        NavExecutor execTown = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset townOff = new PanelOffset(true, 0, 0);
        Snapshot sTownTwoRec = new SnapBuilder(0, 600)
                .stat(Snapshot.MAX_DEPTH, 2)
                .stat(Snapshot.LEV, 3)
                .stat(Snapshot.AU, 10)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) 2 Scrolls of Word of Recall                        1.0 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#@.1....>#",
                        "#........#",
                        "##########")
                .build();
        memTown.update(sTownTwoRec, townOff);
        NavExecutor.Decision dTownRec = decide(execTown, memTown, sTownTwoRec, 200, 10);
        assertNotNull(dTownRec);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, dTownRec.skill());
        assertArrayEquals(new int[] {'r', 'b'}, dTownRec.keys(),
                "Town with maxDepth>=2 and 2 Recalls must activate Word of Recall instead of walking to '>'");

        // While Recall ticks in Town -> waits '5' without walking onto '>'
        Snapshot sTownWait = new SnapBuilder(0, 610)
                .stat(Snapshot.MAX_DEPTH, 2)
                .stat(Snapshot.LEV, 3)
                .stat(Snapshot.AU, 10)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) a Scroll of Word of Recall                         0.5 lb")
                .putRow(Snapshot.ROWS - 1, "Recall                                        Town")
                .putMapLines(0, 0,
                        "##########",
                        "#@.1....>#",
                        "#........#",
                        "##########")
                .build();
        memTown.update(sTownWait, townOff);
        NavExecutor.Decision dWait = decide(execTown, memTown, sTownWait, 201, 11);
        assertNotNull(dWait);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, dWait.skill());
        assertArrayEquals(new int[] {'5'}, dWait.keys());

        // Town with only 1 Recall scroll (no Rod/Spell) -> walks to '>' instead of stranding deep
        FloorMemory memTown1 = new FloorMemory();
        NavExecutor execTown1 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sTownOneRec = new SnapBuilder(0, 600)
                .stat(Snapshot.MAX_DEPTH, 2)
                .stat(Snapshot.LEV, 3)
                .stat(Snapshot.AU, 10)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) a Scroll of Word of Recall                         0.5 lb")
                .putMapLines(0, 0,
                        "##########",
                        "#@.1....>#",
                        "#........#",
                        "##########")
                .build();
        memTown1.update(sTownOneRec, townOff);
        NavExecutor.Decision dTownWalk = decide(execTown1, memTown1, sTownOneRec, 200, 10);
        assertNotNull(dTownWalk);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, dTownWalk.skill());
        assertTrue(dTownWalk.keys().length == 1 && dTownWalk.keys()[0] >= '1' && dTownWalk.keys()[0] <= '9',
                "Town with only 1 Recall scroll must walk to '>' instead of recalling and stranding deep");

        // 7. Recall key preference: Rod of Recall ('z') over Scroll ('r'), charging Rod falls back to Scroll
        Snapshot sRodAndScroll = new SnapBuilder(2, 700)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Scroll of Word of Recall                         0.5 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) a Rod of Recall                                    1.5 lb")
                .build();
        assertArrayEquals(new int[] {'z', 'b'},
                NavExecutor.findRecallKeys(sRodAndScroll, PackInfo.fromSnapshot(sRodAndScroll)));

        Snapshot sChargingRod = new SnapBuilder(2, 700)
                .putPanelRow(Snapshot.INVEN, 1, "a) a Scroll of Word of Recall                         0.5 lb")
                .putPanelRow(Snapshot.INVEN, 2, "b) a Rod of Recall (charging)                         1.5 lb")
                .build();
        assertArrayEquals(new int[] {'r', 'a'},
                NavExecutor.findRecallKeys(sChargingRod, PackInfo.fromSnapshot(sChargingRod)));

        // 8. Confirmation prompts: "Set recall depth to current depth?" & "Word of Recall is already active"
        Snapshot sDepthPromptKeep = new SnapBuilder(2, 710)
                .stat(Snapshot.MAX_DEPTH, 4)
                .stat(Snapshot.LEV, 5)
                .putRow(0, "Set recall depth to current depth? [y/n]")
                .putMapLines(0, 0, "####", "#@.#", "####")
                .build();
        mem1.update(sDepthPromptKeep, off);
        NavExecutor.Decision dKeep = decide(exec1, mem1, sDepthPromptKeep, 300, 0);
        assertNotNull(dKeep);
        assertArrayEquals(new int[] {'n'}, dKeep.keys());

        Snapshot sDepthPromptReset = new SnapBuilder(2, 720)
                .stat(Snapshot.CLASS, 1) // Mage
                .stat(Snapshot.MAX_DEPTH, 6) // minDescentLevel(6, Mage) = 8
                .stat(Snapshot.LEV, 2)
                .putRow(0, "Set recall depth to current depth? [y/n]")
                .putMapLines(0, 0, "####", "#@.#", "####")
                .build();
        mem1.update(sDepthPromptReset, off);
        NavExecutor.Decision dReset = decide(exec1, mem1, sDepthPromptReset, 301, 0);
        assertNotNull(dReset);
        assertArrayEquals(new int[] {'y'}, dReset.keys());

        Snapshot sCancelPrompt = new SnapBuilder(2, 730)
                .putRow(0, "Word of Recall is already active.  Do you want to cancel it? [y/n]")
                .putMapLines(0, 0, "####", "#@.#", "####")
                .build();
        mem1.update(sCancelPrompt, off);
        NavExecutor.Decision dNoCancel = decide(exec1, mem1, sCancelPrompt, 302, 0);
        assertNotNull(dNoCancel);
        assertArrayEquals(new int[] {'n'}, dNoCancel.keys());
    }

    @Test
    void breederOutbreakWithNoStairsKnownRecallsFromFreshDepth2Floor() {
        PanelOffset off = new PanelOffset(true, 10, 10);
        String[] stockedInven = {
                "a) 4 Rations of Food                                  3.2 lb",
                "b) 3 Potions of Cure Light Wounds                     1.2 lb",
                "c) 3 Scrolls of Phase Door                            1.5 lb",
                "d) a Scroll of Word of Recall                         0.5 lb"
        };
        // ESP-only breeder sighting: row 0 stays "no monsters" (no Guard 3
        // interrupt), while BreederCatalog still counts 3 breeders toward
        // floorMaxBreeders via allDetectedTotal().
        FloorMemory memOutbreak = new FloorMemory();
        NavExecutor execOutbreak = new NavExecutor(NavMode.RULE_HYBRID);
        SnapBuilder outbreakBuilder = new SnapBuilder(2, 120)
                .stat(Snapshot.LEV, 4)
                .stat(Snapshot.MAX_LEV, 4)
                .putPanelRow(Snapshot.MONLIST, 0, "You can see no monsters.")
                .putPanelRow(Snapshot.MONLIST, 1, "")
                .putPanelRow(Snapshot.MONLIST, 2, "You are aware of 3 monsters:")
                .putPanelRow(Snapshot.MONLIST, 3, "w   3 giant white rats")
                .putMapLines(0, 0,
                        "########",
                        "#@..... ",
                        "########");
        for (int i = 0; i < stockedInven.length; i++) {
            outbreakBuilder.putPanelRow(Snapshot.INVEN, i + 1, stockedInven[i]);
        }
        Snapshot sOutbreak = outbreakBuilder.build();
        memOutbreak.update(sOutbreak, off);
        assertTrue(memOutbreak.summary(true).turnsOnFloor() < 600,
                "test floor must be fresh (turnsOnFloor < 600)");
        assertTrue(memOutbreak.summary(true).exploredTiles() < 350,
                "test floor must be fresh (exploredTiles < 350)");
        assertTrue(memOutbreak.maxBreedersOnFloor() >= 3,
                "ESP breeder sighting must set floorMaxBreeders >= 3");
        NavExecutor.Decision dOutbreak = decide(execOutbreak, memOutbreak, sOutbreak, 10, 0);
        assertNotNull(dOutbreak, "breeder outbreak with no stairs known must not hand off to TACTICAL");
        assertEquals(NavSkill.GOTO_UP_STAIRS, dOutbreak.skill());
        assertArrayEquals(new int[] {'r', 'd'}, dOutbreak.keys(),
                "breeder outbreak with neither < nor > known must Recall as anti-stall escape valve");

        // Identical setup except maxBreedersOnFloor == 0: must NOT Recall, explore instead.
        FloorMemory memControl = new FloorMemory();
        NavExecutor execControl = new NavExecutor(NavMode.RULE_HYBRID);
        SnapBuilder controlBuilder = new SnapBuilder(2, 120)
                .stat(Snapshot.LEV, 4)
                .stat(Snapshot.MAX_LEV, 4)
                .putPanelRow(Snapshot.MONLIST, 0, "You can see no monsters.")
                .putMapLines(0, 0,
                        "########",
                        "#@..... ",
                        "########");
        for (int i = 0; i < stockedInven.length; i++) {
            controlBuilder.putPanelRow(Snapshot.INVEN, i + 1, stockedInven[i]);
        }
        Snapshot sControl = controlBuilder.build();
        memControl.update(sControl, off);
        assertEquals(0, memControl.maxBreedersOnFloor());
        NavExecutor.Decision dControl = decide(execControl, memControl, sControl, 10, 0);
        assertNotNull(dControl);
        assertEquals(NavSkill.EXPLORE, dControl.skill(),
                "without a breeder outbreak the same fresh floor must explore, not Recall");
        assertFalse(dControl.keys().length == 2 && dControl.keys()[0] == 'r',
                "without a breeder outbreak the same fresh floor must not activate Recall");
    }

    @Test
    void recallWaitInTownStepsOffShopDoorInsteadOfReenteringStoreWithFive() {
        PanelOffset townOff = new PanelOffset(true, 0, 0);

        // Case 1: Known Alchemy Shop door ('5' at (3,1)) -> player steps onto (3,1), exits store,
        // Recall is now active while standing on SHOP_5 -> must step off ('2' south onto FLOOR), NOT '5'!
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sSeeShop = new SnapBuilder(0, 100)
                .stat(Snapshot.MAX_DEPTH, 4)
                .putMapLines(0, 0,
                        "########",
                        "###5####",
                        "#..@..>#",
                        "########")
                .build();
        mem.update(sSeeShop, townOff);
        assertEquals(FloorTile.SHOP_5, mem.terrainAt(3, 1));

        // Now '@' is standing ON Alchemy Shop door (3,1) with Recall ticking
        Snapshot sOnShop = new SnapBuilder(0, 110)
                .stat(Snapshot.MAX_DEPTH, 4)
                .putRow(Snapshot.ROWS - 1, "Recall                                        Town")
                .putMapLines(0, 0,
                        "########",
                        "###@####",
                        "#.....>#",
                        "########")
                .build();
        mem.update(sOnShop, townOff);
        assertEquals(FloorTile.SHOP_5, mem.terrainAt(3, 1), "Persistent SHOP_5 must remain beneath '@'");
        NavExecutor.Decision dStepOff = decide(exec, mem, sOnShop, 10, 5);
        assertNotNull(dStepOff);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, dStepOff.skill());
        assertArrayEquals(new int[] {'2'}, dStepOff.keys(),
                "While recalling on a Town shop door, NavExecutor must step off onto street floor instead of sending '5'");

        // Next turn: '@' is now on street FLOOR (3,2) -> safely waits '5'!
        Snapshot sOnFloor = new SnapBuilder(0, 120)
                .stat(Snapshot.MAX_DEPTH, 4)
                .putRow(Snapshot.ROWS - 1, "Recall                                        Town")
                .putMapLines(0, 0,
                        "########",
                        "###5####",
                        "#..@..>#",
                        "########")
                .build();
        mem.update(sOnFloor, townOff);
        NavExecutor.Decision dWait = decide(exec, mem, sOnFloor, 11, 6);
        assertNotNull(dWait);
        assertArrayEquals(new int[] {'5'}, dWait.keys(),
                "Once off the shop door on street FLOOR, safe Recall wait should emit '5'");

        // Case 2: Unmapped shop door (e.g. Phase Door landed directly on store door, terrain recorded as FLOOR)
        // -> after store visit callback / turnless '5', NavExecutor detects waitFailed and steps off!
        FloorMemory memUnmapped = new FloorMemory();
        NavExecutor execUnmapped = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sUnmapped = new SnapBuilder(0, 200)
                .stat(Snapshot.MAX_DEPTH, 4)
                .putRow(Snapshot.ROWS - 1, "Recall                                        Town")
                .putMapLines(0, 0,
                        "########",
                        "###@####",
                        "#.....>#",
                        "########")
                .build();
        memUnmapped.update(sUnmapped, townOff);
        // Simulate StoreController just exited the store without advancing game turn
        execUnmapped.onStoreVisited(StoreScreen.STORE_GENERAL, 100, 100, 20);
        NavExecutor.Decision dRecover = decide(execUnmapped, memUnmapped, sUnmapped, 21, 10);
        assertNotNull(dRecover);
        assertArrayEquals(new int[] {'2'}, dRecover.keys(),
                "Even on an unmapped shop door, storeEnteredSinceLastStep must trigger stepping off instead of '5'");
    }
}
