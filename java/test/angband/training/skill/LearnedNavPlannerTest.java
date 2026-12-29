package angband.training.skill;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.nav.FloorMemory;
import angband.training.nav.FloorSummary;
import angband.training.nav.NavContext;
import angband.training.nav.NavExecutor;
import angband.training.nav.NavMode;
import angband.training.nav.NavSkill;
import angband.training.nav.PackInfo;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LearnedNavPlannerTest {

    private static Snapshot makeTownSnap(int au, int townFood, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = 0;
        stats[Snapshot.MAX_DEPTH] = 1;
        stats[Snapshot.LEV] = 3;
        stats[Snapshot.MAX_LEV] = 3;
        stats[Snapshot.CHP] = 40;
        stats[Snapshot.MHP] = 40;
        stats[Snapshot.AU] = au;
        stats[Snapshot.TURN] = 100;
        stats[Snapshot.FOOD] = 8000;
        stats[Snapshot.RACE] = 0;
        stats[Snapshot.CLASS] = 0;

        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Warrior     ");
        putRow(chars, 4, "LEVEL      3");
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        putPanelRow(pchars, Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (3500 turns)");
        if (townFood > 0) {
            putPanelRow(pchars, Snapshot.INVEN, 1, "a) " + townFood + " Rations of Food   2.4 lb");
        }
        int cx = 0, cy = 0;
        for (int vy = 0; vy < mapLines.length; vy++) {
            for (int vx = 0; vx < mapLines[vy].length(); vx++) {
                char c = mapLines[vy].charAt(vx);
                int sx = FloorMemory.COL_MAP + vx;
                int sy = FloorMemory.ROW_MAP + vy;
                chars[sy * Snapshot.COLS + sx] = c;
                if (c == '@') {
                    cx = sx;
                    cy = sy;
                }
            }
        }
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static void putRow(char[] chars, int y, String s) {
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            chars[y * Snapshot.COLS + x] = s.charAt(x);
        }
    }

    private static void putPanelRow(char[] pchars, int panel, int y, String s) {
        int base = panel * Snapshot.CELLS + y * Snapshot.COLS;
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            pchars[base + x] = s.charAt(x);
        }
    }

    private static NavContext townCtx(Snapshot sc, FloorMemory floor, int townActions,
            boolean blockTownDive, int visitedMask, int blockedMask) {
        FloorSummary sum = floor.summary(true);
        PackInfo pack = PackInfo.fromSnapshot(sc);
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.TACTICAL.ordinal()] = true;
        legal[NavSkill.EXPLORE.ordinal()] = floor.routeToExplore(true).isFound();
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = floor.routeToDownStairs(true).isFound();
        for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
            legal[NavSkill.townShop(st).ordinal()] = floor.routeToTownStore(st, true).isFound();
        }
        return new NavContext(sc, floor, sum, new TownMemory(), GearCatalog.parseCharContext(sc),
                pack, legal, townActions, townActions, 0, false, true, blockTownDive,
                visitedMask, blockedMask, 0, false, false, -1);
    }

    @Test
    void blockTownDiveMasksGotoDownStairsEvenWithHighDownLogit() {
        Snapshot sc = makeTownSnap(80, 0,
                "############",
                "#1..2......#",
                "#......@..>#",
                "############");
        FloorMemory floor = new FloorMemory();
        floor.update(sc, new PanelOffset(true, 0, 0));

        // Adversarially score GOTO_DOWN_STAIRS = +100, TOWN_SHOP_0 = +1, TOWN_SHOP_1 = 0
        LearnedNavPlanner planner = new LearnedNavPlanner((feats, race, cls, mask) -> {
            assertFalse(mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()],
                    "blockTownDive must mask out GOTO_DOWN_STAIRS before scoring");
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 100f;
            logits[NavSkill.TOWN_SHOP_0.ordinal()] = 1f;
            logits[NavSkill.TOWN_SHOP_1.ordinal()] = 0f;
            return logits;
        }, 0.0, new Random(1));

        NavContext ctx = townCtx(sc, floor, 10, true, 0, 0);
        assertEquals(NavSkill.TOWN_SHOP_0, planner.choose(ctx));
    }

    @Test
    void visitedAndCooldownBlockedTownStoresAreDeduplicatedAndCapForcesExit() {
        Snapshot sc = makeTownSnap(80, 3,
                "############",
                "#1..2......#",
                "#......@..>#",
                "############");
        FloorMemory floor = new FloorMemory();
        floor.update(sc, new PanelOffset(true, 0, 0));

        // Model strongly prefers TOWN_SHOP_0 (+100), then TOWN_SHOP_1 (+50), then GOTO_DOWN_STAIRS (+1)
        LearnedNavPlanner planner = new LearnedNavPlanner((feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.TOWN_SHOP_0.ordinal()] = 100f;
            logits[NavSkill.TOWN_SHOP_1.ordinal()] = 50f;
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 1f;
            return logits;
        }, 0.0, new Random(1));

        // Store 0 already visited this trip -> must skip Store 0 and pick Store 1
        NavContext ctxVisited0 = townCtx(sc, floor, 15, false, 1 << StoreScreen.STORE_GENERAL, 0);
        assertEquals(NavSkill.TOWN_SHOP_1, planner.choose(ctxVisited0));

        // Store 0 visited AND Store 1 on door cooldown -> must skip both and pick GOTO_DOWN_STAIRS
        NavContext ctxBothBlocked = townCtx(sc, floor, 20, false,
                1 << StoreScreen.STORE_GENERAL, 1 << StoreScreen.STORE_ARMOR);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctxBothBlocked));

        // Town action cap (>= 100) -> forces GOTO_DOWN_STAIRS even when unvisited stores exist
        NavContext ctxCap = townCtx(sc, floor, 100, false, 0, 0);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctxCap));
    }

    @Test
    void navModeLearnedIntegratesWithNavExecutorAndInterruptsCleanly() {
        assertEquals(NavMode.LEARNED, NavMode.parse("learned"));

        FloorMemory floor = new FloorMemory();
        // Planner always prefers GOTO_DOWN_STAIRS when legal, else EXPLORE
        LearnedNavPlanner planner = new LearnedNavPlanner((feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 10f;
            logits[NavSkill.EXPLORE.ordinal()] = 5f;
            return logits;
        }, 0.0, new Random(1));
        NavExecutor exec = new NavExecutor(NavMode.LEARNED, planner);

        // Step 1: Town with only General Store & '>' known, blockTownDive=false -> picks GOTO_DOWN_STAIRS
        Snapshot s1 = makeTownSnap(80, 3,
                "############",
                "#1.....@..>#",
                "############");
        floor.update(s1, new PanelOffset(true, 0, 0));
        NavExecutor.Decision d1 = exec.decide(s1, floor, new TownMemory(),
                GearCatalog.parseCharContext(s1), 1, 1, 0, false, true, false, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, d1.skill());

        // Step 2: Low HP in town triggers immediate 1-tick interrupt -> returns null (TACTICAL)
        Snapshot sLowHp = makeTownSnap(80, 3,
                "############",
                "#1......@.>#",
                "############");
        // Simulate HP drop by creating a snapshot with CHP=10
        int[] stats = sLowHp.stats();
        stats[Snapshot.CHP] = 10;
        stats[Snapshot.TURN] = 110;
        // Build via NavExecutor's low-HP town interrupt check using a helper
        Snapshot sHurt = makeTownSnapWithHp(10, 40, 110,
                "############",
                "#1......@.>#",
                "############");
        floor.update(sHurt, new PanelOffset(true, 0, 0));
        NavExecutor.Decision d2 = exec.decide(sHurt, floor, new TownMemory(),
                GearCatalog.parseCharContext(sHurt), 2, 2, 0, false, true, false, 0);
        assertNull(d2, "HP drop must immediately interrupt learned navigation");
        assertTrue(exec.interruptCount() >= 1);
    }

    @Test
    void antiMunchkinGuardBlocksFreshHealthyUpBounceButAllowsOutOfFoodRetreat() {
        // Fresh L1 (turnsOnFloor=0, exploredTiles=24, frontier>0), healthy + 3 rations -> GOTO_UP_STAIRS masked out!
        Snapshot healthyFresh = makeDungeonSnap(1, 40, 40, 8000, 3,
                "##########",
                "#<..@.... ",
                "##########");
        FloorMemory floor1 = new FloorMemory();
        floor1.update(healthyFresh, new PanelOffset(true, 10, 10));
        FloorSummary sum1 = floor1.summary(true);
        PackInfo pack1 = PackInfo.fromSnapshot(healthyFresh);
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.EXPLORE.ordinal()] = true;
        legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctxHealthy = new NavContext(healthyFresh, floor1, sum1, new TownMemory(),
                GearCatalog.parseCharContext(healthyFresh), pack1, legal, 10, 0, 0, false, true, false,
                0, 0, 0, false, false, -1);
        boolean[] effHealthy = LearnedNavPlanner.effectiveLegalMask(ctxHealthy);
        assertFalse(effHealthy[NavSkill.GOTO_UP_STAIRS.ordinal()],
                "Healthy freshly-entered floor with frontier must block munchkin '<' bounce");
        assertTrue(effHealthy[NavSkill.EXPLORE.ordinal()]);

        // Same fresh L1, but 0 food & FOOD=1800 -> GOTO_UP_STAIRS MUST remain legal!
        Snapshot hungryFresh = makeDungeonSnap(1, 40, 40, 1800, 0,
                "##########",
                "#<..@.... ",
                "##########");
        FloorMemory floor2 = new FloorMemory();
        floor2.update(hungryFresh, new PanelOffset(true, 10, 10));
        FloorSummary sum2 = floor2.summary(true);
        PackInfo pack2 = PackInfo.fromSnapshot(hungryFresh);
        NavContext ctxHungry = new NavContext(hungryFresh, floor2, sum2, new TownMemory(),
                GearCatalog.parseCharContext(hungryFresh), pack2, legal, 10, 0, 0, false, true, false,
                0, 0, 0, false, false, -1);
        boolean[] effHungry = LearnedNavPlanner.effectiveLegalMask(ctxHungry);
        assertTrue(effHungry[NavSkill.GOTO_UP_STAIRS.ordinal()],
                "Out-of-food retreat must always keep GOTO_UP_STAIRS legal");
    }

    private static Snapshot makeDungeonSnap(int depth, int chp, int mhp, int food, int foodItems, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = 3;
        stats[Snapshot.MAX_LEV] = 3;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.AU] = 80;
        stats[Snapshot.TURN] = 100;
        stats[Snapshot.FOOD] = food;
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Warrior     ");
        putRow(chars, 4, "LEVEL      3");
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        putPanelRow(pchars, Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (3500 turns)");
        if (foodItems > 0) {
            putPanelRow(pchars, Snapshot.INVEN, 1, "a) " + foodItems + " Rations of Food   2.4 lb");
        }
        int cx = 0, cy = 0;
        for (int vy = 0; vy < mapLines.length; vy++) {
            for (int vx = 0; vx < mapLines[vy].length(); vx++) {
                char c = mapLines[vy].charAt(vx);
                int sx = FloorMemory.COL_MAP + vx;
                int sy = FloorMemory.ROW_MAP + vy;
                chars[sy * Snapshot.COLS + sx] = c;
                if (c == '@') { cx = sx; cy = sy; }
            }
        }
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static Snapshot makeTownSnapWithHp(int chp, int mhp, int turn, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = 0;
        stats[Snapshot.MAX_DEPTH] = 1;
        stats[Snapshot.LEV] = 3;
        stats[Snapshot.MAX_LEV] = 3;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.AU] = 80;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 8000;
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Warrior     ");
        putRow(chars, 4, "LEVEL      3");
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        int cx = 0, cy = 0;
        for (int vy = 0; vy < mapLines.length; vy++) {
            for (int vx = 0; vx < mapLines[vy].length(); vx++) {
                char c = mapLines[vy].charAt(vx);
                int sx = FloorMemory.COL_MAP + vx;
                int sy = FloorMemory.ROW_MAP + vy;
                chars[sy * Snapshot.COLS + sx] = c;
                if (c == '@') { cx = sx; cy = sy; }
            }
        }
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }
}
