package angband.training.skill;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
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
    void townMasksDiveUntilAlchemyVisitedWhenNeedingRecallStockAtMaxDepthTwo() {
        // maxDepth=2, AU=260, 0 Recalls, Alchemy ('5') unvisited -> GOTO_DOWN_STAIRS masked so planner visits Alchemy!
        Snapshot sc = makeTownSnapWithMaxDepth(260, 3, 2, null,
                "############",
                "#1..5......#",
                "#......@..>#",
                "############");
        FloorMemory floor = new FloorMemory();
        floor.update(sc, new PanelOffset(true, 0, 0));

        LearnedNavPlanner planner = new LearnedNavPlanner((feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 100f;
            logits[NavSkill.TOWN_SHOP_4.ordinal()] = 5f;
            logits[NavSkill.TOWN_SHOP_0.ordinal()] = 1f;
            return logits;
        }, 0.0, new Random(1));

        NavContext ctxUnvisited = townCtx(sc, floor, 10, false, 1 << StoreScreen.STORE_GENERAL, 0);
        assertEquals(NavSkill.TOWN_SHOP_4, planner.choose(ctxUnvisited),
                "At maxDepth>=2 with AU>=125 and <2 Recalls, Town must visit Alchemy before diving/recalling");

        // Once Alchemy has been visited this trip -> GOTO_DOWN_STAIRS is legal again!
        NavContext ctxVisited = townCtx(sc, floor, 15, false,
                (1 << StoreScreen.STORE_GENERAL) | (1 << StoreScreen.STORE_ALCHEMY), 0);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctxVisited));

        // Once holding 2 Scrolls of Word of Recall -> GOTO_DOWN_STAIRS is legal immediately!
        Snapshot scStocked = makeTownSnapWithMaxDepth(260, 3, 2,
                "b) 2 Scrolls of Word of Recall                        1.0 lb",
                "############",
                "#1..5......#",
                "#......@..>#",
                "############");
        FloorMemory floor2 = new FloorMemory();
        floor2.update(scStocked, new PanelOffset(true, 0, 0));
        NavContext ctxStocked = townCtx(scStocked, floor2, 10, false, 1 << StoreScreen.STORE_GENERAL, 0);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctxStocked));
    }

    private static Snapshot makeTownSnapWithMaxDepth(int au, int townFood, int maxDepth,
            String extraInvenRow, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = 0;
        stats[Snapshot.MAX_DEPTH] = maxDepth;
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
        if (extraInvenRow != null) {
            putPanelRow(pchars, Snapshot.INVEN, 2, extraInvenRow);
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

    private static NavContext freshFloorCtx(Snapshot sc, FloorMemory floor, int maxBreeders) {
        FloorSummary raw = floor.summary(true);
        FloorSummary sum = new FloorSummary(
                raw.depth(), raw.exploredTiles(), Math.max(1, raw.frontierTiles()),
                raw.distNearestFrontier(), raw.knownUpStairs(), raw.distUpStairs(),
                raw.knownDownStairs(), raw.distDownStairs(), raw.reachableLoot(),
                raw.distNearestLoot(), raw.visibleMonsters(), raw.currentTileVisits(),
                120, raw.knownShopsMask(), raw.chartEpoch(), raw.exactCoords(), maxBreeders);
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.EXPLORE.ordinal()] = true;
        legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        return new NavContext(sc, floor, sum, new TownMemory(),
                GearCatalog.parseCharContext(sc), PackInfo.fromSnapshot(sc), legal,
                10, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
    }

    @Test
    void breederOutbreakUnmasksFreshFloorUpStairsAndEncodesFeatures() {
        Snapshot healthyFresh = makeDungeonSnap(1, 40, 40, 8000, 3,
                "##########",
                "#<..@.... ",
                "##########");
        FloorMemory floor = new FloorMemory();
        floor.update(healthyFresh, new PanelOffset(true, 10, 10));

        // Control: healthy, fresh floor, no breeders -> anti-munchkin masks '<'.
        assertFalse(LearnedNavPlanner.effectiveLegalMask(freshFloorCtx(healthyFresh, floor, 0))
                [NavSkill.GOTO_UP_STAIRS.ordinal()]);

        // 2 breeders at clvl 3 is below the outbreak threshold -> still masked.
        assertFalse(LearnedNavPlanner.effectiveLegalMask(freshFloorCtx(healthyFresh, floor, 2))
                [NavSkill.GOTO_UP_STAIRS.ordinal()],
                "2 breeders must not count as an outbreak");

        // 3 breeders at clvl 3 (< 15) is an outbreak -> '<' stays legal for retreat.
        NavContext outbreakCtx = freshFloorCtx(healthyFresh, floor, 3);
        boolean[] eff = LearnedNavPlanner.effectiveLegalMask(outbreakCtx);
        assertTrue(eff[NavSkill.GOTO_UP_STAIRS.ordinal()],
                "breeder outbreak must unmask GOTO_UP_STAIRS on a fresh floor");
        assertTrue(LearnedNavPlanner.isBreederOutbreak(healthyFresh, outbreakCtx.summary()));

        // Encoder appends log1p(3)/log1p(12) and the outbreak flag at 118/119.
        SkillFeatureEncoder.EncodedInput enc = SkillFeatureEncoder.encode(outbreakCtx, eff);
        assertEquals(120, enc.feats().length);
        assertEquals((float) (Math.log1p(3) / Math.log1p(12)), enc.feats()[118], 1e-5f);
        assertEquals(1f, enc.feats()[119], 0f);
    }

    @Test
    void breederOutbreakAtHighClvlNeedsFiveBreeders() {
        Snapshot highLvl = makeCustomDungeonSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 1, 20, 60, 60, 0, 0, 8000,
                new String[] {"a) 3 Rations of Food   2.4 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4000 turns)"
                },
                "##########",
                "#<..@.... ",
                "##########");
        FloorMemory floor = new FloorMemory();
        floor.update(highLvl, new PanelOffset(true, 10, 10));
        assertFalse(LearnedNavPlanner.effectiveLegalMask(freshFloorCtx(highLvl, floor, 4))
                [NavSkill.GOTO_UP_STAIRS.ordinal()],
                "4 breeders at clvl 20 must not count as an outbreak");
        assertTrue(LearnedNavPlanner.effectiveLegalMask(freshFloorCtx(highLvl, floor, 5))
                [NavSkill.GOTO_UP_STAIRS.ordinal()],
                "5 breeders is an outbreak at any level");
    }

    @Test
    void diveReadinessSuppressesEarlyFragileDiveAndPreservesAntiStallEscapeValve() {
        // clvl 5 High-Elf Mage on L2 (depth=2 -> targetDepth=3: meets minDescentLevel=5, but naked/no-spells
        // compositeMargin=-1.51 <= -0.90) with frontiers & '>' known
        Snapshot mageL2WithFrontier = makeCustomDungeonSnap(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE, 2, 5, 22, 22, 12, 12, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#<..@..>..  ",
                "############");
        FloorMemory f1 = new FloorMemory();
        f1.update(mageL2WithFrontier, new PanelOffset(true, 10, 10));
        FloorSummary s1 = f1.summary(true);
        boolean[] legal1 = new boolean[NavSkill.NUM_SKILLS];
        legal1[NavSkill.EXPLORE.ordinal()] = true;
        legal1[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legal1[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctxFrontier = new NavContext(mageL2WithFrontier, f1, s1, new TownMemory(),
                GearCatalog.parseCharContext(mageL2WithFrontier), PackInfo.fromSnapshot(mageL2WithFrontier),
                legal1, 20, 0, 0, false, true, false, 0, 0, 0, false, false, -1);

        // Even if raw model logits strongly prefer GOTO_DOWN_STAIRS (+5 vs +1), readiness suppresses premature dive
        LearnedNavPlanner.LogitScorer preferDown = (feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 5.0f;
            logits[NavSkill.EXPLORE.ordinal()] = 1.0f;
            logits[NavSkill.GOTO_UP_STAIRS.ordinal()] = 0.0f;
            return logits;
        };
        LearnedNavPlanner plannerOn = new LearnedNavPlanner(preferDown, 0.0, 0.0f, 0.0f, 1.0f, new Random(1));
        assertEquals(NavSkill.EXPLORE, plannerOn.choose(ctxFrontier),
                "Unready clvl 5 Mage on L2 with frontiers must explore instead of diving prematurely");

        // With readinessScale=0.0 (and clvl >= minDescentLevel), raw logits win cleanly
        LearnedNavPlanner plannerOff = new LearnedNavPlanner(preferDown, 0.0, 0.0f, 0.0f, 0.0f, new Random(1));
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, plannerOff.choose(ctxFrontier),
                "readinessScale=0.0 must disable DiveReadiness suppression once minDescentLevel is met");

        // Anti-stall escape valve: same clvl 5 Mage on EXHAUSTED L2 (0 frontiers, 0 loot) -> GOTO_DOWN_STAIRS stays legal
        Snapshot mageL2Exhausted = makeCustomDungeonSnap(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE, 2, 5, 22, 22, 12, 12, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#<..@..>...#",
                "############");
        FloorMemory f2 = new FloorMemory();
        f2.update(mageL2Exhausted, new PanelOffset(true, 10, 10));
        FloorSummary s2 = f2.summary(true);
        assertEquals(0, s2.frontierTiles());
        assertEquals(0, s2.reachableLoot());
        boolean[] legal2 = new boolean[NavSkill.NUM_SKILLS];
        legal2[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legal2[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctxExhausted = new NavContext(mageL2Exhausted, f2, s2, new TownMemory(),
                GearCatalog.parseCharContext(mageL2Exhausted), PackInfo.fromSnapshot(mageL2Exhausted),
                legal2, 200, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, plannerOn.choose(ctxExhausted),
                "Exhausted L2 anti-stall valve must keep GOTO_DOWN_STAIRS legal and never trap the agent");
    }

    @Test
    void smoothDescentLevelCurveBlocksUnderLeveledDiveAcrossDepthsAndResetsViaUpStairs() {
        LearnedNavPlanner.LogitScorer preferDown = (feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 10.0f;
            logits[NavSkill.EXPLORE.ordinal()] = 1.0f;
            logits[NavSkill.GOTO_UP_STAIRS.ordinal()] = 0.0f;
            return logits;
        };
        LearnedNavPlanner plannerPure = new LearnedNavPlanner(preferDown, 0.0, 0.0f, 0.0f, 0.0f, new Random(1));
        LearnedNavPlanner plannerReady = new LearnedNavPlanner(preferDown, 0.0, 0.5f, -0.25f, 1.0f, new Random(1));

        // 1. clvl 4 Half-Elf Mage on L1 (needs clvl 5 for d=2) with frontiers -> MUST explore even at readinessScale=0.0
        Snapshot mageL1Frontier = makeCustomDungeonSnap(
                CombatCalc.RACE_HALF_ELF, CombatCalc.CLASS_MAGE, 1, 4, 24, 24, 16, 16, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#<..@..>..  ",
                "############");
        FloorMemory fm1 = new FloorMemory();
        fm1.update(mageL1Frontier, new PanelOffset(true, 10, 10));
        boolean[] legalBoth = new boolean[NavSkill.NUM_SKILLS];
        legalBoth[NavSkill.EXPLORE.ordinal()] = true;
        legalBoth[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legalBoth[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctx1 = new NavContext(mageL1Frontier, fm1, fm1.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(mageL1Frontier), PackInfo.fromSnapshot(mageL1Frontier),
                legalBoth, 100, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertEquals(NavSkill.EXPLORE, plannerPure.choose(ctx1),
                "clvl 4 Mage on L1 (< minDescentLevel 5) must explore instead of diving to L2");
        assertEquals(NavSkill.EXPLORE, plannerReady.choose(ctx1),
                "clvl 4 Mage on L1 (< minDescentLevel 5) must not dive even with downBias=+0.5");

        // 2. clvl 6 Mage on EXHAUSTED L4 (needs clvl 7 for d=5) with '<' legal -> MUST ascend '<' instead of diving to L5
        Snapshot mageL4Exhausted = makeCustomDungeonSnap(
                CombatCalc.RACE_HALF_TROLL, CombatCalc.CLASS_NECROMANCER, 4, 6, 48, 48, 20, 20, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#<..@..>...#",
                "############");
        FloorMemory fm2 = new FloorMemory();
        fm2.update(mageL4Exhausted, new PanelOffset(true, 10, 10));
        boolean[] legalStairsOnly = new boolean[NavSkill.NUM_SKILLS];
        legalStairsOnly[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legalStairsOnly[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctx2 = new NavContext(mageL4Exhausted, fm2, fm2.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(mageL4Exhausted), PackInfo.fromSnapshot(mageL4Exhausted),
                legalStairsOnly, 800, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertEquals(NavSkill.GOTO_UP_STAIRS, plannerPure.choose(ctx2),
                "Exhausted L4 clvl 6 Necromancer (< minDescentLevel 7 for d=5) must ascend '<' instead of diving");
        assertEquals(NavSkill.GOTO_UP_STAIRS, plannerReady.choose(ctx2),
                "Exhausted L4 clvl 6 Necromancer with downBias=+0.5 must still ascend '<' instead of diving");

        // 3. Anti-stall valve: if '<' is NOT legal on exhausted floor, GOTO_DOWN_STAIRS stays legal so agent never stalls
        boolean[] legalDownOnly = new boolean[NavSkill.NUM_SKILLS];
        legalDownOnly[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        NavContext ctxNoUp = new NavContext(mageL4Exhausted, fm2, fm2.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(mageL4Exhausted), PackInfo.fromSnapshot(mageL4Exhausted),
                legalDownOnly, 800, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, plannerReady.choose(ctxNoUp),
                "Without '<' or other legal skills on exhausted floor, GOTO_DOWN_STAIRS must remain an escape valve");

        // 4. clvl 2 Warrior on L1 meets minDescentLevel(2, Warrior)=2 -> NOT blocked
        Snapshot warrL1 = makeCustomDungeonSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 1, 2, 32, 32, 0, 0, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+1,+1)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#<..@..>..  ",
                "############");
        FloorMemory fm3 = new FloorMemory();
        fm3.update(warrL1, new PanelOffset(true, 10, 10));
        NavContext ctxWarr = new NavContext(warrL1, fm3, fm3.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(warrL1), PackInfo.fromSnapshot(warrL1),
                legalBoth, 100, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, plannerPure.choose(ctxWarr),
                "clvl 2 Warrior meets minDescentLevel(2, Warrior)=2 and must NOT be blocked");
    }

    @Test
    void readyWarriorGetsPositiveDownBiasAndWoundedDescentGuardPrefersSafeRest() {
        // Ready clvl 6 stocked Warrior on L1 with tied logits -> readiness breaks tie toward GOTO_DOWN_STAIRS
        Snapshot readyWarr = makeCustomDungeonSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 1, 6, 75, 75, 0, 0, 8500,
                new String[] {
                        "a) 5 Rations of Food   4.0 lb",
                        "b) 5 Potions of Cure Light Wounds   2.0 lb",
                        "c) 4 Scrolls of Phase Door   2.0 lb"
                },
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4500 turns)",
                        "g) On body       Soft Leather Armour [8,+2]"
                },
                "############",
                "#<..@..>..  ",
                "############");
        FloorMemory fw = new FloorMemory();
        fw.update(readyWarr, new PanelOffset(true, 10, 10));
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.EXPLORE.ordinal()] = true;
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legal[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;
        NavContext ctxWarr = new NavContext(readyWarr, fw, fw.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(readyWarr), PackInfo.fromSnapshot(readyWarr),
                legal, 50, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        LearnedNavPlanner.LogitScorer tiedLogits = (feats, race, cls, mask) -> new float[NavSkill.NUM_SKILLS];
        LearnedNavPlanner planner = new LearnedNavPlanner(tiedLogits, 0.0, 0.0f, 0.0f, 1.0f, new Random(1));
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctxWarr),
                "Ready clvl 6 Warrior should get positive readiness bias toward GOTO_DOWN_STAIRS");

        // Wounded Warrior (40/75 HP = 53% < 65%) with SAFE_REST legal -> GOTO_DOWN_STAIRS masked out!
        Snapshot woundedWarr = makeCustomDungeonSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 2, 6, 40, 75, 0, 0, 8500,
                new String[] {"a) 5 Rations of Food   4.0 lb"},
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4500 turns)"
                },
                "############",
                "#<..@..>...#",
                "############");
        FloorMemory fw2 = new FloorMemory();
        fw2.update(woundedWarr, new PanelOffset(true, 10, 10));
        boolean[] legalRest = new boolean[NavSkill.NUM_SKILLS];
        legalRest[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        legalRest[NavSkill.SAFE_REST.ordinal()] = true;
        NavContext ctxWounded = new NavContext(woundedWarr, fw2, fw2.summary(true), new TownMemory(),
                GearCatalog.parseCharContext(woundedWarr), PackInfo.fromSnapshot(woundedWarr),
                legalRest, 50, 0, 0, false, true, false, 0, 0, 0, true, false, -1);
        boolean[] effWounded = LearnedNavPlanner.effectiveLegalMask(ctxWounded);
        assertFalse(effWounded[NavSkill.GOTO_DOWN_STAIRS.ordinal()],
                "Below 65% HP with SAFE_REST legal & supplied must guard against descending wounded");
        assertTrue(effWounded[NavSkill.SAFE_REST.ordinal()]);
    }

    @Test
    void breederOutbreakKeepsDownStairsAsEscapeWhenUpStairsUnknownAndUnderLeveled() {
        // Mage clvl 4 on L1: under-leveled for L2 (minDescentLevel(2, Mage) == 5).
        Snapshot mageL1 = makeCustomDungeonSnap(
                CombatCalc.RACE_HALF_ELF, CombatCalc.CLASS_MAGE, 1, 4, 24, 24, 16, 16, 8000,
                new String[] {"a) 2 Rations of Food   1.6 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                "############",
                "#..@..>..  ",
                "############");
        FloorMemory floor = new FloorMemory();
        floor.update(mageL1, new PanelOffset(true, 10, 10));
        FloorSummary raw = floor.summary(true);
        assertTrue(raw.frontierTiles() > 0, "test floor must have work remaining");
        FloorSummary sum = new FloorSummary(
                raw.depth(), raw.exploredTiles(), Math.max(1, raw.frontierTiles()),
                raw.distNearestFrontier(), raw.knownUpStairs(), raw.distUpStairs(),
                raw.knownDownStairs(), raw.distDownStairs(), raw.reachableLoot(),
                raw.distNearestLoot(), raw.visibleMonsters(), raw.currentTileVisits(),
                120, raw.knownShopsMask(), raw.chartEpoch(), raw.exactCoords(), 5);
        boolean[] legal = new boolean[NavSkill.NUM_SKILLS];
        legal[NavSkill.EXPLORE.ordinal()] = true;
        legal[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        // GOTO_UP_STAIRS deliberately NOT legal: '<' unknown/unreachable.
        NavContext ctx = new NavContext(mageL1, floor, sum, new TownMemory(),
                GearCatalog.parseCharContext(mageL1), PackInfo.fromSnapshot(mageL1), legal,
                10, 0, 0, false, true, false, 0, 0, 0, false, false, -1);
        assertTrue(LearnedNavPlanner.isBreederOutbreak(mageL1, sum),
                "5 breeders at clvl 4 must be a breeder outbreak");
        boolean[] eff = LearnedNavPlanner.effectiveLegalMask(ctx);
        assertFalse(eff[NavSkill.GOTO_UP_STAIRS.ordinal()]);
        assertTrue(eff[NavSkill.GOTO_DOWN_STAIRS.ordinal()],
                "breeder outbreak with '<' unavailable must keep '>' as escape valve even when under-leveled");

        // With readinessScale=1.0 and logits slightly favoring DOWN, the negative
        // readiness penalty must not push GOTO_DOWN_STAIRS below EXPLORE.
        LearnedNavPlanner.LogitScorer slightlyPreferDown = (feats, race, cls, mask) -> {
            float[] logits = new float[NavSkill.NUM_SKILLS];
            logits[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = 0.5f;
            logits[NavSkill.EXPLORE.ordinal()] = 0.0f;
            return logits;
        };
        LearnedNavPlanner planner = new LearnedNavPlanner(slightlyPreferDown, 0.0, 0.0f, 0.0f, 1.0f, new Random(1));
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, planner.choose(ctx),
                "breeder down-escape must not be suppressed by negative readiness bias");
    }

    private static Snapshot makeCustomDungeonSnap(int race, int cls, int depth, int clvl,
            int chp, int mhp, int csp, int msp, int food, String[] invenRows, String[] equipRows, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.CSP] = csp;
        stats[Snapshot.MSP] = msp;
        stats[Snapshot.AU] = 80;
        stats[Snapshot.TURN] = 100;
        stats[Snapshot.FOOD] = food;
        stats[Snapshot.RACE] = race;
        stats[Snapshot.CLASS] = cls;
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Adventurer  ");
        putRow(chars, 4, String.format("LEVEL     %2d", clvl));
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        for (int i = 0; i < invenRows.length; i++) {
            putPanelRow(pchars, Snapshot.INVEN, i + 1, invenRows[i]);
        }
        for (String eq : equipRows) {
            if (eq.length() < 2) continue;
            int row = switch (eq.charAt(0)) {
                case 'a' -> 0; case 'b' -> 1; case 'c' -> 2; case 'd' -> 3;
                case 'e' -> 4; case 'f' -> 5; case 'g' -> 6; case 'h' -> 7;
                case 'i' -> 8; case 'j' -> 9; case 'k' -> 10; case 'l' -> 11;
                default -> -1;
            };
            if (row >= 0) putPanelRow(pchars, Snapshot.EQUIP, row, eq);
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
