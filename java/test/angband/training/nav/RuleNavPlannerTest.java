package angband.training.nav;

import angband.training.AngbandEnv.PanelOffset;
import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.store.StoreScreen;
import angband.training.store.TownMemory;
import org.junit.jupiter.api.Test;

import static angband.training.nav.NavExecutorTest.SnapBuilder;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

class RuleNavPlannerTest {

    @Test
    void unstickModeStaysTacticalNormallyAndTriggersBoundedBurstOnOscillation() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.UNSTICK);
        PanelOffset off = new PanelOffset(true, 10, 10);

        Snapshot s = new SnapBuilder(1, 10)
                .putMapLines(0, 0,
                        "########",
                        "#@..... ",
                        "########")
                .build();
        mem.update(s, off);

        // Normal non-oscillating frame -> TACTICAL (null)
        NavExecutor.Decision normal = exec.decide(s, mem, new TownMemory(), GearCatalog.parseCharContext(s),
                1, 0, 0, false, true, false, 0);
        assertNull(normal, "UNSTICK mode must return null (TACTICAL) when not stuck/oscillating");

        // Oscillating frame -> triggers EXPLORE recovery burst
        NavExecutor.Decision burst1 = exec.decide(s, mem, new TownMemory(), GearCatalog.parseCharContext(s),
                2, 0, 0, true, true, false, 0);
        assertNotNull(burst1);
        assertEquals(NavSkill.EXPLORE, burst1.skill());

        // Subsequent steps continue burst even when oscillating flag resets (up to 12 total steps)
        for (int step = 2; step <= NavExecutor.UNSTICK_BURST_STEPS; step++) {
            Snapshot sNext = new SnapBuilder(1, 10 + step)
                    .putMapLines(0, 0,
                            "####################",
                            "#@................. ",
                            "####################")
                    .build();
            // Advance player one tile east per step to avoid failed-move guard
            StringBuilder row = new StringBuilder("#");
            for (int x = 0; x < 18; x++) row.append(x == step - 1 ? '@' : '.');
            row.append(' ');
            sNext = new SnapBuilder(1, 10 + step)
                    .putMapLines(0, 0,
                            "####################",
                            row.toString(),
                            "####################")
                    .build();
            mem.update(sNext, off);
            NavExecutor.Decision d = exec.decide(sNext, mem, new TownMemory(), GearCatalog.parseCharContext(sNext),
                    2 + step, 0, 0, false, true, false, 0);
            assertNotNull(d, "Burst step " + step + " should still execute EXPLORE");
            assertEquals(NavSkill.EXPLORE, d.skill());
        }

        // Step 13 (after 12-step burst completes) -> returns to TACTICAL (null)
        Snapshot sAfter = new SnapBuilder(1, 30)
                .putMapLines(0, 0,
                        "####################",
                        "#.............@.... ",
                        "####################")
                .build();
        mem.update(sAfter, off);
        NavExecutor.Decision after = exec.decide(sAfter, mem, new TownMemory(), GearCatalog.parseCharContext(sAfter),
                20, 0, 0, false, true, false, 0);
        assertNull(after, "After 12-step UNSTICK burst finishes, control must return to BcPolicyV2");
    }

    @Test
    void unstickModeHandlesTownSuppliesAndTownDive() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.UNSTICK);
        PanelOffset off = new PanelOffset(true, 0, 0);

        // Town with 0 food and AU >= 6 after townActions >= 12 -> TOWN_SHOP_0
        Snapshot sNeed = new SnapBuilder(0, 20)
                .clearPanel(Snapshot.INVEN)
                .stat(Snapshot.AU, 50)
                .putMapLines(0, 0,
                        "##########",
                        "#@.1....>#",
                        "##########")
                .build();
        mem.update(sNeed, off);
        NavExecutor.Decision d1 = exec.decide(sNeed, mem, new TownMemory(), GearCatalog.parseCharContext(sNeed),
                15, 12, 0, false, true, true, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.TOWN_SHOP_0, d1.skill());

        // Town with supplies met and townActions >= 35 -> GOTO_DOWN_STAIRS
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.UNSTICK);
        Snapshot sDive = new SnapBuilder(0, 40)
                .stat(Snapshot.AU, 10)
                .putMapLines(0, 0,
                        "##########",
                        "#@.1....>#",
                        "#........#",
                        "##########")
                .build();
        mem2.update(sDive, off);
        NavExecutor.Decision d2 = exec2.decide(sDive, mem2, new TownMemory(), GearCatalog.parseCharContext(sDive),
                40, 35, 0, false, true, false, 0);
        assertNotNull(d2);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, d2.skill());
    }

    @Test
    void ruleHybridTownShoppingCircuitAndRevisitAfterSell() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 0, 0);

        // Warrior (class 0, no class books) with 2 rations (< 3 -> wants General Store) and AU=100
        String[] townMap = {
                "################",
                "#@.1.2.3.4.5.6>#",
                "#..............#",
                "################"
        };
        Snapshot town = new SnapBuilder(0, 1)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.AU, 100)
                .putMapLines(0, 0, townMap)
                .build();
        mem.update(town, off);

        // 1. General Store first (foodCnt < 3)
        NavExecutor.Decision d0 = exec.decide(town, mem, new TownMemory(), GearCatalog.parseCharContext(town),
                1, 1, 0, false, true, false, 0);
        assertEquals(NavSkill.TOWN_SHOP_0, d0.skill());

        // Mark General visited (bought rations, gold 100 -> 85)
        exec.onStoreVisited(StoreScreen.STORE_GENERAL, 100, 85, 5);
        Snapshot town2 = new SnapBuilder(0, 2)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.AU, 85)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putMapLines(0, 0, townMap)
                .build();
        mem.update(town2, off);

        // 2. Alchemy Shop next (STORE_ALCHEMY = 4) for survival escapes/heals before Armor/Weapon
        NavExecutor.Decision d1 = exec.decide(town2, mem, new TownMemory(), GearCatalog.parseCharContext(town2),
                6, 6, 0, false, true, false, 0);
        assertNotNull(d1);
        assertEquals(NavSkill.TOWN_SHOP_4, d1.skill());

        // Mark Alchemy and Armor visited, and Weapon visited with a sale (gold 85 -> 120)
        exec.onStoreVisited(StoreScreen.STORE_ALCHEMY, 85, 65, 10);
        exec.onStoreVisited(StoreScreen.STORE_ARMOR, 65, 50, 14);
        exec.onStoreVisited(StoreScreen.STORE_WEAPON, 50, 120, 18);
        // After gold gain from selling, Alchemy is reopened once (and Warrior skips Bookseller)
        Snapshot town3 = new SnapBuilder(0, 3)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.AU, 120)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putMapLines(0, 0, townMap)
                .build();
        mem.update(town3, off);
        NavExecutor.Decision d2 = exec.decide(town3, mem, new TownMemory(), GearCatalog.parseCharContext(town3),
                20, 20, 0, false, true, false, 0);
        assertNotNull(d2);
        assertEquals(NavSkill.TOWN_SHOP_4, d2.skill(), "Gold increase from selling should reopen Alchemy once");

        // Revisit Alchemy & visit Magic (AU >= 100), then AU=40 (< 200 for BM) -> GOTO_DOWN_STAIRS!
        exec.onStoreVisited(StoreScreen.STORE_ALCHEMY, 120, 100, 22);
        exec.onStoreVisited(StoreScreen.STORE_MAGIC, 100, 40, 25);
        Snapshot town4 = new SnapBuilder(0, 4)
                .stat(Snapshot.CLASS, 0)
                .stat(Snapshot.AU, 40)
                .putPanelRow(Snapshot.INVEN, 1, "a) 4 Rations of Food                                  3.2 lb")
                .putMapLines(0, 0, townMap)
                .build();
        mem.update(town4, off);
        NavExecutor.Decision d3 = exec.decide(town4, mem, new TownMemory(), GearCatalog.parseCharContext(town4),
                26, 26, 0, false, true, false, 0);
        assertNotNull(d3);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, d3.skill(), "After shopping circuit, should dive to down stairs");
    }

    @Test
    void ruleHybridDungeonLowLightRetreatsAndHealthyExploresThenDescends() {
        FloorMemory mem = new FloorMemory();
        NavExecutor exec = new NavExecutor(NavMode.RULE_HYBRID);
        PanelOffset off = new PanelOffset(true, 10, 10);

        // Low light (< 400 turns) with known '<' -> GOTO_UP_STAIRS
        Snapshot sLowLight = new SnapBuilder(2, 50)
                .putPanelRow(Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (250 turns)")
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>. ",
                        "##########")
                .build();
        mem.update(sLowLight, off);
        NavExecutor.Decision d1 = exec.decide(sLowLight, mem, new TownMemory(), GearCatalog.parseCharContext(sLowLight),
                10, 0, 0, false, true, false, 0);
        assertEquals(NavSkill.GOTO_UP_STAIRS, d1.skill());

        // Healthy supplies + turnsOnFloor >= 7000 (700 player turns) -> GOTO_DOWN_STAIRS even when frontier exists
        FloorMemory mem2 = new FloorMemory();
        NavExecutor exec2 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sStart = new SnapBuilder(2, 100)
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>. ",
                        "##########")
                .build();
        mem2.update(sStart, off);
        NavExecutor.Decision dExplore = exec2.decide(sStart, mem2, new TownMemory(), GearCatalog.parseCharContext(sStart),
                1, 0, 0, false, true, false, 0);
        assertEquals(NavSkill.EXPLORE, dExplore.skill());

        Snapshot sLate = new SnapBuilder(2, 7500) // turnsOnFloor = 7400 >= 7000 (700 player turns)
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>. ",
                        "##########")
                .build();
        mem2.update(sLate, off);
        NavExecutor.Decision dDescend = exec2.decide(sLate, mem2, new TownMemory(), GearCatalog.parseCharContext(sLate),
                50, 0, 0, false, true, false, 0);
        assertEquals(NavSkill.GOTO_DOWN_STAIRS, dDescend.skill());

        // Exhausted L1 clvl 2 Mage -> ascends '<' to reset L1 instead of descending to L2
        FloorMemory mem3 = new FloorMemory();
        NavExecutor exec3 = new NavExecutor(NavMode.RULE_HYBRID);
        Snapshot sMageL1 = new SnapBuilder(1, 200)
                .stat(Snapshot.CLASS, 1) // Mage
                .stat(Snapshot.LEV, 2)
                .putMapLines(0, 0,
                        "##########",
                        "#<..@..>.#",
                        "##########")
                .build();
        mem3.update(sMageL1, off);
        NavExecutor.Decision dMage = exec3.decide(sMageL1, mem3, new TownMemory(), GearCatalog.parseCharContext(sMageL1),
                100, 0, 0, false, true, false, 0);
        assertEquals(NavSkill.GOTO_UP_STAIRS, dMage.skill(),
                "RuleHybrid must send clvl 2 Mage up '<' on exhausted L1 rather than diving to L2");
    }
}
