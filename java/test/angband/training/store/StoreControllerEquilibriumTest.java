package angband.training.store;

import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.inven.InvenEvaluator;
import angband.training.inven.InvenProps;
import angband.training.items.ItemCatalog;
import angband.training.store.StoreFeatureEncoder.StockSummary;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import ai.djl.Device;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StoreControllerEquilibriumTest {

    private static GearItem[] baseEquip(GearCatalog gc, String lightDesc) {
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        eq[GearProps.EQ_WEAPON] = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        if (lightDesc != null) eq[GearProps.EQ_LIGHT] = gc.parse(lightDesc);
        eq[GearProps.EQ_BACK] = gc.parse("a Cloak [1,+0]   1.0 lb");
        return eq;
    }

    private static Ware ware(char l, String d, int cnt, float wt, int p, ItemCatalog ic, GearCatalog gc) {
        return new Ware(l, d, cnt, wt, p, ic.parse(d), gc.parse(d));
    }

    private static InvEntry inv(char l, String d, int cnt, float wt, ItemCatalog ic, GearCatalog gc) {
        return new InvEntry(l, d, cnt, wt, ic.parse(d), gc.parse(d));
    }

    @Test
    void townMemoryReservesGoldForFoodLightEscapesAndRecall() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (1000 turns)   2.2 lb");
        TownMemory tm = new TownMemory();

        // L1 with 0 food, 1000 light turns, 25 AU inside Armoury -> reserves 15 (food) + 12 (light) = 27 AU
        CharContext poor = new CharContext(0, 0, 1, 0, 0, 20, 0, 25, false, 18, 10, 10, 16, 16, true, 10f);
        StoreScreen armEmpty = new StoreScreen(StoreScreen.STORE_ARMOR,
                List.of(ware('a', "Hard Leather Armour (-1) [6,+0]", 1, 10.0f, 18, ic, gc)),
                List.of(), 0, 0, 0);
        StockSummary stEmpty = new StockSummary(armEmpty, eq, poor.race(), poor.cls(), poor.mhp());
        int reserve = tm.survivalGoldReserve(StoreScreen.STORE_ARMOR, stEmpty, poor, 0L);
        assertTrue(reserve >= 20, "Armoury must reserve food+light gold when holding 0 food & low light: " + reserve);

        // Inside General Store itself, food+light reserve is 0 (we ARE in the store that sells them!)
        int genReserve = tm.survivalGoldReserve(StoreScreen.STORE_GENERAL, stEmpty, poor, 0L);
        assertEquals(0, genReserve);

        // Early/Midgame (maxDepth=2 & maxDepth=10, 500 AU, 5 food, 5000 light, 5 phase, 0 recall)
        // inside Weapon Smiths -> reserves gold for 2 Scrolls of Word of Recall (~300 AU default)
        GearItem[] eqFull = baseEquip(gc, "a Wooden Torch (5000 turns)   2.2 lb");
        CharContext d2 = new CharContext(0, 0, 3, 0, 2, 45, 0, 500, false, 18, 10, 10, 16, 16, true, 30f);
        CharContext mid = new CharContext(0, 0, 12, 0, 10, 140, 0, 500, false, 18, 10, 10, 16, 16, true, 30f);
        List<InvEntry> invMid = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "5 Scrolls of Phase Door", 5, 2.5f, ic, gc));
        StoreScreen wepMid = new StoreScreen(StoreScreen.STORE_WEAPON, List.of(), invMid, 0, 0, 0);
        StockSummary stMid = new StockSummary(wepMid, eqFull, mid.race(), mid.cls(), mid.mhp());
        int d2Res = tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stMid, d2, 0L);
        assertTrue(d2Res >= 250 && d2Res <= 350, "maxDepth=2 must reserve gold for 2 Recalls: " + d2Res);
        int midRes = tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stMid, mid, 0L);
        assertTrue(midRes >= 250 && midRes <= 350, "Midgame Weapon Smiths must reserve gold for 2 Recalls: " + midRes);

        // Holding 1 Scroll of Word of Recall -> reserves for only 1 more scroll (~150 AU)
        List<InvEntry> invOneRec = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "5 Scrolls of Phase Door", 5, 2.5f, ic, gc),
                inv('c', "a Scroll of Word of Recall", 1, 0.5f, ic, gc));
        StockSummary stOneRec = new StockSummary(
                new StoreScreen(StoreScreen.STORE_WEAPON, List.of(), invOneRec, 0, 0, 0),
                eqFull, d2.race(), d2.cls(), d2.mhp());
        int oneRecRes = tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stOneRec, d2, 0L);
        assertTrue(oneRecRes >= 125 && oneRecRes <= 180, "1 Recall held -> reserve for 1 more Recall: " + oneRecRes);

        // Holding 2 Scrolls of Word of Recall or a Rod of Recall -> Recall reserve drops to 0
        List<InvEntry> invRodRec = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "5 Scrolls of Phase Door", 5, 2.5f, ic, gc),
                inv('c', "a Rod of Recall", 1, 1.5f, ic, gc));
        StockSummary stRodRec = new StockSummary(
                new StoreScreen(StoreScreen.STORE_WEAPON, List.of(), invRodRec, 0, 0, 0),
                eqFull, mid.race(), mid.cls(), mid.mhp());
        assertEquals(0, tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stRodRec, mid, 0L));

        // Observed Alchemy Recall price (125 AU) -> exact 2 * 125 = 250 AU reserve
        tm.recordStoreObservation(new StoreScreen(StoreScreen.STORE_ALCHEMY,
                List.of(ware('u', "40 Scrolls of Word of Recall", 40, 0.5f, 125, ic, gc)),
                List.of(), 0, 0, 0), 10);
        assertEquals(250, tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stMid, d2, 0L));

        // With Remove Hunger + Recall spells castable, reserves drop to 0
        long spellMask = InvenProps.spBit(InvenProps.SP_REMOVE_HUNGER) | InvenProps.spBit(InvenProps.SP_RECALL);
        assertEquals(0, tm.survivalGoldReserve(StoreScreen.STORE_WEAPON, stMid, mid, spellMask));
    }

    @Test
    void alchemyMandatoryOverrideStocksTwoRecallsStartingAtMaxDepthTwo() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        List<Ware> alchWares = List.of(
                ware('a', "40 Potions of Cure Light Wounds", 40, 0.4f, 20, ic, gc),
                ware('m', "40 Scrolls of Phase Door", 40, 0.5f, 15, ic, gc),
                ware('u', "40 Scrolls of Word of Recall", 40, 0.5f, 125, ic, gc));
        List<InvEntry> baseInv = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc),
                inv('c', "3 Scrolls of Phase Door", 3, 1.5f, ic, gc));

        // maxDepth=1 -> do not force Recall yet
        CharContext d1 = new CharContext(0, 0, 2, 0, 1, 35, 0, 350, false, 18, 10, 10, 16, 16, true, 15f);
        StoreScreen sc0 = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, baseInv, 0, 0, 0);
        StockSummary st0 = new StockSummary(sc0, eq, d1.race(), d1.cls(), d1.mhp());
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(sc0, d1, st0, sc0.legalBuys(d1.au()), 0L));

        // maxDepth=2, 0 Recalls -> forces buying Recall (index 2)
        CharContext d2 = new CharContext(0, 0, 3, 0, 2, 45, 0, 350, false, 18, 10, 10, 16, 16, true, 15f);
        assertEquals(2, StoreController.mandatorySurvivalBuyOverride(sc0, d2, st0, sc0.legalBuys(d2.au()), 0L));

        // maxDepth=2, 1 Recall -> STILL forces buying 2nd Recall for round-trip pair!
        List<InvEntry> inv1 = new ArrayList<>(baseInv);
        inv1.add(inv('d', "a Scroll of Word of Recall", 1, 0.5f, ic, gc));
        StoreScreen sc1 = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, inv1, 0, 0, 0);
        StockSummary st1 = new StockSummary(sc1, eq, d2.race(), d2.cls(), d2.mhp());
        assertEquals(2, StoreController.mandatorySurvivalBuyOverride(sc1, d2, st1, sc1.legalBuys(d2.au()), 0L));

        // maxDepth=2, 2 Recalls -> satisfied (-1), and both are protected from selling
        List<InvEntry> inv2 = new ArrayList<>(baseInv);
        InvEntry twoRec = inv('d', "2 Scrolls of Word of Recall", 2, 1.0f, ic, gc);
        inv2.add(twoRec);
        StoreScreen sc2 = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, inv2, 0, 0, 0);
        StockSummary st2 = new StockSummary(sc2, eq, d2.race(), d2.cls(), d2.mhp());
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(sc2, d2, st2, sc2.legalBuys(d2.au()), 0L));
        assertTrue(StoreController.isEssentialToKeep(twoRec, st2, d2, 0L),
                "2 Recalls at maxDepth=2 must be protected from selling");

        // Holding Rod of Recall -> no forced scroll buy
        List<InvEntry> invRod = new ArrayList<>(baseInv);
        invRod.add(inv('d', "a Rod of Recall", 1, 1.5f, ic, gc));
        StoreScreen scRod = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, invRod, 0, 0, 0);
        StockSummary stRod = new StockSummary(scRod, eq, d2.race(), d2.cls(), d2.mhp());
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(scRod, d2, stRod, scRod.legalBuys(d2.au()), 0L));
    }

    @Test
    void alchemyMandatoryOverrideStocksPoisonCureWhenHoldingNone() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        List<Ware> alchWares = List.of(
                ware('a', "40 Potions of Neutralize Poison", 40, 0.4f, 5, ic, gc),
                ware('m', "40 Scrolls of Phase Door", 40, 0.5f, 15, ic, gc),
                ware('u', "40 Potions of Cure Light Wounds", 40, 0.4f, 20, ic, gc));
        List<InvEntry> stockedInv = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc),
                inv('c', "3 Scrolls of Phase Door", 3, 1.5f, ic, gc));
        CharContext ctx = new CharContext(0, 0, 2, 0, 1, 35, 0, 200, false, 18, 10, 10, 16, 16, true, 15f);
        StoreScreen sc = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, stockedInv, 0, 0, 0);
        StockSummary st = new StockSummary(sc, eq, ctx.race(), ctx.cls(), ctx.mhp());
        assertEquals(0, st.curePoisonCnt);
        assertEquals(0, StoreController.mandatorySurvivalBuyOverride(
                        sc, ctx, st, sc.legalBuys(ctx.au()), 0L),
                "0 poison cures, no rPois, no Cure Poison spell -> force-buy Neutralize Poison");

        // Holding one cure already satisfies the minimum.
        List<InvEntry> withCure = new ArrayList<>(stockedInv);
        withCure.add(inv('d', "a Potion of Neutralize Poison", 1, 0.4f, ic, gc));
        StoreScreen scCured = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, withCure, 0, 0, 0);
        StockSummary stCured = new StockSummary(scCured, eq, ctx.race(), ctx.cls(), ctx.mhp());
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(
                        scCured, ctx, stCured, scCured.legalBuys(ctx.au()), 0L),
                "holding 1 poison cure must not force another buy");

        // A Cure Poison spell makes the potion unnecessary.
        long spellMask = InvenProps.spBit(InvenProps.SP_CURE_POISON);
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(
                        sc, ctx, st, sc.legalBuys(ctx.au()), spellMask),
                "Cure Poison spell must suppress the forced poison-cure buy");
    }

    @Test
    void alchemyPoisonCureRule4PriceCapPrefersNeutralizeAndResPoisSuppresses() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        // Inventory suppresses Rules 1-3 (maxDepth=1: no Recall pair; 3 Phase Door;
        // 3 Cure Light Wounds: effective heals but no CAP_CURE_POISON) so only Rule #4 can fire.
        List<InvEntry> stockedInv = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc),
                inv('c', "3 Scrolls of Phase Door", 3, 1.5f, ic, gc));
        Ware npWare = ware('a', "40 Potions of Neutralize Poison", 40, 0.4f, 75, ic, gc);
        Ware ccwWare = ware('a', "40 Potions of Cure Critical Wounds", 40, 0.4f, 220, ic, gc);

        // Dedicated Neutralize Poison (75 AU) is always eligible when legalBuy (75 <= 80),
        // even though 75 > au / 2 (40).
        CharContext ctx80 = new CharContext(0, 0, 2, 0, 1, 35, 0, 80, false, 18, 10, 10, 16, 16, true, 15f);
        StoreScreen scNp80 = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(npWare), stockedInv, 0, 0, 0);
        StockSummary stNp80 = new StockSummary(scNp80, eq, ctx80.race(), ctx80.cls(), ctx80.mhp());
        assertEquals(0, stNp80.curePoisonCnt);
        assertTrue(stNp80.effectiveHealCnt > 0, "CLW stock must suppress Rule #3 so only Rule #4 can fire");
        assertEquals(0, StoreController.mandatorySurvivalBuyOverride(
                        scNp80, ctx80, stNp80, scNp80.legalBuys(ctx80.au()), 0L),
                "Neutralize Poison 75 AU at 80 AU must be force-bought");

        // Multi-purpose CCW (220 AU) with no Neutralize Poison in stock is NOT force-bought
        // when 220 > max(100, 230 / 2 = 115).
        CharContext ctx230 = new CharContext(0, 0, 2, 0, 1, 35, 0, 230, false, 18, 10, 10, 16, 16, true, 15f);
        StoreScreen scCcw230 = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(ccwWare), stockedInv, 0, 0, 0);
        StockSummary stCcw230 = new StockSummary(scCcw230, eq, ctx230.race(), ctx230.cls(), ctx230.mhp());
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(
                        scCcw230, ctx230, stCcw230, scCcw230.legalBuys(ctx230.au()), 0L),
                "CCW 220 AU at 230 AU must not be force-bought (220 > max(100, 115))");

        // CCW (220 AU) IS force-bought once affordable: 220 <= 500 / 2 (250).
        CharContext ctx500 = new CharContext(0, 0, 2, 0, 1, 35, 0, 500, false, 18, 10, 10, 16, 16, true, 15f);
        StoreScreen scCcw500 = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(ccwWare), stockedInv, 0, 0, 0);
        StockSummary stCcw500 = new StockSummary(scCcw500, eq, ctx500.race(), ctx500.cls(), ctx500.mhp());
        assertEquals(0, StoreController.mandatorySurvivalBuyOverride(
                        scCcw500, ctx500, stCcw500, scCcw500.legalBuys(ctx500.au()), 0L),
                "CCW 220 AU at 500 AU must be force-bought (220 <= 250)");

        // Both in stock at 500 AU: cheapest eligible cure wins, so Neutralize Poison (75 AU,
        // index 1) is picked over CCW (220 AU, index 0).
        StoreScreen scBoth = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(ccwWare, npWare), stockedInv, 0, 0, 0);
        StockSummary stBoth = new StockSummary(scBoth, eq, ctx500.race(), ctx500.cls(), ctx500.mhp());
        assertEquals(1, StoreController.mandatorySurvivalBuyOverride(
                        scBoth, ctx500, stBoth, scBoth.legalBuys(ctx500.au()), 0L),
                "Neutralize Poison must be preferred over pricier CCW when both are in stock");

        // Equipping RES_POIS suppresses the forced buy entirely.
        GearItem[] eqRPois = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        eqRPois[GearProps.EQ_RIGHT] = gc.parse("a Ring of Resist Poison   0.2 lb");
        assertNotNull(eqRPois[GearProps.EQ_RIGHT]);
        StoreScreen scRPois = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(ccwWare, npWare), stockedInv, 0, 0, 0);
        StockSummary stRPois = new StockSummary(scRPois, eqRPois, ctx500.race(), ctx500.cls(), ctx500.mhp());
        int poisIdx = GearProps.elemIndex("POIS");
        assertTrue(poisIdx >= 0 && ((stRPois.kitResMask >>> poisIdx) & 1L) != 0L,
                "Ring of Resist Poison fixture must set kitResMask POIS bit");
        assertEquals(-1, StoreController.mandatorySurvivalBuyOverride(
                        scRPois, ctx500, stRPois, scRPois.legalBuys(ctx500.au()), 0L),
                "RES_POIS must suppress the forced poison-cure buy");
    }

    @Test
    void townMemoryPreventsSameTripBuySellPingPongAndResetsOnDungeonEntry() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        TownMemory tm = new TownMemory();

        int clwId = ic.parse("a Potion of Cure Light Wounds");
        int swordId = ic.parse("a Short Sword (1d7) (+0,+0)");
        tm.recordBuy(clwId);
        tm.recordSell(swordId);
        assertTrue(tm.wasBoughtInTown(clwId));
        assertTrue(tm.wasSoldInTown(swordId));

        List<Ware> wares = List.of(ware('a', "a Short Sword (1d7) (+0,+0)", 1, 8.0f, 50, ic, gc));
        List<InvEntry> inv = List.of(inv('a', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc));
        StoreScreen sc = new StoreScreen(StoreScreen.STORE_BLACK, wares, inv, 0, 0, 0);
        CharContext ctx = new CharContext(0, 0, 10, 0, 10, 120, 0, 500, false, 18, 10, 10, 16, 16, true, 20f);
        GearItem[] eq = baseEquip(gc, "the Phial of Galadriel   1.0 lb");
        StockSummary st = new StockSummary(sc, eq, ctx.race(), ctx.cls(), ctx.mhp());

        boolean[] legalBuy = sc.legalBuys(ctx.au());
        boolean[] legalSell = sc.legalSells(ctx.cls());
        assertTrue(legalBuy[0]);
        assertTrue(legalSell[0]);

        StoreController.applyEquilibriumGuards(sc, ctx, st, new float[1][], new float[1][],
                new float[] {Float.NaN}, new float[] {-2.0f}, tm, 0L, 0, legalBuy, legalSell);
        assertFalse(legalBuy[0], "Must block buying back item just sold in same town trip");
        assertFalse(legalSell[0], "Must block selling item just bought in same town trip");

        // Entering dungeon resets bought/sold trip memory
        tm.onDepth(1);
        assertFalse(tm.wasBoughtInTown(clwId));
        assertFalse(tm.wasSoldInTown(swordId));
    }

    @Test
    void equilibriumGuardsBlockSaturatedBuysProtectEssentialSellsAndAllowStarvingLiquidation() {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        CharContext ctx = new CharContext(0, 0, 2, 0, 2, 45, 0, 200, false, 18, 10, 10, 16, 16, true, 20f);

        List<Ware> genWares = List.of(
                ware('a', "40 Rations of Food", 40, 0.8f, 3, ic, gc),
                ware('b', "40 Wooden Torches (5000 turns)", 40, 2.2f, 6, ic, gc));
        List<InvEntry> stockedInv = List.of(
                inv('a', "6 Rations of Food", 6, 4.8f, ic, gc),
                inv('b', "5 Wooden Torches (5000 turns)", 5, 11.0f, ic, gc),
                inv('c', "a Potion of Neutralize Poison", 1, 0.4f, ic, gc),
                inv('d', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc));
        StoreScreen sc = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, stockedInv, 0, 0, 0);
        StockSummary st = new StockSummary(sc, eq, ctx.race(), ctx.cls(), ctx.mhp());

        boolean[] legalBuy = sc.legalBuys(ctx.au());
        boolean[] legalSell = sc.legalSells(ctx.cls());
        // Module C reports saturated (-5.6 rations, -5.2 torches) and positive keep (+1.8 neutral poison, +2.0 CLW)
        StoreController.applyEquilibriumGuards(sc, ctx, st, new float[2][], new float[4][],
                new float[] {-5.6f, -5.2f}, new float[] {0.5f, 0.4f, 1.8f, 2.0f},
                new TownMemory(), 0L, 0, legalBuy, legalSell);

        assertFalse(legalBuy[0], "Saturated rations (U < 0) must be blocked");
        assertFalse(legalBuy[1], "Saturated torches (U < 0) must be blocked");
        assertFalse(legalSell[0], "Positive keep score rations must be protected from sell");
        assertFalse(legalSell[1], "Positive keep score torches must be protected from sell");

        // Starving & broke exception: 0 food, 2 AU, ST_HUNGRY -> allow selling item even with positive keep score
        CharContext broke = new CharContext(0, 0, 2, 0, 2, 45, 0, 2, false, 18, 10, 10, 16, 16, true, 10f);
        List<InvEntry> onlyPotions = List.of(inv('a', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc));
        StoreScreen alchBroke = new StoreScreen(StoreScreen.STORE_ALCHEMY, List.of(), onlyPotions, 0, 0, 0);
        StockSummary stBroke = new StockSummary(alchBroke, eq, broke.race(), broke.cls(), broke.mhp());
        boolean[] lbBroke = alchBroke.legalBuys(broke.au());
        boolean[] lsBroke = alchBroke.legalSells(broke.cls());
        StoreController.applyEquilibriumGuards(alchBroke, broke, stBroke, new float[0][], new float[1][],
                new float[0], new float[] {1.5f}, new TownMemory(), 0L, InvenProps.ST_HUNGRY, lbBroke, lsBroke);
        assertTrue(lsBroke[0], "Starving & broke (< 5 AU, 0 food) must allow liquidating to buy food");

        // Duplicate wearable anti-spam: once a Cloak is bought in this town trip, a 2nd Cloak is blocked!
        Ware cloakWare = ware('m', "40 Cloaks [1,+0]", 40, 1.0f, 6, ic, gc);
        TownMemory tmCloak = new TownMemory();
        tmCloak.recordBuy(cloakWare.itemId(), cloakWare.gear());
        GearItem[] eqNoCloak = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");
        eqNoCloak[GearProps.EQ_BACK] = GearItem.empty(GearProps.EQUIP_TO_SLOT[GearProps.EQ_BACK]);
        StoreScreen scCloak = new StoreScreen(StoreScreen.STORE_GENERAL, List.of(cloakWare),
                List.of(inv('a', "a Cloak [1,+0]", 1, 1.0f, ic, gc)), 0, 0, 0);
        StockSummary stCloak = new StockSummary(scCloak, eqNoCloak, ctx.race(), ctx.cls(), ctx.mhp());
        boolean[] lbCloak = scCloak.legalBuys(ctx.au());
        boolean[] lsCloak = scCloak.legalSells(ctx.cls());
        StoreController.applyEquilibriumGuards(scCloak, ctx, stCloak,
                new float[][] {{6.0f, 0.0f, 6.0f}}, new float[][] {{6.0f, 0.0f, 6.0f}},
                new float[] {Float.NaN}, new float[] {Float.NaN}, tmCloak, 0L, 0, lbCloak, lsCloak);
        assertFalse(lbCloak[0], "Must never buy a 2nd Cloak in the same town trip");
    }

    private static boolean hasCheckpoint(Path dir, String prefix) throws java.io.IOException {
        if (!Files.isDirectory(dir)) return false;
        try (var stream = Files.list(dir)) {
            return stream.anyMatch(p -> {
                String n = p.getFileName().toString();
                return n.startsWith(prefix + "-") && n.endsWith(".params");
            });
        }
    }

    @Test
    void legacyStoreCheckpointLoadsCleanlyAndEquilibriumStopsTorchSpamWithRealInvenEvaluator() throws Exception {
        Path legacyStore = Path.of("runs/store-20261219-091824");
        Path invenModel = Path.of("runs/inven-20261227-232349");
        Path gearModel = Path.of("runs/gear-20261228-081029");
        if (!hasCheckpoint(legacyStore, "store") || !hasCheckpoint(invenModel, "inven")
                || !hasCheckpoint(gearModel, "gear")) return;

        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquip(gc, "a Wooden Torch (4500 turns)   2.2 lb");

        List<Ware> genWares = List.of(
                ware('h', "40 Rations of Food", 40, 0.8f, 3, ic, gc),
                ware('n', "40 Wooden Torches (5000 turns)", 40, 2.2f, 6, ic, gc));

        try (StoreController ctrl = StoreController.load(legacyStore, Device.cpu());
             GearEvaluator ge = GearEvaluator.load(gearModel, Device.cpu());
             InvenEvaluator ie = InvenEvaluator.load(invenModel, Device.cpu())) {
            assertTrue(ctrl.policy().wasWidenedFromLegacyV1(), "Legacy v1 store checkpoint must be transparently widened");

            // Simulate repeated visits to General Store starting from 0 food, 0 torches, 340 AU:
            // Must buy food & torches up to equilibrium and STOP (no 15x torch spam!)
            int au = 340;
            int food = 0, torches = 0;
            TownMemory tm = new TownMemory();
            for (int step = 0; step < 25; step++) {
                List<InvEntry> inv = new ArrayList<>();
                char let = 'a';
                if (food > 0) inv.add(inv(let++, food + " Rations of Food", food, food * 0.8f, ic, gc));
                if (torches > 0) inv.add(inv(let++, torches + " Wooden Torches (5000 turns)", torches, torches * 2.2f, ic, gc));
                CharContext ctx = new CharContext(0, 0, 1, 0, 0, 20, 0, au, false, 18, 10, 10, 16, 16, true,
                        10f + food * 0.8f + torches * 2.2f);
                StoreScreen sc = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, inv, 0, 0, 0);
                StoreController.Decision dec = ctrl.choose(sc, eq, ctx, ge, ie, tm, 0L, 0, 0f);
                assertNotNull(dec);
                if (dec.action() == StoreController.Action.LEAVE) break;
                assertEquals(StoreController.Action.BUY, dec.action());
                au -= dec.price();
                if (dec.letter() == 'h') food++;
                else if (dec.letter() == 'n') torches++;
            }
            assertTrue(food >= 3 && food <= 8, "Equilibrium food count should be 3..8, got " + food);
            assertTrue(torches >= 1 && torches <= 7, "Equilibrium torch count should be 1..7 (no spam!), got " + torches);

            // Also verify legacy 5-arg choose(invenEval=null) still works without throwing
            CharContext ctxLegacy = new CharContext(0, 0, 1, 0, 0, 20, 0, 80, false, 18, 10, 10, 16, 16, true, 15f);
            StoreScreen scLegacy = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, List.of(), 0, 0, 0);
            StoreController.Decision decLegacy = ctrl.choose(scLegacy, eq, ctxLegacy, ge, 0f);
            assertNotNull(decLegacy);
            assertNotEquals(0f, decLegacy.prob());
        }
    }

    @Test
    void storePolicyV2CheckpointLoadsOnCpuAndPassesAllSanityProbes() throws Exception {
        Path v2Store = Path.of("runs/store-20261228-083724");
        Path invenModel = Path.of("runs/inven-20261227-232349");
        Path gearModel = Path.of("runs/gear-20261228-081029");
        if (!hasCheckpoint(v2Store, "store") || !hasCheckpoint(invenModel, "inven")
                || !hasCheckpoint(gearModel, "gear")) return;

        try (StoreController ctrl = StoreController.load(v2Store, Device.cpu());
             GearEvaluator ge = GearEvaluator.load(gearModel, Device.cpu());
             InvenEvaluator ie = InvenEvaluator.load(invenModel, Device.cpu())) {
            assertFalse(ctrl.policy().wasWidenedFromLegacyV1(), "Native v2 checkpoint should not trigger legacy widening");
            int[] tally = StoreTrain.runSanityProbe(ctrl, ge, ie);
            assertEquals(tally[1], tally[0], "All StoreTrain v2 qualitative probes must PASS");
        }
    }
}
