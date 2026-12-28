package angband.training.inven;

import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenFeatureEncoder.PackSummary;

import org.junit.jupiter.api.Test;

import java.util.List;

import static angband.training.inven.InvenProps.*;
import static org.junit.jupiter.api.Assertions.*;

class InvenFeatureEncoderTest {

    private static GearItem[] torchKit() {
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        eq[GearProps.EQ_WEAPON] = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        eq[GearProps.EQ_LIGHT] = gc.parse("a Wooden Torch (4500 turns)   2.2 lb");
        return eq;
    }

    @Test
    void stripOneUnitMatchesPreAdditionStateExactly() {
        InvenCatalog ic = InvenCatalog.get();
        GearItem[] eq = torchKit();

        // Case 1: stack of 6 -> strip 1 unit == baseline stack of 5 + adding +1 unit
        CharContext ctx5 = new CharContext(0, 0, 5, 3, 3, 60, 0, 300, false, 16f, 10f, 10f, 15f, 15f, true, 30.0f);
        CharContext ctx6 = new CharContext(0, 0, 5, 3, 3, 60, 0, 300, false, 16f, 10f, 10f, 15f, 15f, true, 30.8f);
        EquipSummary eqSum = InvenCatalog.summarizeEquip(eq, ctx5);

        PackState p5 = new PackState(ctx5, eqSum, List.of(
                ic.parse("5 Rations of Food   4.0 lb"),
                ic.parse("3 Wooden Torches (4500 turns)   6.6 lb")),
                0, 0, 0, 0, 0L, 0);
        PackState p6 = new PackState(ctx6, eqSum, List.of(
                ic.parse("6 Rations of Food   4.8 lb"),
                ic.parse("3 Wooden Torches (4500 turns)   6.6 lb")),
                0, 0, 0, 0, 0L, 0);
        PackState p6Stripped = p6.withoutOneUnit(0);

        InvenItem candAdd = ic.parse("40 Rations of Food   0.8 lb   3"); // store ware
        InvenItem candKeep = p6.packItems.get(0); // pack stack

        assertSameEncoding(p5, candAdd, p6Stripped, candKeep);

        // Case 2: stack of 1 -> strip 1 unit frees the slot (exact match with 0-item baseline)
        CharContext ctx0 = new CharContext(0, 0, 5, 3, 3, 60, 0, 300, false, 16f, 10f, 10f, 15f, 15f, true, 26.0f);
        CharContext ctx1 = new CharContext(0, 0, 5, 3, 3, 60, 0, 300, false, 16f, 10f, 10f, 15f, 15f, true, 26.8f);
        PackState p0 = new PackState(ctx0, eqSum, List.of(ic.parse("3 Wooden Torches (4500 turns)   6.6 lb")),
                0, 0, 0, 0, 0L, 0);
        PackState p1 = new PackState(ctx1, eqSum, List.of(
                ic.parse("3 Wooden Torches (4500 turns)   6.6 lb"),
                ic.parse("a Ration of Food   0.8 lb")),
                0, 0, 0, 0, 0L, 0);
        PackState p1Stripped = p1.withoutOneUnit(1);
        assertEquals(p0.freePackSlots(), p1Stripped.freePackSlots());
        assertSameEncoding(p0, candAdd, p1Stripped, p1.packItems.get(1));
    }

    private static void assertSameEncoding(PackState a, InvenItem candA, PackState b, InvenItem candB) {
        float[] aggA = new float[InvenFeatureEncoder.PACK_AGG_DIM];
        float[] aggB = new float[InvenFeatureEncoder.PACK_AGG_DIM];
        PackSummary sumA = new PackSummary();
        PackSummary sumB = new PackSummary();
        InvenFeatureEncoder.encodePackAgg(a, aggA, 0, sumA);
        InvenFeatureEncoder.encodePackAgg(b, aggB, 0, sumB);
        assertArrayEquals(aggA, aggB, 1e-5f, "packAgg must match identically");

        float[] slotsA = new float[InvenFeatureEncoder.MAX_PACK * InvenFeatureEncoder.ITEM_DIM];
        float[] slotsB = new float[InvenFeatureEncoder.MAX_PACK * InvenFeatureEncoder.ITEM_DIM];
        long[] idsA = new long[InvenFeatureEncoder.MAX_PACK];
        long[] idsB = new long[InvenFeatureEncoder.MAX_PACK];
        InvenFeatureEncoder.encodePackSlots(a, slotsA, 0, idsA, 0);
        InvenFeatureEncoder.encodePackSlots(b, slotsB, 0, idsB, 0);
        assertArrayEquals(idsA, idsB);
        assertArrayEquals(slotsA, slotsB, 1e-5f, "packSlots must match identically");

        float[] charA = new float[InvenFeatureEncoder.CHAR_DIM];
        float[] charB = new float[InvenFeatureEncoder.CHAR_DIM];
        InvenFeatureEncoder.encodeChar(a, charA, 0);
        InvenFeatureEncoder.encodeChar(b, charB, 0);
        assertArrayEquals(charA, charB, 1e-5f, "charFeats must match identically");

        float[] itemA = new float[InvenFeatureEncoder.ITEM_DIM];
        float[] itemB = new float[InvenFeatureEncoder.ITEM_DIM];
        InvenFeatureEncoder.encodeItem(candA, true, itemA, 0);
        InvenFeatureEncoder.encodeItem(candB, true, itemB, 0);
        assertArrayEquals(itemA, itemB, 1e-5f, "unit candidate feats must match identically");

        float[] margA = new float[InvenFeatureEncoder.MARGINAL_DIM];
        float[] margB = new float[InvenFeatureEncoder.MARGINAL_DIM];
        InvenFeatureEncoder.encodeMarginal(candA, sumA, margA, 0);
        InvenFeatureEncoder.encodeMarginal(candB, sumB, margB, 0);
        assertArrayEquals(margA, margB, 1e-5f, "marginal feats must match identically");
    }

    @Test
    void substitutionAndCoverageFlagsWorkForRodsResistsNoFuelAndSpells() {
        InvenCatalog ic = InvenCatalog.get();
        GearCatalog gc = GearCatalog.get();
        CharContext w18 = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                18, 18, 18, 220, 0, 5000, false, 18f, 10f, 10f, 17f, 17f, true, 60f);

        // 1. 5 Rods of Curing subsume Neutralize Poison identically to rPois or Cure Poison spell
        GearItem[] phialKit = torchKit();
        phialKit[GearProps.EQ_LIGHT] = gc.parse("the Phial of Galadriel   1.0 lb");
        EquipSummary phialEq = InvenCatalog.summarizeEquip(phialKit, w18);
        assertEquals(LIGHT_PERM, phialEq.lightKind());

        PackState noCures = new PackState(w18, phialEq, List.of(), 0, 0, 0, 0, 0L, 0);
        PackState fiveRods = new PackState(w18, phialEq, List.of(ic.parse("5 Rods of Curing   7.5 lb")),
                0, 0, 0, 0, 0L, 0);
        PackState spellCure = new PackState(w18, phialEq, List.of(), 0, 0, 0, 0, spBit(SP_CURE_POISON), 0);

        InvenItem np = ic.parse("a Potion of Neutralize Poison   0.4 lb");
        PackSummary sNone = new PackSummary(), sRods = new PackSummary(), sSpell = new PackSummary();
        float[] agg = new float[InvenFeatureEncoder.PACK_AGG_DIM];
        InvenFeatureEncoder.encodePackAgg(noCures, agg, 0, sNone);
        InvenFeatureEncoder.encodePackAgg(fiveRods, agg, 0, sRods);
        InvenFeatureEncoder.encodePackAgg(spellCure, agg, 0, sSpell);

        assertEquals(0, sNone.curePoisonCov);
        assertEquals(20, sRods.curePoisonCov);
        assertEquals(20, sSpell.curePoisonCov);
        assertTrue(sNone.hasPermLightOrNecro);

        float[] mNone = new float[InvenFeatureEncoder.MARGINAL_DIM];
        float[] mRods = new float[InvenFeatureEncoder.MARGINAL_DIM];
        float[] mSpell = new float[InvenFeatureEncoder.MARGINAL_DIM];
        InvenFeatureEncoder.encodeMarginal(np, sNone, mNone, 0);
        InvenFeatureEncoder.encodeMarginal(np, sRods, mRods, 0);
        InvenFeatureEncoder.encodeMarginal(np, sSpell, mSpell, 0);

        // Substitution block starts at index 17 (9 exact + 8 sameCap); index 23 is isStrictlySubsumed
        assertEquals(0f, mNone[23], "Neutralize Poison should NOT be subsumed with 0 cures");
        assertEquals(1f, mRods[23], "Neutralize Poison MUST be subsumed with 5 Rods of Curing");
        assertEquals(1f, mSpell[23], "Neutralize Poison MUST be subsumed with castable Cure Poison");

        // EMPTY item encodes present bit = 0.0 and all zeros
        float[] emptyFeat = new float[InvenFeatureEncoder.ITEM_DIM];
        InvenFeatureEncoder.encodeItem(InvenItem.EMPTY, true, emptyFeat, 0);
        assertEquals(0f, emptyFeat[0]);
        assertEquals(0L, InvenFeatureEncoder.encodeItemId(InvenItem.EMPTY));

        // Character encoding must be invariant between town (depth=0) and dungeon (depth>0) for same maxDepth
        CharContext townCtx = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                18, 0, 18, 220, 0, 5000, false, 18f, 10f, 10f, 17f, 17f, true, 60f);
        PackState townState = new PackState(townCtx, phialEq, List.of(), 0, 0, 0, 0, 0L, 0);
        float[] charDungeon = new float[InvenFeatureEncoder.CHAR_DIM];
        float[] charTown = new float[InvenFeatureEncoder.CHAR_DIM];
        InvenFeatureEncoder.encodeChar(noCures, charDungeon, 0);
        InvenFeatureEncoder.encodeChar(townState, charTown, 0);
        assertArrayEquals(charDungeon, charTown, 1e-6f, "charFeats must not leak town vs dungeon current depth");
    }
}
