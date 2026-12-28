package angband.training.inven;

import angband.training.gear.CombatCalc;
import angband.training.inven.InvenCatalog.InvenItem;

import org.junit.jupiter.api.Test;

import static angband.training.inven.InvenProps.*;
import static org.junit.jupiter.api.Assertions.*;

class InvenCatalogTest {

    @Test
    void parsesPotionsScrollsFoodAndMushrooms() {
        InvenCatalog ic = InvenCatalog.get();

        InvenItem clw = ic.parse("10 Potions of Cure Light Wounds   4.0 lb");
        assertTrue(clw.present);
        assertTrue(clw.isManagedCandidate());
        assertEquals(CAT_POTION, clw.def.category());
        assertEquals(10, clw.stackCount);
        assertEquals(0.4f, clw.unitWeightLb, 1e-3f);
        assertEquals(20f, clw.def.healHp(), 1e-3f);
        assertTrue(clw.def.hasCap(CAP_HEAL));
        assertFalse(clw.def.hasCap(CAP_CURE_POISON));

        InvenItem ccw = ic.parse("6 Potions of Cure Critical Wounds   2.4 lb");
        assertEquals(60f, ccw.def.healHp(), 1e-3f);
        assertTrue(ccw.def.hasCap(CAP_CURE_POISON));
        assertTrue(ccw.def.hasCap(CAP_CURE_CONF));
        assertTrue(ccw.def.hasCap(CAP_CURE_BLIND));
        assertTrue(ccw.def.hasCap(CAP_CURE_STUN));

        InvenItem np = ic.parse("a Potion of Neutralize Poison   0.4 lb");
        assertTrue(np.def.hasCap(CAP_CURE_POISON));
        assertEquals(0f, np.def.healHp(), 1e-3f);

        InvenItem poison = ic.parse("2 Potions of Poison   0.8 lb");
        assertTrue(poison.def.isHarmful());

        InvenItem phase = ic.parse("5 Scrolls of Phase Door   2.5 lb");
        assertEquals(CAT_SCROLL, phase.def.category());
        assertEquals(5, phase.stackCount);
        assertEquals(0.5f, phase.unitWeightLb, 1e-3f);
        assertTrue(phase.def.hasCap(CAP_PHASE_DOOR));

        InvenItem ration = ic.parse("40 Rations of Food   0.8 lb   3"); // store format (unit weight + price)
        assertEquals(CAT_FOOD, ration.def.category());
        assertEquals(40, ration.stackCount);
        assertEquals(0.8f, ration.unitWeightLb, 1e-3f);
        assertTrue(ration.def.hasCap(CAP_FOOD_HI));
        assertEquals(30, ration.def.nutrition());

        InvenItem waybread = ic.parse("3 Pieces of Elvish Waybread   0.9 lb");
        assertTrue(waybread.def.hasCap(CAP_FOOD_HI));
        assertTrue(waybread.def.hasCap(CAP_CURE_POISON));
        assertEquals(75, waybread.def.nutrition());

        InvenItem terror = ic.parse("a Mushroom of Terror   0.1 lb");
        assertEquals(CAT_MUSHROOM, terror.def.category());
        assertTrue(terror.def.isHarmful());
    }

    @Test
    void parsesWandsStavesRodsChargesAndCharging() {
        InvenCatalog ic = InvenCatalog.get();

        InvenItem wand = ic.parse("a Wand of Teleport Other (8 charges)   1.0 lb");
        assertEquals(CAT_WAND, wand.def.category());
        assertEquals(8, wand.charges);
        assertTrue(wand.def.hasCap(CAP_TELEPORT_OTHER));

        InvenItem emptyWand = ic.parse("a Wand of Magic Missile (0 charges)   1.0 lb");
        assertEquals(0, emptyWand.charges);
        assertTrue(emptyWand.def.hasCap(CAP_ATTACK_DEVICE));

        InvenItem staff = ic.parse("2 Staves of Healing (4 charges)   10.0 lb");
        assertEquals(CAT_STAFF, staff.def.category());
        assertEquals(2, staff.stackCount);
        assertEquals(4, staff.charges);
        assertEquals(5.0f, staff.unitWeightLb, 1e-3f);
        assertTrue(staff.def.isReusable());
        assertEquals(2, staff.singleUnit().charges);

        InvenItem rodCuring = ic.parse("5 Rods of Curing (2 charging)   7.5 lb");
        assertEquals(CAT_ROD, rodCuring.def.category());
        assertEquals(5, rodCuring.stackCount);
        assertEquals(2, rodCuring.chargingCount);
        assertEquals(1.5f, rodCuring.unitWeightLb, 1e-3f);
        assertTrue(rodCuring.def.isReusable());
        assertTrue(rodCuring.def.hasCap(CAP_CURE_POISON));
        assertTrue(rodCuring.def.hasCap(CAP_CURE_BLIND));
        assertTrue(rodCuring.def.hasCap(CAP_CURE_CONF));

        InvenItem rodBrace = ic.parse("a Rod of Recall {charging}   1.5 lb");
        assertEquals(1, rodBrace.chargingCount);
        assertTrue(rodBrace.def.hasCap(CAP_RECALL));
    }

    @Test
    void parsesFuelTorchesBooksAmmoAndUnknownFlavors() {
        InvenCatalog ic = InvenCatalog.get();

        InvenItem torch = ic.parse("6 Wooden Torches (4500 turns)   13.2 lb");
        assertTrue(torch.isManagedCandidate());
        assertEquals(CAT_LIGHT_FUEL, torch.def.category());
        assertEquals(6, torch.stackCount);
        assertEquals(4500, torch.fuelTurns);
        assertEquals(2.2f, torch.unitWeightLb, 1e-2f);
        assertFalse(torch.egoLight);

        InvenItem egoTorch = ic.parse("a Wooden Torch of Brightness (4500 turns)   2.2 lb");
        assertTrue(egoTorch.egoLight);
        assertFalse(egoTorch.isManagedCandidate());

        InvenItem townBook = ic.parse("a Book of Magic Spells [First Spells]   3.0 lb");
        assertTrue(townBook.isManagedCandidate());
        assertEquals(CAT_BOOK, townBook.def.category());
        assertFalse(townBook.def.isDungeonBook());

        InvenItem dungeonBook = ic.parse("a Book of Magic Spells [Wizard's Tome of Power]   3.0 lb");
        assertTrue(dungeonBook.def.isDungeonBook());

        InvenItem arrow = ic.parse("20 Arrows of Flame (1d4) (+6,+7)   4.0 lb");
        assertTrue(arrow.isManagedCandidate());
        assertEquals(CAT_ARROW, arrow.def.category());
        assertEquals(CombatCalc.AMMO_ARROW, arrow.def.ammoType());
        assertEquals(20, arrow.stackCount);
        assertEquals(1, arrow.dd);
        assertEquals(4, arrow.ds);
        assertEquals(6, arrow.toHit);
        assertEquals(7, arrow.toDam);
        assertTrue(arrow.egoAmmo);
        assertEquals(0.2f, arrow.unitWeightLb, 1e-3f);

        InvenItem unkPot = ic.parse("3 Azure Potions {??}   1.2 lb");
        assertTrue(unkPot.unknown);
        assertTrue(unkPot.isManagedCandidate());
        assertEquals(CAT_POTION, unkPot.def.category());

        InvenItem sword = ic.parse("a Long Sword (2d5) (+4,+5)   13.0 lb");
        assertFalse(sword.isManagedCandidate());

        assertFalse(InvenItem.EMPTY.present);
        assertFalse(ic.parse("(nothing)").present);
    }
}
