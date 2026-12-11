package angband.training.gear;

import angband.training.gear.GearCatalog.GearItem;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GearCatalogTest {

    private static final GearCatalog GC = GearCatalog.get();

    @Test
    void parsesArtifactsWithBonusesModsAndResists() {
        GearItem narthanc = GC.parse("the Dagger 'Narthanc' (1d4) (+9,+12) [+10]   1.2 lb");
        assertNotNull(narthanc);
        assertEquals(GearProps.SLOT_WEAPON, narthanc.slot);
        assertTrue(narthanc.artId > 0);
        assertEquals(1, narthanc.dd);
        assertEquals(4, narthanc.ds);
        assertEquals(9, narthanc.toHit);
        assertEquals(12, narthanc.toDam);
        assertEquals(10, narthanc.toAc);
        assertTrue(narthanc.resists[GearProps.elemIndex("FIRE")] > 0);

        GearItem ringil = GC.parse("the Long Sword 'Ringil' (4d5) (+22,+25) <+10, +1> 13.0 lb");
        assertNotNull(ringil);
        assertEquals(GearProps.SLOT_WEAPON, ringil.slot);
        assertTrue(ringil.artId > 0);
        assertEquals(4, ringil.dd);
        assertEquals(5, ringil.ds);
        assertEquals(22, ringil.toHit);
        assertEquals(25, ringil.toDam);
        assertEquals(10f, ringil.mods[GearProps.modIndex("SPEED")], 0.01f);

        for (String sample : new String[] {
                "the Ring of Barahir <+1>                          0.2 lb",
                "the Jewel 'Evenstar' <+2>                         0.3 lb",
                "the Necklace of the Dwarves <+3, +5, +1>          0.3 lb",
                "the Amulet of Carlammas <+1, +3>                  0.3 lb",
                "the Phial of Galadriel <+4>                       1.0 lb"
        }) {
            GearItem art = GC.parse(sample);
            assertNotNull(art, () -> "failed to parse artifact: " + sample);
            assertTrue(art.artId > 0, () -> "expected artifact id for: " + sample);
        }
    }

    @Test
    void parsesEgosTruncatedArmourUnknownRingsAndLights() {
        GearItem defender = GC.parse("a Broad Sword (Defender) (2d5) (+8,+9) [+4] <+2>  15.0 lb");
        assertNotNull(defender);
        assertEquals(GearProps.SLOT_WEAPON, defender.slot);
        assertTrue(defender.egoId > 0);
        assertEquals(8, defender.toHit);
        assertEquals(9, defender.toDam);
        assertEquals(4, defender.toAc);

        GearItem truncated = GC.parse("Studded Leather Armour of Resist Lightning (-1) [12,+  10.0 lb");
        assertNotNull(truncated);
        assertEquals(GearProps.SLOT_BODY, truncated.slot);
        assertTrue(truncated.egoId > 0);
        assertTrue(truncated.resists[GearProps.elemIndex("ELEC")] > 0);

        GearItem sandals = GC.parse("a Pair of Leather Sandals of Slow Descent [1,+6]  1.5 lb");
        assertNotNull(sandals);
        assertEquals(GearProps.SLOT_BOOTS, sandals.slot);
        assertTrue(sandals.egoId > 0);
        assertEquals(1, sandals.baseAc);
        assertEquals(6, sandals.toAc);

        GearItem speedRing = GC.parse("a Ring of Speed <+7>                              0.2 lb");
        assertNotNull(speedRing);
        assertEquals(GearProps.SLOT_RING, speedRing.slot);
        assertEquals(7f, speedRing.mods[GearProps.modIndex("SPEED")], 0.01f);

        GearItem goldRing = GC.parse("a Gold Ring                                       0.2 lb");
        assertNotNull(goldRing);
        assertEquals(GearProps.SLOT_RING, goldRing.slot);
        assertTrue(goldRing.unknown);

        GearItem brightTorch = GC.parse("a Wooden Torch of Brightness (2258 turns) <+1>    2.2 lb");
        assertNotNull(brightTorch);
        assertEquals(GearProps.SLOT_LIGHT, brightTorch.slot);
        assertTrue(brightTorch.egoId > 0);
        assertEquals(2258, brightTorch.fuelTurns);
    }

    @Test
    void normalizesStackWeightsToSingleItemWeight() {
        GearItem oneTorch = GC.parse("a Wooden Torch (5000 turns)   2.2 lb");
        GearItem threeTorches = GC.parse("3 Wooden Torches (5000 turns)   6.6 lb");
        GearItem nineTorches = GC.parse("9 Wooden Torches (5000 turns)   19.8 lb");
        assertNotNull(oneTorch);
        assertNotNull(threeTorches);
        assertNotNull(nineTorches);
        assertEquals(2.2f, oneTorch.weightLb, 0.05f);
        assertEquals(2.2f, threeTorches.weightLb, 0.05f);
        assertEquals(2.2f, nineTorches.weightLb, 0.05f);
        assertEquals(5000, threeTorches.fuelTurns);

        GearItem oneDagger = GC.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        GearItem fiveDaggers = GC.parse("5 Daggers (1d4) (+0,+0)   6.0 lb");
        assertNotNull(oneDagger);
        assertNotNull(fiveDaggers);
        assertEquals(1.2f, oneDagger.weightLb, 0.05f);
        assertEquals(1.2f, fiveDaggers.weightLb, 0.05f);
    }
}
