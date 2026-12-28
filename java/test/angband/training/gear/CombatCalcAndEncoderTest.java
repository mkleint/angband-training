package angband.training.gear;

import angband.training.Snapshot;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearFeatureEncoder.KitState;
import angband.training.gear.GearPairExtractor.GearPair;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.zip.GZIPOutputStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CombatCalcAndEncoderTest {

    private static final GearCatalog GC = GearCatalog.get();

    private static GearItem[] emptyEquip() {
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        return eq;
    }

    // --- P1: Blows/round, heavy weapon, melee DPS, delta kit DPS, bow matching ammo ---

    @Test
    void calcBlowsMatchesAngband42TablesAndHeavyWieldCollapse() {
        // Low-level Dwarf Warrior (STR 17 -> ind 14, hold 28 lb, adj_str_blow 17; DEX 13 -> ind 10, adj_dex_blow 1)
        int str17 = CombatCalc.statIndex(17f);
        int dex13 = CombatCalc.statIndex(13f);
        assertEquals(14, str17);
        assertEquals(10, dex13);

        // 30.0 lb Lance exceeds STR 17 hold limit (28 lb) -> heavy_wield = true, collapses to 1.0 blow/round
        assertTrue(CombatCalc.isHeavyWield(str17, 30.0f));
        assertEquals(1.0f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, str17, dex13, 30.0f, 0), 1e-4f);

        // 1.2 lb Dagger: div = max(12, 30) = 30, strIndex = 17*5/30 = 2, dexIndex = 1 -> blows_table[2][1] = 85 -> 1.17
        assertFalse(CombatCalc.isHeavyWield(str17, 1.2f));
        assertEquals(1.17f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, str17, dex13, 1.2f, 0), 1e-4f);

        // Mid-game Warrior (STR 18/50 -> ind 20, adj_str_blow 70; DEX 17 -> ind 14, adj_dex_blow 2)
        // Dagger 1.2 lb: div=30, strIndex=min(11, 70*5/30)=11, dexIndex=2 -> blows_table[11][2]=26 -> 10000/26 = 384 (3.84)
        // Lance 30.0 lb: div=300, strIndex=70*5/300=1, dexIndex=2 -> blows_table[1][2]=85 -> 1.17
        int str1850 = CombatCalc.statIndex(23f);
        int dex17 = CombatCalc.statIndex(17f);
        assertEquals(3.84f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, str1850, dex17, 1.2f, 0), 1e-4f);
        assertEquals(1.17f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, str1850, dex17, 30.0f, 0), 1e-4f);

        // +1 extra blow adds 1.0 blow/round even above class max_attacks
        int strCap = CombatCalc.statIndex(40f);
        int dexCap = CombatCalc.statIndex(40f);
        assertEquals(6.0f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, strCap, dexCap, 3.0f, 0), 1e-4f);
        assertEquals(7.0f, CombatCalc.calcBlows(CombatCalc.CLASS_WARRIOR, strCap, dexCap, 3.0f, 1), 1e-4f);

        // Rogue min_weight = 20 (2.0 lb), Blackguard min_weight = 100 (10.0 lb)
        assertTrue(CombatCalc.calcBlows(CombatCalc.CLASS_ROGUE, str1850, dex17, 1.2f, 0)
                > CombatCalc.calcBlows(CombatCalc.CLASS_BLACKGUARD, str1850, dex17, 1.2f, 0));
    }

    @Test
    void deltaKitMeleeDpsScalesWithKitWeaponBlows() {
        GearItem dagger = GC.parse("a Dagger (1d4) (+4,+4)   1.2 lb");
        GearItem lance = GC.parse("a Lance (2d8) (+4,+4)   30.0 lb");
        GearItem ringDam = GC.parse("a Ring of Damage (+10)   0.2 lb");
        // Note: Ring of Damage (+10) parses toDam or toHit depending on format; test explicit (+0,+10) gauntlets too
        GearItem slaying = GC.parse("a Set of Leather Gloves of Slaying (+4,+10) [1,+3]   0.5 lb");
        assertNotNull(dagger);
        assertNotNull(lance);
        assertNotNull(slaying);
        assertEquals(10, slaying.toDam);

        CharContext w = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                20, 20, 20, 300, 0, 5000, false, 23f, 10f, 10f, 17f, 18f, true, 60f);

        // Equip Dagger (3.84 blows) vs Lance (1.17 blows) in kit and score Gloves of Slaying (+4,+10)
        GearItem[] eqDagger = emptyEquip();
        eqDagger[GearProps.EQ_WEAPON] = dagger;
        GearItem[] eqLance = emptyEquip();
        eqLance[GearProps.EQ_WEAPON] = lance;

        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ksD = new KitState(), ksL = new KitState();
        float[] intD = new float[GearFeatureEncoder.INTERACT_DIM];
        float[] intL = new float[GearFeatureEncoder.INTERACT_DIM];

        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(eqDagger, GearProps.EQ_HANDS),
                GearProps.EQ_HANDS, w, kitA, 0, ksD);
        GearFeatureEncoder.encodeInteract(slaying, ksD, intD, 0);

        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(eqLance, GearProps.EQ_HANDS),
                GearProps.EQ_HANDS, w, kitA, 0, ksL);
        GearFeatureEncoder.encodeInteract(slaying, ksL, intL, 0);

        // +10 dam * 3.84 blows = +38.4 DPS -> /50 = +0.768; +10 dam * 1.17 blows = +11.7 DPS -> /50 = +0.234
        assertEquals(38.4f / 50f, intD[GearFeatureEncoder.INT_DELTA_MELEE_DPS], 0.02f);
        assertEquals(11.7f / 50f, intL[GearFeatureEncoder.INT_DELTA_MELEE_DPS], 0.02f);
        assertTrue(intD[GearFeatureEncoder.INT_DELTA_MELEE_DPS] > 3.0f * intL[GearFeatureEncoder.INT_DELTA_MELEE_DPS]);
    }

    @Test
    void bowMatchingAmmoDetectionFromSnapshotAndEncoder() {
        GearItem sling = GC.parse("a Sling (x2) (+3,+3)   0.5 lb");
        GearItem shortBow = GC.parse("a Short Bow (x2) (+3,+3)   3.0 lb");
        GearItem xbow = GC.parse("a Light Crossbow (x3) (+3,+3)   11.0 lb");
        assertNotNull(sling);
        assertNotNull(shortBow);
        assertNotNull(xbow);
        assertEquals(CombatCalc.AMMO_SHOT, CombatCalc.bowAmmoBit(sling));
        assertEquals(CombatCalc.AMMO_ARROW, CombatCalc.bowAmmoBit(shortBow));
        assertEquals(CombatCalc.AMMO_BOLT, CombatCalc.bowAmmoBit(xbow));

        // Build a synthetic Snapshot containing arrows in quiver and pebbles in pack (no bolts)
        Snapshot snap = snapWithPanels(
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "In quiver (20):",
                        "0) in quiver: 20 Arrows (1d4) (+0,+0)"
                },
                new String[] {
                        "Inventory (Burden 25.0 lb)",
                        "a) 15 Rounded Pebbles (1d2) (+0,+0)   3.0 lb"
                });
        CharContext ctx = GearCatalog.parseCharContext(snap);
        assertTrue((ctx.ammoMask() & CombatCalc.AMMO_KNOWN) != 0);
        assertTrue((ctx.ammoMask() & CombatCalc.AMMO_ARROW) != 0);
        assertTrue((ctx.ammoMask() & CombatCalc.AMMO_SHOT) != 0);
        assertFalse((ctx.ammoMask() & CombatCalc.AMMO_BOLT) != 0);

        GearItem[] eq = emptyEquip();
        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ks = new KitState();
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(eq, GearProps.EQ_BOW),
                GearProps.EQ_BOW, ctx, kitA, 0, ks);

        float[] intBow = new float[GearFeatureEncoder.INTERACT_DIM];
        float[] intXbow = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(shortBow, ks, intBow, 0);
        GearFeatureEncoder.encodeInteract(xbow, ks, intXbow, 0);

        assertEquals(1f, intBow[GearFeatureEncoder.INT_HAS_MATCHING_AMMO]);
        assertEquals(0f, intBow[GearFeatureEncoder.INT_MISSING_MATCHING_AMMO]);
        assertEquals(0f, intXbow[GearFeatureEncoder.INT_HAS_MATCHING_AMMO]);
        assertEquals(1f, intXbow[GearFeatureEncoder.INT_MISSING_MATCHING_AMMO]);
    }

    // --- P2: Caster armor-weight mana loss, Priest/Paladin unblessed edged, burden speed penalty ---

    @Test
    void casterArmorEncumbranceAndBurdenSpeedPenaltyMatchAngband42() {
        // Mage spell_weight = 300 (30.0 lb). Full Plate = 38.0 lb -> excess 80/10 = 8 SP lost!
        assertEquals(8, CombatCalc.calcArmorManaLoss(CombatCalc.CLASS_MAGE, 380));
        assertEquals(0, CombatCalc.calcArmorManaLoss(CombatCalc.CLASS_MAGE, 300));
        assertEquals(0, CombatCalc.calcArmorManaLoss(CombatCalc.CLASS_WARRIOR, 500));

        // STR 10 -> ind 7 -> adj_str_wgt = 12 -> weight_limit = 1200 (120 lb), half = 600 (60 lb), step = 120 (12 lb)
        int str10 = CombatCalc.statIndex(10f);
        assertEquals(0, CombatCalc.burdenSpeedPenalty(600, str10));
        assertEquals(0, CombatCalc.burdenSpeedPenalty(719, str10));
        assertEquals(1, CombatCalc.burdenSpeedPenalty(720, str10));
        assertEquals(2, CombatCalc.burdenSpeedPenalty(840, str10));

        // STR 18/50 -> ind 20 -> adj_str_wgt = 30 -> limit = 3000 (300 lb), half = 1500 (150 lb), step = 300 (30 lb)
        int str1850 = CombatCalc.statIndex(23f);
        assertEquals(0, CombatCalc.burdenSpeedPenalty(1500, str1850));
        assertEquals(1, CombatCalc.burdenSpeedPenalty(1800, str1850));

        // Encode Mage L15 (STR 10, INT 18/50, burden 40 lb) comparing Robe (2 lb) vs Full Plate (38 lb)
        CharContext mage15 = new CharContext(CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                15, 15, 15, 110, 31, 2000, true, 10f, 23f, 12f, 15f, 13f, true, 40f);
        GearItem robe = GC.parse("a Robe [2,+4]   2.0 lb");
        GearItem plate = GC.parse("Full Plate Armour (-3) [25,+5]   38.0 lb");
        assertNotNull(robe);
        assertNotNull(plate);

        GearItem[] eq = emptyEquip();
        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ks = new KitState();
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(eq, GearProps.EQ_BODY),
                GearProps.EQ_BODY, mage15, kitA, 0, ks);

        float[] intRobe = new float[GearFeatureEncoder.INTERACT_DIM];
        float[] intPlate = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(robe, ks, intRobe, 0);
        GearFeatureEncoder.encodeInteract(plate, ks, intPlate, 0);

        assertEquals(0f, intRobe[GearFeatureEncoder.INT_ARMOR_MANA_LOSS_RATIO], 1e-4f);
        assertTrue(intPlate[GearFeatureEncoder.INT_ARMOR_MANA_LOSS_RATIO] > 0.2f);
        assertTrue(intPlate[GearFeatureEncoder.INT_DELTA_MSP_RATIO] < -0.2f);
        assertEquals(0f, intRobe[GearFeatureEncoder.INT_BURDEN_SPEED_PEN], 1e-4f);
        // 40 + 38 = 78 lb at STR 10 -> (780 - 600) / 120 = 1 speed penalty -> 0.1f
        assertEquals(0.1f, intPlate[GearFeatureEncoder.INT_BURDEN_SPEED_PEN], 1e-4f);
    }

    @Test
    void priestUnblessedEdgedPenaltyAndBlessedBonus() {
        GearItem sword = GC.parse("a Long Sword (2d5) (+4,+4)   13.0 lb");
        GearItem blessedSword = GC.parse("a Long Sword (Holy Avenger) (2d5) (+4,+4) [+2] <+2>   13.0 lb");
        GearItem mace = GC.parse("a Mace (2d4) (+4,+4)   12.0 lb");
        assertNotNull(sword);
        assertNotNull(blessedSword);
        assertNotNull(mace);

        assertTrue(CombatCalc.isUnblessedEdged(CombatCalc.CLASS_PRIEST, sword, 0L));
        assertTrue(CombatCalc.isUnblessedEdged(CombatCalc.CLASS_PALADIN, sword, 0L));
        assertFalse(CombatCalc.isUnblessedEdged(CombatCalc.CLASS_WARRIOR, sword, 0L));
        assertFalse(CombatCalc.isUnblessedEdged(CombatCalc.CLASS_PRIEST, mace, 0L));
        assertFalse(CombatCalc.isUnblessedEdged(CombatCalc.CLASS_PRIEST, blessedSword, 0L));
    }

    // --- P3: Racial/class intrinsics & stat-cap awareness ---

    @Test
    void racialAndClassIntrinsicsSeedKitMasksAndMarkDuplicates() {
        int faBit = GearProps.flagIndex("FREE_ACT");
        int siBit = GearProps.flagIndex("SEE_INVIS");
        int pfBit = GearProps.flagIndex("PROT_FEAR");
        int pbBit = GearProps.flagIndex("PROT_BLIND");
        int poisIdx = GearProps.elemIndex("POIS");
        int lightIdx = GearProps.elemIndex("LIGHT");
        int darkIdx = GearProps.elemIndex("DARK");
        int netherIdx = GearProps.elemIndex("NETHER");

        GearItem ringFA = GC.parse("a Ring of Free Action   0.2 lb");
        GearItem ringPois = GC.parse("a Ring of Resist Poison   0.2 lb");
        GearItem ringSI = GC.parse("a Ring of See Invisible   0.2 lb");
        assertNotNull(ringFA);
        assertNotNull(ringPois);
        assertNotNull(ringSI);
        assertTrue(ringPois.resists[poisIdx] > 0);

        GearItem[] empty = emptyEquip();
        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ks = new KitState();

        // Gnome (intrinsic FREE_ACT): Ring of Free Action has newFlag=0, dupFlag=1
        CharContext gnome = new CharContext(CombatCalc.RACE_GNOME, CombatCalc.CLASS_MAGE,
                12, 12, 12, 100, 50, 1000, true, 12, 18, 12, 16, 14, true, 25f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, gnome, kitA, 0, ks);
        float[] inter = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringFA, ks, inter, 0);
        int newFlagOff = 3 * GearProps.NUM_ELEMENTS;
        int dupFlagOff = 3 * GearProps.NUM_ELEMENTS + GearProps.NUM_FLAGS;
        assertEquals(0f, inter[newFlagOff + faBit]);
        assertEquals(1f, inter[dupFlagOff + faBit]);

        // Human (no intrinsic FREE_ACT): Ring of Free Action has newFlag=1, dupFlag=0
        CharContext human = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_MAGE,
                12, 12, 12, 100, 50, 1000, true, 12, 18, 12, 16, 14, true, 25f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, human, kitA, 0, ks);
        inter = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringFA, ks, inter, 0);
        assertEquals(1f, inter[newFlagOff + faBit]);
        assertEquals(0f, inter[dupFlagOff + faBit]);

        // Kobold (intrinsic rPois): Ring of Poison Resistance has newRes=0, dupRes=1
        CharContext kobold = new CharContext(CombatCalc.RACE_KOBOLD, CombatCalc.CLASS_WARRIOR,
                20, 20, 20, 200, 0, 1000, false, 18, 10, 10, 18, 18, true, 40f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, kobold, kitA, 0, ks);
        inter = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringPois, ks, inter, 0);
        assertEquals(0f, inter[poisIdx]); // newRes[POIS]
        assertEquals(1f, inter[2 * GearProps.NUM_ELEMENTS + poisIdx]); // dupRes[POIS]

        // High-Elf: intrinsic SEE_INVIS + rLight; Dwarf: PROT_BLIND; Warrior L29 vs L30: PROT_FEAR; Necro: rDark+rNether
        assertTrue(((CombatCalc.intrinsicFlagMask(CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE, 1) >>> siBit) & 1L) != 0);
        assertTrue(((CombatCalc.intrinsicResMask(CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE) >>> lightIdx) & 1L) != 0);
        assertTrue(((CombatCalc.intrinsicFlagMask(CombatCalc.RACE_DWARF, CombatCalc.CLASS_WARRIOR, 1) >>> pbBit) & 1L) != 0);
        assertEquals(0L, (CombatCalc.intrinsicFlagMask(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 29) >>> pfBit) & 1L);
        assertEquals(1L, (CombatCalc.intrinsicFlagMask(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 30) >>> pfBit) & 1L);
        long necroRes = CombatCalc.intrinsicResMask(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_NECROMANCER);
        assertTrue(((necroRes >>> darkIdx) & 1L) != 0);
        assertTrue(((necroRes >>> netherIdx) & 1L) != 0);
    }

    @Test
    void statCapAwarenessZeroesMarginalGainAt18StarCap() {
        GearItem ringStr5 = GC.parse("a Ring of Strength <+5>   0.2 lb");
        assertNotNull(ringStr5);
        GearItem[] empty = emptyEquip();
        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ks = new KitState();

        // Already at 18/*** (40.0f) -> effective STR delta = 0
        CharContext capped = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                40, 40, 40, 800, 0, 50000, false, 40f, 18f, 18f, 35f, 35f, true, 100f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, capped, kitA, 0, ks);
        float[] intCap = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringStr5, ks, intCap, 0);
        assertEquals(0f, intCap[GearFeatureEncoder.INT_EFF_STAT_DELTA + CombatCalc.STAT_STR], 1e-4f);

        // At 18/200 (38.0f -> ind 35) -> +5 caps at ind 37 -> effective delta = +2/5 = 0.4
        CharContext nearCap = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                40, 40, 40, 800, 0, 50000, false, 38f, 18f, 18f, 35f, 35f, true, 100f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, nearCap, kitA, 0, ks);
        float[] intNear = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringStr5, ks, intNear, 0);
        assertEquals(2f / 5f, intNear[GearFeatureEncoder.INT_EFF_STAT_DELTA + CombatCalc.STAT_STR], 1e-4f);

        // At STR 16 -> full +5/5 = 1.0
        CharContext lowStr = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                10, 10, 10, 150, 0, 1000, false, 16f, 10f, 10f, 15f, 15f, true, 50f);
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_RIGHT),
                GearProps.EQ_RIGHT, lowStr, kitA, 0, ks);
        float[] intLow = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(ringStr5, ks, intLow, 0);
        assertEquals(1.0f, intLow[GearFeatureEncoder.INT_EFF_STAT_DELTA + CombatCalc.STAT_STR], 1e-4f);
    }

    @Test
    void gearPairBinaryRoundTripPreservesAmmoMask(@TempDir Path tmp) throws Exception {
        Path file = tmp.resolve("test.gpair.gz");
        int mask = CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW | CombatCalc.AMMO_BOLT;
        CharContext ctx = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                18, 22, 25, 210, 40, 3200, true, 18f, 15f, 18.5f, 21f, 16f, true, 48.5f, mask);
        String[] other = new String[GearFeatureEncoder.NUM_OTHER];
        for (int i = 0; i < other.length; i++) other[i] = "";
        GearPair pair = new GearPair(GearPairExtractor.SRC_WIELD_SWAP, GearProps.EQ_BOW,
                "a Long Bow (x3) (+5,+6)   4.0 lb", "a Short Bow (x2) (+2,+2)   3.0 lb", other, ctx);

        try (DataOutputStream out = new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(file)))) {
            out.writeInt(GearPairExtractor.MAGIC);
            GearPairExtractor.writePair(out, pair);
        }
        List<GearPair> loaded = GearPairExtractor.readPairs(file);
        assertEquals(1, loaded.size());
        assertEquals(mask, loaded.get(0).ctx().ammoMask());
        assertTrue(loaded.get(0).ctx().caster());
        assertTrue(loaded.get(0).ctx().hasSidebarStats());
    }

    @Test
    void heavyWieldToHitPenaltyAndDpsCollapseAndRangedDps() {
        int str17 = CombatCalc.statIndex(17f); // hold = 28 lb
        int dex13 = CombatCalc.statIndex(13f);
        GearItem dagger = GC.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        GearItem lance = GC.parse("a Lance (2d8) (+4,+5)   30.0 lb");
        GearItem shortSword = GC.parse("a Short Sword (1d7) (+2,+2)   8.0 lb");
        assertNotNull(dagger);
        assertNotNull(lance);
        assertNotNull(shortSword);

        // Exact Angband 4.2 heavy_wield to_h penalty: 2 * (hold - weight_lb)
        assertEquals(0, CombatCalc.heavyWieldToHitPenalty(str17, 1.2f));
        assertEquals(0, CombatCalc.heavyWieldToHitPenalty(str17, 28.0f));
        assertEquals(-4, CombatCalc.heavyWieldToHitPenalty(str17, 30.0f));

        // Heavy-wield DPS collapses below light Dagger at STR 17
        float dpsSword = CombatCalc.calcMeleeDps(CombatCalc.CLASS_WARRIOR, shortSword, str17, dex13, 0, 0, 0L);
        float dpsDagger = CombatCalc.calcMeleeDps(CombatCalc.CLASS_WARRIOR, dagger, str17, dex13, 0, 0, 0L);
        float dpsLance = CombatCalc.calcMeleeDps(CombatCalc.CLASS_WARRIOR, lance, str17, dex13, 0, 0, 0L);
        assertTrue(dpsSword > dpsDagger, "Short Sword should beat Dagger at STR 17");
        assertTrue(dpsDagger > dpsLance, "Light Dagger should beat heavy 30lb Lance at STR 17");

        // Ranged DPS + Ranger PF_FAST_SHOT + 0 usable DPS when missing matching ammo
        GearItem shortBow = GC.parse("a Short Bow (x2) (+4,+4)   3.0 lb");
        GearItem xbow = GC.parse("a Light Crossbow (x3) (+5,+5)   11.0 lb");
        assertNotNull(shortBow);
        assertNotNull(xbow);
        int arrowOnly = CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW;
        int str16 = CombatCalc.statIndex(16f);
        float bowRanger = CombatCalc.calcRangedDps(CombatCalc.CLASS_RANGER, 12, shortBow, str16, 0, 0, true, arrowOnly);
        float bowWarrior = CombatCalc.calcRangedDps(CombatCalc.CLASS_WARRIOR, 12, shortBow, str16, 0, 0, true, arrowOnly);
        float xbowNoBolts = CombatCalc.calcRangedDps(CombatCalc.CLASS_RANGER, 12, xbow, str16, 0, 0, true, arrowOnly);
        assertTrue(bowRanger > bowWarrior, "Ranger PF_FAST_SHOT should exceed Warrior shots at L12");
        assertEquals(0f, xbowNoBolts, 1e-5f, "Missing matching bolts should yield 0 usable ranged DPS");

        // Verify v2.2 interaction features (121..124)
        CharContext ranger12 = new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                12, 12, 12, 140, 30, 1500, true, 16f, 14f, 15f, 18f, 14f, true, 40f, arrowOnly);
        GearItem[] empty = emptyEquip();
        float[] kitA = new float[GearFeatureEncoder.KIT_AGG_DIM];
        KitState ksBow = new KitState();
        GearFeatureEncoder.encodeKitAgg(GearFeatureEncoder.otherEquip(empty, GearProps.EQ_BOW),
                GearProps.EQ_BOW, ranger12, kitA, 0, ksBow);
        float[] intBow = new float[GearFeatureEncoder.INTERACT_DIM];
        float[] intXbow = new float[GearFeatureEncoder.INTERACT_DIM];
        GearFeatureEncoder.encodeInteract(shortBow, ksBow, intBow, 0);
        GearFeatureEncoder.encodeInteract(xbow, ksBow, intXbow, 0);
        assertTrue(intBow[GearFeatureEncoder.INT_USABLE_RANGED_DPS] > 0f);
        assertEquals(0f, intXbow[GearFeatureEncoder.INT_USABLE_RANGED_DPS], 1e-5f);
        assertEquals(1f, intBow[GearFeatureEncoder.INT_RANGER_BOW_MATCH], 1e-5f);
        assertEquals(0f, intXbow[GearFeatureEncoder.INT_RANGER_BOW_MATCH], 1e-5f);

        // Angband 4.2 cumber_armor includes gloves weight (no legacy PF_CUMBER_GLOVE when under spell_weight)
        assertFalse(CombatCalc.isCumberArmor(CombatCalc.CLASS_MAGE, 10));  // 1.0 lb Leather Gloves alone
        assertFalse(CombatCalc.isCumberArmor(CombatCalc.CLASS_MAGE, 300)); // 30.0 lb exact cap
        assertTrue(CombatCalc.isCumberArmor(CombatCalc.CLASS_MAGE, 335));  // 29.5 lb + 4.0 lb Caestus -> encumbered!
        assertFalse(CombatCalc.isCumberArmor(CombatCalc.CLASS_WARRIOR, 500));
    }

    @Test
    void gearScorerForwardPassMatchesUpdatedDimensions() {
        try (Model model = Model.newInstance("gear-test", Device.cpu())) {
            GearScorer scorer = new GearScorer();
            model.setBlock(scorer);
            NDManager m = model.getNDManager();
            scorer.initialize(m, ai.djl.ndarray.types.DataType.FLOAT32,
                    new Shape(1, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, 3),
                    new Shape(1, GearFeatureEncoder.INTERACT_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, 3),
                    new Shape(1, GearFeatureEncoder.KIT_AGG_DIM),
                    new Shape(1, GearFeatureEncoder.CHAR_DIM),
                    new Shape(1),
                    new Shape(1));

            ParameterStore ps = new ParameterStore(m, false);
            int n = 2;
            NDArray scores = scorer.forward(ps, new NDList(
                    m.zeros(new Shape(n, GearFeatureEncoder.ITEM_DIM)),
                    m.zeros(new Shape(n, 3), ai.djl.ndarray.types.DataType.INT64),
                    m.zeros(new Shape(n, GearFeatureEncoder.INTERACT_DIM)),
                    m.zeros(new Shape(n, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM)),
                    m.zeros(new Shape(n, GearFeatureEncoder.NUM_OTHER, 3), ai.djl.ndarray.types.DataType.INT64),
                    m.zeros(new Shape(n, GearFeatureEncoder.KIT_AGG_DIM)),
                    m.zeros(new Shape(n, GearFeatureEncoder.CHAR_DIM)),
                    m.zeros(new Shape(n), ai.djl.ndarray.types.DataType.INT64),
                    m.zeros(new Shape(n), ai.djl.ndarray.types.DataType.INT64)
            ), false).singletonOrThrow();
            assertEquals(new Shape(n), scores.getShape());
        }
    }

    private static Snapshot snapWithPanels(String[] equipRows, String[] invenRows) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) b.putInt(0);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (int i = 0; i < Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        char[] panels = new char[Snapshot.PANELS * Snapshot.CELLS];
        java.util.Arrays.fill(panels, ' ');
        writePanel(panels, Snapshot.EQUIP, equipRows);
        writePanel(panels, Snapshot.INVEN, invenRows);
        for (char c : panels) b.putChar(c);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    private static void writePanel(char[] panels, int panel, String[] rows) {
        int base = panel * Snapshot.CELLS;
        for (int y = 0; y < rows.length && y < Snapshot.ROWS; y++) {
            String r = rows[y];
            for (int x = 0; x < r.length() && x < Snapshot.COLS; x++) {
                panels[base + y * Snapshot.COLS + x] = r.charAt(x);
            }
        }
    }
}
