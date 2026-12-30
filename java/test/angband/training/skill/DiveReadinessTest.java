package angband.training.skill;

import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.nav.FloorMemory;
import angband.training.nav.PackInfo;
import angband.training.spells.SpellPanel;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DiveReadinessTest {

    private static Snapshot buildSnap(int race, int cls, int depth, int clvl, int mhp, int msp,
            String statusBar, String[] invenRows, String[] equipRows, String[] spellRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = Math.max(depth, 1);
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.CHP] = mhp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.CSP] = msp;
        stats[Snapshot.MSP] = msp;
        stats[Snapshot.AU] = 100;
        stats[Snapshot.TURN] = 500;
        stats[Snapshot.FOOD] = 8000;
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
        if (statusBar != null) {
            putRow(chars, Snapshot.ROWS - 1, statusBar);
        }
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        if (invenRows != null) {
            for (int i = 0; i < invenRows.length; i++) {
                putPanelRow(pchars, Snapshot.INVEN, i + 1, invenRows[i]);
            }
        }
        if (equipRows != null) {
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
        }
        if (spellRows != null) {
            for (int i = 0; i < spellRows.length; i++) {
                putPanelRow(pchars, Snapshot.SPELLS, i, spellRows[i]);
            }
        }
        chars[FloorMemory.ROW_MAP * Snapshot.COLS + FloorMemory.COL_MAP] = '@';

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) FloorMemory.COL_MAP);
        b.putShort((short) FloorMemory.ROW_MAP);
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

    @Test
    void nonLinearLevelCurveAndWeightDecayAcrossDepths() {
        // Early depth: class fragility ordering strictly holds
        float wL2 = DiveReadiness.requiredLevel(2, CombatCalc.CLASS_WARRIOR);
        float pL2 = DiveReadiness.requiredLevel(2, CombatCalc.CLASS_PALADIN);
        float rL2 = DiveReadiness.requiredLevel(2, CombatCalc.CLASS_ROGUE);
        float prL2 = DiveReadiness.requiredLevel(2, CombatCalc.CLASS_PRIEST);
        float mL2 = DiveReadiness.requiredLevel(2, CombatCalc.CLASS_MAGE);
        assertTrue(wL2 < pL2 && pL2 < rL2 && rL2 < prL2 && prL2 < mL2,
                "Early L_req ordering must match fragility buffer");
        assertTrue(wL2 > 2.7f && wL2 < 3.1f);
        assertTrue(mL2 > 5.0f && mL2 < 5.6f);

        // Deep depth compression at d=25 continuous, d=41 well below 40 so clvl 40 isn't penalized
        assertEquals(25.0f, DiveReadiness.compressedDepth(25), 1e-4f);
        float d41 = DiveReadiness.compressedDepth(41);
        assertTrue(d41 > 32.0f && d41 < 34.0f, "d_comp(41) should compress smoothly near 32.8, got " + d41);
        assertTrue(DiveReadiness.requiredLevel(41, CombatCalc.CLASS_MAGE) < 34.0f);

        // Level weight decays smoothly from ~0.99 at d=2 to ~0.16 at d=41
        assertTrue(DiveReadiness.levelWeight(2) > 0.98f);
        assertEquals(0.5f, DiveReadiness.levelWeight(18), 1e-4f);
        assertTrue(DiveReadiness.levelWeight(41) < 0.20f);

        // Smoothly decaying minDescentLevel gap: Town->L1 always 1; Mage/Necro 5@d2, 7@d5, 10@d9, 12@d12, compressed at d30+
        assertEquals(1, DiveReadiness.minDescentLevel(1, CombatCalc.CLASS_MAGE));
        assertEquals(5, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_MAGE));
        assertEquals(7, DiveReadiness.minDescentLevel(5, CombatCalc.CLASS_MAGE));
        assertEquals(10, DiveReadiness.minDescentLevel(9, CombatCalc.CLASS_MAGE));
        assertEquals(12, DiveReadiness.minDescentLevel(12, CombatCalc.CLASS_MAGE));
        assertEquals(28, DiveReadiness.minDescentLevel(30, CombatCalc.CLASS_MAGE));
        // Gap (minDescentLevel - d) monotonically decreases from early to mid dungeon
        int gapD2 = DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_MAGE) - 2;
        int gapD5 = DiveReadiness.minDescentLevel(5, CombatCalc.CLASS_MAGE) - 5;
        int gapD9 = DiveReadiness.minDescentLevel(9, CombatCalc.CLASS_MAGE) - 9;
        int gapD12 = DiveReadiness.minDescentLevel(12, CombatCalc.CLASS_MAGE) - 12;
        assertTrue(gapD2 > gapD5 && gapD5 > gapD9 && gapD9 > gapD12 && gapD12 == 0);
        // Class ordering at d=2: Warrior (2) < Paladin (3) < Rogue (4) < Mage (5)
        assertEquals(2, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_WARRIOR));
        assertEquals(3, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_PALADIN));
        assertEquals(4, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_ROGUE));
        assertEquals(4, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_PRIEST));
        assertEquals(5, DiveReadiness.minDescentLevel(2, CombatCalc.CLASS_NECROMANCER));
    }

    @Test
    void fragileLvl1MageIsUnreadyForL2WhileStockedLvl6WarriorIsReady() {
        Snapshot mageSnap = buildSnap(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                1, 1, 11, 8, null,
                new String[] {"a) a Ration of Food   0.8 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                null);
        PackInfo magePack = PackInfo.fromSnapshot(mageSnap);
        CharContext mageCc = GearCatalog.parseCharContext(mageSnap);
        DiveReadiness.Assessment mageA = DiveReadiness.assess(mageSnap, mageCc, magePack, null, 2, Float.NaN);

        assertTrue(mageA.compositeMargin() < -1.5f,
                "Fragile clvl 1 Mage must have strongly negative readiness for L2, got " + mageA.compositeMargin());
        assertTrue(mageA.levelDeficit() > 0.7f);
        assertTrue(mageA.mhpRatioVsReq() < 0.5f);
        assertEquals(1.0f, mageA.resistReadyScore(), 1e-4f, "Resists not gated at d=2");

        Snapshot warrSnap = buildSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                1, 6, 75, 0, null,
                new String[] {
                        "a) 5 Rations of Food   4.0 lb",
                        "b) 6 Potions of Cure Light Wounds   2.4 lb",
                        "c) 5 Scrolls of Phase Door   2.5 lb"
                },
                new String[] {
                        "a) Wielding      a Long Sword (2d5) (+3,+4)",
                        "f) Light source  a Wooden Torch (4500 turns)",
                        "g) On body       Soft Leather Armour [8,+2]",
                        "i) On arms       a Small Metal Shield [5,+1]"
                },
                null);
        PackInfo warrPack = PackInfo.fromSnapshot(warrSnap);
        CharContext warrCc = GearCatalog.parseCharContext(warrSnap);
        DiveReadiness.Assessment warrA = DiveReadiness.assess(warrSnap, warrCc, warrPack, null, 2, Float.NaN);

        assertTrue(warrA.compositeMargin() > 1.0f,
                "Stocked clvl 6 Warrior must have strongly positive readiness for L2, got " + warrA.compositeMargin());
        assertTrue(warrA.compositeMargin() > mageA.compositeMargin() + 2.5f);
    }

    @Test
    void packInfoSpellPortfolioLiftsCasterSpellKitScore() {
        assertTrue(SpellPanel.isAttackSpell("Magic Missile"));
        assertTrue(SpellPanel.isAttackSpell("Nether Bolt"));
        assertTrue(SpellPanel.isAttackSpell("Stinking Cloud"));
        assertTrue(SpellPanel.isDetectSpell("Find Traps, Doors &")); // stripped 20-char SpellPanel name
        assertTrue(SpellPanel.isDetectSpell("Detect Monsters"));
        assertFalse(SpellPanel.isAttackSpell("Phase Door"));

        String[] spells = {
                "1aa Magic Missile         1   1  17% L",
                "1ac Find Traps, Doors &   1   1  15% L",
                "1ad Phase Door            2   2  18% L",
                "1af Detect Monsters       3   2  20% L"
        };
        Snapshot withSpells = buildSnap(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                2, 5, 36, 28, null,
                new String[] {"a) 4 Rations of Food   3.2 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                spells);
        Snapshot noSpells = buildSnap(
                CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                2, 5, 36, 28, null,
                new String[] {"a) 4 Rations of Food   3.2 lb"},
                new String[] {
                        "a) Wielding      a Dagger (1d4) (+0,+0)",
                        "f) Light source  a Wooden Torch (3500 turns)"
                },
                null);

        PackInfo pWith = PackInfo.fromSnapshot(withSpells);
        PackInfo pNone = PackInfo.fromSnapshot(noSpells);
        assertEquals(4, pWith.learnedSpellCount());
        assertTrue(pWith.hasAttackSpell());
        assertTrue(pWith.hasDetectSpell());
        assertTrue(pWith.hasEscapeSpell());
        assertEquals(0, pNone.learnedSpellCount());
        assertFalse(pNone.hasAttackSpell());
        assertFalse(pNone.hasDetectSpell());

        DiveReadiness.Assessment aWith = DiveReadiness.assess(
                withSpells, GearCatalog.parseCharContext(withSpells), pWith, null, 3, Float.NaN);
        DiveReadiness.Assessment aNone = DiveReadiness.assess(
                noSpells, GearCatalog.parseCharContext(noSpells), pNone, null, 3, Float.NaN);
        assertTrue(aWith.spellKitScore() > aNone.spellKitScore() + 0.45f,
                "Learned attack/escape/detect spells must boost spellKitScore");
        assertTrue(aWith.compositeMargin() > aNone.compositeMargin() + 0.25f);
    }

    @Test
    void deepLevelResistsDangerFeelingAndNeuralKitSurplus() {
        // Depth 40 -> 41, clvl 40: compare calm well-resisted kit vs dangerous under-resisted kit
        String[] fullEquip = {
                "a) Wielding      a Long Sword of Westernesse (2d5) (+12,+14) [+0] (+2)",
                "b) Shooting      a Long Bow of Extra Might (x4) (+10,+12)",
                "c) On right hand a Ring of Free Action",
                "d) On left hand  a Ring of Resist Poison",
                "f) Light source  the Phial of Galadriel",
                "g) On body       Partial Plate Armour of Resistance [22,+12]",
                "h) About body    an Elven Cloak [6,+8] (+2)",
                "i) On arms       a Large Metal Shield [8,+10]",
                "j) On head       an Iron Helm of Seeing [5,+8]",
                "k) On hands      a Set of Leather Gloves [1,+6]",
                "l) On feet       a Pair of Hard Leather Boots [3,+6]"
        };
        String[] supplies = {
                "a) 6 Rations of Food   4.8 lb",
                "b) 10 Potions of Healing   4.0 lb",
                "c) 6 Scrolls of Teleportation   3.0 lb",
                "d) 3 Scrolls of Word of Recall   1.5 lb"
        };
        Snapshot calmReady = buildSnap(
                CombatCalc.RACE_DUNADAN, CombatCalc.CLASS_WARRIOR,
                40, 40, 620, 0,
                "                                                 LF:2-3    2000 ft",
                supplies, fullEquip, null);
        DiveReadiness.Assessment aCalm = DiveReadiness.assess(
                calmReady, GearCatalog.parseCharContext(calmReady), PackInfo.fromSnapshot(calmReady),
                null, 41, Float.NaN);
        assertTrue(aCalm.resistReadyScore() >= 0.99f,
                "Full resist kit should score ~1.0 resistReady, got " + aCalm.resistReadyScore());
        assertEquals(0f, aCalm.dangerPenalty(), 1e-4f, "Calm LF:2-3 should incur 0 danger penalty");
        assertTrue(aCalm.compositeMargin() > 0.8f,
                "Well-kitted clvl 40 on calm floor should be ready for d=41, got " + aCalm.compositeMargin());

        // Same clvl 40, but bare gear (no resists) + dangerous vault feeling LF:9-6
        String[] bareEquip = {
                "a) Wielding      a Dagger (1d4) (+0,+0)",
                "f) Light source  a Wooden Torch (3500 turns)"
        };
        Snapshot dangerousBare = buildSnap(
                CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                40, 40, 220, 0,
                "                                                 LF:9-6    2000 ft",
                supplies, bareEquip, null);
        DiveReadiness.Assessment aDanger = DiveReadiness.assess(
                dangerousBare, GearCatalog.parseCharContext(dangerousBare), PackInfo.fromSnapshot(dangerousBare),
                null, 41, Float.NaN);
        assertEquals(0f, aDanger.resistReadyScore(), 1e-4f, "Missing all deep resists must score 0");
        assertTrue(aDanger.dangerPenalty() > 0.7f, "LF:9-6 at d=41 must incur strong danger penalty");
        assertTrue(aDanger.compositeMargin() < -1.0f,
                "Under-geared unresisted char on LF:9-6 must be discouraged from diving, got " + aDanger.compositeMargin());

        // Live neural GearEvaluator kit-surplus gently boosts equipPowerScore when finite
        DiveReadiness.Assessment aNoNeural = DiveReadiness.assess(
                dangerousBare, GearCatalog.parseCharContext(dangerousBare), PackInfo.fromSnapshot(dangerousBare),
                null, 41, Float.NaN);
        DiveReadiness.Assessment aWithNeural = DiveReadiness.assess(
                dangerousBare, GearCatalog.parseCharContext(dangerousBare), PackInfo.fromSnapshot(dangerousBare),
                null, 41, 45.0f);
        assertTrue(aWithNeural.equipPowerScore() > aNoNeural.equipPowerScore() + 0.2f);
    }
}
