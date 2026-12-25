package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BcPlayTest {

    private static int[] keys(String s) {
        return s.chars().map(c -> c == '\u009c' ? Keys.ENTER : c).toArray();
    }

    private static Snapshot snapWithRow0(String row0) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) b.putInt(0);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (int i = 0; i < Snapshot.CELLS; i++) {
            b.putChar(i < row0.length() ? row0.charAt(i) : ' ');
        }
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void throwLetterFindsInventorySlotAfterThrowCommand() {
        assertEquals(6, BcPlay.throwLetter(keys("*p445vd5")));
        assertEquals(1, BcPlay.throwLetter(keys("vd5")));
        assertEquals(-1, BcPlay.throwLetter(keys("v|05")));
        assertEquals(-1, BcPlay.throwLetter(keys("qa")));
        assertEquals(8, BcPlay.throwLetter(keys("{dborg\u009cvd")));
    }

    @Test
    void gearMgmtCommandDetectsWieldAndTakeoff() {
        assertTrue(BcPlay.isGearMgmtCommand(keys("wp")));
        assertTrue(BcPlay.isGearMgmtCommand(keys("tf")));
        assertTrue(BcPlay.isGearMgmtCommand(new int[] {Keys.ESCAPE, 'w', 'a'}));
        assertFalse(BcPlay.isGearMgmtCommand(keys("qa")));
        assertFalse(BcPlay.isGearMgmtCommand(keys("6")));
        assertFalse(BcPlay.isGearMgmtCommand(new int[0]));
    }

    @Test
    void borgHousekeepingDetectsIgnoreAndUninscribe() {
        assertTrue(BcPlay.isBorgHousekeeping(keys("k-aa")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("}syy<")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{iborg ignore\u009cdi")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{vborg ignore\u009cdv")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{aorg ignore\u009cda")));
        assertTrue(BcPlay.isBorgHousekeeping(new int[] {Keys.ESCAPE, 'k', '-', 'a', 'a'}));
        assertFalse(BcPlay.isBorgHousekeeping(keys("6")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("qa")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("da")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("{a@m1\u009c")));
    }

    @Test
    void allowAutoWieldLightPreventsLowFuelEgoPingPongAndNecroLights() {
        GearCatalog gc = GearCatalog.get();
        GearItem empty = GearItem.empty(GearProps.SLOT_LIGHT);
        GearItem plainFull = gc.parse("a Wooden Torch (4025 turns) 2.2 lb");
        GearItem plainLow = gc.parse("a Wooden Torch (400 turns) 2.2 lb");
        GearItem plainEmpty = gc.parse("a Wooden Torch (0 turns) 2.2 lb");
        GearItem brightFull = gc.parse("a Wooden Torch of Brightness (5000 turns) <+1> 2.2 lb");
        GearItem brightLow = gc.parse("a Wooden Torch of Brightness (492 turns) <+1> 2.2 lb");
        GearItem everburning = gc.parse("a Lantern (Everburning) 5.0 lb");
        assertNotNull(plainFull);
        assertNotNull(plainLow);
        assertNotNull(plainEmpty);
        assertNotNull(brightFull);
        assertNotNull(brightLow);
        assertNotNull(everburning);

        int warrior = 0;
        int necro = 4;

        // Core regression: never swap fueled plain torch for low-fuel Brightness torch (kills A<->B loop)
        assertFalse(BcPlay.allowAutoWieldLight(warrior, plainFull, brightLow));
        // Upgrading fueled plain torch to fueled Brightness torch or Everburning lantern IS allowed
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainFull, brightFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainFull, everburning));
        // Replacing a low-fuel light with a full plain torch IS allowed
        assertTrue(BcPlay.allowAutoWieldLight(warrior, brightLow, plainFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainLow, plainFull));
        // Never swap a fueled light for a plain fuel light
        assertFalse(BcPlay.allowAutoWieldLight(warrior, brightFull, plainFull));
        assertFalse(BcPlay.allowAutoWieldLight(warrior, plainFull, plainFull));
        // Empty slot: allow fueled/no-fuel lights, reject 0-turn burnt-out torch
        assertTrue(BcPlay.allowAutoWieldLight(warrior, empty, plainFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, empty, everburning));
        assertFalse(BcPlay.allowAutoWieldLight(warrior, empty, plainEmpty));
        // Necromancers prefer darkness: never auto-wield lights
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, plainFull));
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, brightFull));
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, everburning));
    }

    @Test
    void tunnelSpamBurstDropsFutileAndExcessiveTunneling() {
        Snapshot okSnap = snapWithRow0("");
        Snapshot futileSnap = snapWithRow0("You chip away futilely with your swap digger at the granite wall.");
        Snapshot permSnap = snapWithRow0("This seems to be permanent rock.");

        // 2 futile messages -> drop
        List<BcPlay.BurstRec> futileBurst = List.of(
                new BcPlay.BurstRec(0, futileSnap, keys("T8"), 0),
                new BcPlay.BurstRec(0, futileSnap, keys("T8"), 0),
                new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(futileBurst));

        // 2 permanent rock messages -> drop
        List<BcPlay.BurstRec> permBurst = List.of(
                new BcPlay.BurstRec(0, permSnap, keys("T4"), 0),
                new BcPlay.BurstRec(0, permSnap, keys("T4"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(permBurst));

        // 4 tunnels in a 12-step burst (>= 1/3) -> drop
        List<BcPlay.BurstRec> heavyTunnel = new ArrayList<>();
        for (int i = 0; i < 4; i++) heavyTunnel.add(new BcPlay.BurstRec(0, okSnap, keys("T2"), 0));
        for (int i = 0; i < 8; i++) heavyTunnel.add(new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(heavyTunnel));

        // 2 normal rubble tunnels in a 12-step burst -> keep
        List<BcPlay.BurstRec> normalBurst = new ArrayList<>();
        for (int i = 0; i < 2; i++) normalBurst.add(new BcPlay.BurstRec(0, okSnap, keys("T2"), 0));
        for (int i = 0; i < 10; i++) normalBurst.add(new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertFalse(BcPlay.isTunnelSpamBurst(normalBurst));
    }

    @Test
    void allowAutoWieldEquipmentGuardsCasterMspBurdenSpeedAndHeavyWeapon() {
        GearCatalog gc = GearCatalog.get();
        GearItem[] empty = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) empty[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);

        // 1. Heavy-weapon guard: L1 Dwarf Warrior (STR 17, hold 28 lb) wearing Dagger must NOT auto-wield 30 lb Lance
        GearItem dagger = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        GearItem lance = gc.parse("a Lance (2d8) (+4,+5)   30.0 lb");
        GearItem shortSword = gc.parse("a Short Sword (1d7) (+3,+3)   8.0 lb");
        assertNotNull(dagger);
        assertNotNull(lance);
        assertNotNull(shortSword);

        GearItem[] wEq = empty.clone();
        wEq[GearProps.EQ_WEAPON] = dagger;
        CharContext dwarfW1 = new CharContext(CombatCalc.RACE_DWARF, CombatCalc.CLASS_WARRIOR,
                1, 1, 1, 22, 0, 100, false, 17f, 7f, 12f, 13f, 17f, true, 45f);
        assertFalse(BcPlay.allowAutoWieldEquipment(dwarfW1, wEq, GearProps.EQ_WEAPON, lance, 6.84f, 0.75f));
        assertTrue(BcPlay.allowAutoWieldEquipment(dwarfW1, wEq, GearProps.EQ_WEAPON, shortSword, 2.0f, 0.75f));
        // Emergency margin overrides the guard
        assertTrue(BcPlay.allowAutoWieldEquipment(dwarfW1, wEq, GearProps.EQ_WEAPON, lance, 9.0f, 0.75f));

        // 2. Caster MSP guard: Mage (spell_weight 30 lb) wearing Robe must NOT auto-wield 38 lb Full Plate
        GearItem robe = gc.parse("a Robe [2,+2]   2.0 lb");
        GearItem plate = gc.parse("Full Plate Armour (-3) [25,+5]   38.0 lb");
        GearItem elvenRobe = gc.parse("a Robe of Resist Acid [2,+6]   2.0 lb");
        assertNotNull(robe);
        assertNotNull(plate);
        assertNotNull(elvenRobe);

        GearItem[] mEq = empty.clone();
        mEq[GearProps.EQ_BODY] = robe;
        CharContext mage15 = new CharContext(CombatCalc.RACE_HIGH_ELF, CombatCalc.CLASS_MAGE,
                15, 15, 15, 110, 31, 2000, true, 14f, 23f, 12f, 15f, 13f, true, 50f);
        assertFalse(BcPlay.allowAutoWieldEquipment(mage15, mEq, GearProps.EQ_BODY, plate, 3.5f, 0.75f));
        assertTrue(BcPlay.allowAutoWieldEquipment(mage15, mEq, GearProps.EQ_BODY, elvenRobe, 2.0f, 0.75f));

        // 3. Burden speed penalty guard: STR 10 (limit 120 lb, -1 speed at 72 lb) carrying 80 lb total with 38 lb Plate in pack
        // Keeping Plate (drop 2 lb Robe) -> 78 lb (-1 speed); keeping Robe (drop 38 lb Plate) -> 42 lb (0 speed) -> BLOCK!
        CharContext weakWarrior = new CharContext(CombatCalc.RACE_HOBBIT, CombatCalc.CLASS_WARRIOR,
                5, 5, 5, 50, 0, 500, false, 10f, 10f, 10f, 15f, 12f, true, 80f);
        assertFalse(BcPlay.allowAutoWieldEquipment(weakWarrior, mEq, GearProps.EQ_BODY, plate, 3.0f, 0.75f));
    }

    /** Builds a synthetic Snapshot waiting for a command (or in a store / prompt) with given panels and stats. */
    private static Snapshot makeSnap(int chp, int mhp, int turn, boolean store, boolean waitingForCmd,
            List<String> invenRows, List<String> equipRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.LEV] = 5;
        stats[Snapshot.DEPTH] = 2;
        stats[Snapshot.MAX_DEPTH] = 2;
        stats[Snapshot.CLASS] = CombatCalc.CLASS_WARRIOR;

        char[] chars = new char[Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        if (store) {
            putRow(chars, 0, 2, "Store Inventory");
        } else if (waitingForCmd) {
            putRow(chars, 0, 4, "LEVEL      5");
            chars[5 * Snapshot.COLS + 20] = '@';
        } else {
            putRow(chars, 0, 0, "Wield which item? (Inven: a-c, ESC)");
            putRow(chars, 0, 4, "LEVEL      5");
        }

        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(pchars, ' ');
        for (int y = 0; y < invenRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.INVEN * Snapshot.CELLS, y, invenRows.get(y));
        }
        for (int y = 0; y < equipRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.EQUIP * Snapshot.CELLS, y, equipRows.get(y));
        }

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int st : stats) b.putInt(st);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (char c : chars) b.putChar(c);
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (char c : pchars) b.putChar(c);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    private static void putRow(char[] grid, int base, int y, String text) {
        int off = base + y * Snapshot.COLS;
        for (int i = 0; i < text.length() && i < Snapshot.COLS; i++) {
            grid[off + i] = text.charAt(i);
        }
    }

    private static CharContext baseWarriorCtx() {
        return new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                5, 2, 2, 60, 0, 200, false, 17f, 10f, 10f, 15f, 15f, true, 30f, CombatCalc.AMMO_KNOWN);
    }

    private static int[] freshLastWield() {
        int[] a = new int[GearProps.NUM_EQUIP];
        Arrays.fill(a, -1000);
        return a;
    }

    @Test
    void autoWieldCacheSkipsUnchangedStateAndInvalidatesOnPanelOrContextChange() {
        List<String> inv = List.of(
                "Burden 30.0 lb",
                "a) a Dagger (1d4) (+0,+0)   1.2 lb");
        List<String> eq = List.of(
                "a) Wielding      a Short Sword (1d7) (+3,+3)   8.0 lb");
        Snapshot s1 = makeSnap(60, 60, 100, false, true, inv, eq);
        Snapshot s1LaterTurn = makeSnap(55, 60, 105, false, true, inv, eq);
        CharContext ctx = baseWarriorCtx();
        BcPlay.AutoWieldState cache = new BcPlay.AutoWieldState();
        int[] lastWield = freshLastWield();
        String[] removed = new String[GearProps.NUM_EQUIP];
        AtomicInteger evalCalls = new AtomicInteger();

        BcPlay.UpgradeBatchEvaluator noUpgradeEval = (c, e, cands, inPack) -> {
            evalCalls.incrementAndGet();
            GearEvaluator.UpgradeResult[] res = new GearEvaluator.UpgradeResult[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                res[i] = new GearEvaluator.UpgradeResult(GearProps.EQ_WEAPON, 1.0f, 2.0f, -1.0f);
            }
            return res;
        };

        // First call evaluates and caches no-upgrade
        assertNull(BcPlay.selectAutoWieldCandidate(s1, ctx, 10, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(1, evalCalls.get());

        // Same panels & context (even with different turn and CHP >= 50%) -> skipped!
        assertNull(BcPlay.selectAutoWieldCandidate(s1LaterTurn, ctx, 11, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(1, evalCalls.get());

        // Inventory panel changes -> invalidates cache
        Snapshot sInvChanged = makeSnap(55, 60, 106, false, true,
                List.of("Burden 31.2 lb", "a) a Dagger (1d4) (+1,+1)   1.2 lb"), eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sInvChanged, ctx, 12, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(2, evalCalls.get());

        // Equipment panel changes -> invalidates cache
        Snapshot sEqChanged = makeSnap(55, 60, 107, false, true,
                List.of("Burden 31.2 lb", "a) a Dagger (1d4) (+1,+1)   1.2 lb"),
                List.of("a) Wielding      a Broad Sword (2d5) (+3,+3)   15.0 lb"));
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctx, 13, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(3, evalCalls.get());

        // Each relevant CharContext change (clvl, depth, STR, burden, ammoMask) invalidates cache
        CharContext ctxClvl = new CharContext(ctx.race(), ctx.cls(), 6, ctx.depth(), ctx.maxDepth(),
                ctx.mhp(), ctx.msp(), ctx.au(), ctx.caster(), ctx.str(), ctx.intel(), ctx.wis(), ctx.dex(), ctx.con(),
                ctx.hasSidebarStats(), ctx.burdenLb(), ctx.ammoMask());
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxClvl, 14, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(4, evalCalls.get());

        CharContext ctxDepth = new CharContext(ctxClvl.race(), ctxClvl.cls(), ctxClvl.clvl(), 3, 3,
                ctxClvl.mhp(), ctxClvl.msp(), ctxClvl.au(), ctxClvl.caster(), ctxClvl.str(), ctxClvl.intel(), ctxClvl.wis(),
                ctxClvl.dex(), ctxClvl.con(), ctxClvl.hasSidebarStats(), ctxClvl.burdenLb(), ctxClvl.ammoMask());
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxDepth, 15, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(5, evalCalls.get());

        CharContext ctxStr = new CharContext(ctxDepth.race(), ctxDepth.cls(), ctxDepth.clvl(), ctxDepth.depth(), ctxDepth.maxDepth(),
                ctxDepth.mhp(), ctxDepth.msp(), ctxDepth.au(), ctxDepth.caster(), 18f, ctxDepth.intel(), ctxDepth.wis(),
                ctxDepth.dex(), ctxDepth.con(), ctxDepth.hasSidebarStats(), ctxDepth.burdenLb(), ctxDepth.ammoMask());
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxStr, 16, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(6, evalCalls.get());

        CharContext ctxBurden = new CharContext(ctxStr.race(), ctxStr.cls(), ctxStr.clvl(), ctxStr.depth(), ctxStr.maxDepth(),
                ctxStr.mhp(), ctxStr.msp(), ctxStr.au(), ctxStr.caster(), ctxStr.str(), ctxStr.intel(), ctxStr.wis(),
                ctxStr.dex(), ctxStr.con(), ctxStr.hasSidebarStats(), 42.5f, ctxStr.ammoMask());
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxBurden, 17, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(7, evalCalls.get());

        CharContext ctxAmmo = new CharContext(ctxBurden.race(), ctxBurden.cls(), ctxBurden.clvl(), ctxBurden.depth(), ctxBurden.maxDepth(),
                ctxBurden.mhp(), ctxBurden.msp(), ctxBurden.au(), ctxBurden.caster(), ctxBurden.str(), ctxBurden.intel(), ctxBurden.wis(),
                ctxBurden.dex(), ctxBurden.con(), ctxBurden.hasSidebarStats(), ctxBurden.burdenLb(),
                CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW);
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxAmmo, 18, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(8, evalCalls.get());

        // Subsequent unchanged call hits cache again
        assertNull(BcPlay.selectAutoWieldCandidate(sEqChanged, ctxAmmo, 19, 0, lastWield, removed, 0.75f, cache, noUpgradeEval));
        assertEquals(8, evalCalls.get());
    }

    @Test
    void autoWieldEarlyReturnsDoNotPoisonCache() {
        List<String> invA = List.of("Burden 30.0 lb", "a) a Dagger (1d4) (+0,+0)   1.2 lb");
        List<String> invB = List.of("Burden 35.0 lb", "a) a Long Sword (2d5) (+6,+6)   13.0 lb");
        List<String> eq = List.of("a) Wielding      a Short Sword (1d7) (+1,+1)   8.0 lb");
        CharContext ctx = baseWarriorCtx();
        BcPlay.AutoWieldState cache = new BcPlay.AutoWieldState();
        int[] lastWield = freshLastWield();
        String[] removed = new String[GearProps.NUM_EQUIP];
        AtomicInteger evalCalls = new AtomicInteger();

        BcPlay.UpgradeBatchEvaluator eval = (c, e, cands, inPack) -> {
            evalCalls.incrementAndGet();
            GearEvaluator.UpgradeResult[] res = new GearEvaluator.UpgradeResult[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                float delta = cands.get(i).raw.contains("Long Sword") ? 3.0f : -1.0f;
                res[i] = new GearEvaluator.UpgradeResult(GearProps.EQ_WEAPON, 5.0f, 5.0f - delta, delta);
            }
            return res;
        };

        // Prime cache with invA (no upgrade)
        Snapshot sA = makeSnap(60, 60, 100, false, true, invA, eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sA, ctx, 10, 0, lastWield, removed, 0.75f, cache, eval));
        assertEquals(1, evalCalls.get());

        // Early returns on invB must NOT call evaluator and must NOT cache invB as no-upgrade:
        // 1. Low HP (< 50%)
        Snapshot sBLowHp = makeSnap(20, 60, 101, false, true, invB, eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sBLowHp, ctx, 11, 0, lastWield, removed, 0.75f, cache, eval));
        // 2. Inside a store
        Snapshot sBStore = makeSnap(60, 60, 102, true, false, invB, eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sBStore, ctx, 12, 0, lastWield, removed, 0.75f, cache, eval));
        // 3. Not waiting for command (open prompt)
        Snapshot sBPrompt = makeSnap(60, 60, 103, false, false, invB, eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sBPrompt, ctx, 13, 0, lastWield, removed, 0.75f, cache, eval));
        // 4. actions < nextWieldAt
        Snapshot sBReady = makeSnap(60, 60, 104, false, true, invB, eq);
        assertNull(BcPlay.selectAutoWieldCandidate(sBReady, ctx, 14, 20, lastWield, removed, 0.75f, cache, eval));
        assertEquals(1, evalCalls.get());

        // Once guards clear on invB, evaluator MUST run and return the Long Sword upgrade (and invalidate cache)
        BcPlay.AutoWieldCandidate cand = BcPlay.selectAutoWieldCandidate(sBReady, ctx, 20, 20, lastWield, removed, 0.75f, cache, eval);
        assertNotNull(cand);
        assertEquals('a', cand.letter());
        assertEquals(GearProps.EQ_WEAPON, cand.eqSlot());
        assertEquals(2, evalCalls.get());

        // Returning a candidate invalidated cache, so calling again re-evaluates
        assertNotNull(BcPlay.selectAutoWieldCandidate(sBReady, ctx, 21, 20, lastWield, removed, 0.75f, cache, eval));
        assertEquals(3, evalCalls.get());
    }

    @Test
    void autoWieldCacheBypassesWhenSlotOrRecentlyRemovedCooldownExpires() {
        List<String> inv = List.of("Burden 35.0 lb", "a) a Long Sword (2d5) (+6,+6)   13.0 lb");
        List<String> eq = List.of("a) Wielding      a Short Sword (1d7) (+1,+1)   8.0 lb");
        Snapshot snap = makeSnap(60, 60, 100, false, true, inv, eq);
        CharContext ctx = baseWarriorCtx();
        GearItem sword = GearCatalog.get().parse("a Long Sword (2d5) (+6,+6)   13.0 lb");
        assertNotNull(sword);
        String swordKey = sword.kindId + ":" + sword.egoId + ":" + sword.artId;

        AtomicInteger evalCalls = new AtomicInteger();
        BcPlay.UpgradeBatchEvaluator upgradeEval = (c, e, cands, inPack) -> {
            evalCalls.incrementAndGet();
            GearEvaluator.UpgradeResult[] res = new GearEvaluator.UpgradeResult[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                res[i] = new GearEvaluator.UpgradeResult(GearProps.EQ_WEAPON, 5.0f, 2.0f, 3.0f);
            }
            return res;
        };

        // Case 1: 20-action slot cooldown (last wielded at action 90 -> ready at 110)
        BcPlay.AutoWieldState cache1 = new BcPlay.AutoWieldState();
        int[] lastWield1 = freshLastWield();
        lastWield1[GearProps.EQ_WEAPON] = 90;
        String[] removed1 = new String[GearProps.NUM_EQUIP];

        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 100, 0, lastWield1, removed1, 0.75f, cache1, upgradeEval));
        assertEquals(1, evalCalls.get());
        // Actions 101..109 skip via cache
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 105, 0, lastWield1, removed1, 0.75f, cache1, upgradeEval));
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 109, 0, lastWield1, removed1, 0.75f, cache1, upgradeEval));
        assertEquals(1, evalCalls.get());
        // Action 110 hits cooldown expiry -> bypasses cache and selects upgrade!
        BcPlay.AutoWieldCandidate c1 = BcPlay.selectAutoWieldCandidate(snap, ctx, 110, 0, lastWield1, removed1, 0.75f, cache1, upgradeEval);
        assertNotNull(c1);
        assertEquals('a', c1.letter());
        assertEquals(2, evalCalls.get());

        // Case 2: 250-action recentlyRemovedKey cooldown (last wielded at action 90 -> ready at 340)
        evalCalls.set(0);
        BcPlay.AutoWieldState cache2 = new BcPlay.AutoWieldState();
        int[] lastWield2 = freshLastWield();
        lastWield2[GearProps.EQ_WEAPON] = 90;
        String[] removed2 = new String[GearProps.NUM_EQUIP];
        removed2[GearProps.EQ_WEAPON] = swordKey;

        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 100, 0, lastWield2, removed2, 0.75f, cache2, upgradeEval));
        assertEquals(1, evalCalls.get());
        // Even past action 110 (20-action slot cooldown), still cached until action 340
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 110, 0, lastWield2, removed2, 0.75f, cache2, upgradeEval));
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 339, 0, lastWield2, removed2, 0.75f, cache2, upgradeEval));
        assertEquals(1, evalCalls.get());
        // Action 340 hits 250-action expiry -> bypasses cache and selects upgrade!
        BcPlay.AutoWieldCandidate c2 = BcPlay.selectAutoWieldCandidate(snap, ctx, 340, 0, lastWield2, removed2, 0.75f, cache2, upgradeEval);
        assertNotNull(c2);
        assertEquals('a', c2.letter());
        assertEquals(2, evalCalls.get());

        // Case 3: Downgrade blocked by cooldown does NOT schedule unnecessary wake-up at expiry
        evalCalls.set(0);
        BcPlay.AutoWieldState cache3 = new BcPlay.AutoWieldState();
        BcPlay.UpgradeBatchEvaluator downgradeEval = (c, e, cands, inPack) -> {
            evalCalls.incrementAndGet();
            GearEvaluator.UpgradeResult[] res = new GearEvaluator.UpgradeResult[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                res[i] = new GearEvaluator.UpgradeResult(GearProps.EQ_WEAPON, 1.0f, 3.0f, -2.0f);
            }
            return res;
        };
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 100, 0, lastWield2, removed2, 0.75f, cache3, downgradeEval));
        assertEquals(1, evalCalls.get());
        assertNull(BcPlay.selectAutoWieldCandidate(snap, ctx, 400, 0, lastWield2, removed2, 0.75f, cache3, downgradeEval));
        assertEquals(1, evalCalls.get());
    }
}
