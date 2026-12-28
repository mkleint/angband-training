package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.items.ItemActions;
import angband.training.items.ItemCatalog;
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

class BcPlayInvenTest {

    private static Snapshot makeSnap(int depth, int cls, int chp, int mhp, int turn, int food,
            String row0, List<String> mapRows, List<String> invenRows, List<String> equipRows,
            List<String> monlistRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = Math.max(depth, 5);
        stats[Snapshot.LEV] = 10;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = food;
        stats[Snapshot.AU] = 500;
        stats[Snapshot.CLASS] = cls;

        char[] chars = new char[Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        if (row0 != null && !row0.isEmpty()) putRow(chars, 0, 0, row0);
        putRow(chars, 0, 4, "LEVEL     10");
        chars[5 * Snapshot.COLS + 20] = '@';
        if (mapRows != null) {
            for (int i = 0; i < mapRows.size() && i + 1 < Snapshot.ROWS - 1; i++) {
                putRow(chars, 0, i + 1, mapRows.get(i));
            }
        }

        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(pchars, ' ');
        for (int y = 0; y < invenRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.INVEN * Snapshot.CELLS, y, invenRows.get(y));
        }
        for (int y = 0; y < equipRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.EQUIP * Snapshot.CELLS, y, equipRows.get(y));
        }
        for (int y = 0; y < monlistRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.MONLIST * Snapshot.CELLS, y, monlistRows.get(y));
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

    private static CharContext rangerCtx(float burdenLb) {
        return new CharContext(CombatCalc.RACE_ELF, CombatCalc.CLASS_RANGER,
                25, 25, 25, 320, 60, 5000, true, 18f, 16f, 12f, 18f, 18f, true, burdenLb,
                CombatCalc.AMMO_KNOWN | CombatCalc.AMMO_ARROW);
    }

    @Test
    void adjustInvenActionBlocksEssentialDropAndRespectsCircuitBreaker() {
        ItemCatalog ic = ItemCatalog.get();
        List<String> inv = List.of(
                "Burden 20.0 lb",
                "a) 2 Rations of Food   1.6 lb",
                "b) a Scroll of Word of Recall   0.5 lb",
                "c) 3 Potions of Poison   1.2 lb");
        List<String> eq = List.of(
                "a) Wielding      a Long Sword (2d5) (+4,+5)   13.0 lb",
                "f) Light source  the Phial of Galadriel   1.0 lb");
        Snapshot sc = makeSnap(10, CombatCalc.CLASS_WARRIOR, 120, 120, 500, 6000, "", null, inv, eq,
                List.of("You can see no monsters."));
        CharContext ctx = rangerCtx(20f);

        int rationId = ic.parse("2 Rations of Food");
        int recallId = ic.parse("a Scroll of Word of Recall");
        int poisonId = ic.parse("3 Potions of Poison");

        BcPlay.PackKeepEvaluator keepEval = ps -> new float[] {+3.5f, +4.0f, -6.5f};

        // Dropping Rations (keep +3.5) -> BLOCKED with <Esc>
        var adjRation = BcPlay.adjustInvenActionCore(sc,
                new int[] {'d', ItemActions.symbol(rationId)}, new int[] {'d', 'a'}, ctx, true, keepEval);
        assertNotNull(adjRation);
        assertEquals(Keys.ESCAPE, adjRation.keys()[0]);

        // Dropping Word of Recall (keep +4.0) -> BLOCKED with <Esc>
        var adjRecall = BcPlay.adjustInvenActionCore(sc,
                new int[] {'d', ItemActions.symbol(recallId)}, new int[] {'d', 'b'}, ctx, true, keepEval);
        assertNotNull(adjRecall);
        assertEquals(Keys.ESCAPE, adjRecall.keys()[0]);

        // Circuit breaker (allowBlock == false) -> allows drop to proceed (prevents stuck loop!)
        var adjBreaker = BcPlay.adjustInvenActionCore(sc,
                new int[] {'d', ItemActions.symbol(recallId)}, new int[] {'d', 'b'}, ctx, false, keepEval);
        assertNull(adjBreaker);

        // Dropping Potion of Poison (keep -6.5) -> ALLOWED!
        var adjPoison = BcPlay.adjustInvenActionCore(sc,
                new int[] {'d', ItemActions.symbol(poisonId)}, new int[] {'d', 'c'}, ctx, true, keepEval);
        assertNull(adjPoison);
    }

    @Test
    void autoPruneDropsHarmfulObsoleteAndMismatchedAmmoAndCachesUnchangedState() {
        List<String> inv = new ArrayList<>();
        inv.add("Burden 60.0 lb");
        inv.add("a) 5 Rations of Food   4.0 lb");
        inv.add("b) 6 Potions of Cure Critical Wounds   2.4 lb");
        inv.add("c) 3 Potions of Cure Light Wounds   1.2 lb");
        inv.add("d) 20 Bolts (1d5) (+0,+0)   6.0 lb");
        inv.add("e) 2 Potions of Poison   0.8 lb");
        for (int i = 0; i < 16; i++) {
            char let = (char) ('f' + i);
            inv.add(let + ") a Scroll of Teleportation   0.5 lb");
        }
        // 21 slots used; Ranger wielding Short Bow
        List<String> eq = List.of(
                "a) Wielding      a Long Sword (2d5) (+4,+5)   13.0 lb",
                "b) Shooting      a Short Bow (x2) (+4,+4)   3.0 lb",
                "f) Light source  the Phial of Galadriel   1.0 lb");
        Snapshot sc = makeSnap(25, CombatCalc.CLASS_RANGER, 320, 320, 1000, 6000, "", null, inv, eq,
                List.of("You can see no monsters."));
        CharContext ctx = rangerCtx(60f);
        BcPlay.AutoInvenState cache = new BcPlay.AutoInvenState();
        AtomicInteger calls = new AtomicInteger();

        // Scores: Ration +2, CCW +4, CLW -2.0, Bolts -7.0, Poison -7.5, rest +1.5
        BcPlay.PackKeepEvaluator keepEval = ps -> {
            calls.incrementAndGet();
            float[] scores = new float[ps.packItems.size()];
            Arrays.fill(scores, 1.5f);
            scores[0] = 2.0f;
            scores[1] = 4.0f;
            scores[2] = -2.0f;
            scores[3] = -7.0f;
            scores[4] = -7.5f;
            return scores;
        };
        BcPlay.MarginalAddEvaluator addEval = (ps, cands) -> new float[] {-5.0f};

        // 1. Worst item is Potion of Poison (-7.5) -> dropped whole stack!
        BcPlay.PruneCandidate cand = BcPlay.selectAutoPruneCandidate(
                sc, ctx, 100, 0, 0, cache, keepEval, addEval, null);
        assertNotNull(cand);
        assertEquals('e', cand.letter());
        assertFalse(cand.consume());
        assertTrue(cand.dropAll(), "Harmful Potion of Poison must drop entire stack");

        // 2. When monsters are visible, must NOT prune
        Snapshot monSnap = makeSnap(25, CombatCalc.CLASS_RANGER, 320, 320, 1000, 6000, "", null, inv, eq,
                List.of("You can see 1 monster:", "o Orc (10 ft)"));
        assertNull(BcPlay.selectAutoPruneCandidate(monSnap, ctx, 100, 0, 0, cache, keepEval, addEval, null));

        // 3. Same-turn cap (>= 3 prunes on same turn) stops pruning to prevent turnless loops
        assertNull(BcPlay.selectAutoPruneCandidate(sc, ctx, 100, 0, BcPlay.MAX_PRUNES_PER_TURN,
                cache, keepEval, addEval, null));

        // 4. Clean pack caches no-prune so second identical call incurs 0 evaluator invocations
        calls.set(0);
        BcPlay.AutoInvenState cleanCache = new BcPlay.AutoInvenState();
        BcPlay.PackKeepEvaluator allGood = ps -> {
            calls.incrementAndGet();
            float[] scores = new float[ps.packItems.size()];
            Arrays.fill(scores, 2.0f);
            return scores;
        };
        assertNull(BcPlay.selectAutoPruneCandidate(sc, ctx, 100, 0, 0, cleanCache, allGood, addEval, null));
        assertEquals(1, calls.get());
        assertNull(BcPlay.selectAutoPruneCandidate(sc, ctx, 101, 0, 0, cleanCache, allGood, addEval, null));
        assertEquals(1, calls.get(), "AutoInvenState cache must skip unchanged pack with 0 eval calls");

        // 5. Borg-style consume: hurt player with obsolete CLW (-2.0) and no Poison/Bolts -> quaffs CLW!
        List<String> invClw = new ArrayList<>();
        invClw.add("Burden 40.0 lb");
        invClw.add("a) 5 Rations of Food   4.0 lb");
        invClw.add("b) 6 Potions of Cure Critical Wounds   2.4 lb");
        invClw.add("c) 3 Potions of Cure Light Wounds   1.2 lb");
        for (int i = 0; i < 18; i++) {
            invClw.add((char) ('d' + i) + ") a Scroll of Teleportation   0.5 lb");
        }
        Snapshot hurtSnap = makeSnap(25, CombatCalc.CLASS_RANGER, 280, 320, 1005, 6000, "", null, invClw, eq,
                List.of("You can see no monsters."));
        BcPlay.PackKeepEvaluator clwObsolete = ps -> {
            float[] scores = new float[ps.packItems.size()];
            Arrays.fill(scores, 2.0f);
            scores[2] = -2.0f;
            return scores;
        };
        BcPlay.PruneCandidate consumeCand = BcPlay.selectAutoPruneCandidate(
                hurtSnap, ctx, 105, 0, 0, new BcPlay.AutoInvenState(), clwObsolete, addEval, null);
        assertNotNull(consumeCand);
        assertEquals('c', consumeCand.letter());
        assertTrue(consumeCand.consume(), "Obsolete CLW when CHP < MHP should be consumed ('q')");
        assertEquals('q', consumeCand.consumeCmd());
    }

    @Test
    void autoPickupParsesFloorMessagesSkipsRecentlyDroppedAndHandlesPackFullSwap() {
        List<String> eq = List.of(
                "a) Wielding      a Short Sword (1d7) (+1,+1)   8.0 lb",
                "f) Light source  the Phial of Galadriel   1.0 lb");
        List<String> invSmall = List.of(
                "Burden 25.0 lb",
                "a) 5 Rations of Food   4.0 lb");
        CharContext ctx = rangerCtx(25f);

        // 1. Parse single-item Row 0 message (even with preceding combat message)
        Snapshot floorPot = makeSnap(10, CombatCalc.CLASS_RANGER, 320, 320, 500, 6000,
                "You hit the orc. You see a Potion of Cure Critical Wounds.", null, invSmall, eq,
                List.of("You can see no monsters."));
        List<BcPlay.FloorItem> parsed = BcPlay.parseFloorItems(floorPot);
        assertEquals(1, parsed.size());
        assertEquals("a Potion of Cure Critical Wounds", parsed.get(0).desc());
        assertFalse(parsed.get(0).noRoom());

        // Non-item messages are ignored
        Snapshot nothingSnap = makeSnap(10, CombatCalc.CLASS_RANGER, 320, 320, 500, 6000,
                "You see nothing there.", null, invSmall, eq, List.of("You can see no monsters."));
        assertTrue(BcPlay.parseFloorItems(nothingSnap).isEmpty());

        // 2. Positive marginal utility picks up the potion
        BcPlay.MarginalAddEvaluator posAdd = (ps, cands) -> new float[] {+4.2f};
        BcPlay.PickupCandidate pick = BcPlay.selectAutoPickupCandidate(
                floorPot, ctx, 100, 0, 0.75f, 0.75f, List.of(), null, posAdd, null);
        assertNotNull(pick);
        assertNull(pick.swapDrop());
        assertEquals("a Potion of Cure Critical Wounds", pick.floorItem().desc());

        // 3. Recently dropped item on the same tile is NEVER re-picked up!
        int ccwId = ItemCatalog.get().parse("a Potion of Cure Critical Wounds");
        List<BcPlay.DroppedEntry> dropped = List.of(
                new BcPlay.DroppedEntry(10, 20, 5, ccwId,
                        BcPlay.normalizeItemDesc("a Potion of Cure Critical Wounds"), 95));
        assertNull(BcPlay.selectAutoPickupCandidate(
                floorPot, ctx, 100, 0, 0.75f, 0.75f, dropped, null, posAdd, null));

        // 4. Pack full (23/23): swaps out worst prunable junk (-5.0) for high-value floor item (+4.5)
        List<String> fullInv = new ArrayList<>();
        fullInv.add("Burden 50.0 lb");
        fullInv.add("a) 5 Rations of Food   4.0 lb");
        fullInv.add("b) a Potion of Poison   0.4 lb");
        for (int i = 0; i < 21; i++) {
            fullInv.add((char) ('c' + i) + ") a Scroll of Teleportation   0.5 lb");
        }
        Snapshot fullSnap = makeSnap(10, CombatCalc.CLASS_RANGER, 320, 320, 505, 6000,
                "You have no room for a Potion of Healing.", null, fullInv, eq,
                List.of("You can see no monsters."));
        BcPlay.PackKeepEvaluator fullKeep = ps -> {
            float[] s = new float[ps.packItems.size()];
            Arrays.fill(s, 3.0f);
            s[1] = -6.0f; // Potion of Poison
            return s;
        };
        BcPlay.PickupCandidate swapPick = BcPlay.selectAutoPickupCandidate(
                fullSnap, ctx, 105, 0, 0.75f, 0.75f, List.of(), fullKeep, posAdd, null);
        assertNotNull(swapPick);
        assertNotNull(swapPick.swapDrop(), "Full pack should schedule dropping Potion of Poison before pickup");
        assertEquals('b', swapPick.swapDrop().letter());
        assertTrue(swapPick.swapDrop().dropAll());

        // 5. Multi-item floor overlay ("You see:") parses all items and picks matching menu letter
        List<String> overlayRows = List.of(
                "             a) a Potion of Poison   0.4 lb",
                "             b) a Long Sword (2d5) (+6,+6)   13.0 lb");
        Snapshot overlaySnap = makeSnap(10, CombatCalc.CLASS_RANGER, 320, 320, 510, 6000,
                "You see: ", overlayRows, invSmall, eq, List.of("You can see no monsters."));
        List<BcPlay.FloorItem> overlayItems = BcPlay.parseFloorItems(overlaySnap);
        assertEquals(2, overlayItems.size());
        assertEquals('b', overlayItems.get(1).letter());
        BcPlay.UpgradeBatchEvaluator upgradeEval = (c, e, cands, inPack) -> new GearEvaluator.UpgradeResult[] {
                new GearEvaluator.UpgradeResult(GearProps.EQ_WEAPON, 6.0f, 2.0f, 4.0f)
        };
        BcPlay.MarginalAddEvaluator negAdd = (ps, cands) -> new float[] {-7.0f};
        BcPlay.PickupCandidate overlayPick = BcPlay.selectAutoPickupCandidate(
                overlaySnap, ctx, 110, 0, 0.75f, 0.75f, List.of(), null, negAdd, upgradeEval);
        assertNotNull(overlayPick);
        assertEquals('b', overlayPick.floorItem().letter());
    }

    @Test
    void townDiveGuardRequiresFoodAndLightUnlessNecromancerOrPermLight() {
        List<String> eqTorch = List.of("f) Light source  a Wooden Torch (4000 turns)   2.2 lb");
        List<String> eqZeroTorch = List.of("f) Light source  a Wooden Torch (0 turns)   2.2 lb");
        List<String> eqPhial = List.of("f) Light source  the Phial of Galadriel   1.0 lb");
        List<String> invEmpty = List.of("Burden 10.0 lb");
        List<String> invFood = List.of("Burden 14.0 lb", "a) 5 Rations of Food   4.0 lb");
        List<String> noMon = List.of("You can see no monsters.");

        // 0 food in town -> needs supplies!
        assertTrue(BcPlay.needsTownSuppliesBeforeDive(
                makeSnap(0, CombatCalc.CLASS_WARRIOR, 20, 20, 10, 6000, "", null, invEmpty, eqTorch, noMon)));
        // Has food & fueled torch -> ready to dive!
        assertFalse(BcPlay.needsTownSuppliesBeforeDive(
                makeSnap(0, CombatCalc.CLASS_WARRIOR, 20, 20, 10, 6000, "", null, invFood, eqTorch, noMon)));
        // Has food but 0-turn torch & 0 pack torches -> needs light!
        assertTrue(BcPlay.needsTownSuppliesBeforeDive(
                makeSnap(0, CombatCalc.CLASS_WARRIOR, 20, 20, 10, 6000, "", null, invFood, eqZeroTorch, noMon)));
        // Necromancer with food & no light -> ready to dive!
        assertFalse(BcPlay.needsTownSuppliesBeforeDive(
                makeSnap(0, CombatCalc.CLASS_NECROMANCER, 20, 20, 10, 6000, "", null, invFood, List.of(), noMon)));
        // Phial of Galadriel with food -> ready to dive!
        assertFalse(BcPlay.needsTownSuppliesBeforeDive(
                makeSnap(0, CombatCalc.CLASS_WARRIOR, 20, 20, 10, 6000, "", null, invFood, eqPhial, noMon)));
    }

    private static Snapshot makeSnapWithSpells(int depth, int cls, int chp, int mhp, int csp, int msp,
            int turn, int food, String statusRow, List<String> invenRows, List<String> equipRows,
            List<String> spellRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = Math.max(depth, 5);
        stats[Snapshot.LEV] = 8;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.CSP] = csp;
        stats[Snapshot.MSP] = msp;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = food;
        stats[Snapshot.AU] = 750;
        stats[Snapshot.CLASS] = cls;

        char[] chars = new char[Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        if (statusRow != null && !statusRow.isEmpty()) putRow(chars, 0, Snapshot.ROWS - 1, statusRow);

        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(pchars, ' ');
        for (int y = 0; y < invenRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.INVEN * Snapshot.CELLS, y, invenRows.get(y));
        }
        for (int y = 0; y < equipRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.EQUIP * Snapshot.CELLS, y, equipRows.get(y));
        }
        for (int y = 0; y < spellRows.size() && y < Snapshot.ROWS; y++) {
            putRow(pchars, Snapshot.SPELLS * Snapshot.CELLS, y, spellRows.get(y));
        }

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int st : stats) b.putInt(st);
        b.putShort((short) 0);
        b.putShort((short) 0);
        for (char c : chars) b.putChar(c);
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (char c : pchars) b.putChar(c);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void deathDiagnosticsAnalyzeInventorySpellsAndFormatSummary() {
        assertTrue(BcPlay.isStarvationCause("starvation"));
        assertTrue(BcPlay.isPoisonCause("poison"));
        assertTrue(BcPlay.isStarvationOrPoisonCause("starvation"));
        assertTrue(BcPlay.isStarvationOrPoisonCause("poison"));
        assertFalse(BcPlay.isStarvationOrPoisonCause("a soldier"));

        List<String> eq = List.of(
                "a) Wielding      a Dagger (1d4) (+3,+4)   1.2 lb",
                "f) Light source  a Wooden Torch (2000 turns)   2.2 lb");

        // Case 1: Starving character carrying 3 Rations of Food -> HAD_FOOD
        Snapshot snapWithFood = makeSnapWithSpells(2, CombatCalc.CLASS_WARRIOR, 4, 65, 0, 0, 95000, 30,
                "             LF:1-? Light 2000  Starving 0 %",
                List.of("Burden 12.0 lb", "a) 3 Rations of Food   2.4 lb", "b) 2 Potions of Cure Light Wounds   0.8 lb"),
                eq, List.of());
        BcPlay.DeathInventoryDiag dFood = BcPlay.analyzeDeathInventory(snapWithFood);
        assertEquals(3, dFood.foodItems());
        assertEquals(0, dFood.poisonCureItems());
        assertEquals(2, dFood.healItems());
        assertTrue(dFood.hasFoodOption());
        assertEquals("HAD_FOOD", dFood.diagnosisTag("starvation"));

        String panels = BcPlay.formatFinalPanels(snapWithFood);
        assertTrue(panels.contains("--- equipment ---"));
        assertTrue(panels.contains("a Dagger (1d4) (+3,+4)"));
        assertTrue(panels.contains("--- inventory ---"));
        assertTrue(panels.contains("3 Rations of Food"));
        assertFalse(panels.contains("--- spells ---"));

        // Case 2: Poisoned caster with Cure Poison spell (4 mana) but only 1 CSP -> NO_CURE_SPELL_OOM
        Snapshot snapSpellOom = makeSnapWithSpells(3, CombatCalc.CLASS_PRIEST, 5, 50, 1, 20, 42000, 4000,
                "             Poisoned",
                List.of("Burden 10.0 lb", "a) 2 Potions of Cure Light Wounds   0.8 lb"),
                eq,
                List.of("1aa Cure Poison           3   4  12% L"));
        BcPlay.DeathInventoryDiag dOom = BcPlay.analyzeDeathInventory(snapSpellOom);
        assertEquals(0, dOom.poisonCureItems());
        assertEquals(2, dOom.healItems());
        assertTrue(dOom.hasPoisonCureSpell());
        assertFalse(dOom.canCastPoisonCureSpellNow());
        assertFalse(dOom.hasPoisonCureOption());
        assertEquals("NO_CURE_SPELL_OOM", dOom.diagnosisTag("poison"));

        String panelsWithSpells = BcPlay.formatFinalPanels(snapSpellOom);
        assertTrue(panelsWithSpells.contains("--- spells ---"));
        assertTrue(panelsWithSpells.contains("Cure Poison"));

        // Case 3: Poisoned character with Neutralize Poison + Remove Hunger spell castable now
        Snapshot snapWithCure = makeSnapWithSpells(4, CombatCalc.CLASS_PRIEST, 6, 55, 10, 20, 50000, 20,
                "             Poisoned",
                List.of("Burden 10.0 lb", "a) 2 Potions of Neutralize Poison   0.8 lb"),
                eq,
                List.of("1ab Remove Hunger         2   3  10% L"));
        BcPlay.DeathInventoryDiag dCure = BcPlay.analyzeDeathInventory(snapWithCure);
        assertEquals(2, dCure.poisonCureItems());
        assertTrue(dCure.hasPoisonCureOption());
        assertTrue(dCure.canCastFoodSpellNow());
        assertTrue(dCure.hasFoodOption());
        assertEquals("HAD_POISON_CURE", dCure.diagnosisTag("poison"));
        assertEquals("HAD_FOOD_SPELL", dCure.diagnosisTag("starvation"));

        // Case 4: Summary breakdown formatting
        BcPlay.DeathInventoryDiag dEmpty = new BcPlay.DeathInventoryDiag(0, 0, 0, false, false, false, false);
        String summary = BcPlay.formatStarvationPoisonSummary(
                List.of(dFood, dCure, dEmpty),
                List.of(dCure, dOom));
        assertTrue(summary.contains("starvation: 3 total -> had food/spell: 2 (pack: 1, castable spell: 1), no food: 1"));
        assertTrue(summary.contains("poison:     2 total -> had cure/spell: 1 (pack: 1, castable spell: 0), no cure: 1 (had heal: 1) (spell oom: 1)"));
    }
}
