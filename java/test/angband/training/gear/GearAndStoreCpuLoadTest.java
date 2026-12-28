package angband.training.gear;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.items.ItemCatalog;
import angband.training.store.StoreController;
import angband.training.store.StoreFeatureEncoder;
import angband.training.store.StorePolicy;
import angband.training.store.StoreScreen;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GearAndStoreCpuLoadTest {

    private static Device preferredSaveDevice() {
        if (MpsAutoreleasePool.isAvailable()) {
            try {
                Device mps = Device.of("mps", 0);
                try (Model probe = Model.newInstance("probe", mps)) {
                    probe.getNDManager().zeros(new Shape(1)).close();
                }
                return mps;
            } catch (Throwable ignored) {
                // Fall back to CPU when MPS runtime isn't usable
            }
        }
        return Device.cpu();
    }

    private static GearItem[] baseEquipment() {
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        }
        eq[GearProps.EQ_WEAPON] = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        eq[GearProps.EQ_LIGHT] = gc.parse("a Wooden Torch (4500 turns)   2.2 lb");
        eq[GearProps.EQ_BODY] = gc.parse("a Robe [2,+0]   2.0 lb");
        return eq;
    }

    @Test
    void gearEvaluatorLoadsCheckpointOnCpuAndBatchMatchesSingle(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model m = Model.newInstance("gear", saveDev)) {
            GearScorer scorer = new GearScorer();
            m.setBlock(scorer);
            scorer.initialize(m.getNDManager(), DataType.FLOAT32,
                    new Shape(1, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, 3),
                    new Shape(1, GearFeatureEncoder.INTERACT_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, 3),
                    new Shape(1, GearFeatureEncoder.KIT_AGG_DIM),
                    new Shape(1, GearFeatureEncoder.CHAR_DIM),
                    new Shape(1),
                    new Shape(1));
            m.setProperty("Epoch", "1");
            m.save(tmp, "gear");
        }

        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquipment();
        CharContext ctx = new CharContext(0, 0, 10, 8, 8, 120, 0, 500, false, 17f, 10f, 10f, 15f, 15f, true, 30f);
        List<GearItem> candidates = List.of(
                gc.parse("a Long Sword (2d5) (+4,+5)   13.0 lb"),
                gc.parse("a Ring of Protection [+5]   0.2 lb"),
                gc.parse("Studded Leather Armour (-1) [12,+2]   10.0 lb"));

        try (GearEvaluator eval = GearEvaluator.load(tmp, Device.cpu())) {
            assertEquals(Device.cpu(), eval.device());
            assertFalse(eval.scorer().wasWidenedFromLegacy121());
            GearEvaluator.UpgradeResult[] batch = eval.evaluateUpgradesBatch(ctx, eq, candidates, true);
            assertEquals(candidates.size(), batch.length);
            for (int i = 0; i < candidates.size(); i++) {
                GearEvaluator.UpgradeResult single = eval.evaluateUpgrade(ctx, eq, candidates.get(i), true);
                assertNotNull(batch[i]);
                assertTrue(Float.isFinite(single.newScore()) && Float.isFinite(single.oldScore()));
                assertEquals(single.eqSlot(), batch[i].eqSlot());
                assertEquals(single.newScore(), batch[i].newScore(), 1e-4f);
                assertEquals(single.oldScore(), batch[i].oldScore(), 1e-4f);
                assertEquals(single.delta(), batch[i].delta(), 1e-4f);
            }

            // Exercise 2-slot joint swap evaluator in a single batched CPU pass
            GearEvaluator.TwoSlotUpgrade two = eval.evaluateBestTwoSlotUpgrade(
                    ctx, eq, candidates, batch, true, Float.NEGATIVE_INFINITY, null);
            assertNotNull(two);
            assertTrue(two.eqSlotA() != two.eqSlotB());
            assertTrue(two.candIndexA() != two.candIndexB());
            assertTrue(Float.isFinite(two.jointDelta()));
            assertEquals(two.step1Delta() + two.step2Delta(), two.jointDelta(), 1e-4f);
        }
    }

    private static boolean hasCheckpoint(Path dir, String prefix) throws java.io.IOException {
        if (!java.nio.file.Files.isDirectory(dir)) return false;
        try (var stream = java.nio.file.Files.list(dir)) {
            return stream.anyMatch(p -> {
                String n = p.getFileName().toString();
                return n.startsWith(prefix + "-") && n.endsWith(".params");
            });
        }
    }

    @Test
    void gearEvaluatorLoadsLegacy121CheckpointBackwardCompatiblyOnCpu() throws Exception {
        Path legacyDir = Path.of("runs/gear-20261219-091824");
        if (!hasCheckpoint(legacyDir, "gear")) return;
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquipment();
        CharContext ctx = new CharContext(0, 0, 15, 15, 15, 220, 0, 2000, false, 18.5f, 10f, 10f, 17f, 17f, true, 60f);
        GearItem ringil = gc.parse("the Long Sword 'Ringil' (4d5) (+22,+25) <+10, +1>   13.0 lb");
        GearItem dagger = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        assertNotNull(ringil);
        assertNotNull(dagger);

        try (GearEvaluator eval = GearEvaluator.load(legacyDir, Device.cpu())) {
            assertEquals(Device.cpu(), eval.device());
            assertTrue(eval.scorer().wasWidenedFromLegacy121(), "Legacy 121-dim checkpoint should be widened cleanly");
            float[] scores = eval.scoreSlot(ctx, eq, GearProps.EQ_WEAPON, List.of(ringil, dagger));
            assertEquals(2, scores.length);
            assertTrue(Float.isFinite(scores[0]) && Float.isFinite(scores[1]));
            assertTrue(scores[0] > scores[1] + 10.0f, "Ringil should strongly beat Dagger on widened legacy checkpoint");
        }
    }

    @Test
    void gearEvaluatorLoadsV22CheckpointOnCpuAndFindsTwoSlotGlovesRingUpgrade() throws Exception {
        Path v22Dir = Path.of("runs/gear-20261228-081029");
        if (!hasCheckpoint(v22Dir, "gear")) return;
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = baseEquipment();
        eq[GearProps.EQ_HANDS] = gc.parse("a Set of Leather Gloves [1,+4]   1.0 lb");
        eq[GearProps.EQ_RIGHT] = gc.parse("a Ring of Free Action   0.2 lb");
        eq[GearProps.EQ_LEFT] = gc.parse("a Ring of Protection [+8]   0.2 lb");
        CharContext ctx = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                20, 20, 20, 300, 0, 10000, false, 20f, 10f, 10f, 18f, 18f, true, 50f);

        GearItem glovesFA = gc.parse("a Set of Leather Gloves of Free Action [1,+2]   1.0 lb");
        GearItem ringSpeed = gc.parse("a Ring of Speed <+5>   0.2 lb");
        assertNotNull(glovesFA);
        assertNotNull(ringSpeed);

        try (GearEvaluator eval = GearEvaluator.load(v22Dir, Device.cpu())) {
            assertEquals(Device.cpu(), eval.device());
            assertFalse(eval.scorer().wasWidenedFromLegacy121());
            List<GearItem> cands = List.of(glovesFA, ringSpeed);
            GearEvaluator.UpgradeResult[] single = eval.evaluateUpgradesBatch(ctx, eq, cands, true);
            GearEvaluator.TwoSlotUpgrade two = eval.evaluateBestTwoSlotUpgrade(
                    ctx, eq, cands, single, true, 1.50f, null);
            assertNotNull(two, "2-slot joint swap (Gloves of FA + Ring of Speed) should clear joint margin");
            assertTrue(two.jointDelta() > 1.50f);
            assertTrue(two.eqSlotA() != two.eqSlotB());
        }
    }

    @Test
    void storeControllerLoadsCheckpointOnCpuAndChoosesLegalAction(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        Path gearDir = tmp.resolve("gear");
        Path storeDir = tmp.resolve("store");
        java.nio.file.Files.createDirectories(gearDir);
        java.nio.file.Files.createDirectories(storeDir);

        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model gm = Model.newInstance("gear", saveDev);
             Model sm = Model.newInstance("store", saveDev)) {
            GearScorer scorer = new GearScorer();
            gm.setBlock(scorer);
            scorer.initialize(gm.getNDManager(), DataType.FLOAT32,
                    new Shape(1, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, 3),
                    new Shape(1, GearFeatureEncoder.INTERACT_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM),
                    new Shape(1, GearFeatureEncoder.NUM_OTHER, 3),
                    new Shape(1, GearFeatureEncoder.KIT_AGG_DIM),
                    new Shape(1, GearFeatureEncoder.CHAR_DIM),
                    new Shape(1),
                    new Shape(1));
            gm.setProperty("Epoch", "1");
            gm.save(gearDir, "gear");

            StorePolicy policy = new StorePolicy();
            sm.setBlock(policy);
            policy.initialize(sm.getNDManager(), DataType.FLOAT32,
                    new Shape(1, StoreFeatureEncoder.CTX_DIM),
                    new Shape(1), new Shape(1), new Shape(1),
                    new Shape(1, StoreFeatureEncoder.MAX_WARES, StoreFeatureEncoder.WARE_DIM),
                    new Shape(1, StoreFeatureEncoder.MAX_WARES, 4),
                    new Shape(1, StoreFeatureEncoder.MAX_WARES),
                    new Shape(1, StoreFeatureEncoder.MAX_INVEN, StoreFeatureEncoder.SELL_DIM),
                    new Shape(1, StoreFeatureEncoder.MAX_INVEN, 4),
                    new Shape(1, StoreFeatureEncoder.MAX_INVEN));
            sm.setProperty("Epoch", "1");
            sm.save(storeDir, "store");
        }

        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        List<Ware> wares = List.of(
                new Ware('a', "10 Potions of Cure Light Wounds", 10, 0.4f, 20,
                        ic.parse("10 Potions of Cure Light Wounds"), gc.parse("10 Potions of Cure Light Wounds")),
                new Ware('b', "a Long Sword (2d5) (+4,+5)", 1, 13.0f, 350,
                        ic.parse("a Long Sword (2d5) (+4,+5)"), gc.parse("a Long Sword (2d5) (+4,+5)")));
        List<InvEntry> inv = List.of(
                new InvEntry('a', "a Short Sword (1d7) (+0,+0)", 1, 8.0f,
                        ic.parse("a Short Sword (1d7) (+0,+0)"), gc.parse("a Short Sword (1d7) (+0,+0)")));
        StoreScreen sc = new StoreScreen(StoreScreen.STORE_WEAPON, wares, inv, 0, 0, 0);
        CharContext ctx = new CharContext(0, 0, 5, 0, 5, 60, 0, 500, false, 17f, 10f, 10f, 15f, 15f, true, 20f);
        GearItem[] eq = baseEquipment();

        try (GearEvaluator ge = GearEvaluator.load(gearDir, Device.cpu());
             StoreController ctrl = StoreController.load(storeDir, Device.cpu())) {
            assertEquals(Device.cpu(), ge.device());
            assertEquals(Device.cpu(), ctrl.device());
            StoreController.Decision dec = ctrl.choose(sc, eq, ctx, ge, 0f);
            assertNotNull(dec);
            assertTrue(dec.prob() > 0f && dec.prob() <= 1.0001f);
        }
    }
}
