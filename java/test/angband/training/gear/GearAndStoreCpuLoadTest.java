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
