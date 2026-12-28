package angband.training.inven;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenFeatureEncoder.PackState;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class InvenCpuLoadTest {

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

    @Test
    void invenEvaluatorLoadsOnCpuAnchorsEmptyToZeroAndMatchesKeepSymmetry(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model m = Model.newInstance("inven", saveDev)) {
            InvenScorer scorer = new InvenScorer();
            m.setBlock(scorer);
            scorer.initialize(m.getNDManager(), DataType.FLOAT32,
                    new Shape(1, InvenFeatureEncoder.ITEM_DIM),
                    new Shape(1),
                    new Shape(1, InvenFeatureEncoder.MARGINAL_DIM),
                    new Shape(1, InvenFeatureEncoder.MAX_PACK, InvenFeatureEncoder.ITEM_DIM),
                    new Shape(1, InvenFeatureEncoder.MAX_PACK),
                    new Shape(1, InvenFeatureEncoder.PACK_AGG_DIM),
                    new Shape(1, InvenFeatureEncoder.CHAR_DIM),
                    new Shape(1),
                    new Shape(1));
            m.setProperty("Epoch", "1");
            m.save(tmp, "inven");
        }

        GearCatalog gc = GearCatalog.get();
        InvenCatalog ic = InvenCatalog.get();
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        eq[GearProps.EQ_WEAPON] = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        eq[GearProps.EQ_LIGHT] = gc.parse("a Wooden Torch (4500 turns)   2.2 lb");
        CharContext ctx = new CharContext(CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR,
                10, 8, 8, 120, 0, 500, false, 17f, 10f, 10f, 15f, 15f, true, 30f);
        EquipSummary eqSum = InvenCatalog.summarizeEquip(eq, ctx);
        PackState pack = new PackState(ctx, eqSum, List.of(
                ic.parse("5 Rations of Food   4.0 lb"),
                ic.parse("3 Wooden Torches (4500 turns)   6.6 lb"),
                ic.parse("4 Potions of Cure Critical Wounds   1.6 lb")),
                0, 0, 0, 0, 0L, 0);

        List<InvenItem> cands = List.of(
                InvenItem.EMPTY,
                ic.parse("a Potion of Healing   0.4 lb"),
                ic.parse("a Potion of Poison   0.4 lb"),
                ic.parse("a Scroll of Phase Door   0.5 lb"));

        try (InvenEvaluator eval = InvenEvaluator.load(tmp, Device.cpu())) {
            assertEquals(Device.cpu(), eval.device());
            float[] addScores = eval.scoreMarginalAdd(pack, cands);
            assertEquals(cands.size(), addScores.length);
            assertEquals(0.0f, addScores[0], 0.0f, "InvenItem.EMPTY must score identically 0.0f");
            for (float v : addScores) assertTrue(Float.isFinite(v));

            // Verify batched scorePackKeep matches individual scoreMarginalAdd on stripped states!
            float[] keepScores = eval.scorePackKeep(pack);
            assertEquals(pack.packItems.size(), keepScores.length);
            for (int i = 0; i < pack.packItems.size(); i++) {
                float[] single = eval.scoreMarginalAdd(pack.withoutOneUnit(i), List.of(pack.packItems.get(i)));
                assertTrue(Float.isFinite(keepScores[i]));
                assertEquals(single[0], keepScores[i], 1e-4f, "batched scorePackKeep must match single stripped scoreMarginalAdd");
            }
        }
    }
}
