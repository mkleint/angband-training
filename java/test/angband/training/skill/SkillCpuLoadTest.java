package angband.training.skill;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.nav.NavSkill;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SkillCpuLoadTest {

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
    void skillPolicySavesOnMpsAndLoadsOnCpuWithExactIllegalMasking(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model m = Model.newInstance("skill", saveDev)) {
            SkillPolicy policy = new SkillPolicy();
            m.setBlock(policy);
            policy.initialize(m.getNDManager(), DataType.FLOAT32,
                    new Shape(1, SkillFeatureEncoder.FEAT_DIM),
                    new Shape(1),
                    new Shape(1),
                    new Shape(1, NavSkill.NUM_SKILLS));
            m.setProperty("Epoch", "1");
            m.save(tmp, "skill");
        }

        float[] feats = new float[SkillFeatureEncoder.FEAT_DIM];
        feats[0] = 0.04f; // depth=2
        feats[2] = 0.10f; // clvl=5
        feats[10] = 0.85f; // hpRatio

        boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
        mask[NavSkill.EXPLORE.ordinal()] = true;
        mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        mask[NavSkill.GOTO_UP_STAIRS.ordinal()] = true;

        try (SkillEvaluator eval = SkillEvaluator.load(tmp, Device.cpu())) {
            assertEquals(Device.cpu(), eval.device());
            float[] logits = eval.predictLogits(feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            assertEquals(NavSkill.NUM_SKILLS, logits.length);
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                assertTrue(Float.isFinite(logits[i]), "logit " + i + " must be finite");
                if (!mask[i]) {
                    assertEquals(SkillPolicy.MASK_NEG, logits[i], 1e-2f,
                            "illegal skill " + NavSkill.values()[i] + " must be masked to -1e4f");
                } else {
                    assertTrue(logits[i] > SkillPolicy.MASK_NEG + 100f,
                            "legal skill " + NavSkill.values()[i] + " must not be masked");
                }
            }

            float[] probs = eval.predictProbs(feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            float sum = 0f;
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                assertTrue(Float.isFinite(probs[i]) && probs[i] >= 0f);
                if (!mask[i]) {
                    assertEquals(0f, probs[i], 0f, "illegal skill must have 0 probability");
                }
                sum += probs[i];
            }
            assertEquals(1.0f, sum, 1e-4f, "legal skill probabilities must sum to 1");
            assertEquals(SkillFeatureEncoder.FEAT_DIM, eval.policy().featDim());
        }
    }

    @Test
    void legacy98DimCheckpointLoadsOnCpuAndSlicesV2FeatureVectors(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model m = Model.newInstance("skill", saveDev)) {
            SkillPolicy v1 = new SkillPolicy(SkillFeatureEncoder.FEAT_DIM_V1);
            m.setBlock(v1);
            v1.initialize(m.getNDManager(), DataType.FLOAT32,
                    new Shape(1, SkillFeatureEncoder.FEAT_DIM_V1),
                    new Shape(1),
                    new Shape(1),
                    new Shape(1, NavSkill.NUM_SKILLS));
            m.setProperty("Epoch", "1");
            m.save(tmp, "skill");
        }

        float[] v2Feats = new float[SkillFeatureEncoder.FEAT_DIM];
        v2Feats[0] = 0.04f;
        v2Feats[2] = 0.10f;
        v2Feats[10] = 0.70f;
        v2Feats[SkillFeatureEncoder.OFF_PHASE31] = 0.30f; // extra v2 feature beyond 98
        float[] v1Feats = Arrays.copyOf(v2Feats, SkillFeatureEncoder.FEAT_DIM_V1);

        boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
        mask[NavSkill.EXPLORE.ordinal()] = true;
        mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        mask[NavSkill.SAFE_REST.ordinal()] = true;

        try (SkillEvaluator eval = SkillEvaluator.load(tmp, Device.cpu())) {
            assertEquals(SkillFeatureEncoder.FEAT_DIM_V1, eval.policy().featDim(),
                    "Legacy v1 checkpoint must infer featDim=98");
            float[] logitsFromV1 = eval.predictLogits(v1Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            float[] logitsFromV2 = eval.predictLogits(v2Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                assertEquals(logitsFromV1[i], logitsFromV2[i], 1e-5f,
                        "Slicing v2 vector to 98 dims must match v1 input bit-for-bit");
            }
        }
    }

    @Test
    void legacy118DimCheckpointLoadsOnCpuAndSlicesV3FeatureVectors(@TempDir Path tmp) throws Exception {
        Device saveDev = preferredSaveDevice();
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(saveDev);
             Model m = Model.newInstance("skill", saveDev)) {
            SkillPolicy v2 = new SkillPolicy(SkillFeatureEncoder.FEAT_DIM_V2);
            m.setBlock(v2);
            v2.initialize(m.getNDManager(), DataType.FLOAT32,
                    new Shape(1, SkillFeatureEncoder.FEAT_DIM_V2),
                    new Shape(1),
                    new Shape(1),
                    new Shape(1, NavSkill.NUM_SKILLS));
            m.setProperty("Epoch", "1");
            m.save(tmp, "skill");
        }

        float[] v3Feats = new float[SkillFeatureEncoder.FEAT_DIM];
        v3Feats[0] = 0.04f;
        v3Feats[2] = 0.10f;
        v3Feats[10] = 0.70f;
        v3Feats[SkillFeatureEncoder.OFF_PHASE31] = 0.30f; // v2 feature within 118
        v3Feats[SkillFeatureEncoder.OFF_BREEDER] = 0.90f; // breeder count feature, beyond 118
        v3Feats[SkillFeatureEncoder.OFF_BREEDER + 1] = 1.0f; // breeder outbreak flag, beyond 118
        float[] v2Feats = Arrays.copyOf(v3Feats, SkillFeatureEncoder.FEAT_DIM_V2);

        boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
        mask[NavSkill.EXPLORE.ordinal()] = true;
        mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
        mask[NavSkill.SAFE_REST.ordinal()] = true;

        try (SkillEvaluator eval = SkillEvaluator.load(tmp, Device.cpu())) {
            assertEquals(SkillFeatureEncoder.FEAT_DIM_V2, eval.policy().featDim(),
                    "Legacy v2 checkpoint must infer featDim=118");
            float[] logitsFromV2 = eval.predictLogits(v2Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            float[] logitsFromV3 = eval.predictLogits(v3Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
            for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                assertEquals(logitsFromV2[i], logitsFromV3[i], 1e-5f,
                        "Slicing v3 vector to 118 dims must match v2 input bit-for-bit");
            }
        }
    }

    @Test
    void existingV1CheckpointAndGearKitSurplusLoadCleanlyOnCpu() throws Exception {
        Path v1Run = Path.of("runs/skill-20261229-201308");
        if (Files.isDirectory(v1Run)) {
            float[] v2Feats = new float[SkillFeatureEncoder.FEAT_DIM];
            v2Feats[0] = 0.02f;
            v2Feats[2] = 0.10f;
            boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
            mask[NavSkill.EXPLORE.ordinal()] = true;
            mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
            try (SkillEvaluator eval = SkillEvaluator.load(v1Run, Device.cpu())) {
                assertEquals(SkillFeatureEncoder.FEAT_DIM_V1, eval.policy().featDim());
                float[] probs = eval.predictProbs(v2Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
                assertEquals(1.0f, probs[NavSkill.EXPLORE.ordinal()] + probs[NavSkill.GOTO_DOWN_STAIRS.ordinal()], 1e-4f);
            }
        }

        Path v2Run = Path.of("runs/skill-v2-rw3.5");
        if (Files.isDirectory(v2Run)) {
            float[] v3Feats = new float[SkillFeatureEncoder.FEAT_DIM];
            v3Feats[0] = 0.02f;
            v3Feats[2] = 0.10f;
            v3Feats[SkillFeatureEncoder.OFF_BREEDER] = 0.90f;
            v3Feats[SkillFeatureEncoder.OFF_BREEDER + 1] = 1.0f;
            boolean[] mask = new boolean[NavSkill.NUM_SKILLS];
            mask[NavSkill.EXPLORE.ordinal()] = true;
            mask[NavSkill.GOTO_DOWN_STAIRS.ordinal()] = true;
            try (SkillEvaluator eval = SkillEvaluator.load(v2Run, Device.cpu())) {
                assertEquals(SkillFeatureEncoder.FEAT_DIM_V2, eval.policy().featDim(),
                        "runs/skill-v2-rw3.5 must infer featDim=118");
                float[] probs = eval.predictProbs(v3Feats, CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, mask);
                float sum = 0f;
                for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
                    assertTrue(Float.isFinite(probs[i]) && probs[i] >= 0f);
                    if (!mask[i]) {
                        assertEquals(0f, probs[i], 0f, "illegal skill must have 0 probability");
                    }
                    sum += probs[i];
                }
                assertEquals(1.0f, sum, 1e-4f,
                        "120-dim vector sliced to 118 must produce probabilities summing to 1");
            }
        }

        Path gearRun = Path.of("runs/gear-20261228-081029");
        if (Files.isDirectory(gearRun)) {
            try (GearEvaluator gear = GearEvaluator.load(gearRun, Device.cpu())) {
                GearCatalog gc = GearCatalog.get();
                GearCatalog.CharContext cc = new GearCatalog.CharContext(
                        CombatCalc.RACE_HUMAN, CombatCalc.CLASS_WARRIOR, 6, 2, 2, 75, 0, 100,
                        false, 17f, 10f, 10f, 15f, 16f, true, 30f, 0);
                GearCatalog.GearItem[] emptyEq = new GearCatalog.GearItem[GearProps.NUM_EQUIP];
                for (int s = 0; s < GearProps.NUM_EQUIP; s++) {
                    emptyEq[s] = GearCatalog.GearItem.empty(GearProps.EQUIP_TO_SLOT[s]);
                }
                assertEquals(0f, gear.evaluateKitSurplus(cc, emptyEq), 1e-6f);

                GearCatalog.GearItem[] wornEq = emptyEq.clone();
                wornEq[GearProps.EQ_WEAPON] = gc.parse("a Long Sword (2d5) (+3,+4)");
                wornEq[GearProps.EQ_BODY] = gc.parse("Soft Leather Armour [8,+2]");
                float surplus = gear.evaluateKitSurplus(cc, wornEq);
                assertTrue(Float.isFinite(surplus) && surplus > 0f,
                        "Worn sword+armour must have positive kit surplus over EMPTY, got " + surplus);
            }
        }
    }
}
