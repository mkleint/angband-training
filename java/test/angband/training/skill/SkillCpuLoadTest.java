package angband.training.skill;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.CombatCalc;
import angband.training.nav.NavSkill;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;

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
        }
    }
}
