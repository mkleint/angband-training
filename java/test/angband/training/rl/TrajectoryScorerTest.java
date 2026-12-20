package angband.training.rl;

import angband.training.AngbandEnv.Telemetry;
import angband.training.gear.CombatCalc;
import angband.training.rl.TrajectoryScorer.ScoredTrajectory;
import angband.training.rl.TrajectoryScorer.StepMeta;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrajectoryScorerTest {

    private static Telemetry tel(int uniques, int uDepthSum, int flags, int speed, int light, int lfDanger, int... resistElems) {
        short[] res = new short[Telemetry.NUM_ELEMS];
        for (int e : resistElems) res[e] = 1;
        return new Telemetry(uniques, uniques > 0 ? uDepthSum : 0, uDepthSum, res, flags,
                speed, 200, 30, light, 5, lfDanger, lfDanger >= 0 ? 3 : -1);
    }

    private static StepMeta step(long seq, int turn, int depth, int clvl, int exp, int mhp, int food,
            int cls, int recalls, int escapes, int ccw, boolean valid, boolean frozen, Telemetry t) {
        return new StepMeta(seq, turn, depth, depth, clvl, clvl, exp, exp, mhp, mhp, food, cls,
                0, recalls, escapes, ccw, ccw + 2, 2, valid, frozen, frozen ? 3 : 0, t);
    }

    @Test
    void readinessIncreasesWithSurvivalGearAndLocksAtDepth() {
        Telemetry bare = tel(0, 0, 0, 0, 1, 2);
        Telemetry geared = tel(0, 0,
                Telemetry.FLAG_FREE_ACT | Telemetry.FLAG_SEE_INVIS | Telemetry.FLAG_PROT_CONF | Telemetry.FLAG_PROT_BLIND,
                5, 2, 2,
                Telemetry.ELEM_FIRE, Telemetry.ELEM_ACID, Telemetry.ELEM_COLD, Telemetry.ELEM_ELEC, Telemetry.ELEM_POIS);

        StepMeta weakAtL20 = step(0, 100, 20, 15, 2000, 80, 5000, 0, 0, 0, 0, true, false, bare);
        StepMeta readyAtL20 = step(1, 100, 20, 25, 20000, 240, 5000, 0, 2, 4, 5, true, false, geared);

        float rWeak = TrajectoryScorer.readiness(weakAtL20, 20);
        float rReady = TrajectoryScorer.readiness(readyAtL20, 20);
        assertTrue(rWeak >= 0.2f && rWeak < 0.6f, "unprepared L20 readiness should be low: " + rWeak);
        assertTrue(rReady > 0.90f && rReady <= 1.0f, "prepared L20 readiness should be near 1.0: " + rReady);
    }

    @Test
    void hwmBuildMilestonesPayOnceAndNeverInvertReturnsOrPenalizeConsumables() {
        Telemetry withoutRing = tel(0, 0, 0, 0, 1, -1);
        Telemetry withRing = tel(0, 0, Telemetry.FLAG_FREE_ACT, 0, 1, -1, Telemetry.ELEM_FIRE);

        List<StepMeta> steps = new ArrayList<>();
        // Step 0: start naked; step 1: equip FA + rFire; steps 2..20: toggle ring on/off and drink potions/scrolls
        steps.add(step(0, 10, 0, 1, 0, 30, 5000, 0, 2, 5, 5, true, false, withoutRing));
        for (int i = 1; i <= 20; i++) {
            Telemetry t = (i % 2 == 1) ? withRing : withoutRing;
            int ccw = Math.max(0, 5 - i / 4);
            int esc = Math.max(0, 5 - i / 5);
            steps.add(step(i, (i + 1) * 10, 0, 1, 0, 30, 5000, 0, 2, esc, ccw, true, false, t));
        }

        ScoredTrajectory scored = TrajectoryScorer.score(steps, "limit");
        // First equip pays +0.8 (FA) + 0.4 (rFire) = +1.2; every subsequent toggle & consumable use pays 0.0 (never negative!)
        assertEquals(1.2f, scored.rewards()[1], 1e-4f);
        for (int i = 2; i < steps.size(); i++) {
            assertEquals(0.0f, scored.rewards()[i], 1e-6f, "toggling ring or drinking consumables must pay 0, not negative");
            assertTrue(scored.mcReturns()[i] >= 0.0f, "mcReturn must never go negative from having gear: " + scored.mcReturns()[i]);
        }
    }

    @Test
    void frozenPenaltyIsCappedPerVisitAndMcReturnsStayBounded() {
        Telemetry okTel = tel(0, 0, 0, 0, 1, 2);
        List<StepMeta> steps = new ArrayList<>();
        for (int i = 0; i < 300; i++) {
            steps.add(step(i, 100, 1, 1, 0, 30, 5000, 0, 0, 1, 0, false, true, okTel));
        }
        ScoredTrajectory scored = TrajectoryScorer.score(steps, "stuck");
        for (float r : scored.mcReturns()) {
            assertTrue(r >= TrajectoryScorer.MC_RETURN_MIN && r <= TrajectoryScorer.MC_RETURN_MAX,
                    "mcReturn out of bounds: " + r);
        }
        assertTrue(scored.mcReturns()[0] > -2.5f, "stuck return should be bounded ~ -2.0, not -60: " + scored.mcReturns()[0]);
    }

    @Test
    void classStratifiedEliteFilteringKeepsDeepRunsAndCastersWhileZeroingMediocreWarriors() {
        Telemetry okTel = tel(0, 0, 0, 0, 1, 2);
        Telemetry killerTel = tel(0, 0, 0, 0, 1, 9);

        // Mediocre Warrior: consolidated L1, dies on L2 -> NOT elite (restWeight = 0)
        List<StepMeta> medWarrior = List.of(
                step(0, 10, 1, 1, 0, 30, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, okTel),
                step(1, 80, 1, 2, 20, 35, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, okTel),
                step(2, 90, 2, 2, 20, 35, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, killerTel));
        ScoredTrajectory mw = TrajectoryScorer.score(medWarrior, "died");
        assertFalse(mw.elite(), "L1 Warrior should not be elite");
        assertEquals(0f, mw.restWeights()[0]);
        assertEquals(0f, mw.restWeights()[2]);
        // Critic still gets positive return on survived L1 and negative return on fatal L2
        assertTrue(mw.mcReturns()[0] > 0f, "survived L1 return should be positive: " + mw.mcReturns()[0]);
        assertTrue(mw.mcReturns()[2] < -1.5f, "fatal L2 return should be negative: " + mw.mcReturns()[2]);

        // Good Mage: consolidated L3, dies on L4 -> ELITE for Caster!
        List<StepMeta> goodMage = List.of(
                step(0, 10, 1, 1, 0, 20, 5000, CombatCalc.CLASS_MAGE, 0, 1, 0, true, false, okTel),
                step(1, 80, 1, 2, 30, 24, 5000, CombatCalc.CLASS_MAGE, 0, 1, 0, true, false, okTel),
                step(2, 90, 2, 2, 30, 24, 5000, CombatCalc.CLASS_MAGE, 0, 1, 0, true, false, okTel),
                step(3, 160, 2, 3, 90, 28, 5000, CombatCalc.CLASS_MAGE, 0, 2, 0, true, false, okTel),
                step(4, 170, 3, 3, 90, 28, 5000, CombatCalc.CLASS_MAGE, 0, 2, 0, true, false, okTel),
                step(5, 240, 3, 4, 200, 32, 5000, CombatCalc.CLASS_MAGE, 0, 2, 0, true, false, okTel),
                step(6, 250, 4, 4, 200, 32, 5000, CombatCalc.CLASS_MAGE, 0, 2, 0, true, false, killerTel));
        ScoredTrajectory gm = TrajectoryScorer.score(goodMage, "died");
        assertTrue(gm.elite(), "consolidated L3 Mage should be elite");
        assertEquals(3, gm.consolidatedDepth());
        assertTrue(gm.restWeights()[0] >= 0.75f && gm.restWeights()[0] <= 2.0f);
        assertEquals(0f, gm.restWeights()[6], "fatal L4 visit must still be masked in ReST");
    }

    @Test
    void smartRetreatFromOmensOfDeathGetsPositiveWeightEvenOnNonEliteGame() {
        Telemetry normalTel = tel(0, 0, 0, 0, 1, 2);
        Telemetry omenTel = tel(0, 0, 0, 0, 1, 9);

        List<StepMeta> steps = List.of(
                step(0, 10, 1, 1, 0, 30, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, normalTel),
                step(1, 20, 2, 1, 0, 30, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, omenTel),
                step(2, 50, 2, 1, 0, 30, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, omenTel),
                step(3, 60, 1, 1, 0, 30, 5000, CombatCalc.CLASS_WARRIOR, 0, 1, 0, true, false, normalTel));

        ScoredTrajectory scored = TrajectoryScorer.score(steps, "limit");
        assertEquals(1, scored.smartRetreats());
        assertEquals(1.5f, scored.restWeights()[1], 1e-6f);
        assertEquals(1.5f, scored.restWeights()[2], 1e-6f);
    }

    @Test
    void uniqueKillsRewardScalesWithUniqueDepth() {
        Telemetry t0 = tel(0, 0, 0, 0, 1, 2);
        Telemetry t1 = tel(1, 8, 0, 0, 1, 2); // killed Wormtongue (L8)

        List<StepMeta> steps = List.of(
                step(0, 10, 1, 3, 50, 40, 5000, 0, 0, 1, 0, true, false, t0),
                step(1, 20, 1, 3, 50, 40, 5000, 0, 0, 1, 0, true, false, t1));

        ScoredTrajectory scored = TrajectoryScorer.score(steps, "limit");
        assertTrue(scored.rewards()[1] >= 1.45f, "unique kill reward should include depth bonus: " + scored.rewards()[1]);
    }
}
