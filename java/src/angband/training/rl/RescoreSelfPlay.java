package angband.training.rl;

import angband.training.AngbandEnv.Telemetry;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BatchLoader;
import angband.training.bc.StatusParser;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Re-scores existing Phase 4B self-play trace files ({@code *.btr} / {@code *.btr.zst}) in place,
 * regenerating their aligned {@code .rlw} sidecars using the current {@link TrajectoryScorer} logic
 * without needing to re-run Angband rollouts.
 *
 * <p>Reconstructs equipment resists/flags, racial/class intrinsics, speed, light, level feelings,
 * and unique kill messages directly from each recorded {@link Snapshot}.
 */
public final class RescoreSelfPlay {

    private static final int IDX_FA = GearProps.flagIndex("FREE_ACT");
    private static final int IDX_SINV = GearProps.flagIndex("SEE_INVIS");
    private static final int IDX_PCONF = GearProps.flagIndex("PROT_CONF");
    private static final int IDX_PBLIND = GearProps.flagIndex("PROT_BLIND");
    private static final int IDX_PFEAR = GearProps.flagIndex("PROT_FEAR");
    private static final int IDX_PSTUN = GearProps.flagIndex("PROT_STUN");
    private static final int IDX_HLIFE = GearProps.flagIndex("HOLD_LIFE");
    private static final int IDX_ESP = GearProps.flagIndex("TELEPATHY");
    private static final int IDX_SDIG = GearProps.flagIndex("SLOW_DIGEST");
    private static final int IDX_REGEN = GearProps.flagIndex("REGEN");
    private static final int IDX_NOFUEL = GearProps.flagIndex("NO_FUEL");
    private static final int IDX_SSTR = GearProps.flagIndex("SUST_STR");
    private static final int IDX_SINT = GearProps.flagIndex("SUST_INT");
    private static final int IDX_SWIS = GearProps.flagIndex("SUST_WIS");
    private static final int IDX_SDEX = GearProps.flagIndex("SUST_DEX");
    private static final int IDX_SCON = GearProps.flagIndex("SUST_CON");
    private static final int IDX_FEATH = GearProps.flagIndex("FEATHER");
    private static final int IDX_TRAP = GearProps.flagIndex("TRAP_IMMUNE");
    private static final int IDX_LIGHT2 = GearProps.flagIndex("LIGHT_2");
    private static final int IDX_LIGHT3 = GearProps.flagIndex("LIGHT_3");

    private static final Pattern SPEED_FAST = Pattern.compile("Fast \\(\\+(\\d+)\\)");
    private static final Pattern SPEED_SLOW = Pattern.compile("Slow \\(-(\\d+)\\)");
    private static final Pattern UNIQUE_KILL = Pattern.compile("(?:You have slain|You destroy) ([A-Z][A-Za-z'\\- ,]+)\\.");

    private RescoreSelfPlay() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            System.err.println("usage: RescoreSelfPlay <selfplay-dir-or-trace> [...]");
            System.exit(2);
        }
        List<Path> roots = new ArrayList<>();
        for (String a : args) roots.add(Path.of(a));
        List<Path> traces = BatchLoader.findTraces(roots);
        if (traces.isEmpty()) {
            System.err.println("no trace files found under " + roots);
            System.exit(2);
        }

        long totalGames = 0, eliteGames = 0, totalSteps = 0, activeSteps = 0, fatalMasked = 0, smartRetreats = 0;
        long posReturnSteps = 0;
        double weightSum = 0, activeWeightSum = 0, retSum = 0, scoreSum = 0, cdepthSum = 0;
        float minRet = Float.POSITIVE_INFINITY, maxRet = Float.NEGATIVE_INFINITY;

        long t0 = System.nanoTime();
        for (Path trace : traces) {
            Path rlw = RlSidecar.forTrace(trace);
            Path tmp = rlw.resolveSibling(rlw.getFileName() + ".tmp");
            FileStats fs = rescoreFile(trace, tmp);
            Files.move(tmp, rlw, StandardCopyOption.REPLACE_EXISTING);

            totalGames += fs.games;
            eliteGames += fs.eliteGames;
            totalSteps += fs.steps;
            activeSteps += fs.activeSteps;
            fatalMasked += fs.fatalMasked;
            smartRetreats += fs.smartRetreats;
            posReturnSteps += fs.posReturns;
            weightSum += fs.weightSum;
            activeWeightSum += fs.activeWeightSum;
            retSum += fs.retSum;
            scoreSum += fs.scoreSum;
            cdepthSum += fs.cdepthSum;
            if (fs.minRet < minRet) minRet = fs.minRet;
            if (fs.maxRet > maxRet) maxRet = fs.maxRet;
        }

        double secs = (System.nanoTime() - t0) / 1e9;
        System.out.printf("Rescored %d files in %.1fs:%n", traces.size(), secs);
        System.out.printf("  games        : %,d total, %,d elite (%.1f%%), mean score %.2f, mean cdepth %.2f, retreats %,d%n",
                totalGames, eliteGames, 100.0 * eliteGames / Math.max(1, totalGames),
                scoreSum / Math.max(1, totalGames), cdepthSum / Math.max(1, totalGames), smartRetreats);
        System.out.printf("  steps        : %,d total, %,d ReST active (%.1f%%), %,d fatal masked (%.1f%%)%n",
                totalSteps, activeSteps, 100.0 * activeSteps / Math.max(1, totalSteps),
                fatalMasked, 100.0 * fatalMasked / Math.max(1, totalSteps));
        System.out.printf("  restWeight   : mean_all %.3f, mean_active %.3f%n",
                weightSum / Math.max(1, totalSteps), activeWeightSum / Math.max(1, activeSteps));
        System.out.printf("  mcReturn     : mean %.3f, positive %.1f%%, range [%.2f, %.2f]%n",
                retSum / Math.max(1, totalSteps), 100.0 * posReturnSteps / Math.max(1, totalSteps),
                minRet, maxRet);
    }

    private static final class FileStats {
        long games, eliteGames, steps, activeSteps, fatalMasked, smartRetreats, posReturns;
        double weightSum, activeWeightSum, retSum, scoreSum, cdepthSum;
        float minRet = Float.POSITIVE_INFINITY, maxRet = Float.NEGATIVE_INFINITY;
    }

    private static FileStats rescoreFile(Path trace, Path outRlw) throws IOException {
        FileStats fs = new FileStats();
        GearCatalog gc = GearCatalog.get();
        List<TrajectoryScorer.StepMeta> lifeSteps = new ArrayList<>();
        long curLife = -1;
        int prevTurn = Integer.MIN_VALUE;
        int prevDepth = -1;
        int frozenStreak = 0;
        int lfDangerCarry = -1, lfStuffCarry = -1;
        int uniquesKilled = 0, uniqueDepthSum = 0, maxUniqueDepth = 0;
        boolean lastDead = false;
        int lastMaxFrozen = 0;
        float[] lfBuf = new float[3];

        try (TraceReader reader = new TraceReader(trace);
             RlSidecar.Writer writer = new RlSidecar.Writer(outRlw)) {
            TraceReader.Record r;
            while ((r = reader.next()) != null) {
                if (curLife >= 0 && r.life() != curLife) {
                    flushLife(lifeSteps, lastDead, lastMaxFrozen, writer, fs);
                    lifeSteps.clear();
                    prevTurn = Integer.MIN_VALUE;
                    prevDepth = -1;
                    frozenStreak = 0;
                    lfDangerCarry = -1;
                    lfStuffCarry = -1;
                    uniquesKilled = 0;
                    uniqueDepthSum = 0;
                    maxUniqueDepth = 0;
                    lastDead = false;
                    lastMaxFrozen = 0;
                }
                curLife = r.life();
                Snapshot s = r.snapshot();
                int turn = s.stat(Snapshot.TURN);
                int depth = s.stat(Snapshot.DEPTH);
                boolean frozen = (prevTurn != Integer.MIN_VALUE && turn == prevTurn);
                frozenStreak = frozen ? (frozenStreak + 1) : 0;
                if (frozenStreak > lastMaxFrozen) lastMaxFrozen = frozenStreak;
                prevTurn = turn;

                if (depth != prevDepth || depth <= 0) {
                    lfDangerCarry = -1;
                    lfStuffCarry = -1;
                    prevDepth = depth;
                }
                if (depth > 0 && StatusParser.parseLevelFeeling(s.row(Snapshot.ROWS - 1), lfBuf, 0) && lfBuf[0] > 0f) {
                    lfDangerCarry = Math.round(lfBuf[1] * 9f);
                    lfStuffCarry = Math.round(lfBuf[2] * 9f);
                }

                // Approximate unique kill detection from Row 0 message
                String r0 = s.row(0);
                if (r0.contains("slain") || r0.contains("destroy")) {
                    Matcher m = UNIQUE_KILL.matcher(r0);
                    if (m.find()) {
                        uniquesKilled++;
                        int ud = Math.max(1, depth);
                        uniqueDepthSum += ud;
                        if (ud > maxUniqueDepth) maxUniqueDepth = ud;
                    }
                }

                Telemetry tel = reconstructTelemetry(s, gc, uniquesKilled, maxUniqueDepth, uniqueDepthSum,
                        lfDangerCarry, lfStuffCarry);
                boolean actionValid = r.keys().length > 0 && !frozen;
                lifeSteps.add(TrajectoryScorer.capture(r.seq(), s, tel, actionValid, frozen, frozenStreak));
                lastDead = s.isDead() || s.stat(Snapshot.CHP) <= 0;
            }
            if (!lifeSteps.isEmpty()) {
                // Assume final life in file ended on death unless last snapshot was clearly healthy/target
                flushLife(lifeSteps, lastDead, lastMaxFrozen, writer, fs);
            }
        }
        return fs;
    }

    private static void flushLife(List<TrajectoryScorer.StepMeta> steps, boolean lastDead, int maxFrozen,
            RlSidecar.Writer writer, FileStats fs) throws IOException {
        if (steps.isEmpty()) return;
        String outcome;
        if (maxFrozen >= 250) {
            outcome = "stuck";
        } else if (lastDead || steps.get(steps.size() - 1).depth() > 0) {
            // Almost all self-play games end in death (255/279 in iter-01); only target-cutoff games end alive.
            // If last step had CHP <= 50% MHP or depth > 0 and short final visit, treat as died unless near cap.
            TrajectoryScorer.StepMeta last = steps.get(steps.size() - 1);
            boolean lowHp = last.mhp() > 0 && last.chp() * 2 <= last.mhp();
            outcome = (lastDead || lowHp || steps.size() < 49_000) ? "died" : "limit";
        } else {
            outcome = "died";
        }
        TrajectoryScorer.ScoredTrajectory sc = TrajectoryScorer.score(steps, outcome);
        float[] rw = sc.restWeights();
        float[] ret = sc.mcReturns();
        for (int i = 0; i < steps.size(); i++) {
            writer.write(steps.get(i).seq(), rw[i], ret[i]);
            fs.steps++;
            fs.weightSum += rw[i];
            if (rw[i] > 0f) {
                fs.activeSteps++;
                fs.activeWeightSum += rw[i];
            }
            fs.retSum += ret[i];
            if (ret[i] > 0f) fs.posReturns++;
            if (ret[i] < fs.minRet) fs.minRet = ret[i];
            if (ret[i] > fs.maxRet) fs.maxRet = ret[i];
        }
        fs.games++;
        if (sc.elite()) fs.eliteGames++;
        fs.fatalMasked += sc.fatalStepsMasked();
        fs.smartRetreats += sc.smartRetreats();
        fs.scoreSum += sc.totalScore();
        fs.cdepthSum += sc.consolidatedDepth();
    }

    private static Telemetry reconstructTelemetry(Snapshot s, GearCatalog gc,
            int uniquesKilled, int maxUniqueDepth, int uniqueDepthSum, int lfDanger, int lfStuff) {
        int race = s.stat(Snapshot.RACE);
        int cls = s.stat(Snapshot.CLASS);
        int clvl = s.stat(Snapshot.LEV);
        long resMask = CombatCalc.intrinsicResMask(race, cls);
        long flagMask = CombatCalc.intrinsicFlagMask(race, cls, clvl);

        GearItem[] eq = gc.parseEquipment(s);
        int curLight = 0;
        for (int i = 0; i < eq.length; i++) {
            GearItem g = eq[i];
            if (g == null || !g.present) continue;
            for (int e = 0; e < Telemetry.NUM_ELEMS && e < g.resists.length; e++) {
                if (g.resists[e] > 0) resMask |= (1L << e);
            }
            flagMask |= g.flags;
            if (i == GearProps.EQ_LIGHT) {
                curLight = Math.max(curLight, 1);
                if (hasGearFlag(g.flags, IDX_LIGHT2)) curLight = Math.max(curLight, 2);
                if (hasGearFlag(g.flags, IDX_LIGHT3)) curLight = Math.max(curLight, 3);
            }
        }

        short[] res = new short[Telemetry.NUM_ELEMS];
        for (int e = 0; e < Telemetry.NUM_ELEMS; e++) {
            if ((resMask & (1L << e)) != 0) res[e] = 1;
        }

        int pf = 0;
        if (hasGearFlag(flagMask, IDX_FA))     pf |= Telemetry.FLAG_FREE_ACT;
        if (hasGearFlag(flagMask, IDX_SINV))   pf |= Telemetry.FLAG_SEE_INVIS;
        if (hasGearFlag(flagMask, IDX_PCONF))  pf |= Telemetry.FLAG_PROT_CONF;
        if (hasGearFlag(flagMask, IDX_PBLIND)) pf |= Telemetry.FLAG_PROT_BLIND;
        if (hasGearFlag(flagMask, IDX_PFEAR))  pf |= Telemetry.FLAG_PROT_FEAR;
        if (hasGearFlag(flagMask, IDX_PSTUN))  pf |= Telemetry.FLAG_PROT_STUN;
        if (hasGearFlag(flagMask, IDX_HLIFE))  pf |= Telemetry.FLAG_HOLD_LIFE;
        if (hasGearFlag(flagMask, IDX_ESP))    pf |= Telemetry.FLAG_TELEPATHY;
        if (hasGearFlag(flagMask, IDX_SDIG))   pf |= Telemetry.FLAG_SLOW_DIGEST;
        if (hasGearFlag(flagMask, IDX_REGEN))  pf |= Telemetry.FLAG_REGEN;
        if (hasGearFlag(flagMask, IDX_NOFUEL)) pf |= Telemetry.FLAG_NO_FUEL;
        if (hasGearFlag(flagMask, IDX_SSTR))   pf |= Telemetry.FLAG_SUST_STR;
        if (hasGearFlag(flagMask, IDX_SINT))   pf |= Telemetry.FLAG_SUST_INT;
        if (hasGearFlag(flagMask, IDX_SWIS))   pf |= Telemetry.FLAG_SUST_WIS;
        if (hasGearFlag(flagMask, IDX_SDEX))   pf |= Telemetry.FLAG_SUST_DEX;
        if (hasGearFlag(flagMask, IDX_SCON))   pf |= Telemetry.FLAG_SUST_CON;
        if (hasGearFlag(flagMask, IDX_FEATH))  pf |= Telemetry.FLAG_FEATHER;
        if (hasGearFlag(flagMask, IDX_TRAP))   pf |= Telemetry.FLAG_TRAP_IMMUNE;

        int speed = parseSpeed(s);
        return new Telemetry(uniquesKilled, maxUniqueDepth, uniqueDepthSum, res, pf,
                speed, 100, 0, curLight, 0, lfDanger, lfStuff);
    }

    private static boolean hasGearFlag(long mask, int bit) {
        return bit >= 0 && (mask & (1L << bit)) != 0;
    }

    private static int parseSpeed(Snapshot s) {
        String bar = s.row(Snapshot.ROWS - 1);
        Matcher mf = SPEED_FAST.matcher(bar);
        if (mf.find()) return Integer.parseInt(mf.group(1));
        Matcher ms = SPEED_SLOW.matcher(bar);
        if (ms.find()) return -Integer.parseInt(ms.group(1));
        return 0;
    }
}
