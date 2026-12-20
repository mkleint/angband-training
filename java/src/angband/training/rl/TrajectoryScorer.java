package angband.training.rl;

import angband.training.AngbandEnv.Telemetry;
import angband.training.Snapshot;
import angband.training.bc.StatusParser;
import angband.training.gear.CombatCalc;
import angband.training.items.ItemCatalog;
import angband.training.spells.SpellPanel;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Phase 4B trajectory reward, readiness, monotonic HWM build milestones, and class-stratified
 * floor-visit segmentation scorer (see {@code docs/phase-4b-rl-guide.md} Sections 7–8).
 *
 * <p>Key invariants:
 * <ul>
 *   <li>All permanent build progress (locks, resists, speed) uses strictly monotonic per-life
 *       high-water marks (paid at most once per game) so there is zero loop farming and zero
 *       {@code -Phi(s_t)} return inversion in Monte-Carlo {@code R_t}.</li>
 *   <li>Consumables (Recall, escapes, healing) enter only the depth readiness multiplier
 *       {@code rho(s, d)} — using a potion or scroll never incurs a negative reward penalty.</li>
 *   <li>ReST weights use class-stratified elite filtering so only top-performing runs (plus
 *       {@code LF:7–9} smart retreats) receive positive policy weight, preventing self-imitation
 *       collapse on mediocre early deaths.</li>
 * </ul>
 */
public final class TrajectoryScorer {

    public static final float GAMMA = 0.999f;
    public static final int CONSOLIDATION_TURNS = 50;
    public static final int SMART_RETREAT_MAX_TURNS = 150;
    public static final int CLASS_NECROMANCER = CombatCalc.CLASS_NECROMANCER;

    public static final float MC_RETURN_MIN = -5.0f;
    public static final float MC_RETURN_MAX = 25.0f;
    private static final float FUTURE_PROGRESS_ANCHOR = 0.20f;
    private static final float MAX_VISIT_FROZEN_PENALTY = 0.50f;
    private static final float REST_WEIGHT_MAX = 2.0f;

    /** Lightweight per-step state captured during live self-play (~120 bytes). */
    public record StepMeta(
            long seq,
            int turn,
            int depth,
            int maxDepth,
            int clvl,
            int maxClvl,
            int exp,
            int maxExp,
            int chp,
            int mhp,
            int food,
            int cls,
            int spellsLearned,
            int recallCount,
            int escapeCount,
            int ccwOrBetterCount,
            int healAnyCount,
            int foodCount,
            boolean actionValid,
            boolean frozenStep,
            int frozenStreak,
            Telemetry telemetry) {}

    /** Scored output for a completed episode. */
    public record ScoredTrajectory(
            float[] rewards,
            float[] mcReturns,
            float[] restWeights,
            float totalScore,
            int consolidatedDepth,
            int smartRetreats,
            int fatalStepsMasked,
            int survivedDungeonVisits,
            boolean elite) {}

    private static final Pattern STACK_COUNT = Pattern.compile("^(\\d+)\\s+");

    private TrajectoryScorer() {
    }

    /** Captures lightweight RL metadata from a snapshot and its read-only C telemetry. */
    public static StepMeta capture(long seq, Snapshot s, Telemetry tel,
            boolean actionValid, boolean frozenStep, int frozenStreak) {
        Telemetry t = tel != null ? tel : Telemetry.EMPTY;
        int recalls = 0, escapes = 0, ccwBetter = 0, healAny = 0, foods = 0;

        ItemCatalog cat = ItemCatalog.get();
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String row = s.panelRow(Snapshot.INVEN, y);
            if (row.length() < 4 || row.charAt(1) != ')') continue;
            String desc = row.substring(3).strip();
            if (desc.isEmpty()) continue;
            int id = cat.parse(desc);
            if (id == ItemCatalog.NONE) continue;
            String key = cat.key(id);
            int qty = parseQty(desc);
            if (key.equals("scroll:Word of Recall") || key.equals("rod:Recall")) {
                recalls += qty;
            } else if (key.equals("scroll:Phase Door") || key.equals("scroll:Teleportation")
                    || key.equals("staff:Teleportation") || key.equals("scroll:Teleport Level")) {
                escapes += qty;
            } else if (key.equals("potion:Cure Critical Wounds") || key.equals("potion:Healing")
                    || key.equals("potion:*Healing*") || key.equals("potion:Life")
                    || key.equals("rod:Healing") || key.equals("staff:Healing")) {
                ccwBetter += qty;
                healAny += qty;
            } else if (key.equals("potion:Cure Light Wounds") || key.equals("potion:Cure Serious Wounds")
                    || key.equals("staff:Cure Light Wounds")) {
                healAny += qty;
            } else if (key.startsWith("food:") || key.equals("scroll:Remove Hunger")
                    || key.equals("potion:Slime Mold Juice")) {
                foods += qty;
            }
        }

        int spellsLearned = 0;
        for (SpellPanel.Spell sp : SpellPanel.parse(s)) {
            if (sp.learned()) {
                spellsLearned++;
                if (sp.bookCarried()) {
                    if (SpellPanel.sameName(sp.name(), "Word of Recall")) recalls = Math.max(recalls, 1);
                    if (SpellPanel.sameName(sp.name(), "Phase Door")
                            || SpellPanel.sameName(sp.name(), "Teleport Self")
                            || SpellPanel.sameName(sp.name(), "Portal")
                            || SpellPanel.sameName(sp.name(), "Shadow Shift")
                            || SpellPanel.sameName(sp.name(), "Teleport Level")) {
                        escapes = Math.max(escapes, 2);
                    }
                }
            }
        }

        // Fall back to Row 23 LF parsing if C telemetry did not report lfDanger.
        int lfDanger = t.lfDanger();
        int lfStuff = t.lfStuff();
        if (lfDanger < 0 && s.stat(Snapshot.DEPTH) > 0) {
            float[] lf = new float[3];
            if (StatusParser.parseLevelFeeling(s.row(Snapshot.ROWS - 1), lf, 0) && lf[0] > 0f) {
                lfDanger = Math.round(lf[1] * 9f);
                lfStuff = Math.round(lf[2] * 9f);
                t = new Telemetry(t.uniquesKilled(), t.maxUniqueDepth(), t.uniqueDepthSum(),
                        t.resLevel(), t.protFlags(), t.speed(), t.numBlows(), t.ac(), t.curLight(),
                        t.knownRunes(), lfDanger, lfStuff);
            }
        }

        return new StepMeta(
                seq,
                s.stat(Snapshot.TURN),
                s.stat(Snapshot.DEPTH),
                s.stat(Snapshot.MAX_DEPTH),
                s.stat(Snapshot.LEV),
                s.stat(Snapshot.MAX_LEV),
                s.stat(Snapshot.EXP),
                s.stat(Snapshot.MAX_EXP),
                s.stat(Snapshot.CHP),
                s.stat(Snapshot.MHP),
                s.stat(Snapshot.FOOD),
                s.stat(Snapshot.CLASS),
                spellsLearned,
                recalls,
                escapes,
                ccwBetter,
                healAny,
                foods,
                actionValid,
                frozenStep,
                frozenStreak,
                t);
    }

    private static int parseQty(String desc) {
        Matcher m = STACK_COUNT.matcher(desc);
        if (m.find()) {
            try {
                return Math.max(1, Integer.parseInt(m.group(1)));
            } catch (NumberFormatException ignored) {
                return 1;
            }
        }
        return 1;
    }

    /**
     * Smooth continuous readiness multiplier {@code rho(s, d) in [0.2, 1.0]} for dungeon depth
     * {@code d >= 1} (see {@code docs/phase-4b-rl-guide.md} Section 7.2).
     */
    public static float readiness(StepMeta m, int d) {
        if (d <= 0) return 1.0f;
        Telemetry t = m.telemetry();
        float num = 0f, den = 0f;

        // 1. HP buffer (smooth depth target: ~25 at L1 -> ~100 at L12 -> ~300 at L30 -> ~550 at L50)
        float targetHp = 18f + 5.5f * d + 0.10f * d * d;
        float hpScore = clamp(m.mhp() / targetHp, 0f, 1f);
        num += 2.0f * hpScore;
        den += 2.0f;

        // 2. Light & Food basics (non-necromancers need light; everyone needs non-starving food)
        boolean necro = m.cls() == CLASS_NECROMANCER;
        float lightScore = necro ? 1.0f : (t.curLight() >= (d >= 10 ? 2 : 1) || t.hasFlag(Telemetry.FLAG_NO_FUEL) ? 1.0f
                : (t.curLight() >= 1 ? 0.6f : 0.0f));
        float foodScore = (m.food() >= 2000 || m.foodCount() >= 1 || t.hasFlag(Telemetry.FLAG_SLOW_DIGEST))
                ? 1.0f : (m.food() >= 1000 ? 0.5f : 0.0f);
        num += 1.0f * lightScore + 0.8f * foodScore;
        den += 1.8f;

        // 3. Escape & healing supplies
        float escapeScore = clamp(m.escapeCount() / (d >= 10 ? 3f : 1f), 0f, 1f);
        float healScore = d >= 10
                ? clamp((m.ccwOrBetterCount() + 0.35f * Math.max(0, m.healAnyCount() - m.ccwOrBetterCount())) / 4f, 0f, 1f)
                : clamp(m.healAnyCount() / 2f, 0f, 1f);
        num += 1.0f * escapeScore + 0.8f * healScore;
        den += 1.8f;

        // 4. Recall ("two-way ticket") from L5+
        if (d >= 5) {
            float w = clamp((d - 4) / 6f, 0.25f, 1.5f);
            num += w * clamp(m.recallCount() / 1.5f, 0f, 1f);
            den += w;
        }

        // 5. Insta-death locks from L10+ (FA, SInv, rConf, rBlind)
        if (d >= 10) {
            float w = clamp((d - 9) / 10f, 0.3f, 2.2f);
            float lockScore = (t.hasFlag(Telemetry.FLAG_FREE_ACT) ? 0.35f : 0f)
                    + (t.hasFlag(Telemetry.FLAG_SEE_INVIS) ? 0.25f : 0f)
                    + (t.hasFlag(Telemetry.FLAG_PROT_CONF) ? 0.25f : 0f)
                    + (t.hasFlag(Telemetry.FLAG_PROT_BLIND) ? 0.15f : 0f);
            num += w * lockScore;
            den += w;
        }

        // 6. Basic 4 elemental resists from L18+
        if (d >= 18) {
            float w = clamp((d - 17) / 14f, 0.3f, 2.0f);
            int b4 = (t.hasResist(Telemetry.ELEM_FIRE) ? 1 : 0)
                    + (t.hasResist(Telemetry.ELEM_ACID) ? 1 : 0)
                    + (t.hasResist(Telemetry.ELEM_COLD) ? 1 : 0)
                    + (t.hasResist(Telemetry.ELEM_ELEC) ? 1 : 0);
            num += w * (b4 / 4f);
            den += w;
        }

        // 7. Speed & rPois from L30+
        if (d >= 30) {
            float wSpd = clamp((d - 29) / 15f, 0.4f, 2.0f);
            float targetSpd = 3f + 0.35f * (d - 30);
            num += wSpd * clamp(Math.max(0, t.speed()) / targetSpd, 0f, 1f);
            den += wSpd;

            if (d >= 34) {
                float wPois = clamp((d - 33) / 10f, 0.5f, 2.0f);
                num += wPois * (t.hasResist(Telemetry.ELEM_POIS) ? 1f : 0f);
                den += wPois;
            }
        }

        float ratio = den > 0f ? num / den : 1.0f;
        return 0.2f + 0.8f * clamp(ratio, 0f, 1f);
    }

    /** Class-stratified elite score threshold (top ~20-30% of runs per archetype). */
    public static float eliteScoreThreshold(int cls) {
        if (cls == CombatCalc.CLASS_WARRIOR) return 10.5f;
        if (cls >= CombatCalc.CLASS_MAGE && cls <= CombatCalc.CLASS_NECROMANCER) return 4.5f;
        return 6.5f; // Hybrids: Paladin, Rogue, Ranger, Blackguard
    }

    /** Class-stratified elite consolidated-depth threshold. */
    public static int eliteDepthThreshold(int cls) {
        if (cls == CombatCalc.CLASS_WARRIOR) return 7;
        if (cls >= CombatCalc.CLASS_MAGE && cls <= CombatCalc.CLASS_NECROMANCER) return 3;
        return 4;
    }

    public static boolean isElite(int cls, int consolidatedDepth, float totalProgressScore) {
        return consolidatedDepth >= eliteDepthThreshold(cls) || totalProgressScore >= eliteScoreThreshold(cls);
    }

    private static int resistMask(Telemetry t) {
        int m = 0;
        for (int e = 0; e < Telemetry.NUM_ELEMS; e++) {
            if (t.hasResist(e)) m |= (1 << e);
        }
        return m;
    }

    private static final class FloorVisit {
        final int depth;
        final int startIdx;
        int endIdx; // inclusive
        int maxLfDanger = -1;
        int firstHighDangerTurn = -1;
        float entryReadiness;
        boolean fatal;
        boolean stuckTerminal;
        boolean smartRetreat;
        float positiveProgress;
        float frozenPenaltyAccum;

        FloorVisit(int depth, int startIdx, float entryReadiness) {
            this.depth = depth;
            this.startIdx = startIdx;
            this.endIdx = startIdx;
            this.entryReadiness = entryReadiness;
        }
    }

    /** Scores a full completed episode into per-step rewards, returns-to-go, and elite ReST weights. */
    public static ScoredTrajectory score(List<StepMeta> steps, String outcome) {
        int n = steps.size();
        if (n == 0) {
            return new ScoredTrajectory(new float[0], new float[0], new float[0], 0f, 0, 0, 0, 0, false);
        }

        float[] rewards = new float[n];
        float[] stepProgress = new float[n];

        // 1. Segment into contiguous floor visits
        List<FloorVisit> visits = new ArrayList<>();
        int[] visitOfStep = new int[n];
        FloorVisit cur = null;
        for (int t = 0; t < n; t++) {
            StepMeta m = steps.get(t);
            if (cur == null || m.depth() != cur.depth) {
                cur = new FloorVisit(m.depth(), t, readiness(m, m.depth()));
                visits.add(cur);
            }
            cur.endIdx = t;
            visitOfStep[t] = visits.size() - 1;
            int lfd = m.telemetry().lfDanger();
            if (lfd > cur.maxLfDanger) cur.maxLfDanger = lfd;
            boolean highDanger = lfd >= 7 || (lfd >= 5 && cur.entryReadiness < 0.50f);
            if (highDanger && cur.firstHighDangerTurn < 0) {
                cur.firstHighDangerTurn = m.turn();
            }
        }

        boolean died = "died".equals(outcome);
        boolean stuck = "stuck".equals(outcome);
        FloorVisit lastVisit = visits.get(visits.size() - 1);
        if (died && lastVisit.depth > 0) {
            lastVisit.fatal = true;
        } else if (stuck) {
            lastVisit.stuckTerminal = true;
        }

        // Detect Smart Retreat visits: entered high-danger floor and left alive to shallower depth quickly.
        int smartRetreats = 0;
        for (int v = 0; v + 1 < visits.size(); v++) {
            FloorVisit fv = visits.get(v);
            FloorVisit next = visits.get(v + 1);
            if (fv.depth > 0 && !fv.fatal && next.depth < fv.depth && fv.firstHighDangerTurn >= 0) {
                int exitTurn = steps.get(fv.endIdx).turn();
                if (exitTurn - fv.firstHighDangerTurn <= SMART_RETREAT_MAX_TURNS) {
                    fv.smartRetreat = true;
                    smartRetreats++;
                }
            }
        }

        // 2. Forward pass: strictly monotonic HWM milestones + consolidated depth + bounded penalties
        StepMeta s0 = steps.get(0);
        int arrivedMaxDepth = Math.max(0, s0.depth());
        int consolidatedMaxDepth = Math.max(0, s0.depth());
        int pendingArrivalTurn = s0.turn();
        int pendingArrivalExp = s0.maxExp();
        float[] arrivedReadiness = new float[128];

        Telemetry t0 = s0.telemetry();
        int hwmUniques = t0.uniquesKilled();
        int hwmUniqueDepthSum = t0.uniqueDepthSum();
        int hwmClvl = Math.max(1, s0.maxClvl());
        int hwmExp = Math.max(0, s0.maxExp());
        int hwmSpells = s0.spellsLearned();
        int hwmRunes = t0.knownRunes();

        // Seed build HWMs from step 0 so racial/starting intrinsics aren't paid as step-0 spikes.
        int hwmFlags = t0.protFlags();
        int hwmResMask = resistMask(t0);
        boolean hwmBasic4 = t0.hasBasic4();
        int hwmSpeed = Math.max(0, t0.speed());

        float totalProgressScore = 0f;

        for (int t = 0; t < n; t++) {
            StepMeta m = steps.get(t);
            FloorVisit fv = visits.get(visitOfStep[t]);
            float stepHwm = 0f;

            // Consolidated depth: 25% on first arrival, 75% on consolidation
            int d = m.depth();
            if (d > arrivedMaxDepth) {
                for (int nd = arrivedMaxDepth + 1; nd <= d; nd++) {
                    float rho = readiness(m, nd);
                    if (nd < arrivedReadiness.length) arrivedReadiness[nd] = rho;
                    stepHwm += 0.25f * (0.8f + 0.04f * nd) * rho;
                }
                arrivedMaxDepth = d;
                pendingArrivalTurn = m.turn();
                pendingArrivalExp = m.maxExp();
            }

            if (arrivedMaxDepth > consolidatedMaxDepth) {
                boolean survivedEnough = (d >= arrivedMaxDepth)
                        && ((m.turn() - pendingArrivalTurn >= CONSOLIDATION_TURNS) || (m.maxExp() > pendingArrivalExp));
                boolean exitedAlive = (d < arrivedMaxDepth) && !(died && t == n - 1);
                if (survivedEnough || exitedAlive) {
                    for (int cd = consolidatedMaxDepth + 1; cd <= arrivedMaxDepth; cd++) {
                        float rho = cd < arrivedReadiness.length && arrivedReadiness[cd] > 0f
                                ? arrivedReadiness[cd] : readiness(m, cd);
                        stepHwm += 0.75f * (0.8f + 0.04f * cd) * rho;
                    }
                    consolidatedMaxDepth = arrivedMaxDepth;
                }
            }

            // Unique kills HWM
            Telemetry tel = m.telemetry();
            if (tel.uniquesKilled() > hwmUniques || tel.uniqueDepthSum() > hwmUniqueDepthSum) {
                int du = Math.max(0, tel.uniquesKilled() - hwmUniques);
                int dd = Math.max(0, tel.uniqueDepthSum() - hwmUniqueDepthSum);
                stepHwm += 0.5f * du + 0.12f * dd;
                hwmUniques = Math.max(hwmUniques, tel.uniquesKilled());
                hwmUniqueDepthSum = Math.max(hwmUniqueDepthSum, tel.uniqueDepthSum());
            }

            // Character growth HWM
            if (m.maxClvl() > hwmClvl) {
                stepHwm += 0.35f * (m.maxClvl() - hwmClvl);
                hwmClvl = m.maxClvl();
            }
            if (m.maxExp() > hwmExp) {
                double dLog = log2(1.0 + m.maxExp()) - log2(1.0 + hwmExp);
                stepHwm += (float) (0.25 * dLog);
                hwmExp = m.maxExp();
            }
            if (m.spellsLearned() > hwmSpells) {
                stepHwm += 0.15f * (m.spellsLearned() - hwmSpells);
                hwmSpells = m.spellsLearned();
            }
            if (tel.knownRunes() > hwmRunes) {
                stepHwm += 0.05f * (tel.knownRunes() - hwmRunes);
                hwmRunes = tel.knownRunes();
            }

            // Strictly monotonic build milestones (paid at most once per life -> zero loop farming, zero -Phi drag)
            int newFlags = tel.protFlags() & ~hwmFlags;
            if (newFlags != 0) {
                if ((newFlags & Telemetry.FLAG_FREE_ACT) != 0)   stepHwm += 0.8f;
                if ((newFlags & Telemetry.FLAG_SEE_INVIS) != 0)  stepHwm += 0.6f;
                if ((newFlags & Telemetry.FLAG_PROT_CONF) != 0)  stepHwm += 0.6f;
                if ((newFlags & Telemetry.FLAG_PROT_BLIND) != 0) stepHwm += 0.5f;
                if ((newFlags & Telemetry.FLAG_HOLD_LIFE) != 0)  stepHwm += 0.4f;
                if ((newFlags & Telemetry.FLAG_TELEPATHY) != 0)  stepHwm += 0.8f;
                hwmFlags |= newFlags;
            }
            int curResMask = resistMask(tel);
            int newRes = curResMask & ~hwmResMask;
            if (newRes != 0) {
                if ((newRes & (1 << Telemetry.ELEM_FIRE)) != 0)   stepHwm += 0.4f;
                if ((newRes & (1 << Telemetry.ELEM_ACID)) != 0)   stepHwm += 0.4f;
                if ((newRes & (1 << Telemetry.ELEM_COLD)) != 0)   stepHwm += 0.4f;
                if ((newRes & (1 << Telemetry.ELEM_ELEC)) != 0)   stepHwm += 0.4f;
                if ((newRes & (1 << Telemetry.ELEM_POIS)) != 0)   stepHwm += 1.0f;
                if ((newRes & (1 << Telemetry.ELEM_CHAOS)) != 0)  stepHwm += 0.3f;
                if ((newRes & (1 << Telemetry.ELEM_DISEN)) != 0)  stepHwm += 0.3f;
                if ((newRes & (1 << Telemetry.ELEM_NETHER)) != 0) stepHwm += 0.3f;
                if ((newRes & (1 << Telemetry.ELEM_NEXUS)) != 0)  stepHwm += 0.3f;
                if ((newRes & (1 << Telemetry.ELEM_SHARD)) != 0)  stepHwm += 0.3f;
                if ((newRes & (1 << Telemetry.ELEM_SOUND)) != 0)  stepHwm += 0.3f;
                hwmResMask |= newRes;
            }
            if (!hwmBasic4 && tel.hasBasic4()) {
                stepHwm += 0.4f;
                hwmBasic4 = true;
            }
            int spd = Math.max(0, Math.min(20, tel.speed()));
            if (spd > hwmSpeed) {
                stepHwm += 0.25f * (spd - hwmSpeed);
                hwmSpeed = spd;
            }

            // Smart retreat bonus paid on the visit's exit step
            if (fv.smartRetreat && t == fv.endIdx) {
                stepHwm += 0.75f;
            }

            stepProgress[t] = stepHwm;
            fv.positiveProgress += stepHwm;
            totalProgressScore += stepHwm;

            // Bounded penalties (capped per visit so stuck games never blow up critic targets)
            float penalty = 0f;
            if (m.frozenStep() && fv.frozenPenaltyAccum < MAX_VISIT_FROZEN_PENALTY) {
                float p = Math.min(0.01f, MAX_VISIT_FROZEN_PENALTY - fv.frozenPenaltyAccum);
                fv.frozenPenaltyAccum += p;
                penalty -= p;
            }
            if (t == n - 1) {
                if (died) {
                    penalty -= (2.0f + 0.15f * Math.min(hwmClvl, 20));
                } else if (stuck) {
                    penalty -= 1.5f;
                }
            }

            rewards[t] = stepHwm + penalty;
        }

        // 3. Backward pass: discounted return-to-go R_t + survived future-progress anchor
        float[] mcReturns = new float[n];
        float g = 0f;
        float futureSurvived = 0f;
        for (int t = n - 1; t >= 0; t--) {
            if (t + 1 < n && visitOfStep[t] != visitOfStep[t + 1]) {
                FloorVisit nextVisit = visits.get(visitOfStep[t + 1]);
                if (nextVisit.fatal && g < 0f) {
                    // Protect earlier survived floors from fatal-floor ambush unless entered dark/starving.
                    StepMeta entry = steps.get(nextVisit.startIdx);
                    boolean dark = entry.cls() != CLASS_NECROMANCER
                            && entry.telemetry().curLight() <= 0
                            && !entry.telemetry().hasFlag(Telemetry.FLAG_NO_FUEL);
                    boolean starving = entry.food() < 1000;
                    if (!dark && !starving) {
                        g = 0f;
                    }
                }
            }
            FloorVisit fv = visits.get(visitOfStep[t]);
            g = rewards[t] + GAMMA * g;
            float anchor = (fv.fatal || fv.stuckTerminal) ? 0f : FUTURE_PROGRESS_ANCHOR * futureSurvived;
            mcReturns[t] = clamp(g + anchor, MC_RETURN_MIN, MC_RETURN_MAX);
            if (!fv.fatal && !fv.stuckTerminal) {
                futureSurvived += stepProgress[t];
            }
        }

        // 4. Class-stratified Elite ReST weights (only top ~25-30% runs + smart retreats get w > 0)
        int cls = s0.cls();
        float eliteThr = eliteScoreThreshold(cls);
        boolean elite = isElite(cls, consolidatedMaxDepth, totalProgressScore);
        float eliteScale = clamp(0.75f + 0.10f * Math.max(0f, totalProgressScore - eliteThr), 0.75f, REST_WEIGHT_MAX);

        float[] restWeights = new float[n];
        int fatalMasked = 0;
        int survivedDungeonVisits = 0;
        for (FloorVisit fv : visits) {
            if (fv.depth > 0 && !fv.fatal && !fv.stuckTerminal) {
                survivedDungeonVisits++;
            }
        }

        for (int t = 0; t < n; t++) {
            StepMeta m = steps.get(t);
            FloorVisit fv = visits.get(visitOfStep[t]);
            if (fv.fatal || fv.stuckTerminal) {
                restWeights[t] = 0f;
                fatalMasked++;
                continue;
            }
            if (!m.actionValid() || m.frozenStep()) {
                restWeights[t] = 0f;
                continue;
            }
            if (fv.smartRetreat) {
                // Always teach smart retreat from LF:7-9 regardless of overall game depth.
                restWeights[t] = 1.5f;
                continue;
            }
            if (!elite) {
                restWeights[t] = 0f;
                continue;
            }
            if (fv.depth == 0) {
                restWeights[t] = clamp(0.35f * eliteScale, 0.25f, 0.70f);
            } else {
                float visitBoost = 1.0f + 0.12f * Math.min(fv.positiveProgress, 5.0f);
                restWeights[t] = clamp(eliteScale * visitBoost, 0.75f, REST_WEIGHT_MAX);
            }
        }

        return new ScoredTrajectory(rewards, mcReturns, restWeights, totalProgressScore,
                consolidatedMaxDepth, smartRetreats, fatalMasked, survivedDungeonVisits, elite);
    }

    private static double log2(double x) {
        return Math.log(Math.max(1.0, x)) / Math.log(2.0);
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
