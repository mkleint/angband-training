package angband.training.gear;

import angband.training.MpsAutoreleasePool;
import angband.training.Snapshot;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Runtime wrapper around a trained {@link GearScorer} for scoring candidate wearable items
 * against a character's current {@link Snapshot} (or explicit equipment + character context).
 * Thread-safe via synchronization around DJL inference.
 */
public final class GearEvaluator implements AutoCloseable {

    private final Model model;
    private final GearScorer scorer;
    private final ParameterStore ps;
    private final Device dev;

    public GearEvaluator(Model model, Device dev) {
        this.model = model;
        this.scorer = (GearScorer) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    public Device device() {
        return dev;
    }

    /** Loads a gear-model run directory's latest checkpoint, or a specific {@code gear-NNNN.params} file. */
    public static GearEvaluator load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("gear", dev);
        model.setBlock(new GearScorer());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "gear", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run dir or gear-NNNN.params: " + path);
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new GearEvaluator(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("gear-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no gear-*.params in " + dir));
        }
    }

    /**
     * Scores a list of candidate items for physical equipment slot {@code eqSlot} (0..11) in the
     * context of the character and the other 11 equipped items in {@code equip12}.
     */
    public float[] scoreSlot(CharContext ctx, GearItem[] equip12, int eqSlot, List<GearItem> candidates) {
        return scoreSlotInternal(ctx, equip12, eqSlot, candidates, 0f);
    }

    private synchronized float[] scoreSlotInternal(CharContext ctx, GearItem[] equip12, int eqSlot,
            List<GearItem> candidates, float extraBurdenSubtractLb) {
        int n = candidates.size();
        if (n == 0) return new float[0];
        int slot = GearProps.EQUIP_TO_SLOT[eqSlot];
        GearItem[] other = GearFeatureEncoder.otherEquip(equip12, eqSlot);
        CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(ctx, equip12[eqSlot], extraBurdenSubtractLb);

        float[] otherFeats = new float[GearFeatureEncoder.NUM_OTHER * GearFeatureEncoder.ITEM_DIM];
        long[] otherIds = new long[GearFeatureEncoder.NUM_OTHER * 3];
        for (int j = 0; j < GearFeatureEncoder.NUM_OTHER; j++) {
            GearFeatureEncoder.encodeItem(other[j], otherFeats, j * GearFeatureEncoder.ITEM_DIM);
            GearFeatureEncoder.encodeItemIds(other[j], otherIds, j * 3);
        }
        float[] kitAgg = new float[GearFeatureEncoder.KIT_AGG_DIM];
        GearFeatureEncoder.KitState kitState = new GearFeatureEncoder.KitState();
        GearFeatureEncoder.encodeKitAgg(other, eqSlot, baseCtx, kitAgg, 0, kitState);

        float[] charFeats = new float[GearFeatureEncoder.CHAR_DIM];
        GearFeatureEncoder.encodeChar(baseCtx, slot, charFeats, 0);

        float[] candFeats = new float[n * GearFeatureEncoder.ITEM_DIM];
        long[] candIds = new long[n * 3];
        float[] candInteract = new float[n * GearFeatureEncoder.INTERACT_DIM];
        for (int i = 0; i < n; i++) {
            GearItem c = candidates.get(i);
            GearFeatureEncoder.encodeItem(c, candFeats, i * GearFeatureEncoder.ITEM_DIM);
            GearFeatureEncoder.encodeItemIds(c, candIds, i * 3);
            GearFeatureEncoder.encodeInteract(c, kitState, candInteract, i * GearFeatureEncoder.INTERACT_DIM);
        }

        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(otherFeats, new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM)),
                    sub.create(otherIds, new Shape(1, GearFeatureEncoder.NUM_OTHER, 3)),
                    sub.create(kitAgg, new Shape(1, GearFeatureEncoder.KIT_AGG_DIM)),
                    sub.create(charFeats, new Shape(1, GearFeatureEncoder.CHAR_DIM)),
                    sub.create(new long[] {GearFeatureEncoder.clampRace(baseCtx.race())}, new Shape(1)),
                    sub.create(new long[] {GearFeatureEncoder.clampClass(baseCtx.cls())}, new Shape(1)),
                    false);
            NDArray ctxRep = n == 1 ? ctxEmb : ctxEmb.repeat(0, n);
            NDArray scores = scorer.scoreCandidates(ps,
                    sub.create(candFeats, new Shape(n, GearFeatureEncoder.ITEM_DIM)),
                    sub.create(candIds, new Shape(n, 3)),
                    sub.create(candInteract, new Shape(n, GearFeatureEncoder.INTERACT_DIM)),
                    ctxRep, false);
            return scores.toFloatArray();
        }
    }

    /** Convenience overload reading equipment and character context directly from {@code s}. */
    public float[] scoreSlot(Snapshot s, int eqSlot, List<GearItem> candidates) {
        return scoreSlot(GearCatalog.parseCharContext(s), GearCatalog.get().parseEquipment(s), eqSlot, candidates);
    }

    /**
     * Evaluates {@code candidate} against what is currently worn in its slot. For rings, checks
     * both ring slots (right & left) and returns the best upgrade slot and score delta
     * {@code V(candidate) - V(currentlyEquipped)}.
     */
    public UpgradeResult evaluateUpgrade(Snapshot s, GearItem candidate) {
        CharContext ctx = GearCatalog.parseCharContext(s);
        GearItem[] eq = GearCatalog.get().parseEquipment(s);
        return evaluateUpgrade(ctx, eq, candidate, false);
    }

    public UpgradeResult evaluateUpgrade(CharContext ctx, GearItem[] eq, GearItem candidate) {
        return evaluateUpgrade(ctx, eq, candidate, false);
    }

    /**
     * Evaluates {@code candidate} against what is currently worn in its slot. Set {@code inPack}
     * to {@code true} when {@code candidate} is already in the player's inventory so its weight
     * is subtracted from {@code ctx.burdenLb()} once before comparing steady-state burden.
     */
    public UpgradeResult evaluateUpgrade(CharContext ctx, GearItem[] eq, GearItem candidate, boolean inPack) {
        float extraSub = (inPack && candidate != null && candidate.present) ? candidate.weightLb : 0f;
        if (candidate.slot != GearProps.SLOT_RING) {
            int eqSlot = GearProps.primaryEquipSlot(candidate.slot);
            float[] sc = scoreSlotInternal(ctx, eq, eqSlot, List.of(candidate, eq[eqSlot]), extraSub);
            return new UpgradeResult(eqSlot, sc[0], sc[1], sc[0] - sc[1]);
        }
        float[] scR = scoreSlotInternal(ctx, eq, GearProps.EQ_RIGHT, List.of(candidate, eq[GearProps.EQ_RIGHT]), extraSub);
        float[] scL = scoreSlotInternal(ctx, eq, GearProps.EQ_LEFT, List.of(candidate, eq[GearProps.EQ_LEFT]), extraSub);
        float dR = scR[0] - scR[1], dL = scL[0] - scL[1];
        return dR >= dL
                ? new UpgradeResult(GearProps.EQ_RIGHT, scR[0], scR[1], dR)
                : new UpgradeResult(GearProps.EQ_LEFT, scL[0], scL[1], dL);
    }

    /**
     * Batched version of {@link #evaluateUpgrade(CharContext, GearItem[], GearItem)}: evaluates
     * every non-null wearable item in {@code candidates} in a single batched forward pass.
     * Null entries in {@code candidates} produce null entries in the returned array.
     */
    public UpgradeResult[] evaluateUpgradesBatch(CharContext ctx, GearItem[] eq, List<GearItem> candidates) {
        return evaluateUpgradesBatch(ctx, eq, candidates, false);
    }

    public synchronized UpgradeResult[] evaluateUpgradesBatch(CharContext ctx, GearItem[] eq,
            List<GearItem> candidates, boolean inPack) {
        int nCand = candidates.size();
        UpgradeResult[] out = new UpgradeResult[nCand];
        // Collect (candIdx, eqSlot) evaluation jobs
        int[] jobCand = new int[nCand * 2];
        int[] jobSlot = new int[nCand * 2];
        int m = 0;
        for (int i = 0; i < nCand; i++) {
            GearItem g = candidates.get(i);
            if (g == null || !g.present) continue;
            if (g.slot == GearProps.SLOT_RING) {
                jobCand[m] = i; jobSlot[m++] = GearProps.EQ_RIGHT;
                jobCand[m] = i; jobSlot[m++] = GearProps.EQ_LEFT;
            } else {
                jobCand[m] = i; jobSlot[m++] = GearProps.primaryEquipSlot(g.slot);
            }
        }
        if (m == 0) return out;

        int ID = GearFeatureEncoder.ITEM_DIM, IND = GearFeatureEncoder.INTERACT_DIM;
        int KD = GearFeatureEncoder.KIT_AGG_DIM, CD = GearFeatureEncoder.CHAR_DIM;
        int K = GearFeatureEncoder.NUM_OTHER;

        float[] othF = new float[m * K * ID];
        long[] othId = new long[m * K * 3];
        float[] kitA = new float[m * KD];
        float[] charF = new float[m * CD];
        long[] race = new long[m], cls = new long[m];
        long rVal = GearFeatureEncoder.clampRace(ctx.race()), cVal = GearFeatureEncoder.clampClass(ctx.cls());

        float[] candF = new float[2 * m * ID];
        long[] candId = new long[2 * m * 3];
        float[] candInt = new float[2 * m * IND];
        GearFeatureEncoder.KitState kitState = new GearFeatureEncoder.KitState();

        for (int j = 0; j < m; j++) {
            int eqSlot = jobSlot[j];
            GearItem cand = candidates.get(jobCand[j]);
            GearItem old = eq[eqSlot];
            GearItem[] other = GearFeatureEncoder.otherEquip(eq, eqSlot);
            float extraSub = (inPack && cand.present) ? cand.weightLb : 0f;
            CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(ctx, old, extraSub);
            for (int k = 0; k < K; k++) {
                GearFeatureEncoder.encodeItem(other[k], othF, (j * K + k) * ID);
                GearFeatureEncoder.encodeItemIds(other[k], othId, (j * K + k) * 3);
            }
            GearFeatureEncoder.encodeKitAgg(other, eqSlot, baseCtx, kitA, j * KD, kitState);
            GearFeatureEncoder.encodeChar(baseCtx, GearProps.EQUIP_TO_SLOT[eqSlot], charF, j * CD);
            race[j] = rVal;
            cls[j] = cVal;

            int newIdx = j, oldIdx = m + j;
            GearFeatureEncoder.encodeItem(cand, candF, newIdx * ID);
            GearFeatureEncoder.encodeItemIds(cand, candId, newIdx * 3);
            GearFeatureEncoder.encodeInteract(cand, kitState, candInt, newIdx * IND);
            GearFeatureEncoder.encodeItem(old, candF, oldIdx * ID);
            GearFeatureEncoder.encodeItemIds(old, candId, oldIdx * 3);
            GearFeatureEncoder.encodeInteract(old, kitState, candInt, oldIdx * IND);
        }

        float[] scores;
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(othF, new Shape(m, K, ID)),
                    sub.create(othId, new Shape(m, K, 3)),
                    sub.create(kitA, new Shape(m, KD)),
                    sub.create(charF, new Shape(m, CD)),
                    sub.create(race, new Shape(m)),
                    sub.create(cls, new Shape(m)),
                    false);
            NDArray ctx2 = ai.djl.ndarray.NDArrays.concat(new ai.djl.ndarray.NDList(ctxEmb, ctxEmb), 0);
            NDArray sc = scorer.scoreCandidates(ps,
                    sub.create(candF, new Shape(2L * m, ID)),
                    sub.create(candId, new Shape(2L * m, 3)),
                    sub.create(candInt, new Shape(2L * m, IND)),
                    ctx2, false);
            scores = sc.toFloatArray();
        }

        for (int j = 0; j < m; j++) {
            int ci = jobCand[j];
            float ns = scores[j], os = scores[m + j], d = ns - os;
            if (out[ci] == null || d > out[ci].delta()) {
                out[ci] = new UpgradeResult(jobSlot[j], ns, os, d);
            }
        }
        return out;
    }

    /**
     * Evaluates total neural equipment kit surplus over empty slots in a single batched forward
     * pass: {@code sum_{s: eq[s] present} max(0, V_gear(eq[s]) - V_gear(EMPTY_s))}.
     */
    public synchronized float evaluateKitSurplus(CharContext ctx, GearItem[] eq) {
        if (ctx == null || eq == null) return 0f;
        int[] activeSlots = new int[GearProps.NUM_EQUIP];
        int m = 0;
        for (int s = 0; s < Math.min(eq.length, GearProps.NUM_EQUIP); s++) {
            if (eq[s] != null && eq[s].present) {
                activeSlots[m++] = s;
            }
        }
        if (m == 0) return 0f;

        int ID = GearFeatureEncoder.ITEM_DIM, IND = GearFeatureEncoder.INTERACT_DIM;
        int KD = GearFeatureEncoder.KIT_AGG_DIM, CD = GearFeatureEncoder.CHAR_DIM;
        int K = GearFeatureEncoder.NUM_OTHER;

        float[] othF = new float[m * K * ID];
        long[] othId = new long[m * K * 3];
        float[] kitA = new float[m * KD];
        float[] charF = new float[m * CD];
        long[] race = new long[m], cls = new long[m];
        long rVal = GearFeatureEncoder.clampRace(ctx.race()), cVal = GearFeatureEncoder.clampClass(ctx.cls());

        float[] candF = new float[2 * m * ID];
        long[] candId = new long[2 * m * 3];
        float[] candInt = new float[2 * m * IND];
        GearFeatureEncoder.KitState kitState = new GearFeatureEncoder.KitState();

        for (int j = 0; j < m; j++) {
            int eqSlot = activeSlots[j];
            GearItem worn = eq[eqSlot];
            GearItem[] other = GearFeatureEncoder.otherEquip(eq, eqSlot);
            // Strip worn's stat/burden contribution from ctx so worn vs EMPTY share the exact same base context.
            CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(ctx, worn, 0f);
            for (int k = 0; k < K; k++) {
                GearFeatureEncoder.encodeItem(other[k], othF, (j * K + k) * ID);
                GearFeatureEncoder.encodeItemIds(other[k], othId, (j * K + k) * 3);
            }
            GearFeatureEncoder.encodeKitAgg(other, eqSlot, baseCtx, kitA, j * KD, kitState);
            GearFeatureEncoder.encodeChar(baseCtx, GearProps.EQUIP_TO_SLOT[eqSlot], charF, j * CD);
            race[j] = rVal;
            cls[j] = cVal;

            int newIdx = j, oldIdx = m + j;
            GearItem emptySlot = GearItem.empty(GearProps.EQUIP_TO_SLOT[eqSlot]);
            GearFeatureEncoder.encodeItem(worn, candF, newIdx * ID);
            GearFeatureEncoder.encodeItemIds(worn, candId, newIdx * 3);
            GearFeatureEncoder.encodeInteract(worn, kitState, candInt, newIdx * IND);
            GearFeatureEncoder.encodeItem(emptySlot, candF, oldIdx * ID);
            GearFeatureEncoder.encodeItemIds(emptySlot, candId, oldIdx * 3);
            GearFeatureEncoder.encodeInteract(emptySlot, kitState, candInt, oldIdx * IND);
        }

        float[] scores;
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(othF, new Shape(m, K, ID)),
                    sub.create(othId, new Shape(m, K, 3)),
                    sub.create(kitA, new Shape(m, KD)),
                    sub.create(charF, new Shape(m, CD)),
                    sub.create(race, new Shape(m)),
                    sub.create(cls, new Shape(m)),
                    false);
            NDArray ctx2 = ai.djl.ndarray.NDArrays.concat(new ai.djl.ndarray.NDList(ctxEmb, ctxEmb), 0);
            NDArray sc = scorer.scoreCandidates(ps,
                    sub.create(candF, new Shape(2L * m, ID)),
                    sub.create(candId, new Shape(2L * m, 3)),
                    sub.create(candInt, new Shape(2L * m, IND)),
                    ctx2, false);
            scores = sc.toFloatArray();
        }

        float surplus = 0f;
        for (int j = 0; j < m; j++) {
            float delta = scores[j] - scores[m + j];
            if (Float.isFinite(delta) && delta > 0f) {
                surplus += delta;
            }
        }
        return surplus;
    }

    public record UpgradeResult(int eqSlot, float newScore, float oldScore, float delta) {}

    /**
     * Result of a 2-slot joint equipment upgrade {@code (candA -> eqSlotA)} followed by
     * {@code (candB -> eqSlotB)} evaluated via telescoping chain gain
     * {@code jointDelta = step1Delta + step2Delta}.
     */
    public record TwoSlotUpgrade(int candIndexA, int eqSlotA, int candIndexB, int eqSlotB,
            float step1Delta, float step2Delta, float jointDelta) {}

    /** Optional per-step legality/safety filter for {@link #evaluateBestTwoSlotUpgrade}. */
    @FunctionalInterface
    public interface TwoSlotStepFilter {
        boolean allow(int step, CharContext ctx, GearItem[] eq, int candIndex, int eqSlot,
                GearItem cand, float delta);
    }

    private static final int MAX_TWO_SLOT_CANDS = 8;
    private static final int MAX_TWO_SLOT_PAIRS = 32;

    /**
     * Returns the updated {@link CharContext} after replacing {@code oldItem} with {@code newItem}
     * in equipment (adjusting sidebar stats by modifier deltas and steady-state burden if {@code inPack}).
     */
    public static CharContext applySwapToContext(CharContext ctx, GearItem oldItem, GearItem newItem, boolean inPack) {
        float str = ctx.str(), intel = ctx.intel(), wis = ctx.wis(), dex = ctx.dex(), con = ctx.con();
        if (ctx.hasSidebarStats()) {
            float dStr = (newItem != null && newItem.present ? newItem.mods[CombatCalc.STAT_STR] : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.mods[CombatCalc.STAT_STR] : 0f);
            float dInt = (newItem != null && newItem.present ? newItem.mods[CombatCalc.STAT_INT] : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.mods[CombatCalc.STAT_INT] : 0f);
            float dWis = (newItem != null && newItem.present ? newItem.mods[CombatCalc.STAT_WIS] : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.mods[CombatCalc.STAT_WIS] : 0f);
            float dDex = (newItem != null && newItem.present ? newItem.mods[CombatCalc.STAT_DEX] : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.mods[CombatCalc.STAT_DEX] : 0f);
            float dCon = (newItem != null && newItem.present ? newItem.mods[CombatCalc.STAT_CON] : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.mods[CombatCalc.STAT_CON] : 0f);
            str = clampStat(str + dStr);
            intel = clampStat(intel + dInt);
            wis = clampStat(wis + dWis);
            dex = clampStat(dex + dDex);
            con = clampStat(con + dCon);
        }
        float burden = ctx.burdenLb();
        if (inPack) {
            if (oldItem != null && oldItem.present) burden = Math.max(0f, burden - oldItem.weightLb);
        } else {
            float dWgt = (newItem != null && newItem.present ? newItem.weightLb : 0f)
                    - (oldItem != null && oldItem.present ? oldItem.weightLb : 0f);
            burden = Math.max(0f, burden + dWgt);
        }
        return new CharContext(ctx.race(), ctx.cls(), ctx.clvl(), ctx.depth(), ctx.maxDepth(),
                ctx.mhp(), ctx.msp(), ctx.au(), ctx.caster(),
                str, intel, wis, dex, con, ctx.hasSidebarStats(), burden, ctx.ammoMask());
    }

    private static float clampStat(float v) {
        return Math.max(3f, Math.min(CombatCalc.STAT_CAP, v));
    }

    private record OrderedPair(int candA, int slotA, int candB, int slotB, int priority) {}

    /**
     * Evaluates 2-slot joint equipment swaps {@code (candA -> slotA, candB -> slotB)} across
     * distinct physical equipment slots in a single batched forward pass, returning the highest-gain
     * legal 2-step chain whose telescoping sum {@code step1Delta + step2Delta > minJointDelta},
     * or {@code null} if none qualifies.
     */
    public synchronized TwoSlotUpgrade evaluateBestTwoSlotUpgrade(CharContext ctx, GearItem[] eq,
            List<GearItem> candidates, UpgradeResult[] singleResults, boolean inPack,
            float minJointDelta, TwoSlotStepFilter filter) {
        if (candidates == null || candidates.size() < 2) return null;

        // 1. Pick up to MAX_TWO_SLOT_CANDS plausible candidates
        List<Integer> elig = new ArrayList<>();
        for (int i = 0; i < candidates.size(); i++) {
            GearItem g = candidates.get(i);
            if (g != null && g.present && !g.unknown && !g.cursed && !g.isDigger()) {
                elig.add(i);
            }
        }
        if (elig.size() < 2) return null;
        if (elig.size() > MAX_TWO_SLOT_CANDS) {
            elig.sort((a, b) -> {
                float da = (singleResults != null && a < singleResults.length && singleResults[a] != null)
                        ? singleResults[a].delta() : 0f;
                float db = (singleResults != null && b < singleResults.length && singleResults[b] != null)
                        ? singleResults[b].delta() : 0f;
                return Float.compare(db, da);
            });
            elig = elig.subList(0, MAX_TWO_SLOT_CANDS);
        }

        // 2. Enumerate ordered distinct-slot pairs, prioritizing synergy transfers
        //    (where candA covers flags/resists currently provided by eq[slotB])
        List<OrderedPair> pairs = new ArrayList<>();
        for (int ia = 0; ia < elig.size(); ia++) {
            int ciA = elig.get(ia);
            GearItem gA = candidates.get(ciA);
            int[] slotsA = targetSlots(gA);
            for (int ib = 0; ib < elig.size(); ib++) {
                if (ia == ib) continue;
                int ciB = elig.get(ib);
                GearItem gB = candidates.get(ciB);
                int[] slotsB = targetSlots(gB);
                for (int sA : slotsA) {
                    for (int sB : slotsB) {
                        if (sA == sB) continue;
                        int prio = pairSynergyPriority(gA, eq[sB]) + pairSynergyPriority(gB, eq[sA]);
                        pairs.add(new OrderedPair(ciA, sA, ciB, sB, prio));
                    }
                }
            }
        }
        if (pairs.isEmpty()) return null;
        if (pairs.size() > MAX_TWO_SLOT_PAIRS) {
            pairs.sort((p1, p2) -> Integer.compare(p2.priority, p1.priority));
            pairs = pairs.subList(0, MAX_TWO_SLOT_PAIRS);
        }

        int pCount = pairs.size();
        int m = 2 * pCount; // 2 evaluation jobs per ordered pair: [2*p] = Step 1, [2*p+1] = Step 2
        int ID = GearFeatureEncoder.ITEM_DIM, IND = GearFeatureEncoder.INTERACT_DIM;
        int KD = GearFeatureEncoder.KIT_AGG_DIM, CD = GearFeatureEncoder.CHAR_DIM;
        int K = GearFeatureEncoder.NUM_OTHER;

        float[] othF = new float[m * K * ID];
        long[] othId = new long[m * K * 3];
        float[] kitA = new float[m * KD];
        float[] charF = new float[m * CD];
        long[] race = new long[m], cls = new long[m];
        long rVal = GearFeatureEncoder.clampRace(ctx.race()), cVal = GearFeatureEncoder.clampClass(ctx.cls());

        float[] candF = new float[2 * m * ID];
        long[] candId = new long[2 * m * 3];
        float[] candInt = new float[2 * m * IND];
        GearFeatureEncoder.KitState kitState = new GearFeatureEncoder.KitState();

        GearItem[][] eq1Cache = new GearItem[pCount][];
        CharContext[] ctx1Cache = new CharContext[pCount];

        for (int p = 0; p < pCount; p++) {
            OrderedPair op = pairs.get(p);
            GearItem candA = candidates.get(op.candA);
            GearItem oldA = eq[op.slotA];
            GearItem candB = candidates.get(op.candB);
            GearItem oldB = eq[op.slotB];

            // Step 1 job: eq -> eq[slotA <- candA]
            encodeUpgradeJob(2 * p, m, ctx, eq, op.slotA, candA, oldA, inPack, rVal, cVal,
                    othF, othId, kitA, charF, race, cls, candF, candId, candInt, kitState);

            // Step 2 job: eq1 -> eq1[slotB <- candB]
            GearItem[] eq1 = eq.clone();
            eq1[op.slotA] = candA;
            CharContext ctx1 = applySwapToContext(ctx, oldA, candA, inPack);
            eq1Cache[p] = eq1;
            ctx1Cache[p] = ctx1;
            encodeUpgradeJob(2 * p + 1, m, ctx1, eq1, op.slotB, candB, oldB, inPack, rVal, cVal,
                    othF, othId, kitA, charF, race, cls, candF, candId, candInt, kitState);
        }

        float[] scores;
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(othF, new Shape(m, K, ID)),
                    sub.create(othId, new Shape(m, K, 3)),
                    sub.create(kitA, new Shape(m, KD)),
                    sub.create(charF, new Shape(m, CD)),
                    sub.create(race, new Shape(m)),
                    sub.create(cls, new Shape(m)),
                    false);
            NDArray ctx2 = ai.djl.ndarray.NDArrays.concat(new ai.djl.ndarray.NDList(ctxEmb, ctxEmb), 0);
            NDArray sc = scorer.scoreCandidates(ps,
                    sub.create(candF, new Shape(2L * m, ID)),
                    sub.create(candId, new Shape(2L * m, 3)),
                    sub.create(candInt, new Shape(2L * m, IND)),
                    ctx2, false);
            scores = sc.toFloatArray();
        }

        TwoSlotUpgrade best = null;
        for (int p = 0; p < pCount; p++) {
            OrderedPair op = pairs.get(p);
            int j1 = 2 * p;
            int j2 = 2 * p + 1;
            float d1 = scores[j1] - scores[m + j1];
            float d2 = scores[j2] - scores[m + j2];
            float joint = d1 + d2;
            if (joint <= minJointDelta) continue;
            GearItem candA = candidates.get(op.candA);
            GearItem candB = candidates.get(op.candB);
            if (filter != null) {
                if (!filter.allow(1, ctx, eq, op.candA, op.slotA, candA, d1)) continue;
                if (!filter.allow(2, ctx1Cache[p], eq1Cache[p], op.candB, op.slotB, candB, d2)) continue;
            }
            if (best == null || joint > best.jointDelta() + 1e-4f
                    || (Math.abs(joint - best.jointDelta()) <= 1e-4f && d1 > best.step1Delta())) {
                best = new TwoSlotUpgrade(op.candA, op.slotA, op.candB, op.slotB, d1, d2, joint);
            }
        }
        return best;
    }

    private static void encodeUpgradeJob(int jobIdx, int totalJobs, CharContext ctx, GearItem[] eq,
            int eqSlot, GearItem cand, GearItem old, boolean inPack, long rVal, long cVal,
            float[] othF, long[] othId, float[] kitA, float[] charF, long[] race, long[] cls,
            float[] candF, long[] candId, float[] candInt, GearFeatureEncoder.KitState kitState) {
        int ID = GearFeatureEncoder.ITEM_DIM, IND = GearFeatureEncoder.INTERACT_DIM;
        int KD = GearFeatureEncoder.KIT_AGG_DIM, CD = GearFeatureEncoder.CHAR_DIM;
        int K = GearFeatureEncoder.NUM_OTHER;

        GearItem[] other = GearFeatureEncoder.otherEquip(eq, eqSlot);
        float extraSub = (inPack && cand.present) ? cand.weightLb : 0f;
        CharContext baseCtx = GearFeatureEncoder.stripWornFromContext(ctx, old, extraSub);
        for (int k = 0; k < K; k++) {
            GearFeatureEncoder.encodeItem(other[k], othF, (jobIdx * K + k) * ID);
            GearFeatureEncoder.encodeItemIds(other[k], othId, (jobIdx * K + k) * 3);
        }
        GearFeatureEncoder.encodeKitAgg(other, eqSlot, baseCtx, kitA, jobIdx * KD, kitState);
        GearFeatureEncoder.encodeChar(baseCtx, GearProps.EQUIP_TO_SLOT[eqSlot], charF, jobIdx * CD);
        race[jobIdx] = rVal;
        cls[jobIdx] = cVal;

        int newIdx = jobIdx, oldIdx = totalJobs + jobIdx;
        GearFeatureEncoder.encodeItem(cand, candF, newIdx * ID);
        GearFeatureEncoder.encodeItemIds(cand, candId, newIdx * 3);
        GearFeatureEncoder.encodeInteract(cand, kitState, candInt, newIdx * IND);
        GearFeatureEncoder.encodeItem(old, candF, oldIdx * ID);
        GearFeatureEncoder.encodeItemIds(old, candId, oldIdx * 3);
        GearFeatureEncoder.encodeInteract(old, kitState, candInt, oldIdx * IND);
    }

    private static int[] targetSlots(GearItem g) {
        if (g.slot == GearProps.SLOT_RING) {
            return new int[] {GearProps.EQ_RIGHT, GearProps.EQ_LEFT};
        }
        return new int[] {GearProps.primaryEquipSlot(g.slot)};
    }

    /** Priority heuristic favoring pairs where {@code cand} covers flags/resists held by {@code wornOther}. */
    private static int pairSynergyPriority(GearItem cand, GearItem wornOther) {
        if (cand == null || !cand.present || wornOther == null || !wornOther.present) return 0;
        int score = Long.bitCount(cand.flags & wornOther.flags) * 3;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            if (cand.resists[e] >= 1 && wornOther.resists[e] >= 1) score += 3;
        }
        for (int m = 0; m < 5; m++) {
            if (cand.mods[m] > 0f && wornOther.mods[m] > 0f) score += 1;
        }
        return score;
    }

    /** Exposed for tests verifying backward-compatible legacy checkpoint loading. */
    public GearScorer scorer() {
        return scorer;
    }

    @Override
    public void close() {
        model.close();
    }
}
