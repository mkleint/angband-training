package angband.training.inven;

import angband.training.MpsAutoreleasePool;
import angband.training.Snapshot;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenFeatureEncoder.PackSummary;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Runtime wrapper around a trained {@link InvenScorer} for evaluating marginal inventory utility:
 * <ul>
 *   <li>{@link #scoreMarginalAdd(PackState, List)}: utility {@code U(+1 unit | current PackState)}
 *       for candidate store wares or floor items, in a single batched forward pass;</li>
 *   <li>{@link #scorePackKeep(PackState)} / {@link #evaluatePack(Snapshot)}: marginal keep-utility
 *       {@code U(+1 unit of slot i | Pack_{-slot_i})} of the last unit of every carried pack item,
 *       computed in a single batched GPU/CPU forward pass.</li>
 * </ul>
 * Thread-safe via synchronization around DJL inference.
 */
public final class InvenEvaluator implements AutoCloseable {

    private final Model model;
    private final InvenScorer scorer;
    private final ParameterStore ps;
    private final Device dev;

    public InvenEvaluator(Model model, Device dev) {
        this.model = model;
        this.scorer = (InvenScorer) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    public Device device() {
        return dev;
    }

    /** Loads an inven-model run directory's latest checkpoint, or a specific {@code inven-NNNN.params} file. */
    public static InvenEvaluator load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("inven", dev);
        model.setBlock(new InvenScorer());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "inven", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run dir or inven-NNNN.params: " + path);
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new InvenEvaluator(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("inven-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no inven-*.params in " + dir));
        }
    }

    /**
     * Scores adding +1 unit of each item in {@code candidates} onto the current {@code state}.
     * Positive score means worth adding; negative score means redundant/obsolete; {@code EMPTY}
     * always scores {@code 0.0f}.
     */
    public synchronized float[] scoreMarginalAdd(PackState state, List<InvenItem> candidates) {
        int n = candidates.size();
        if (n == 0) return new float[0];
        int ID = InvenFeatureEncoder.ITEM_DIM;
        int MD = InvenFeatureEncoder.MARGINAL_DIM;
        int AD = InvenFeatureEncoder.PACK_AGG_DIM;
        int CD = InvenFeatureEncoder.CHAR_DIM;
        int P = InvenFeatureEncoder.MAX_PACK;

        float[] packF = new float[P * ID];
        long[] packId = new long[P];
        InvenFeatureEncoder.encodePackSlots(state, packF, 0, packId, 0);

        float[] packAgg = new float[AD];
        PackSummary sum = new PackSummary();
        InvenFeatureEncoder.encodePackAgg(state, packAgg, 0, sum);

        float[] charF = new float[CD];
        InvenFeatureEncoder.encodeChar(state, charF, 0);

        float[] candF = new float[n * ID];
        long[] candId = new long[n];
        float[] candMarg = new float[n * MD];
        for (int i = 0; i < n; i++) {
            InvenItem c = candidates.get(i);
            InvenFeatureEncoder.encodeItem(c, true, candF, i * ID);
            candId[i] = InvenFeatureEncoder.encodeItemId(c);
            InvenFeatureEncoder.encodeMarginal(c, sum, candMarg, i * MD);
        }

        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(packF, new Shape(1, P, ID)),
                    sub.create(packId, new Shape(1, P)),
                    sub.create(packAgg, new Shape(1, AD)),
                    sub.create(charF, new Shape(1, CD)),
                    sub.create(new long[] {InvenFeatureEncoder.clampRace(state.ctx.race())}, new Shape(1)),
                    sub.create(new long[] {InvenFeatureEncoder.clampClass(state.ctx.cls())}, new Shape(1)),
                    false);
            NDArray ctxRep = n == 1 ? ctxEmb : ctxEmb.repeat(0, n);
            NDArray scores = scorer.scoreCandidates(ps,
                    sub.create(candF, new Shape(n, ID)),
                    sub.create(candId, new Shape(n)),
                    sub.create(candMarg, new Shape(n, MD)),
                    ctxRep, false);
            return scores.toFloatArray();
        }
    }

    /** Convenience overload reading {@link PackState} directly from {@code s}. */
    public float[] scoreMarginalAdd(Snapshot s, List<InvenItem> candidates) {
        return scoreMarginalAdd(PackState.fromSnapshot(s), candidates);
    }

    /**
     * Evaluates the marginal keep-utility of the <em>last unit</em> of every slot currently in
     * {@code state.packItems} by stripping 1 unit of slot {@code i} ({@code state.withoutOneUnit(i)})
     * and scoring {@code U(+1 unit of slot i | Pack_{-slot_i})} in a single batched forward pass.
     */
    public synchronized float[] scorePackKeep(PackState state) {
        int m = state.packItems.size();
        if (m == 0) return new float[0];
        int ID = InvenFeatureEncoder.ITEM_DIM;
        int MD = InvenFeatureEncoder.MARGINAL_DIM;
        int AD = InvenFeatureEncoder.PACK_AGG_DIM;
        int CD = InvenFeatureEncoder.CHAR_DIM;
        int P = InvenFeatureEncoder.MAX_PACK;

        float[] packF = new float[m * P * ID];
        long[] packId = new long[m * P];
        float[] packAgg = new float[m * AD];
        float[] charF = new float[m * CD];
        long[] race = new long[m];
        long[] cls = new long[m];
        float[] candF = new float[m * ID];
        long[] candId = new long[m];
        float[] candMarg = new float[m * MD];

        long rVal = InvenFeatureEncoder.clampRace(state.ctx.race());
        long cVal = InvenFeatureEncoder.clampClass(state.ctx.cls());
        PackSummary sum = new PackSummary();

        for (int i = 0; i < m; i++) {
            InvenItem slotItem = state.packItems.get(i);
            PackState stripped = state.withoutOneUnit(i);
            InvenFeatureEncoder.encodePackSlots(stripped, packF, i * P * ID, packId, i * P);
            InvenFeatureEncoder.encodePackAgg(stripped, packAgg, i * AD, sum);
            InvenFeatureEncoder.encodeChar(stripped, charF, i * CD);
            race[i] = rVal;
            cls[i] = cVal;
            InvenFeatureEncoder.encodeItem(slotItem, true, candF, i * ID);
            candId[i] = InvenFeatureEncoder.encodeItemId(slotItem);
            InvenFeatureEncoder.encodeMarginal(slotItem, sum, candMarg, i * MD);
        }

        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(packF, new Shape(m, P, ID)),
                    sub.create(packId, new Shape(m, P)),
                    sub.create(packAgg, new Shape(m, AD)),
                    sub.create(charF, new Shape(m, CD)),
                    sub.create(race, new Shape(m)),
                    sub.create(cls, new Shape(m)),
                    false);
            NDArray scores = scorer.scoreCandidates(ps,
                    sub.create(candF, new Shape(m, ID)),
                    sub.create(candId, new Shape(m)),
                    sub.create(candMarg, new Shape(m, MD)),
                    ctxEmb, false);
            return scores.toFloatArray();
        }
    }

    /** Convenience overload reading {@link PackState} directly from {@code s}. */
    public float[] scorePackKeep(Snapshot s) {
        return scorePackKeep(PackState.fromSnapshot(s));
    }

    /** Pack-wide evaluation result pairing inventory letters, items, and marginal keep scores. */
    public record PackEval(List<InvenCatalog.PackSlot> slots, float[] keepScores) {
        /** Index of the lowest-scoring managed candidate in the pack, or -1 if none. */
        public int worstManagedSlot() {
            int bestIdx = -1;
            float bestVal = Float.POSITIVE_INFINITY;
            for (int i = 0; i < slots.size(); i++) {
                if (!slots.get(i).item().isManagedCandidate()) continue;
                if (keepScores[i] < bestVal) {
                    bestVal = keepScores[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }
    }

    /** Evaluates the entire pack of {@code s} in a single batched pass. */
    public PackEval evaluatePack(Snapshot s) {
        List<InvenCatalog.PackSlot> slots = InvenCatalog.get().parsePackSlots(s);
        PackState state = PackState.fromSnapshot(s);
        float[] scores = scorePackKeep(state);
        return new PackEval(slots, scores);
    }

    @Override
    public void close() {
        model.close();
    }
}
