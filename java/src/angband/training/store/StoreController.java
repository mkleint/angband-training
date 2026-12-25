package angband.training.store;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Runtime wrapper around a trained {@link StorePolicy} (Module B) for deciding {@code BUY(ware)},
 * {@code SELL(inven)}, or {@code LEAVE} inside Angband stores.
 */
public final class StoreController implements AutoCloseable {

    public enum Action { BUY, SELL, LEAVE }

    public record Decision(Action action, int index, char letter, String desc, int price, float prob) {
        @Override
        public String toString() {
            return switch (action) {
                case BUY -> String.format("BUY (%c) %s [%d AU] (p=%.2f)", letter, desc, price, prob);
                case SELL -> String.format("SELL (%c) %s (p=%.2f)", letter, desc, prob);
                case LEAVE -> String.format("LEAVE (p=%.2f)", prob);
            };
        }
    }

    private final Model model;
    private final StorePolicy policy;
    private final ParameterStore ps;
    private final Device dev;

    public StoreController(Model model, Device dev) {
        this.model = model;
        this.policy = (StorePolicy) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    public Device device() {
        return dev;
    }

    /** Loads a store-model run dir's latest checkpoint or a specific {@code store-NNNN.params} file. */
    public static StoreController load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("store", dev);
        model.setBlock(new StorePolicy());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "store", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run dir or store-NNNN.params: " + path);
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new StoreController(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("store-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no store-*.params in " + dir));
        }
    }

    /** Picks the highest-probability legal action ({@code BUY}, {@code SELL}, or {@code LEAVE}). */
    public Decision choose(StoreScreen sc, GearItem[] eq, CharContext ctx, GearEvaluator gearEval) {
        return choose(sc, eq, ctx, gearEval, 0f);
    }

    /**
     * Picks the best legal store action; {@code leaveBias} adds to the {@code LEAVE} logit
     * (positive = leave more readily, negative = buy/sell more readily).
     */
    public synchronized Decision choose(StoreScreen sc, GearItem[] eq, CharContext ctx,
            GearEvaluator gearEval, float leaveBias) {
        int CD = StoreFeatureEncoder.CTX_DIM;
        int W = StoreFeatureEncoder.MAX_WARES, WD = StoreFeatureEncoder.WARE_DIM;
        int M = StoreFeatureEncoder.MAX_INVEN, SD = StoreFeatureEncoder.SELL_DIM;

        boolean[] legalBuy = sc.legalBuys(ctx.au());
        boolean[] legalSell = sc.legalSells(ctx.cls());
        boolean anyLegal = false;
        for (boolean b : legalBuy) anyLegal |= b;
        for (boolean b : legalSell) anyLegal |= b;
        if (!anyLegal) return new Decision(Action.LEAVE, -1, (char) 0, "", 0, 1.0f);

        float[] ctxF = new float[CD];
        StoreFeatureEncoder.StockSummary st = StoreFeatureEncoder.encodeContext(sc, eq, ctx, ctxF, 0);

        float[][] wGear = StoreFeatureEncoder.scoreGearEntries(sc.wares, eq, ctx, gearEval, true);
        float[][] sGear = StoreFeatureEncoder.scoreGearEntries(sc.inven, eq, ctx, gearEval, false);

        float[] wareF = new float[W * WD], wareMask = new float[W];
        long[] wareIds = new long[W * 4];
        for (int w = 0; w < sc.wares.size(); w++) {
            StoreFeatureEncoder.encodeWare(sc.wares.get(w), sc, eq, ctx, st, wGear[w],
                    wareF, w * WD, wareIds, w * 4);
            wareMask[w] = legalBuy[w] ? 1f : 0f;
        }

        float[] sellF = new float[M * SD], sellMask = new float[M];
        long[] sellIds = new long[M * 4];
        for (int s = 0; s < sc.inven.size(); s++) {
            StoreFeatureEncoder.encodeSell(sc.inven.get(s), sc, eq, ctx, st, sGear[s],
                    sellF, s * SD, sellIds, s * 4);
            sellMask[s] = legalSell[s] ? 1f : 0f;
        }

        float[] logits;
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDList in = new NDList(
                    sub.create(ctxF, new Shape(1, CD)),
                    sub.create(new long[] {sc.storeType}, new Shape(1)),
                    sub.create(new long[] {StoreFeatureEncoder.clampRace(ctx.race())}, new Shape(1)),
                    sub.create(new long[] {StoreFeatureEncoder.clampClass(ctx.cls())}, new Shape(1)),
                    sub.create(wareF, new Shape(1, W, WD)),
                    sub.create(wareIds, new Shape(1, W, 4)),
                    sub.create(wareMask, new Shape(1, W)),
                    sub.create(sellF, new Shape(1, M, SD)),
                    sub.create(sellIds, new Shape(1, M, 4)),
                    sub.create(sellMask, new Shape(1, M)));
            NDArray out = policy.forward(ps, in, false).singletonOrThrow().squeeze(0);
            logits = out.toFloatArray();
        }
        logits[StoreFeatureEncoder.LEAVE_ACTION] += leaveBias;

        // Re-enforce strict legality on the CPU side and compute softmax probability
        int best = StoreFeatureEncoder.LEAVE_ACTION;
        float max = logits[best];
        for (int w = 0; w < sc.wares.size(); w++) {
            if (!legalBuy[w]) { logits[w] = Float.NEGATIVE_INFINITY; continue; }
            if (logits[w] > max) { max = logits[w]; best = w; }
        }
        for (int w = sc.wares.size(); w < W; w++) logits[w] = Float.NEGATIVE_INFINITY;
        for (int s = 0; s < sc.inven.size(); s++) {
            int idx = W + s;
            if (!legalSell[s]) { logits[idx] = Float.NEGATIVE_INFINITY; continue; }
            if (logits[idx] > max) { max = logits[idx]; best = idx; }
        }
        for (int s = sc.inven.size(); s < M; s++) logits[W + s] = Float.NEGATIVE_INFINITY;

        double sum = 0;
        for (float l : logits) if (l > -1e3f) sum += Math.exp(l - max);
        float prob = (float) (1.0 / Math.max(1e-9, sum));

        if (best == StoreFeatureEncoder.LEAVE_ACTION) {
            return new Decision(Action.LEAVE, -1, (char) 0, "", 0, prob);
        } else if (best < W) {
            StoreScreen.Ware w = sc.wares.get(best);
            return new Decision(Action.BUY, best, w.letter(), w.rawDesc(), w.price(), prob);
        } else {
            int sIdx = best - W;
            StoreScreen.InvEntry e = sc.inven.get(sIdx);
            return new Decision(Action.SELL, sIdx, e.letter(), e.rawDesc(), 0, prob);
        }
    }

    @Override
    public void close() {
        model.close();
    }
}
