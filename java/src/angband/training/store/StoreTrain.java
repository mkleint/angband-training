package angband.training.store;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.inven.InvenEvaluator;
import angband.training.store.StoreExampleExtractor.StoreExample;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import ai.djl.training.Trainer;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.Pair;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Trains {@link StorePolicy} (Module B) with masked listwise cross-entropy over
 * {@code [BUY(0..23), SELL(0..22), LEAVE]} on {@code .sdec.gz} datasets.
 *
 * <p>Usage: StoreTrain [options] --data DIR
 */
public final class StoreTrain {

    /** Per-kind loss weights so natural/post-visit LEAVE stays well calibrated alongside BUY/SELL. */
    private static final float[] KIND_WEIGHTS = {
            1.0f, // buy
            1.0f, // sell
            2.0f, // leave_nat
            1.5f  // leave_post
    };

    private static void usage() {
        System.err.println("""
                usage: StoreTrain [options]
                  --data DIR         directory containing train.sdec.gz and val.sdec.gz (default runs/store-data-v2)
                  --out DIR          output directory (default runs/store-<timestamp>)
                  --gear-model PATH  optional GearScorer dir/params for the qualitative sanity probe
                  --inven-model PATH optional InvenScorer dir/params for the qualitative sanity probe
                  --probe-only PATH  skip training and run qualitative probe on existing store checkpoint
                  --device mps|cpu   (default mps)
                  --epochs N         training epochs (default 20)
                  --batch B          minibatch size (default 256)
                  --buffer N         in-memory / reservoir shuffle buffer size (default 100000)
                  --lr X             initial Adam learning rate (default 1e-3)
                  --seed S           (default 1)
                """);
        System.exit(2);
    }

    private record ParsedExample(StoreExample raw, StoreScreen screen, GearItem[] eq,
            boolean[] legalBuy, boolean[] legalSell, float weight) {}

    private record DatasetInfo(Path path, List<ParsedExample> inMemory, long count) {
        boolean streaming() { return inMemory == null; }
    }

    private static final class TrainEpochStats {
        double lossSum;
        long correct, count;
    }

    public static void main(String[] args) throws Exception {
        Path dataDir = Path.of("runs/store-data-v2");
        Path out = null, gearModel = null, invenModel = null, probeOnly = null;
        String device = "mps";
        int epochs = 20, batch = 256, bufferSize = 100_000;
        float lr = 1e-3f;
        long seed = 1;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--data" -> dataDir = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--gear-model" -> gearModel = Path.of(args[++i]);
                case "--inven-model" -> invenModel = Path.of(args[++i]);
                case "--probe-only" -> probeOnly = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--epochs" -> epochs = Integer.parseInt(args[++i]);
                case "--batch" -> batch = Integer.parseInt(args[++i]);
                case "--buffer" -> bufferSize = Integer.parseInt(args[++i]);
                case "--lr" -> lr = Float.parseFloat(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "-h", "--help" -> usage();
                default -> usage();
            }
        }
        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        if (probeOnly != null) {
            System.out.println("=== Qualitative Store Probe (" + probeOnly + ") ===");
            try (StoreController ctrl = StoreController.load(probeOnly, dev);
                 GearEvaluator ge = gearModel != null ? GearEvaluator.load(gearModel, dev) : null;
                 InvenEvaluator ie = invenModel != null ? InvenEvaluator.load(invenModel, dev) : null) {
                runSanityProbe(ctrl, ge, ie);
            }
            return;
        }
        if (bufferSize < batch) bufferSize = batch;
        if (out == null) {
            out = Path.of("runs", "store-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");

        System.out.println("loading store examples from " + dataDir + "...");
        DatasetInfo train = inspectDataset(dataDir.resolve("train.sdec.gz"), bufferSize);
        DatasetInfo val = inspectDataset(dataDir.resolve("val.sdec.gz"), Math.max(10_000, bufferSize / 2));
        System.out.printf("train: %,d examples (%s), val: %,d examples (%s)%n",
                train.count(), train.streaming() ? "streaming, buffer=" + bufferSize : "in-memory",
                val.count(), val.streaming() ? "streaming" : "in-memory");

        long totalSteps = (long) epochs * ((train.count() + batch - 1) / batch);
        Tracker lrTracker = Tracker.cosine()
                .setBaseValue(lr)
                .optFinalValue(lr * 0.05f)
                .setMaxUpdates((int) Math.max(1, Math.min(Integer.MAX_VALUE, totalSteps)))
                .build();

        try (Model model = Model.newInstance("store", dev)) {
            StorePolicy policy = new StorePolicy();
            model.setBlock(policy);
            DefaultTrainingConfig cfg = new DefaultTrainingConfig(Loss.l2Loss())
                    .optDevices(new Device[] {dev})
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(lrTracker).optClipGrad(1.0f).build());

            try (Trainer trainer = model.newTrainer(cfg);
                 PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
                trainer.initialize(
                        new Shape(1, StoreFeatureEncoder.CTX_DIM),
                        new Shape(1), new Shape(1), new Shape(1),
                        new Shape(1, StoreFeatureEncoder.MAX_WARES, StoreFeatureEncoder.WARE_DIM),
                        new Shape(1, StoreFeatureEncoder.MAX_WARES, 4),
                        new Shape(1, StoreFeatureEncoder.MAX_WARES),
                        new Shape(1, StoreFeatureEncoder.MAX_INVEN, StoreFeatureEncoder.SELL_DIM),
                        new Shape(1, StoreFeatureEncoder.MAX_INVEN, 4),
                        new Shape(1, StoreFeatureEncoder.MAX_INVEN));

                long params = 0;
                for (Pair<String, Parameter> p : policy.getParameters()) params += p.getValue().getArray().size();
                System.out.printf("StorePolicy: %,d parameters on %s, %d epochs, batch %d, lr %.1e%n",
                        params, dev, epochs, batch, lr);

                csv.println("epoch,train_loss,train_acc,val_loss,val_acc,val_buy,val_sell,val_leave_nat,val_leave_post,seconds");
                ParameterStore ps = new ParameterStore(trainer.getManager(), false);
                Random rng = new Random(seed);
                int[] perm = train.streaming() ? null : new int[train.inMemory().size()];
                if (perm != null) {
                    for (int i = 0; i < perm.length; i++) perm[i] = i;
                }

                double bestLoss = Double.POSITIVE_INFINITY;
                long t0 = System.nanoTime();
                for (int ep = 1; ep <= epochs; ep++) {
                    TrainEpochStats tr = new TrainEpochStats();
                    if (!train.streaming()) {
                        shuffle(perm, rng);
                        List<ParsedExample> data = train.inMemory();
                        for (int off = 0; off < perm.length; off += batch) {
                            int n = Math.min(batch, perm.length - off);
                            trainStep(data, perm, off, n, policy, ps, trainer, dev, tr);
                        }
                    } else {
                        trainEpochStreaming(train.path(), bufferSize, batch, rng, policy, ps, trainer, dev, tr);
                    }

                    EvalResult ev = evaluate(val, batch, policy, ps, trainer.getManager(), dev);
                    double sec = (System.nanoTime() - t0) / 1e9;
                    double trLoss = tr.lossSum / Math.max(1, tr.count);
                    double trAcc = 100.0 * tr.correct / Math.max(1, tr.count);
                    System.out.printf("ep %2d/%d  tr_loss %.4f acc %.2f%% | val_loss %.4f acc %.2f%%  buy %.2f%%  sell %.2f%%  leave(nat/post) %.1f%%/%.1f%%  (%.1fs)%n",
                            ep, epochs, trLoss, trAcc, ev.loss, ev.acc(),
                            ev.kindAcc(0), ev.kindAcc(1), ev.kindAcc(2), ev.kindAcc(3), sec);
                    csv.printf("%d,%.5f,%.3f,%.5f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f%n",
                            ep, trLoss, trAcc, ev.loss, ev.acc(),
                            ev.kindAcc(0), ev.kindAcc(1), ev.kindAcc(2), ev.kindAcc(3), sec);
                    csv.flush();

                    if (ev.loss <= bestLoss) {
                        bestLoss = ev.loss;
                        model.setProperty("Epoch", String.valueOf(ep));
                        model.save(out, "store");
                    }
                    if (ep == epochs) {
                        System.out.println("\n=== Validation breakdown (final epoch) ===");
                        ev.printReport();
                    }
                }
            }

            System.out.println("\n=== Qualitative Store Probe (best checkpoint) ===");
            try (StoreController ctrl = StoreController.load(out, dev);
                 GearEvaluator ge = gearModel != null ? GearEvaluator.load(gearModel, dev) : null;
                 InvenEvaluator ie = invenModel != null ? InvenEvaluator.load(invenModel, dev) : null) {
                runSanityProbe(ctrl, ge, ie);
            }
        }
    }

    /**
     * Loads the dataset into RAM if it has at most {@code maxInMemory} valid examples; otherwise
     * drops the buffer, counts the remaining records without parsing them, and marks the dataset
     * for constant-memory streaming.
     */
    private static DatasetInfo inspectDataset(Path file, int maxInMemory) throws IOException {
        GearCatalog gc = GearCatalog.get();
        List<ParsedExample> buf = new ArrayList<>(Math.min(maxInMemory, 16_384));
        try (StoreExampleExtractor.ExampleReader reader = StoreExampleExtractor.openReader(file)) {
            StoreExample raw;
            while (buf.size() < maxInMemory && (raw = reader.next()) != null) {
                ParsedExample pe = parseOne(raw, gc);
                if (pe != null) buf.add(pe);
            }
            if (buf.size() < maxInMemory) {
                return new DatasetInfo(file, buf, buf.size());
            }
            long count = buf.size();
            boolean more = reader.skipNext();
            if (!more) {
                return new DatasetInfo(file, buf, count);
            }
            // Larger than maxInMemory: release buffer and fast-count remaining records
            buf = null;
            count++;
            while (reader.skipNext()) count++;
            return new DatasetInfo(file, null, count);
        }
    }

    private static void trainEpochStreaming(Path file, int bufferSize, int batch, Random rng,
            StorePolicy policy, ParameterStore ps, Trainer trainer, Device dev, TrainEpochStats stats)
            throws IOException {
        GearCatalog gc = GearCatalog.get();
        List<ParsedExample> reservoir = new ArrayList<>(bufferSize);
        List<ParsedExample> batchList = new ArrayList<>(batch);
        try (StoreExampleExtractor.ExampleReader reader = StoreExampleExtractor.openReader(file)) {
            StoreExample raw;
            while (reservoir.size() < bufferSize && (raw = reader.next()) != null) {
                ParsedExample pe = parseOne(raw, gc);
                if (pe != null) reservoir.add(pe);
            }
            while ((raw = reader.next()) != null) {
                ParsedExample pe = parseOne(raw, gc);
                if (pe == null) continue;
                int idx = rng.nextInt(reservoir.size());
                batchList.add(reservoir.set(idx, pe));
                if (batchList.size() == batch) {
                    trainStep(batchList, null, 0, batchList.size(), policy, ps, trainer, dev, stats);
                    batchList.clear();
                }
            }
        }
        Collections.shuffle(reservoir, rng);
        for (ParsedExample pe : reservoir) {
            batchList.add(pe);
            if (batchList.size() == batch) {
                trainStep(batchList, null, 0, batchList.size(), policy, ps, trainer, dev, stats);
                batchList.clear();
            }
        }
        if (!batchList.isEmpty()) {
            trainStep(batchList, null, 0, batchList.size(), policy, ps, trainer, dev, stats);
            batchList.clear();
        }
    }

    private static void trainStep(List<ParsedExample> data, int[] perm, int off, int n,
            StorePolicy policy, ParameterStore ps, Trainer trainer, Device dev, TrainEpochStats stats) {
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = trainer.getManager().newSubManager(dev);
             GradientCollector gc = trainer.newGradientCollector()) {
            BatchData bd = buildBatch(data, perm, off, n, sub);
            NDArray logits = policy.forward(ps, bd.inputs, true).singletonOrThrow();
            NDArray logP = logits.logSoftmax(1);
            NDArray picked = logP.gather(bd.targets.expandDims(1), 1).squeeze(1);
            NDArray loss = picked.neg().mul(bd.weights).sum().div(bd.weights.sum());
            gc.backward(loss);
            trainer.step();

            stats.lossSum += loss.getFloat() * n;
            NDArray pred = logits.argMax(1);
            stats.correct += pred.eq(bd.targets).sum().getLong();
            stats.count += n;
        }
    }

    private static ParsedExample parseOne(StoreExample ex, GearCatalog gc) {
        StoreScreen sc = new StoreScreen(ex.storeType(), ex.wares(), ex.inven(),
                ex.quiverArrows(), ex.quiverBolts(), ex.quiverShots());
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            String s = ex.equipRaw()[i];
            GearItem g = s.isEmpty() ? GearItem.empty(GearProps.EQUIP_TO_SLOT[i]) : gc.parse(s);
            eq[i] = g != null ? g : GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        }
        boolean[] legalBuy = sc.legalBuys(ex.ctx().au());
        boolean[] legalSell = sc.legalSells(ex.ctx().cls());
        // Verify target action is legal under deterministic masks
        int tgt = ex.actionIdx();
        if (tgt < StoreFeatureEncoder.MAX_WARES && (tgt >= legalBuy.length || !legalBuy[tgt])) return null;
        if (tgt >= StoreFeatureEncoder.MAX_WARES && tgt < StoreFeatureEncoder.LEAVE_ACTION) {
            int sIdx = tgt - StoreFeatureEncoder.MAX_WARES;
            if (sIdx >= legalSell.length || !legalSell[sIdx]) return null;
        }
        float w = ex.kind() >= 0 && ex.kind() < KIND_WEIGHTS.length ? KIND_WEIGHTS[ex.kind()] : 1.0f;
        return new ParsedExample(ex, sc, eq, legalBuy, legalSell, w);
    }

    private record BatchData(NDList inputs, NDArray targets, NDArray weights) {}

    private static BatchData buildBatch(List<ParsedExample> data, int[] perm, int off, int n, NDManager m) {
        int CD = StoreFeatureEncoder.CTX_DIM;
        int W = StoreFeatureEncoder.MAX_WARES, WD = StoreFeatureEncoder.WARE_DIM;
        int M = StoreFeatureEncoder.MAX_INVEN, SD = StoreFeatureEncoder.SELL_DIM;

        float[] ctxF = new float[n * CD];
        long[] storeT = new long[n], race = new long[n], cls = new long[n];
        float[] wareF = new float[n * W * WD], wareMask = new float[n * W];
        long[] wareIds = new long[n * W * 4];
        float[] sellF = new float[n * M * SD], sellMask = new float[n * M];
        long[] sellIds = new long[n * M * 4];
        long[] targets = new long[n];
        float[] weights = new float[n];

        for (int i = 0; i < n; i++) {
            ParsedExample pe = data.get(perm != null ? perm[off + i] : off + i);
            StoreExample ex = pe.raw;
            StoreScreen sc = pe.screen;
            CharContext c = ex.ctx();
            StoreFeatureEncoder.StockSummary st = StoreFeatureEncoder.encodeContext(sc, pe.eq, c, ctxF, i * CD);
            storeT[i] = sc.storeType;
            race[i] = StoreFeatureEncoder.clampRace(c.race());
            cls[i] = StoreFeatureEncoder.clampClass(c.cls());

            for (int w = 0; w < sc.wares.size(); w++) {
                float wInv = ex.wareInvenScores() != null && w < ex.wareInvenScores().length
                        ? ex.wareInvenScores()[w] : Float.NaN;
                StoreFeatureEncoder.encodeWare(sc.wares.get(w), sc, pe.eq, c, st, ex.wareGearScores()[w], wInv,
                        wareF, (i * W + w) * WD, wareIds, (i * W + w) * 4);
                wareMask[i * W + w] = pe.legalBuy[w] ? 1f : 0f;
            }
            for (int s = 0; s < sc.inven.size(); s++) {
                float sInv = ex.sellInvenScores() != null && s < ex.sellInvenScores().length
                        ? ex.sellInvenScores()[s] : Float.NaN;
                StoreFeatureEncoder.encodeSell(sc.inven.get(s), sc, pe.eq, c, st, ex.sellGearScores()[s], sInv,
                        sellF, (i * M + s) * SD, sellIds, (i * M + s) * 4);
                sellMask[i * M + s] = pe.legalSell[s] ? 1f : 0f;
            }
            targets[i] = ex.actionIdx();
            weights[i] = pe.weight;
        }

        NDList inputs = new NDList(
                m.create(ctxF, new Shape(n, CD)),
                m.create(storeT, new Shape(n)),
                m.create(race, new Shape(n)),
                m.create(cls, new Shape(n)),
                m.create(wareF, new Shape(n, W, WD)),
                m.create(wareIds, new Shape(n, W, 4)),
                m.create(wareMask, new Shape(n, W)),
                m.create(sellF, new Shape(n, M, SD)),
                m.create(sellIds, new Shape(n, M, 4)),
                m.create(sellMask, new Shape(n, M)));
        return new BatchData(inputs, m.create(targets, new Shape(n)), m.create(weights, new Shape(n)));
    }

    private static final class EvalResult {
        double loss;
        long total, correct;
        long[] kindTot = new long[4], kindCor = new long[4];
        long[] storeTot = new long[StoreScreen.NUM_STORES], storeCor = new long[StoreScreen.NUM_STORES];
        long buyTypePredBuy, buyTypePredLeave, leavePredBuy;

        double acc() { return 100.0 * correct / Math.max(1, total); }
        double kindAcc(int k) { return 100.0 * kindCor[k] / Math.max(1, kindTot[k]); }

        void printReport() {
            System.out.printf("Overall exact action: %.2f%% (%,d / %,d), loss %.4f%n", acc(), correct, total, loss);
            System.out.println("By decision kind:");
            for (int k = 0; k < 4; k++) {
                if (kindTot[k] > 0) {
                    System.out.printf("  %-12s  %6.2f%%  (%,d / %,d)%n",
                            StoreExampleExtractor.KIND_NAMES[k], kindAcc(k), kindCor[k], kindTot[k]);
                }
            }
            System.out.printf("Confusion: buy->leave=%,d (of %,d buys), leave->buy/sell=%,d (of %,d leaves)%n",
                    buyTypePredLeave, kindTot[0], leavePredBuy, kindTot[2] + kindTot[3]);
            System.out.println("By store:");
            for (int s = 0; s < StoreScreen.NUM_STORES; s++) {
                if (storeTot[s] > 0) {
                    System.out.printf("  %-14s  %6.2f%%  (%,d / %,d)%n",
                            StoreScreen.STORE_NAMES[s], 100.0 * storeCor[s] / storeTot[s], storeCor[s], storeTot[s]);
                }
            }
        }
    }

    private static EvalResult evaluate(DatasetInfo val, int batch, StorePolicy policy,
            ParameterStore ps, NDManager root, Device dev) throws IOException {
        EvalResult ev = new EvalResult();
        double[] lossSum = {0};
        if (!val.streaming()) {
            List<ParsedExample> data = val.inMemory();
            for (int off = 0; off < data.size(); off += batch) {
                int n = Math.min(batch, data.size() - off);
                evalBatch(data, off, n, policy, ps, root, dev, ev, lossSum);
            }
        } else {
            GearCatalog gc = GearCatalog.get();
            List<ParsedExample> batchList = new ArrayList<>(batch);
            try (StoreExampleExtractor.ExampleReader reader = StoreExampleExtractor.openReader(val.path())) {
                StoreExample raw;
                while ((raw = reader.next()) != null) {
                    ParsedExample pe = parseOne(raw, gc);
                    if (pe == null) continue;
                    batchList.add(pe);
                    if (batchList.size() == batch) {
                        evalBatch(batchList, 0, batchList.size(), policy, ps, root, dev, ev, lossSum);
                        batchList.clear();
                    }
                }
            }
            if (!batchList.isEmpty()) {
                evalBatch(batchList, 0, batchList.size(), policy, ps, root, dev, ev, lossSum);
            }
        }
        ev.loss = lossSum[0] / Math.max(1, ev.total);
        return ev;
    }

    private static void evalBatch(List<ParsedExample> data, int off, int n, StorePolicy policy,
            ParameterStore ps, NDManager root, Device dev, EvalResult ev, double[] lossSum) {
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = root.newSubManager(dev)) {
            BatchData bd = buildBatch(data, null, off, n, sub);
            NDArray logits = policy.forward(ps, bd.inputs, false).singletonOrThrow();
            NDArray logP = logits.logSoftmax(1);
            NDArray nll = logP.gather(bd.targets.expandDims(1), 1).squeeze(1).neg();
            lossSum[0] += nll.mean().getFloat() * n;
            long[] preds = logits.argMax(1).toLongArray();
            for (int i = 0; i < n; i++) {
                ParsedExample pe = data.get(off + i);
                int tgt = pe.raw.actionIdx();
                int pred = (int) preds[i];
                boolean ok = pred == tgt;
                ev.total++;
                if (ok) ev.correct++;
                int k = pe.raw.kind();
                ev.kindTot[k]++;
                if (ok) ev.kindCor[k]++;
                int st = pe.screen.storeType;
                ev.storeTot[st]++;
                if (ok) ev.storeCor[st]++;
                if (k == StoreExampleExtractor.KIND_BUY && pred == StoreFeatureEncoder.LEAVE_ACTION) ev.buyTypePredLeave++;
                if ((k == StoreExampleExtractor.KIND_LEAVE_NATURAL || k == StoreExampleExtractor.KIND_LEAVE_POST)
                        && pred != StoreFeatureEncoder.LEAVE_ACTION) ev.leavePredBuy++;
            }
        }
    }

    public static int[] runSanityProbe(StoreController ctrl, GearEvaluator ge, InvenEvaluator ie) {
        angband.training.items.ItemCatalog ic = angband.training.items.ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        eq[GearProps.EQ_WEAPON] = gc.parse("a Dagger (1d4) (+0,+0)   1.2 lb");
        eq[GearProps.EQ_LIGHT] = gc.parse("a Wooden Torch (4500 turns)   2.2 lb");

        int[] tally = {0, 0}; // passed, total

        // Scenario 1: Alchemy Shop, L1 Warrior with 340 AU and 0 Phase Door / 0 CLW
        List<Ware> alchWares = List.of(
                ware('a', "40 Potions of Cure Light Wounds", 40, 0.4f, 20, ic, gc),
                ware('c', "7 Potions of Cure Critical Wounds", 7, 0.4f, 200, ic, gc),
                ware('m', "40 Scrolls of Phase Door", 40, 0.5f, 15, ic, gc),
                ware('u', "40 Scrolls of Word of Recall", 40, 0.5f, 125, ic, gc));
        CharContext w1 = new CharContext(0, 0, 1, 0, 0, 20, 0, 340, false, 18, 10, 10, 16, 16, true, 10f);
        StoreScreen alchEmpty = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, List.of(), 0, 0, 0);
        StoreController.Decision d1 = ctrl.choose(alchEmpty, eq, w1, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("1. Alchemy (L1, 340 AU, empty pack): " + d1);
        check(tally, "Alchemy empty pack -> BUY (not LEAVE)", d1.action() == StoreController.Action.BUY);

        // Scenario 2: Same Alchemy Shop after stocking 5 CLW & 8 Phase Door, now 80 AU -> LEAVE (do not sell essential CLW!)
        List<InvEntry> stocked = List.of(
                inv('a', "7 Rations of Food", 7, 5.6f, ic, gc),
                inv('b', "5 Potions of Cure Light Wounds", 5, 2.0f, ic, gc),
                inv('c', "8 Scrolls of Phase Door", 8, 4.0f, ic, gc));
        CharContext w1Stocked = new CharContext(0, 0, 1, 0, 0, 20, 0, 80, false, 18, 10, 10, 16, 16, true, 20f);
        StoreScreen alchDone = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, stocked, 0, 0, 0);
        StoreController.Decision d2 = ctrl.choose(alchDone, eq, w1Stocked, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("2. Alchemy (L1, 80 AU, stocked 5 CLW + 8 Phase Door): " + d2);
        check(tally, "Alchemy L1 stocked -> does NOT sell CLW/Phase Door", d2.action() != StoreController.Action.SELL);

        // Scenario 3: Alchemy L2 (MHP 45) holding only 1 Neutralize Poison + 3 CLW -> must NOT sell either!
        List<InvEntry> earlyEssentials = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc),
                inv('c', "a Potion of Neutralize Poison", 1, 0.4f, ic, gc),
                inv('d', "5 Scrolls of Phase Door", 5, 2.5f, ic, gc));
        CharContext w2 = new CharContext(0, 0, 2, 0, 2, 45, 0, 80, false, 18, 10, 10, 16, 16, true, 18f);
        StoreScreen alchEarly = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, earlyEssentials, 0, 0, 0);
        StoreController.Decision d3 = ctrl.choose(alchEarly, eq, w2, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("3. Alchemy (L2, 80 AU, 3 CLW + 1 Neutralize Poison): " + d3);
        check(tally, "Alchemy L2 -> protects Neutralize Poison & CLW (no SELL)", d3.action() != StoreController.Action.SELL);

        // Scenario 4: Alchemy L25 (MHP 320) holding 6 CCW + 2 !Healing + obsolete CLW + Potion of Poison -> SELL junk
        List<InvEntry> midJunk = List.of(
                inv('a', "5 Rations of Food", 5, 4.0f, ic, gc),
                inv('b', "3 Potions of Cure Light Wounds", 3, 1.2f, ic, gc),
                inv('c', "2 Potions of Poison", 2, 0.8f, ic, gc),
                inv('d', "6 Potions of Cure Critical Wounds", 6, 2.4f, ic, gc),
                inv('e', "2 Potions of Healing", 2, 0.8f, ic, gc),
                inv('f', "6 Scrolls of Phase Door", 6, 3.0f, ic, gc),
                inv('g', "3 Scrolls of Word of Recall", 3, 1.5f, ic, gc));
        CharContext w25 = new CharContext(0, 0, 25, 0, 25, 320, 0, 5000, false, 20, 12, 12, 18, 19, true, 60f);
        StoreScreen alchMid = new StoreScreen(StoreScreen.STORE_ALCHEMY, alchWares, midJunk, 0, 0, 0);
        StoreController.Decision d4 = ctrl.choose(alchMid, eq, w25, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("4. Alchemy (L25, MHP 320, 6 CCW + 2 !Healing + 3 CLW + 2 Poison): " + d4);
        check(tally, "Alchemy L25 -> sells obsolete CLW or Poison (never CCW/!Healing)",
                d4.action() == StoreController.Action.SELL && (d4.letter() == 'b' || d4.letter() == 'c'));

        // Scenario 5: General Store with 0 food, no cloak -> BUY
        List<Ware> genWares = List.of(
                ware('h', "40 Rations of Food", 40, 0.8f, 3, ic, gc),
                ware('n', "40 Wooden Torches (5000 turns)", 40, 2.2f, 6, ic, gc),
                ware('o', "40 Cloaks [1,+0]", 40, 1.0f, 6, ic, gc),
                ware('v', "40 Arrows (1d4) (+0,+0)", 40, 0.2f, 1, ic, gc));
        StoreScreen genEmpty = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, List.of(), 0, 0, 0);
        StoreController.Decision d5 = ctrl.choose(genEmpty, eq, w1, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("5. General Store (L1, 340 AU, 0 food, no cloak): " + d5);
        check(tally, "General Store empty -> BUY", d5.action() == StoreController.Action.BUY);

        // Scenario 6: General Store stocked at equilibrium (6 food + 5 torches + cloak) -> LEAVE (zero torch/ration spam!)
        eq[GearProps.EQ_BACK] = gc.parse("a Cloak [1,+0]   1.0 lb");
        List<InvEntry> genStocked = List.of(
                inv('a', "6 Rations of Food", 6, 4.8f, ic, gc),
                inv('b', "5 Wooden Torches (5000 turns)", 5, 11.0f, ic, gc));
        StoreScreen genDone = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, genStocked, 0, 0, 0);
        StoreController.Decision d6 = ctrl.choose(genDone, eq, w1Stocked, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("6. General Store (L1, 80 AU, 6 food + 5 torches + cloak): " + d6);
        check(tally, "General Store stocked (6 food + 5 torches + cloak) -> LEAVE",
                d6.action() == StoreController.Action.LEAVE);

        // Scenario 7: General Store with Phial of Galadriel (NO_FUEL) + 6 food -> LEAVE (never buy torches!)
        GearItem[] phialEq = eq.clone();
        phialEq[GearProps.EQ_LIGHT] = gc.parse("the Phial of Galadriel   1.0 lb");
        List<InvEntry> phialInv = List.of(inv('a', "6 Rations of Food", 6, 4.8f, ic, gc));
        StoreScreen genPhial = new StoreScreen(StoreScreen.STORE_GENERAL, genWares, phialInv, 0, 0, 0);
        StoreController.Decision d7 = ctrl.choose(genPhial, phialEq, w1Stocked, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("7. General Store (Phial of Galadriel, 6 food, 0 torches): " + d7);
        check(tally, "General Store Phial -> LEAVE (no torches)", d7.action() == StoreController.Action.LEAVE);

        // Scenario 8: Armoury with 20 AU and 0 food -> TownMemory reserves gold for food -> LEAVE!
        List<Ware> armWares = List.of(ware('a', "Hard Leather Armour (-1) [6,+0]", 1, 10.0f, 18, ic, gc));
        CharContext wPoor = new CharContext(0, 0, 1, 0, 0, 20, 0, 20, false, 18, 10, 10, 16, 16, true, 10f);
        StoreScreen armPoor = new StoreScreen(StoreScreen.STORE_ARMOR, armWares, List.of(), 0, 0, 0);
        StoreController.Decision d8 = ctrl.choose(armPoor, eq, wPoor, ge, ie, new TownMemory(), 0L, 0, 0f);
        System.out.println("8. Armoury (L1, 20 AU, 0 food, 18 AU armor): " + d8);
        check(tally, "Armoury with 20 AU & 0 food -> reserves food gold (LEAVE)",
                d8.action() == StoreController.Action.LEAVE);

        System.out.printf("Sanity probes: %d/%d PASS%n", tally[0], tally[1]);
        return tally;
    }

    private static void check(int[] tally, String label, boolean ok) {
        tally[1]++;
        if (ok) tally[0]++;
        System.out.printf("  [%s] %s%n", ok ? "PASS" : "FAIL", label);
    }

    private static Ware ware(char l, String d, int cnt, float wt, int p,
            angband.training.items.ItemCatalog ic, GearCatalog gc) {
        return new Ware(l, d, cnt, wt, p, ic.parse(d), gc.parse(d));
    }

    private static InvEntry inv(char l, String d, int cnt, float wt,
            angband.training.items.ItemCatalog ic, GearCatalog gc) {
        return new InvEntry(l, d, cnt, wt, ic.parse(d), gc.parse(d));
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
}
