package angband.training.bc;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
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
import angband.training.rl.ValueHead;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Trains {@link BcPolicyV2} to reproduce the Borg's key sequences with cosine LR decay,
 * action-importance weighting, and death-tail trimming.
 *
 * <p>Usage: BcTrain [options] traces-or-dirs... (see {@link #usage()}). Writes metrics.csv,
 * train.log-style output on stdout and checkpoints bc-NNNN.params to the output directory.
 */
public final class BcTrain {

    private static final long FIXED_VAL_SEED = 1337L;
    private static final long FIXED_SELFPLAY_VAL_SEED = 2674L;

    private static void usage() {
        System.err.println("""
                usage: BcTrain [options] <trace files or directories>...
                  --out DIR                 output directory (default runs/bc-<timestamp>)
                  --device mps|cpu          (default mps)
                  --decisions N             stop after N more training decisions (default 250000000)
                  --total-decisions N       total schedule horizon for cosine LR decay (default = decisions + resumed)
                  --lanes B                 parallel trace streams per batch (default 32)
                  --steps T                 decisions per lane per batch / BPTT length (default 64)
                  --lr X                    peak Adam learning rate (default 3e-4)
                  --min-lr X                minimum cosine learning rate (default 1e-5; set == lr for fixed)
                  --warmup-batches N        linear warmup batches from 0 to peak lr (default 1000)
                  --death-tail N            drop last N decisions before each Borg death (default 50; 0 disables)
                  --no-loop-filter          disable BorgLoopFilter (time-advancing rest/tunnel/repeat loop filter)
                  --early-frac F            fraction of lanes dedicated to early-game lives (default 0.20; 0 disables)
                  --early-max-lev L         max character level for early-game lanes (default 8)
                  --early-min-depth D       min maxDepth a life must reach for early-game lanes (default 5; 0 = all)
                  --ema-decay D             per-batch EMA weight decay saved as bc-ema-NNNN.params (default 0.9995; 0 disables)
                  --ema-every N             batches between EMA updates (default 10)
                  --non-move-weight W       loss weight for non-movement/multi-key decisions (default 1.0)
                  --danger-mult M           extra loss multiplier when low HP or bad status (default 1.0)
                  --log-every N             batches between log lines (default 50)
                  --val-every N             batches between validation runs (default 1000)
                  --val-batches N           batches per validation run (default 50)
                  --val-percent P           files held out for validation (default 5)
                  --save-every N            batches between checkpoints (default 2000)
                  --resume DIR              load the latest bc-*.params (and val-*.params) from DIR first and continue
                                            its batch numbering (checkpoints, metrics.csv, cosine LR schedule)
                  --init-from DIR|FILE      initialize live weights & EMA from DIR (prefers bc-ema-*.params)
                                            or a .params file, starting a fresh fine-tune at batch 0
                  --selfplay-dir PATH       Phase 4B self-play trace file or directory (repeatable); loads aligned
                                            .rlw sidecars and mixes into dedicated lanes (no DeathTailFilter)
                  --selfplay-frac F         fraction of lanes dedicated to self-play traces (default 0.25 when
                                            --selfplay-dir is given, else 0.0)
                  --selfplay-val-percent P  self-play files held out for val_selfplay metric (default 10)
                  --rl-mode rest|awr        Phase 4B weighting mode on self-play lanes (default rest):
                                            rest = precomputed floor-visit ReST weights from .rlw;
                                            awr  = train scalar ValueHead V(s) and weight by exp((R_t - V(s_t)) / beta)
                  --awr-beta X              AWR temperature beta (default 1.5)
                  --awr-max-weight X        maximum AWR weight clip w_max (default 5.0)
                  --value-lr X              Adam learning rate for ValueHead in awr mode (default 3e-4)
                  --value-warmup-batches N  batches to calibrate ValueHead using ReST weights before AWR (default 500)
                  --value-huber-delta X     Huber loss delta for ValueHead (default 5.0)
                  --seed S                  (default 1)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        String device = "mps";
        long decisions = 250_000_000L;
        long totalDecisions = -1L;
        int lanes = 32, steps = 64, logEvery = 50, valEvery = 1000, valBatches = 50, valPercent = 5, saveEvery = 2000;
        int warmupBatches = 1000;
        int deathTail = BatchLoader.DEFAULT_DEATH_TAIL;
        boolean filterLoops = true;
        float earlyFrac = BatchLoader.DEFAULT_EARLY_FRAC;
        int earlyMaxLev = BatchLoader.DEFAULT_EARLY_MAX_LEV;
        int earlyMinDepth = BatchLoader.DEFAULT_EARLY_MIN_DEPTH;
        double emaDecay = 0.9995;
        int emaEvery = 10;
        float lr = 3e-4f, minLr = 1e-5f;
        float nonMoveWeight = BatchLoader.DEFAULT_NON_MOVE_WEIGHT;
        float dangerMult = BatchLoader.DEFAULT_DANGER_MULT;
        float selfplayFrac = -1f;
        int selfplayValPercent = 10;
        String rlMode = "rest";
        float awrBeta = 1.5f;
        float awrMaxWeight = 5.0f;
        float valueLr = 3e-4f;
        int valueWarmupBatches = 500;
        float valueHuberDelta = 5.0f;
        long seed = 1;
        Path out = null, resume = null, initFrom = null;
        List<Path> roots = new ArrayList<>();
        List<Path> selfplayRoots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--decisions" -> decisions = Long.parseLong(args[++i].replace("_", ""));
                case "--total-decisions" -> totalDecisions = Long.parseLong(args[++i].replace("_", ""));
                case "--lanes" -> lanes = Integer.parseInt(args[++i]);
                case "--steps" -> steps = Integer.parseInt(args[++i]);
                case "--lr" -> lr = Float.parseFloat(args[++i]);
                case "--min-lr" -> minLr = Float.parseFloat(args[++i]);
                case "--warmup-batches" -> warmupBatches = Integer.parseInt(args[++i]);
                case "--death-tail" -> deathTail = Integer.parseInt(args[++i]);
                case "--no-loop-filter" -> filterLoops = false;
                case "--early-frac" -> earlyFrac = Float.parseFloat(args[++i]);
                case "--early-max-lev" -> earlyMaxLev = Integer.parseInt(args[++i]);
                case "--early-min-depth" -> earlyMinDepth = Integer.parseInt(args[++i]);
                case "--ema-decay" -> emaDecay = Double.parseDouble(args[++i]);
                case "--ema-every" -> emaEvery = Integer.parseInt(args[++i]);
                case "--non-move-weight" -> nonMoveWeight = Float.parseFloat(args[++i]);
                case "--danger-mult" -> dangerMult = Float.parseFloat(args[++i]);
                case "--log-every" -> logEvery = Integer.parseInt(args[++i]);
                case "--val-every" -> valEvery = Integer.parseInt(args[++i]);
                case "--val-batches" -> valBatches = Integer.parseInt(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--save-every" -> saveEvery = Integer.parseInt(args[++i]);
                case "--resume" -> resume = Path.of(args[++i]);
                case "--init-from" -> initFrom = Path.of(args[++i]);
                case "--selfplay-dir" -> selfplayRoots.add(Path.of(args[++i]));
                case "--selfplay-frac" -> selfplayFrac = Float.parseFloat(args[++i]);
                case "--selfplay-val-percent" -> selfplayValPercent = Integer.parseInt(args[++i]);
                case "--rl-mode" -> rlMode = args[++i].toLowerCase();
                case "--awr-beta" -> awrBeta = Float.parseFloat(args[++i]);
                case "--awr-max-weight" -> awrMaxWeight = Float.parseFloat(args[++i]);
                case "--value-lr" -> valueLr = Float.parseFloat(args[++i]);
                case "--value-warmup-batches" -> valueWarmupBatches = Integer.parseInt(args[++i]);
                case "--value-huber-delta" -> valueHuberDelta = Float.parseFloat(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    if (args[i].startsWith("--")) usage();
                    roots.add(Path.of(args[i]));
                }
            }
        }
        if (roots.isEmpty() && selfplayRoots.isEmpty()) usage();
        if (resume != null && initFrom != null) {
            throw new IllegalArgumentException("--resume and --init-from are mutually exclusive");
        }
        if (!"rest".equals(rlMode) && !"awr".equals(rlMode)) {
            throw new IllegalArgumentException("unknown --rl-mode '" + rlMode + "' (expected rest or awr)");
        }
        if (selfplayFrac < 0f) {
            selfplayFrac = selfplayRoots.isEmpty() ? 0.0f : (roots.isEmpty() ? 1.0f : 0.15f);
        }
        if (out == null) {
            out = Path.of("runs", "bc-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        long firstBatch = resume == null ? 0 : latestBatch(resume);
        boolean csvHeader = firstBatch == 0 || Files.notExists(out.resolve("metrics.csv"));
        seed += firstBatch;

        List<Path> all = roots.isEmpty() ? List.of() : BatchLoader.findTraces(roots);
        List<Path> trainFiles = BatchLoader.split(all, false, valPercent);
        List<Path> valFiles = BatchLoader.split(all, true, valPercent);
        List<Path> allSelfplay = selfplayRoots.isEmpty() ? List.of() : BatchLoader.findTraces(selfplayRoots);
        List<Path> selfplayTrainFiles = BatchLoader.splitByPath(allSelfplay, false, selfplayValPercent);
        List<Path> selfplayValFiles = BatchLoader.splitByPath(allSelfplay, true, selfplayValPercent);
        if (trainFiles.isEmpty() && selfplayTrainFiles.isEmpty()) {
            throw new IllegalArgumentException("no training trace files under " + roots + " / " + selfplayRoots);
        }
        boolean awrMode = "awr".equals(rlMode) && !selfplayTrainFiles.isEmpty();

        StringBuilder runTxt = new StringBuilder();
        runTxt.append("args: ").append(String.join(" ", args)).append('\n')
                .append("policy: BcPolicyV2 (hidden=").append(BcPolicyV2.HIDDEN)
                .append(", decoder=").append(BcPolicyV2.DECODER)
                .append(", stats=").append(ObservationEncoder.STATS)
                .append(awrMode ? ", rl=awr" : (!allSelfplay.isEmpty() ? ", rl=rest" : ""))
                .append(")\n")
                .append("train files (").append(trainFiles.size()).append("):\n").append(join(trainFiles))
                .append("validation files (").append(valFiles.size()).append("):\n").append(join(valFiles));
        if (!allSelfplay.isEmpty()) {
            runTxt.append("selfplay train files (").append(selfplayTrainFiles.size()).append("):\n").append(join(selfplayTrainFiles))
                    .append("selfplay validation files (").append(selfplayValFiles.size()).append("):\n").append(join(selfplayValFiles));
        }
        Files.writeString(out.resolve("run.txt"), runTxt.toString(),
                StandardOpenOption.CREATE, resume == null ? StandardOpenOption.TRUNCATE_EXISTING : StandardOpenOption.APPEND,
                StandardOpenOption.WRITE);

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        long batchSize = (long) lanes * steps;
        long batches = (decisions + batchSize - 1) / batchSize;
        long totalBatches = totalDecisions > 0
                ? (totalDecisions + batchSize - 1) / batchSize
                : (firstBatch + batches);
        CosineSchedule schedule = new CosineSchedule(firstBatch, warmupBatches, totalBatches, lr, minLr);

        System.out.printf("BcPolicyV2 on %s, %d train / %d val offline (+ %d/%d selfplay @ %.0f%%, mode=%s), %,d batches of %dx%d, lr %.1e->%.1e (warmup %,d, total %,d batches), ema %.5f/%d, early %.0f%% (lv<=%d, d>=%d), loopFilter=%s, output %s%n",
                dev, trainFiles.size(), valFiles.size(), selfplayTrainFiles.size(), selfplayValFiles.size(),
                selfplayFrac * 100f, allSelfplay.isEmpty() ? "bc" : rlMode, batches, lanes, steps, lr, minLr,
                warmupBatches, totalBatches, emaDecay, emaEvery, earlyFrac * 100f, earlyMaxLev, earlyMinDepth,
                filterLoops, out);
        if (awrMode) {
            System.out.printf("  AWR critic: ValueHead(768->%d->1), value-lr %.1e, warmup %,d batches, beta %.2f, max-w %.2f, huber %.1f%n",
                    ValueHead.HIDDEN, valueLr, valueWarmupBatches, awrBeta, awrMaxWeight, valueHuberDelta);
        }

        try (Model model = Model.newInstance("bc", dev);
             Model valModel = awrMode ? Model.newInstance("val", dev) : null) {
            BcPolicyV2 policy = new BcPolicyV2();
            if (awrMode) policy.setReturnContext(true);
            model.setBlock(policy);
            if (resume != null) {
                model.load(resume, "bc", Map.of("epoch", String.valueOf(firstBatch)));
                String loaded = model.getProperty("Epoch");
                if (!String.valueOf(firstBatch).equals(loaded)) {
                    throw new IllegalStateException("expected batch " + firstBatch + " from " + resume + ", got " + loaded);
                }
                String widened = policy.wasWidenedFromLegacy35() ? " (widened stats 35->38)" : "";
                System.out.println("resumed from " + resume + " batch " + loaded + widened);
            } else if (initFrom != null) {
                String desc = loadInitWeights(model, initFrom);
                System.out.println("initialized weights (fresh batch 0 + EMA) from " + desc);
            }
            if (valModel != null) {
                valModel.setBlock(new ValueHead());
                if (resume != null) {
                    long valBatch = latestBatchOrNone(resume, "val");
                    if (valBatch >= 0) {
                        valModel.load(resume, "val", Map.of("epoch", String.valueOf(valBatch)));
                        System.out.println("resumed ValueHead from " + resume + " batch " + valBatch);
                    }
                }
            }
            DefaultTrainingConfig config = new DefaultTrainingConfig(Loss.l2Loss()) // loss computed below
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(schedule).optClipGrad(1f).build())
                    .optDevices(new Device[] {dev});
            DefaultTrainingConfig valConfig = awrMode
                    ? new DefaultTrainingConfig(Loss.l2Loss())
                            .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(valueLr)).optClipGrad(1f).build())
                            .optDevices(new Device[] {dev})
                    : null;
            try (Trainer trainer = model.newTrainer(config);
                    Trainer valTrainer = valModel != null ? valModel.newTrainer(valConfig) : null;
                    PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv"),
                            StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                            csvHeader ? StandardOpenOption.TRUNCATE_EXISTING : StandardOpenOption.APPEND))) {
                trainer.initialize(BcPolicyV2.initShapes(lanes, steps));
                if (valTrainer != null) {
                    valTrainer.initialize(ValueHead.initShapes());
                }
                long params = 0;
                for (Pair<String, Parameter> p : model.getBlock().getParameters()) params += p.getValue().getArray().size();
                if (valModel != null) {
                    long vParams = 0;
                    for (Pair<String, Parameter> p : valModel.getBlock().getParameters()) vParams += p.getValue().getArray().size();
                    System.out.printf("parameters: %,d (+ %,d ValueHead)%n", params, vParams);
                } else {
                    System.out.printf("parameters: %,d%n", params);
                }
                EmaWeights ema = emaDecay > 0 ? EmaWeights.init(model, resume, firstBatch, emaDecay) : null;
                if (csvHeader) csv.println("batch,decisions,split,loss,token_acc,action_acc,first_key_acc,decisions_per_s");

                NDManager root = trainer.getManager();
                Metrics m = new Metrics();
                float maxLogW = (float) Math.log(Math.max(1.01f, awrMaxWeight));
                long start = System.nanoTime(), lastLog = start;
                try (Lanes train = new Lanes(root, lanes);
                        BatchLoader loader = new BatchLoader(trainFiles, selfplayTrainFiles, selfplayFrac, lanes, steps, seed,
                                BatchLoader.DEFAULT_MAX_FROZEN_RUN, deathTail, nonMoveWeight, dangerMult,
                                filterLoops, earlyFrac, earlyMaxLev, earlyMinDepth, 4)) {
                    long lastBatch = firstBatch + batches;
                    for (long b = firstBatch + 1; b <= lastBatch; b++) {
                        Batch batch = loader.next();
                        try (NDManager sub = root.newSubManager()) {
                            NDList nd = BatchTensors.toNDList(sub, batch);
                            int len = maxActionLength(batch);
                            NDArray actionIn = nd.get(BatchTensors.ACTION_IN).get(":, :, :" + len);
                            NDArray target = nd.get(BatchTensors.ACTION_OUT).get(":, :, :" + len);
                            NDArray actionMask = nd.get(BatchTensors.ACTION_MASK);
                            NDArray baseWeight = nd.get(BatchTensors.ACTION_WEIGHT);
                            NDArray rlRet = nd.get(BatchTensors.RL_RETURN);
                            NDArray rlVMask = nd.get(BatchTensors.RL_VALUE_MASK);
                            NDList outputs;
                            NDArray stats;
                            NDArray detCtx = null;
                            float spWeightSum = 0f, spActiveSum = 0f, spTotalSum = 0f;
                            try (GradientCollector gc = trainer.newGradientCollector()) {
                                outputs = trainer.forward(BcPolicyV2.inputs(nd, actionIn, train.h(sub), train.c(sub)));
                                NDArray effWeight = baseWeight;
                                if (valTrainer != null) {
                                    detCtx = outputs.get(3).stopGradient();
                                    if (b > valueWarmupBatches) {
                                        NDArray predV = valTrainer.evaluate(new NDList(detCtx))
                                                .singletonOrThrow().reshape(lanes, steps).stopGradient();
                                        // Batch-normalize advantages on valid self-play steps so awrBeta is scale-invariant.
                                        NDArray vCount = rlVMask.sum().maximum(1f);
                                        NDArray adv = rlRet.sub(predV);
                                        NDArray advMean = adv.mul(rlVMask).sum().div(vCount);
                                        NDArray advCent = adv.sub(advMean).mul(rlVMask);
                                        NDArray advStd = advCent.mul(advCent).sum().div(vCount).sqrt().maximum(0.5f);
                                        NDArray advNorm = advCent.div(advStd);
                                        NDArray rawAwr = advNorm.div(awrBeta).clip(-6f, maxLogW).exp().clip(0f, awrMaxWeight);
                                        // Gate on baseWeight > 0 so fatal-floor & frozen steps stay masked, then cap
                                        // mean self-play weight <= 1.0 so selfplayFrac accurately bounds gradient share.
                                        NDArray spActive = baseWeight.gt(0f).toType(DataType.FLOAT32, false)
                                                .mul(actionMask).mul(rlVMask);
                                        NDArray awrMasked = rawAwr.mul(spActive);
                                        NDArray meanSpW = awrMasked.sum().div(vCount).maximum(1.0f);
                                        NDArray awrNorm = awrMasked.div(meanSpW);
                                        NDArray keepOffline = rlVMask.mul(-1f).add(1f);
                                        effWeight = baseWeight.mul(keepOffline).add(awrNorm);
                                    } else {
                                        // Warmup (ReST): cap mean self-play weight <= 1.0 against offline anchor.
                                        NDArray vCount = rlVMask.sum().maximum(1f);
                                        NDArray spW = baseWeight.mul(rlVMask);
                                        NDArray meanSpW = spW.sum().div(vCount).maximum(1.0f);
                                        NDArray keepOffline = rlVMask.mul(-1f).add(1f);
                                        effWeight = baseWeight.mul(keepOffline).add(spW.div(meanSpW));
                                    }
                                } else if (!selfplayTrainFiles.isEmpty()) {
                                    // Pure ReST: normalize self-play lane mean weight <= 1.0 so offline anchor isn't drowned out.
                                    NDArray vCount = rlVMask.sum().maximum(1f);
                                    NDArray spW = baseWeight.mul(rlVMask);
                                    NDArray meanSpW = spW.sum().div(vCount).maximum(1.0f);
                                    NDArray keepOffline = rlVMask.mul(-1f).add(1f);
                                    effWeight = baseWeight.mul(keepOffline).add(spW.div(meanSpW));
                                }
                                if (!selfplayTrainFiles.isEmpty()) {
                                    NDArray spEff = effWeight.stopGradient().mul(rlVMask);
                                    spWeightSum = spEff.sum().getFloat();
                                    spActiveSum = spEff.gt(0f).toType(DataType.FLOAT32, false).sum().getFloat();
                                    spTotalSum = rlVMask.sum().getFloat();
                                }
                                NDArray[] lossAndStats = loss(outputs.get(0), target, actionMask, effWeight);
                                gc.backward(lossAndStats[0]);
                                stats = lossAndStats[1];
                            }
                            trainer.step();
                            train.update(outputs.get(1), outputs.get(2));
                            m.add(stats.toFloatArray());
                            m.addSelfplay(spWeightSum, spActiveSum, spTotalSum);
                            m.decisions += batch.size();

                            if (valTrainer != null && detCtx != null) {
                                float[] vStats;
                                try (GradientCollector vgc = valTrainer.newGradientCollector()) {
                                    NDArray predV = valTrainer.forward(new NDList(detCtx))
                                            .singletonOrThrow().reshape(lanes, steps);
                                    NDArray[] vLoss = ValueHead.huberLoss(predV, rlRet, rlVMask, valueHuberDelta);
                                    vgc.backward(vLoss[0]);
                                    vStats = vLoss[1].toFloatArray();
                                }
                                valTrainer.step();
                                m.addValue(vStats);
                            }
                        }
                        if (ema != null && (b % emaEvery == 0 || b == lastBatch)) {
                            ema.update(model, b);
                        }

                        if (b % logEvery == 0 || b == lastBatch) {
                            long now = System.nanoTime();
                            double rate = m.decisions * 1e9 / (now - lastLog);
                            long done = b * batchSize;
                            float curLr = schedule.atGlobalStep(b);
                            String spStr = !selfplayTrainFiles.isEmpty()
                                    ? String.format("  sp_w %.2f(%.0f%%)", m.spMeanWeight(), m.spActivePct()) : "";
                            String vStr = awrMode ? String.format("  vloss %.3f%s", m.valueLoss(),
                                    b <= valueWarmupBatches ? "(warm)" : "") : "";
                            System.out.printf("batch %,d  decisions %,d  loss %.4f  token %.4f  action %.4f  first-key %.4f%s%s"
                                            + "  lr %.2e  %,.0f dec/s  epoch %d  rss %.1fG  %s%n",
                                    b, done, m.loss(), m.tokenAcc(), m.actionAcc(), m.firstAcc(), spStr, vStr,
                                    curLr, rate, loader.epoch(), rssGb(), elapsed(start));
                            csv.printf("%d,%d,train,%.5f,%.5f,%.5f,%.5f,%.0f%n", b, done, m.loss(), m.tokenAcc(),
                                    m.actionAcc(), m.firstAcc(), rate);
                            csv.flush();
                            m = new Metrics();
                            lastLog = now;
                        }
                        if ((!valFiles.isEmpty() || !selfplayValFiles.isEmpty()) && (b % valEvery == 0 || b == lastBatch)) {
                            if (!valFiles.isEmpty()) {
                                // Fixed seed & fresh loader/LSTM state so every checkpoint and run
                                // validates on the exact same held-out offline slices.
                                try (Lanes val = new Lanes(root, lanes);
                                        BatchLoader valLoader = new BatchLoader(valFiles, lanes, steps, FIXED_VAL_SEED,
                                                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 0, 1.0f, 1.0f,
                                                false, 0.0f, earlyMaxLev, 0, 4)) {
                                    Metrics v = ema != null
                                            ? ema.validate(dev, valLoader, val, valBatches)
                                            : validate(trainer, valLoader, val, valBatches);
                                    System.out.printf("  validation%s  loss %.4f  token %.4f  action %.4f  first-key %.4f%n",
                                            ema != null ? " (ema)" : "", v.loss(), v.tokenAcc(), v.actionAcc(), v.firstAcc());
                                    csv.printf("%d,%d,val,%.5f,%.5f,%.5f,%.5f,%n", b, b * batchSize, v.loss(),
                                            v.tokenAcc(), v.actionAcc(), v.firstAcc());
                                }
                            }
                            if (!selfplayValFiles.isEmpty()) {
                                int sBatches = Math.min(valBatches, 25);
                                try (Lanes spVal = new Lanes(root, lanes);
                                        BatchLoader spValLoader = new BatchLoader(List.of(), selfplayValFiles, 1.0f,
                                                lanes, steps, FIXED_SELFPLAY_VAL_SEED, BatchLoader.DEFAULT_MAX_FROZEN_RUN, 0,
                                                1.0f, 1.0f, false, 0.0f, earlyMaxLev, 0, 4)) {
                                    Metrics sv = ema != null
                                            ? ema.validate(dev, spValLoader, spVal, sBatches)
                                            : validate(trainer, spValLoader, spVal, sBatches);
                                    System.out.printf("  validation-selfplay%s  loss %.4f  token %.4f  action %.4f  first-key %.4f%n",
                                            ema != null ? " (ema)" : "", sv.loss(), sv.tokenAcc(), sv.actionAcc(), sv.firstAcc());
                                    csv.printf("%d,%d,val_selfplay,%.5f,%.5f,%.5f,%.5f,%n", b, b * batchSize, sv.loss(),
                                            sv.tokenAcc(), sv.actionAcc(), sv.firstAcc());
                                }
                            }
                            csv.flush();
                            lastLog = System.nanoTime();
                        }
                        if (b % saveEvery == 0 || b == lastBatch) {
                            model.setProperty("Epoch", String.valueOf(b));
                            model.save(out, "bc");
                            System.out.println("  saved " + out.resolve(String.format("bc-%04d.params", b)));
                            if (ema != null) {
                                ema.save(out, b);
                                System.out.println("  saved " + out.resolve(String.format("bc-ema-%04d.params", b)));
                            }
                            if (valModel != null) {
                                valModel.setProperty("Epoch", String.valueOf(b));
                                valModel.save(out, "val");
                                System.out.println("  saved " + out.resolve(String.format("val-%04d.params", b)));
                            }
                            System.out.println("  loader: " + loader.filterReport());
                            lastLog = System.nanoTime();
                        }
                    }
                }
                System.out.println("done in " + elapsed(start));
            }
        }
    }

    private static Metrics validate(Trainer trainer, BatchLoader loader, Lanes state, int batches) {
        Metrics m = new Metrics();
        for (int k = 0; k < batches; k++) {
            Batch batch = loader.next();
            try (NDManager sub = trainer.getManager().newSubManager()) {
                NDList nd = BatchTensors.toNDList(sub, batch);
                int len = maxActionLength(batch);
                NDArray actionIn = nd.get(BatchTensors.ACTION_IN).get(":, :, :" + len);
                NDArray target = nd.get(BatchTensors.ACTION_OUT).get(":, :, :" + len);
                NDList outputs = trainer.evaluate(BcPolicyV2.inputs(nd, actionIn, state.h(sub), state.c(sub)));
                // Validation uses unweighted actionMask so metrics stay comparable across runs.
                NDArray mask = nd.get(BatchTensors.ACTION_MASK);
                m.add(loss(outputs.get(0), target, mask, mask)[1].toFloatArray());
                state.update(outputs.get(1), outputs.get(2));
            }
        }
        return m;
    }

    /**
     * Weighted masked token cross-entropy. Optimization loss uses {@code actionWeight} (upweighting
     * non-movement and danger decisions); reported {@code stats} are unweighted cross-entropy and
     * accuracies so train/val metrics stay directly comparable.
     *
     * <p>Returns {@code {weightedLoss, stats}} where stats (no gradient) is
     * {@code [unweightedLossSum, tokens, correctTokens, actions, correctActions, correctFirstKeys]}.
     */
    static NDArray[] loss(NDArray logits, NDArray target, NDArray actionMask, NDArray actionWeight) {
        NDArray notPad = target.neq(ActionCodec.PAD).toType(DataType.FLOAT32, false);
        NDArray tokenMask = notPad.mul(actionMask.expandDims(-1));
        NDArray tokenWeight = notPad.mul(actionWeight.expandDims(-1));
        NDArray picked = logits.logSoftmax(-1).gather(target.expandDims(-1), -1).squeeze(-1);

        NDArray weightedLoss = picked.mul(tokenWeight).sum().neg().div(tokenWeight.sum().maximum(1));

        NDArray tokens = tokenMask.sum();
        NDArray unweightedLossSum = picked.stopGradient().mul(tokenMask).sum().neg();
        NDArray correct = logits.stopGradient().argMax(-1).eq(target).toType(DataType.FLOAT32, false).mul(tokenMask);
        NDArray wrongPerAction = tokenMask.sub(correct).sum(new int[] {-1});
        NDArray actionsOk = wrongPerAction.eq(0).toType(DataType.FLOAT32, false).mul(actionMask);
        NDArray firstOk = correct.get(":, :, 0");
        NDArray stats = NDArrays.stack(new NDList(unweightedLossSum, tokens, correct.sum(), actionMask.sum(),
                actionsOk.sum(), firstOk.sum()));
        return new NDArray[] {weightedLoss, stats};
    }

    /** Linear warmup followed by cosine decay, anchored on global batch index across chunks. */
    private static final class CosineSchedule implements Tracker {
        private final long offset, warmup, total;
        private final float peakLr, minLr;

        CosineSchedule(long offset, long warmup, long total, float peakLr, float minLr) {
            this.offset = offset;
            this.warmup = Math.max(0, warmup);
            this.total = Math.max(offset + 1, total);
            this.peakLr = peakLr;
            this.minLr = Math.min(minLr, peakLr);
        }

        @Override
        public float getNewValue(int numUpdate) {
            return atGlobalStep(offset + numUpdate);
        }

        float atGlobalStep(long step) {
            if (warmup > 0 && step < warmup) {
                return peakLr * (float) (step + 1) / (float) warmup;
            }
            if (minLr >= peakLr) return peakLr;
            long decaySteps = Math.max(1, total - warmup);
            double progress = Math.min(1.0, Math.max(0.0, (double) (step - warmup) / decaySteps));
            return (float) (minLr + 0.5 * (peakLr - minLr) * (1.0 + Math.cos(Math.PI * progress)));
        }
    }

    /** Longest action (tokens incl. EOS) in the batch, so the decoder skips all-PAD positions. */
    static int maxActionLength(Batch b) {
        int max = 1;
        for (int i = 0; i < b.size(); i++) {
            int off = i * ActionCodec.MAX_LEN;
            for (int n = ActionCodec.MAX_LEN; n > max; n--) {
                if (b.actionOut[off + n - 1] != ActionCodec.PAD) {
                    max = n;
                    break;
                }
            }
        }
        return max;
    }

    /** LSTM state carried from one batch of a loader to the next, without gradient. */
    private static final class Lanes implements AutoCloseable {
        private final NDManager manager;
        private NDArray h, c;

        Lanes(NDManager parent, int lanes) {
            manager = parent.newSubManager();
            h = manager.zeros(new Shape(lanes, BcPolicyV2.HIDDEN));
            c = manager.zeros(new Shape(lanes, BcPolicyV2.HIDDEN));
        }

        NDArray h(NDManager sub) {
            NDArray x = h.duplicate();
            x.attach(sub);
            return x;
        }

        NDArray c(NDManager sub) {
            NDArray x = c.duplicate();
            x.attach(sub);
            return x;
        }

        void update(NDArray newH, NDArray newC) {
            NDArray nh = newH.stopGradient(), nc = newC.stopGradient();
            nh.attach(manager);
            nc.attach(manager);
            h.close();
            c.close();
            h = nh;
            c = nc;
        }

        @Override
        public void close() {
            manager.close();
        }
    }

    private static final class Metrics {
        double lossSum, tokens, correct, actions, actionsOk, firstOk;
        double valueLossSum, valueCount;
        double spWeightSum, spActiveSum, spTotalSum;
        long decisions;

        void add(float[] s) {
            lossSum += s[0];
            tokens += s[1];
            correct += s[2];
            actions += s[3];
            actionsOk += s[4];
            firstOk += s[5];
        }

        void addValue(float[] s) {
            valueLossSum += s[0];
            valueCount += s[1];
        }

        void addSelfplay(float wSum, float actSum, float totSum) {
            spWeightSum += wSum;
            spActiveSum += actSum;
            spTotalSum += totSum;
        }

        double loss() { return lossSum / Math.max(tokens, 1); }
        double tokenAcc() { return correct / Math.max(tokens, 1); }
        double actionAcc() { return actionsOk / Math.max(actions, 1); }
        double firstAcc() { return firstOk / Math.max(actions, 1); }
        double valueLoss() { return valueLossSum / Math.max(valueCount, 1); }
        double spMeanWeight() { return spWeightSum / Math.max(spTotalSum, 1); }
        double spActivePct() { return 100.0 * spActiveSum / Math.max(spTotalSum, 1); }
    }

    /**
     * CPU-side exponential moving average of model weights (~48 MB RAM, zero GPU memory overhead).
     * Smooths out per-lane recency spikes at high LR. Never mutates the live training model's MPS
     * tensors in place (saving uses a temporary CPU model; validation uses a temporary no-grad
     * model on the target device).
     */
    private static final class EmaWeights {
        private final double perBatchDecay;
        private final Map<String, float[]> shadow = new LinkedHashMap<>();
        private long lastUpdateBatch;

        private EmaWeights(double perBatchDecay, long firstBatch) {
            this.perBatchDecay = perBatchDecay;
            this.lastUpdateBatch = firstBatch;
        }

        static EmaWeights init(Model model, Path resumeDir, long firstBatch, double perBatchDecay)
                throws Exception {
            EmaWeights ema = new EmaWeights(perBatchDecay, firstBatch);
            Path emaFile = resumeDir != null
                    ? resumeDir.resolve(String.format("bc-ema-%04d.params", firstBatch)) : null;
            if (emaFile != null && Files.exists(emaFile)) {
                try (Model tmp = Model.newInstance("bc-ema", Device.cpu())) {
                    tmp.setBlock(new BcPolicyV2());
                    tmp.load(resumeDir, "bc-ema", Map.of("epoch", String.valueOf(firstBatch)));
                    for (Pair<String, Parameter> p : tmp.getBlock().getParameters()) {
                        ema.shadow.put(p.getKey(), p.getValue().getArray().toFloatArray());
                    }
                }
                System.out.println("resumed EMA weights from " + emaFile);
            } else {
                for (Pair<String, Parameter> p : model.getBlock().getParameters()) {
                    ema.shadow.put(p.getKey(), toFloatArrayScoped(p.getValue().getArray()));
                }
            }
            return ema;
        }

        /**
         * Reads a float array without leaking DJL's temporary CPU tensor/sub-manager onto the
         * parameter's long-lived NDManager when the parameter resides on MPS/GPU.
         */
        private static float[] toFloatArrayScoped(NDArray arr) {
            try (NDManager sub = arr.getManager().newSubManager()) {
                arr.tempAttach(sub);
                return arr.toFloatArray();
            }
        }

        void update(Model model, long globalBatch) {
            long delta = Math.max(1, globalBatch - lastUpdateBatch);
            lastUpdateBatch = globalBatch;
            // Warm up EMA decay early in training so shadow weights don't lag random init.
            double effDecay = Math.min(perBatchDecay, (1.0 + globalBatch) / (10.0 + globalBatch));
            float beta = (float) Math.pow(effDecay, delta);
            float alpha = 1f - beta;
            for (Pair<String, Parameter> p : model.getBlock().getParameters()) {
                float[] s = shadow.get(p.getKey());
                float[] w = toFloatArrayScoped(p.getValue().getArray());
                for (int i = 0; i < s.length; i++) {
                    s[i] = beta * s[i] + alpha * w[i];
                }
            }
        }

        private byte[] serializeCpu() throws IOException {
            try (Model tmp = Model.newInstance("bc-ema", Device.cpu())) {
                BcPolicyV2 blk = new BcPolicyV2();
                tmp.setBlock(blk);
                blk.initialize(tmp.getNDManager(), DataType.FLOAT32, BcPolicyV2.initShapes(1, 1));
                for (Pair<String, Parameter> p : blk.getParameters()) {
                    p.getValue().getArray().set(shadow.get(p.getKey()));
                }
                ByteArrayOutputStream baos = new ByteArrayOutputStream(50 * 1024 * 1024);
                blk.saveParameters(new DataOutputStream(baos));
                return baos.toByteArray();
            }
        }

        void save(Path outDir, long epoch) throws IOException {
            try (Model tmp = Model.newInstance("bc-ema", Device.cpu())) {
                BcPolicyV2 blk = new BcPolicyV2();
                tmp.setBlock(blk);
                blk.initialize(tmp.getNDManager(), DataType.FLOAT32, BcPolicyV2.initShapes(1, 1));
                for (Pair<String, Parameter> p : blk.getParameters()) {
                    p.getValue().getArray().set(shadow.get(p.getKey()));
                }
                tmp.setProperty("Epoch", String.valueOf(epoch));
                tmp.save(outDir, "bc-ema");
            }
        }

        Metrics validate(Device dev, BatchLoader loader, Lanes state, int batches) throws Exception {
            Metrics m = new Metrics();
            byte[] raw = serializeCpu();
            try (Model eval = Model.newInstance("bc-ema", dev)) {
                BcPolicyV2 blk = new BcPolicyV2();
                eval.setBlock(blk);
                NDManager evalMgr = eval.getNDManager();
                blk.loadParameters(evalMgr, new DataInputStream(new ByteArrayInputStream(raw)));
                ParameterStore ps = new ParameterStore(evalMgr, false);
                for (int k = 0; k < batches; k++) {
                    Batch batch = loader.next();
                    try (NDManager sub = evalMgr.newSubManager()) {
                        NDList nd = BatchTensors.toNDList(sub, batch);
                        int len = maxActionLength(batch);
                        NDArray actionIn = nd.get(BatchTensors.ACTION_IN).get(":, :, :" + len);
                        NDArray target = nd.get(BatchTensors.ACTION_OUT).get(":, :, :" + len);
                        NDList outputs = blk.forward(ps, BcPolicyV2.inputs(nd, actionIn, state.h(sub), state.c(sub)), false);
                        NDArray mask = nd.get(BatchTensors.ACTION_MASK);
                        m.add(loss(outputs.get(0), target, mask, mask)[1].toFloatArray());
                        state.update(outputs.get(1), outputs.get(2));
                    }
                }
            }
            return m;
        }
    }

    /** Loads weights for --init-from (directory preferring bc-ema-*.params, or explicit .params file). */
    private static String loadInitWeights(Model model, Path path) throws Exception {
        String desc;
        if (Files.isDirectory(path)) {
            long emaBatch = latestBatchOrNone(path, "bc-ema");
            if (emaBatch >= 0) {
                model.load(path, "bc-ema", Map.of("epoch", String.valueOf(emaBatch)));
                desc = path + " (bc-ema-" + emaBatch + ".params)";
            } else {
                long batch = latestBatch(path);
                model.load(path, "bc", Map.of("epoch", String.valueOf(batch)));
                desc = path + " (bc-" + batch + ".params)";
            }
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) {
                throw new IllegalArgumentException("--init-from expects a run directory or <prefix>-NNNN.params: " + path);
            }
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
            desc = path.toString();
        }
        if (((BcPolicyV2) model.getBlock()).wasWidenedFromLegacy35()) {
            desc += " [widened stats 35->38]";
        }
        return desc;
    }

    /** Batch count in the newest bc-N.params of a run directory. */
    static long latestBatch(Path dir) throws IOException {
        return latestBatch(dir, "bc");
    }

    /** Batch count in the newest {@code <prefix>-N.params} of a run directory, or -1 if none. */
    static long latestBatchOrNone(Path dir, String prefix) throws IOException {
        Pattern p = Pattern.compile(Pattern.quote(prefix) + "-(\\d+)\\.params");
        try (Stream<Path> files = Files.list(dir)) {
            return files.map(f -> p.matcher(f.getFileName().toString())).filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1))).max().orElse(-1L);
        }
    }

    static long latestBatch(Path dir, String prefix) throws IOException {
        long batch = latestBatchOrNone(dir, prefix);
        if (batch < 0) throw new IllegalArgumentException("no " + prefix + "-*.params in " + dir);
        return batch;
    }

    /** Resident memory of this process in GB (MPS and libtorch memory is native, not Java heap); -1 if unknown. */
    private static double rssGb() {
        try {
            Process ps = new ProcessBuilder("ps", "-o", "rss=", "-p", String.valueOf(ProcessHandle.current().pid()))
                    .redirectErrorStream(true).start();
            String line = new String(ps.getInputStream().readAllBytes()).trim();
            ps.waitFor();
            return Long.parseLong(line) / 1024.0 / 1024.0;
        } catch (IOException | NumberFormatException e) {
            return -1;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return -1;
        }
    }

    private static String elapsed(long start) {
        long s = (System.nanoTime() - start) / 1_000_000_000L;
        return String.format("%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
    }

    private static String join(List<Path> files) {
        StringBuilder sb = new StringBuilder();
        for (Path p : files) sb.append("  ").append(p).append('\n');
        return sb.toString();
    }

    private BcTrain() {
    }
}
