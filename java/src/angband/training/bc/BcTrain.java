package angband.training.bc;

import angband.training.Snapshot;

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
import ai.djl.training.Trainer;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.Pair;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Trains {@link BcPolicy} to reproduce the Borg's key sequences.
 *
 * <p>Usage: BcTrain [options] traces-or-dirs... (see {@link #usage()}). Writes metrics.csv,
 * train.log-style output on stdout and checkpoints bc-NNNN.params to the output directory.
 */
public final class BcTrain {

    private static void usage() {
        System.err.println("""
                usage: BcTrain [options] <trace files or directories>...
                  --out DIR          output directory (default runs/bc-<timestamp>)
                  --device mps|cpu   (default mps)
                  --decisions N      stop after N more training decisions (default 10000000)
                  --lanes B          parallel trace streams per batch (default 32)
                  --steps T          decisions per lane per batch (default 32)
                  --lr X             Adam learning rate (default 3e-4)
                  --log-every N      batches between log lines (default 50)
                  --val-every N      batches between validation runs (default 1000)
                  --val-batches N    batches per validation run (default 50)
                  --val-percent P    files held out for validation (default 5)
                  --save-every N     batches between checkpoints (default 2000)
                  --resume DIR       load the latest bc-*.params from DIR first and continue its
                                     batch numbering (checkpoints, metrics.csv); Adam state is not kept
                  --seed S           (default 1)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        String device = "mps";
        long decisions = 10_000_000L;
        int lanes = 32, steps = 32, logEvery = 50, valEvery = 1000, valBatches = 50, valPercent = 5, saveEvery = 2000;
        float lr = 3e-4f;
        long seed = 1;
        Path out = null, resume = null;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--decisions" -> decisions = Long.parseLong(args[++i].replace("_", ""));
                case "--lanes" -> lanes = Integer.parseInt(args[++i]);
                case "--steps" -> steps = Integer.parseInt(args[++i]);
                case "--lr" -> lr = Float.parseFloat(args[++i]);
                case "--log-every" -> logEvery = Integer.parseInt(args[++i]);
                case "--val-every" -> valEvery = Integer.parseInt(args[++i]);
                case "--val-batches" -> valBatches = Integer.parseInt(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--save-every" -> saveEvery = Integer.parseInt(args[++i]);
                case "--resume" -> resume = Path.of(args[++i]);
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    if (args[i].startsWith("--")) usage();
                    roots.add(Path.of(args[i]));
                }
            }
        }
        if (roots.isEmpty()) usage();
        if (out == null) {
            out = Path.of("runs", "bc-" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        }
        Files.createDirectories(out);
        // The checkpoint name carries the batch count; continue from it so chunked runs keep one numbering.
        long firstBatch = resume == null ? 0 : latestBatch(resume);
        boolean csvHeader = firstBatch == 0 || Files.notExists(out.resolve("metrics.csv"));
        seed += firstBatch;

        List<Path> all = BatchLoader.findTraces(roots);
        List<Path> trainFiles = BatchLoader.split(all, false, valPercent);
        List<Path> valFiles = BatchLoader.split(all, true, valPercent);
        if (trainFiles.isEmpty()) throw new IllegalArgumentException("no training trace files under " + roots);
        Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n"
                + "train files (" + trainFiles.size() + "):\n" + join(trainFiles)
                + "validation files (" + valFiles.size() + "):\n" + join(valFiles),
                StandardOpenOption.CREATE, resume == null ? StandardOpenOption.TRUNCATE_EXISTING : StandardOpenOption.APPEND,
                StandardOpenOption.WRITE);

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        long batches = (decisions + (long) lanes * steps - 1) / ((long) lanes * steps);
        System.out.printf("device %s, %d train / %d validation files, %,d batches of %dx%d, output %s%n",
                dev, trainFiles.size(), valFiles.size(), batches, lanes, steps, out);

        try (Model model = Model.newInstance("bc", dev)) {
            model.setBlock(new BcPolicy());
            if (resume != null) {
                // Must happen before the trainer exists: it caches the parameter arrays.
                // Pass the epoch explicitly: DJL's default lookup matches only 4-digit epochs (\d{4}).
                model.load(resume, "bc", Map.of("epoch", String.valueOf(firstBatch)));
                String loaded = model.getProperty("Epoch");
                if (!String.valueOf(firstBatch).equals(loaded)) {
                    throw new IllegalStateException("expected batch " + firstBatch + " from " + resume + ", got " + loaded);
                }
                System.out.println("resumed from " + resume + " batch " + loaded);
            }
            DefaultTrainingConfig config = new DefaultTrainingConfig(Loss.l2Loss()) // loss computed below
                    .optOptimizer(Optimizer.adam().optLearningRateTracker(Tracker.fixed(lr)).optClipGrad(1f).build())
                    .optDevices(new Device[] {dev});
            try (Trainer trainer = model.newTrainer(config);
                    PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv"),
                            StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                            csvHeader ? StandardOpenOption.TRUNCATE_EXISTING : StandardOpenOption.APPEND))) {
                int L = ActionCodec.MAX_LEN, C = ObservationEncoder.CROP;
                trainer.initialize(new Shape(lanes, steps, Snapshot.ROWS, Snapshot.COLS),
                        new Shape(lanes, steps, Snapshot.ROWS, Snapshot.COLS),
                        new Shape(lanes * steps * Snapshot.PANELS, Snapshot.ROWS, Snapshot.COLS),
                        new Shape(lanes * steps * Snapshot.PANELS, Snapshot.ROWS, Snapshot.COLS),
                        new Shape(lanes, steps, Snapshot.PANELS), new Shape(lanes, steps, C, C),
                        new Shape(lanes, steps, C, C), new Shape(lanes, steps, ObservationEncoder.STATS),
                        new Shape(lanes, steps), new Shape(lanes, steps), new Shape(lanes, steps, L),
                        new Shape(lanes, steps), new Shape(lanes, BcPolicy.HIDDEN), new Shape(lanes, BcPolicy.HIDDEN));
                long params = 0;
                for (Pair<String, Parameter> p : model.getBlock().getParameters()) params += p.getValue().getArray().size();
                System.out.printf("parameters: %,d%n", params);
                if (csvHeader) csv.println("batch,decisions,split,loss,token_acc,action_acc,first_key_acc,decisions_per_s");

                NDManager root = trainer.getManager();
                Lanes train = new Lanes(root, lanes);
                Lanes val = new Lanes(root, lanes);
                Metrics m = new Metrics();
                long start = System.nanoTime(), lastLog = start;
                try (BatchLoader loader = new BatchLoader(trainFiles, lanes, steps, seed);
                        BatchLoader valLoader = valFiles.isEmpty() ? null : new BatchLoader(valFiles, lanes, steps, seed + 1)) {
                    long lastBatch = firstBatch + batches;
                    for (long b = firstBatch + 1; b <= lastBatch; b++) {
                        Batch batch = loader.next();
                        try (NDManager sub = root.newSubManager()) {
                            NDList nd = BatchTensors.toNDList(sub, batch);
                            int len = maxActionLength(batch);
                            NDArray actionIn = nd.get(BatchTensors.ACTION_IN).get(":, :, :" + len);
                            NDArray target = nd.get(BatchTensors.ACTION_OUT).get(":, :, :" + len);
                            NDList outputs;
                            NDArray stats;
                            try (GradientCollector gc = trainer.newGradientCollector()) {
                                outputs = trainer.forward(BcPolicy.inputs(nd, actionIn, train.h(sub), train.c(sub)));
                                NDArray[] lossAndStats = loss(outputs.get(0), target, nd.get(BatchTensors.ACTION_MASK));
                                gc.backward(lossAndStats[0]);
                                stats = lossAndStats[1];
                            }
                            trainer.step();
                            train.update(outputs.get(1), outputs.get(2));
                            m.add(stats.toFloatArray());
                            m.decisions += batch.size();
                        }

                        if (b % logEvery == 0 || b == lastBatch) {
                            long now = System.nanoTime();
                            double rate = m.decisions * 1e9 / (now - lastLog);
                            long done = b * lanes * steps;
                            System.out.printf("batch %,d  decisions %,d  loss %.4f  token %.4f  action %.4f  first-key %.4f"
                                            + "  %,.0f dec/s  epoch %d  rss %.1fG  %s%n", b, done, m.loss(), m.tokenAcc(),
                                    m.actionAcc(), m.firstAcc(), rate, loader.epoch(), rssGb(), elapsed(start));
                            csv.printf("%d,%d,train,%.5f,%.5f,%.5f,%.5f,%.0f%n", b, done, m.loss(), m.tokenAcc(),
                                    m.actionAcc(), m.firstAcc(), rate);
                            csv.flush();
                            m = new Metrics();
                            lastLog = now;
                        }
                        if (valLoader != null && (b % valEvery == 0 || b == lastBatch)) {
                            Metrics v = validate(trainer, valLoader, val, valBatches);
                            System.out.printf("  validation  loss %.4f  token %.4f  action %.4f  first-key %.4f%n",
                                    v.loss(), v.tokenAcc(), v.actionAcc(), v.firstAcc());
                            csv.printf("%d,%d,val,%.5f,%.5f,%.5f,%.5f,%n", b, b * lanes * steps, v.loss(),
                                    v.tokenAcc(), v.actionAcc(), v.firstAcc());
                            csv.flush();
                            lastLog = System.nanoTime();
                        }
                        if (b % saveEvery == 0 || b == lastBatch) {
                            model.setProperty("Epoch", String.valueOf(b));
                            model.save(out, "bc");
                            System.out.println("  saved " + out.resolve(String.format("bc-%04d.params", b)));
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
                NDList outputs = trainer.evaluate(BcPolicy.inputs(nd, actionIn, state.h(sub), state.c(sub)));
                m.add(loss(outputs.get(0), target, nd.get(BatchTensors.ACTION_MASK))[1].toFloatArray());
                state.update(outputs.get(1), outputs.get(2));
            }
        }
        return m;
    }

    /**
     * Masked token cross-entropy. Returns {loss, stats} where stats (no gradient) is
     * [loss*tokens, tokens, correct tokens, actions, correct actions, correct first keys].
     * Accuracies are teacher-forced: each key is predicted given the Borg's previous keys.
     */
    static NDArray[] loss(NDArray logits, NDArray target, NDArray actionMask) {
        NDArray tokenMask = target.neq(ActionCodec.PAD).toType(DataType.FLOAT32, false).mul(actionMask.expandDims(-1));
        NDArray picked = logits.logSoftmax(-1).gather(target.expandDims(-1), -1).squeeze(-1);
        NDArray tokens = tokenMask.sum();
        NDArray lossSum = picked.mul(tokenMask).sum().neg();
        NDArray loss = lossSum.div(tokens.maximum(1));

        NDArray correct = logits.stopGradient().argMax(-1).eq(target).toType(DataType.FLOAT32, false).mul(tokenMask);
        NDArray wrongPerAction = tokenMask.sub(correct).sum(new int[] {-1});
        NDArray actionsOk = wrongPerAction.eq(0).toType(DataType.FLOAT32, false).mul(actionMask);
        NDArray firstOk = correct.get(":, :, 0");
        NDArray stats = NDArrays.stack(new NDList(lossSum.stopGradient(), tokens, correct.sum(), actionMask.sum(),
                actionsOk.sum(), firstOk.sum()));
        return new NDArray[] {loss, stats};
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
    private static final class Lanes {
        private final NDManager manager;
        private NDArray h, c;

        Lanes(NDManager parent, int lanes) {
            manager = parent.newSubManager();
            h = manager.zeros(new Shape(lanes, BcPolicy.HIDDEN));
            c = manager.zeros(new Shape(lanes, BcPolicy.HIDDEN));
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
    }

    private static final class Metrics {
        double lossSum, tokens, correct, actions, actionsOk, firstOk;
        long decisions;

        void add(float[] s) {
            lossSum += s[0];
            tokens += s[1];
            correct += s[2];
            actions += s[3];
            actionsOk += s[4];
            firstOk += s[5];
        }

        double loss() { return lossSum / Math.max(tokens, 1); }
        double tokenAcc() { return correct / Math.max(tokens, 1); }
        double actionAcc() { return actionsOk / Math.max(actions, 1); }
        double firstAcc() { return firstOk / Math.max(actions, 1); }
    }

    /** Batch count in the newest bc-N.params of a run directory. */
    static long latestBatch(Path dir) throws IOException {
        Pattern p = Pattern.compile("bc-(\\d+)\\.params");
        try (Stream<Path> files = Files.list(dir)) {
            return files.map(f -> p.matcher(f.getFileName().toString())).filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1))).max()
                    .orElseThrow(() -> new IllegalArgumentException("no bc-*.params in " + dir));
        }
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
