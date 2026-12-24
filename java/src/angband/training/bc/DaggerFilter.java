package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.TraceWriter;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

/**
 * Offline burst-level filter, context trimmer, and class rebalancer for collected DAgger
 * {@code .btr.zst} trace directories.
 *
 * <p>Streams one character {@code life} at a time (constant memory even on multi-GB worker traces),
 * reconstructs contiguous bursts (delimited by {@code life} changes, {@code seq} gaps {@code > 20}
 * from {@link TraceWriter#advanceSeq}, or transitions from labeled Borg frames back to
 * {@code nkeys == 0} student warm-up context frames), and emits filtered {@code worker-*.btr.zst}
 * files without re-collecting games.
 */
public final class DaggerFilter {

    /** Sequence gap threshold matching {@link BatchLoader} ({@code SEQ_RESET_GAP = 20}). */
    static final long SEQ_RESET_GAP = 20L;
    /** Sequence advance inserted before each output burst so {@link BatchLoader} resets LSTM state. */
    static final long OUT_SEQ_GAP = 100L;
    /** Life-ID stride added to upsampled extra passes so {@link BorgLoopFilter} resets cleanly. */
    static final long UPSAMPLE_LIFE_STRIDE = 1_000_000L;

    public enum Preset {
        NONE,
        INSPECT,
        SURVIVED,
        CTX0,
        DENOISED,
        CASTER2X
    }

    public record Config(
            boolean inspectOnly,
            boolean dropDeathBursts,
            int deathTailTurns,
            int capThreshold,
            int minBurstLen,
            boolean dropColdUturns,
            double maxRestFrac,
            int maxContext,
            int casterMult,
            int hybridMult,
            int valPercent
    ) {
        public static Config defaults() {
            return new Config(false, false, 25, 3800, 1, false, 1.0, -1, 1, 1, 10);
        }

        public Config withPreset(Preset p) {
            return switch (p) {
                case NONE -> this;
                case INSPECT -> new Config(true, true, deathTailTurns, capThreshold, 4, true, 0.50,
                        maxContext, 1, 1, valPercent);
                case SURVIVED -> new Config(false, true, deathTailTurns, capThreshold, 4, false, 1.0,
                        -1, 1, 1, valPercent);
                case CTX0 -> new Config(false, false, deathTailTurns, capThreshold, 1, false, 1.0,
                        0, 1, 1, valPercent);
                case DENOISED -> new Config(false, true, deathTailTurns, capThreshold, 4, true, 0.50,
                        -1, 1, 1, valPercent);
                case CASTER2X -> new Config(false, true, deathTailTurns, capThreshold, 4, true, 0.50,
                        -1, 2, 1, valPercent);
            };
        }
    }

    /** One contiguous DAgger segment: 0..N context frames (nkeys=0) followed by 1..M labeled frames. */
    static final class Burst {
        final long life;
        final List<Record> context;
        final List<Record> labeled;

        Burst(long life, List<Record> context, List<Record> labeled) {
            this.life = life;
            this.context = context;
            this.labeled = labeled;
        }

        Snapshot firstSnap() {
            return labeled.get(0).snapshot();
        }

        Snapshot lastSnap() {
            return labeled.get(labeled.size() - 1).snapshot();
        }

        int charClass() {
            return firstSnap().stat(Snapshot.CLASS);
        }

        int lastTurn() {
            return lastSnap().stat(Snapshot.TURN);
        }
    }

    public static final class Stats {
        final AtomicLong filesRead = new AtomicLong();
        final AtomicLong filesSkippedEmpty = new AtomicLong();
        final AtomicLong filesWritten = new AtomicLong();
        final AtomicLong livesSeen = new AtomicLong();
        final AtomicLong livesCapped = new AtomicLong();
        final AtomicLong livesDoomed = new AtomicLong();

        final AtomicLong burstsIn = new AtomicLong();
        final AtomicLong orphanContextDropped = new AtomicLong();
        final AtomicLong droppedDeathBurst = new AtomicLong();
        final AtomicLong droppedMicroBurst = new AtomicLong();
        final AtomicLong droppedColdUturn = new AtomicLong();
        final AtomicLong droppedRestHeavy = new AtomicLong();

        final AtomicLong burstsKeptUnique = new AtomicLong();
        final AtomicLong burstsUpsampledExtra = new AtomicLong();
        final AtomicLong burstsWrittenTotal = new AtomicLong();

        final AtomicLong labeledIn = new AtomicLong();
        final AtomicLong contextIn = new AtomicLong();
        final AtomicLong labeledOut = new AtomicLong();
        final AtomicLong contextOut = new AtomicLong();

        final AtomicLong warriorBurstsIn = new AtomicLong();
        final AtomicLong hybridBurstsIn = new AtomicLong();
        final AtomicLong casterBurstsIn = new AtomicLong();

        final AtomicLong warriorBurstsOut = new AtomicLong();
        final AtomicLong hybridBurstsOut = new AtomicLong();
        final AtomicLong casterBurstsOut = new AtomicLong();

        final AtomicLong dangerBurstsIn = new AtomicLong();
        final AtomicLong dangerBurstsOut = new AtomicLong();

        public String report(Path inDir, Path outDir, Config cfg, double seconds) {
            long bIn = Math.max(1, burstsIn.get());
            long bOut = Math.max(1, burstsWrittenTotal.get());
            long rawIn = labeledIn.get() + contextIn.get();
            long rawOut = labeledOut.get() + contextOut.get();
            double inLabeledShare = rawIn > 0 ? 100.0 * labeledIn.get() / rawIn : 0.0;
            double outLabeledShare = rawOut > 0 ? 100.0 * labeledOut.get() / rawOut : 0.0;
            double fracScale = (inLabeledShare > 0.0 && outLabeledShare > 0.0)
                    ? (inLabeledShare / outLabeledShare) : 1.0;

            StringBuilder sb = new StringBuilder();
            sb.append(String.format(Locale.ROOT, "DaggerFilter report (%.1fs):%n", seconds));
            sb.append(String.format(Locale.ROOT, "  input           : %s (%d files, %d empty skipped)%n",
                    inDir, filesRead.get(), filesSkippedEmpty.get()));
            sb.append(String.format(Locale.ROOT, "  output          : %s%n",
                    cfg.inspectOnly() ? "(inspect-only / dry-run)" : outDir + " (" + filesWritten.get() + " files)"));
            sb.append(String.format(Locale.ROOT, "  config          : dropDeath=%s (tailTurns=%d, cap>=%d), minLen=%d, dropColdUturn=%s, maxRest=%.2f, maxCtx=%d, casterMult=%dx, hybridMult=%dx%n",
                    cfg.dropDeathBursts(), cfg.deathTailTurns(), cfg.capThreshold(), cfg.minBurstLen(),
                    cfg.dropColdUturns(), cfg.maxRestFrac(), cfg.maxContext(), cfg.casterMult(), cfg.hybridMult()));
            sb.append(String.format(Locale.ROOT, "  lives           : %,d total (%,d survived-cap, %,d ended-doomed)%n",
                    livesSeen.get(), livesCapped.get(), livesDoomed.get()));
            sb.append(String.format(Locale.ROOT, "  bursts in       : %,d (danger entry %,d = %.1f%%; orphan ctx-only segments dropped: %,d)%n",
                    burstsIn.get(), dangerBurstsIn.get(), 100.0 * dangerBurstsIn.get() / bIn, orphanContextDropped.get()));
            sb.append(String.format(Locale.ROOT, "  bursts dropped  : death-tail %,d (%.1f%%), micro %,d (%.1f%%), cold-uturn %,d (%.1f%%), rest-heavy %,d (%.1f%%)%n",
                    droppedDeathBurst.get(), 100.0 * droppedDeathBurst.get() / bIn,
                    droppedMicroBurst.get(), 100.0 * droppedMicroBurst.get() / bIn,
                    droppedColdUturn.get(), 100.0 * droppedColdUturn.get() / bIn,
                    droppedRestHeavy.get(), 100.0 * droppedRestHeavy.get() / bIn));
            sb.append(String.format(Locale.ROOT, "  bursts out      : %,d unique kept (%.1f%%) + %,d upsampled = %,d total (danger %,d = %.1f%%)%n",
                    burstsKeptUnique.get(), 100.0 * burstsKeptUnique.get() / bIn,
                    burstsUpsampledExtra.get(), burstsWrittenTotal.get(),
                    dangerBurstsOut.get(), 100.0 * dangerBurstsOut.get() / bOut));
            sb.append(String.format(Locale.ROOT, "  records in      : %,d labeled + %,d context = %,d raw (%.1f%% labeled)%n",
                    labeledIn.get(), contextIn.get(), rawIn, inLabeledShare));
            sb.append(String.format(Locale.ROOT, "  records out     : %,d labeled + %,d context = %,d raw (%.1f%% labeled)%n",
                    labeledOut.get(), contextOut.get(), rawOut, outLabeledShare));
            sb.append(String.format(Locale.ROOT, "  class bursts in : warrior %,d (%.1f%%), hybrid %,d (%.1f%%), caster %,d (%.1f%%)%n",
                    warriorBurstsIn.get(), 100.0 * warriorBurstsIn.get() / bIn,
                    hybridBurstsIn.get(), 100.0 * hybridBurstsIn.get() / bIn,
                    casterBurstsIn.get(), 100.0 * casterBurstsIn.get() / bIn));
            sb.append(String.format(Locale.ROOT, "  class bursts out: warrior %,d (%.1f%%), hybrid %,d (%.1f%%), caster %,d (%.1f%%)%n",
                    warriorBurstsOut.get(), 100.0 * warriorBurstsOut.get() / bOut,
                    hybridBurstsOut.get(), 100.0 * hybridBurstsOut.get() / bOut,
                    casterBurstsOut.get(), 100.0 * casterBurstsOut.get() / bOut));
            sb.append(String.format(Locale.ROOT, "  dagger-frac tip : multiply raw --dagger-frac by %.3f to match effective labeled gradient share%n",
                    fracScale));
            return sb.toString();
        }
    }

    private static void usage() {
        System.err.println("""
                usage: DaggerFilter --in DIR [--out DIR] [options]
                  --in DIR                 REQUIRED: input DAgger trace directory or .btr/.btr.zst file
                  --out DIR                output directory for filtered traces (required unless --preset inspect)
                  --preset NAME            inspect | survived | ctx0 | denoised | caster2x
                  --drop-death-bursts      drop doomed final burst(s) of lives that died / failed to recover
                  --no-drop-death-bursts   keep final bursts of dead lives
                  --death-tail-turns N     also drop split sub-bursts within N game turns of a doomed end (default 25)
                  --cap-threshold N        labeled records/life treated as surviving per-game cap (default 3800; 0 disables)
                  --min-burst-len N        drop bursts shorter than N labeled steps unless tactical rescue/stairs (default 1)
                  --drop-cold-uturns       drop non-danger bursts whose first Borg step 180-reverses student walk
                  --no-drop-cold-uturns    keep cold U-turn bursts
                  --max-rest-frac F        drop non-danger bursts with > F fraction of rest/wait actions (default 1.0)
                  --max-context K          keep at most K trailing student context frames per burst (-1 = all, 0 = strip)
                  --caster-mult M          upsample factor for Mage/Druid/Priest/Necromancer bursts in train files (default 1)
                  --hybrid-mult H          upsample factor for Paladin/Rogue/Ranger/Blackguard bursts in train files (default 1)
                  --val-percent P          held-out validation percent left non-duplicated matching BcTrain (default 10)
                  --threads T              parallel worker files (default 6)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path in = null, out = null;
        Config cfg = Config.defaults();
        int threads = 6;

        for (int i = 0; i < args.length; i++) {
            if ("--preset".equals(args[i]) && i + 1 < args.length) {
                Preset p = Preset.valueOf(args[++i].trim().toUpperCase(Locale.ROOT));
                cfg = cfg.withPreset(p);
            } else if ("-h".equals(args[i]) || "--help".equals(args[i])) {
                usage();
            }
        }

        boolean inspectOnly = cfg.inspectOnly();
        boolean dropDeath = cfg.dropDeathBursts();
        int deathTailTurns = cfg.deathTailTurns();
        int capThreshold = cfg.capThreshold();
        int minBurstLen = cfg.minBurstLen();
        boolean dropColdUturns = cfg.dropColdUturns();
        double maxRestFrac = cfg.maxRestFrac();
        int maxContext = cfg.maxContext();
        int casterMult = cfg.casterMult();
        int hybridMult = cfg.hybridMult();
        int valPercent = cfg.valPercent();

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--in" -> in = Path.of(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--preset" -> i++;
                case "--inspect" -> inspectOnly = true;
                case "--drop-death-bursts" -> dropDeath = true;
                case "--no-drop-death-bursts" -> dropDeath = false;
                case "--death-tail-turns" -> deathTailTurns = Integer.parseInt(args[++i]);
                case "--cap-threshold" -> capThreshold = Integer.parseInt(args[++i]);
                case "--min-burst-len" -> minBurstLen = Integer.parseInt(args[++i]);
                case "--drop-cold-uturns" -> dropColdUturns = true;
                case "--no-drop-cold-uturns" -> dropColdUturns = false;
                case "--max-rest-frac" -> maxRestFrac = Double.parseDouble(args[++i]);
                case "--max-context" -> maxContext = Integer.parseInt(args[++i]);
                case "--caster-mult" -> casterMult = Math.max(1, Integer.parseInt(args[++i]));
                case "--hybrid-mult" -> hybridMult = Math.max(1, Integer.parseInt(args[++i]));
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Math.max(1, Integer.parseInt(args[++i]));
                case "-h", "--help" -> usage();
                default -> {
                    System.err.println("error: unknown option " + args[i]);
                    usage();
                }
            }
        }
        if (in == null || !Files.exists(in)) {
            System.err.println("error: --in path is required and must exist");
            usage();
        }
        if (!inspectOnly && out == null) {
            System.err.println("error: --out DIR is required (or pass --preset inspect)");
            usage();
        }
        if (!inspectOnly && out.toAbsolutePath().normalize().equals(in.toAbsolutePath().normalize())) {
            throw new IllegalArgumentException("--out must differ from --in so raw traces are never overwritten");
        }

        Config finalCfg = new Config(inspectOnly, dropDeath, deathTailTurns, capThreshold, minBurstLen,
                dropColdUturns, maxRestFrac, maxContext, casterMult, hybridMult, valPercent);

        long t0 = System.nanoTime();
        Stats stats = run(in, out, finalCfg, threads);
        double elapsed = (System.nanoTime() - t0) / 1e9;
        String report = stats.report(in, out, finalCfg, elapsed);
        System.out.print(report);
        if (!inspectOnly && out != null) {
            Files.createDirectories(out);
            Files.writeString(out.resolve("run.txt"), "args: " + String.join(" ", args) + "\n");
            Files.writeString(out.resolve("filter-stats.txt"), report);
        }
    }

    public static Stats run(Path in, Path out, Config cfg, int threads) throws Exception {
        List<Path> inputFiles = BatchLoader.findTraces(List.of(in));
        if (inputFiles.isEmpty()) {
            throw new IllegalArgumentException("no .btr / .btr.zst files found under " + in);
        }

        Set<Path> valOutPaths = new LinkedHashSet<>();
        if (!cfg.inspectOnly() && out != null) {
            Files.createDirectories(out);
            List<Path> plannedOuts = new ArrayList<>(inputFiles.size());
            for (Path f : inputFiles) {
                plannedOuts.add(resolveOutFile(in, out, f));
            }
            valOutPaths.addAll(BatchLoader.splitByPath(plannedOuts, true, cfg.valPercent()));
        }

        Stats stats = new Stats();
        ExecutorService pool = Executors.newFixedThreadPool(Math.min(threads, Math.max(1, inputFiles.size())));
        try {
            List<Callable<Void>> tasks = new ArrayList<>(inputFiles.size());
            for (Path inFile : inputFiles) {
                Path outFile = (!cfg.inspectOnly() && out != null) ? resolveOutFile(in, out, inFile) : null;
                boolean isValFile = outFile != null && valOutPaths.contains(outFile);
                tasks.add(() -> {
                    processFile(inFile, outFile, isValFile, cfg, stats);
                    return null;
                });
            }
            for (Future<Void> fut : pool.invokeAll(tasks)) {
                fut.get();
            }
        } finally {
            pool.shutdownNow();
        }
        return stats;
    }

    private static Path resolveOutFile(Path inRoot, Path outRoot, Path inFile) {
        if (Files.isDirectory(inRoot)) {
            Path rel = inRoot.relativize(inFile);
            return outRoot.resolve(rel);
        }
        return outRoot.resolve(inFile.getFileName());
    }

    static void processFile(Path inFile, Path outFile, boolean isValFile, Config cfg, Stats stats) throws IOException {
        if (Files.size(inFile) == 0L) {
            stats.filesSkippedEmpty.incrementAndGet();
            System.err.println("warning: skipping 0-byte trace file " + inFile);
            return;
        }
        stats.filesRead.incrementAndGet();

        int maxMult = isValFile ? 1 : Math.max(1, Math.max(cfg.casterMult(), cfg.hybridMult()));
        if (cfg.inspectOnly() || outFile == null) {
            streamLives(inFile, stats, lifeBursts -> {
                List<Burst> kept = filterLife(lifeBursts, cfg, stats, true);
                for (Burst b : kept) {
                    int mult = isValFile ? 1 : multForClass(b.charClass(), cfg);
                    int ctxCount = trimmedContextCount(b.context.size(), cfg.maxContext());
                    stats.burstsKeptUnique.incrementAndGet();
                    stats.burstsUpsampledExtra.addAndGet(mult - 1);
                    stats.burstsWrittenTotal.addAndGet(mult);
                    stats.labeledOut.addAndGet((long) b.labeled.size() * mult);
                    stats.contextOut.addAndGet((long) ctxCount * mult);
                    recordClassCount(b.charClass(), stats.warriorBurstsOut, stats.hybridBurstsOut, stats.casterBurstsOut, mult);
                    if (isInDanger(b.firstSnap())) stats.dangerBurstsOut.addAndGet(mult);
                }
            });
            return;
        }

        // Lazy TraceWriter creation so worker files with 0 kept bursts never produce empty .btr.zst files.
        TraceWriter[] writerHolder = new TraceWriter[1];
        try {
            for (int pass = 0; pass < maxMult; pass++) {
                final int curPass = pass;
                final long lifeOffset = pass * UPSAMPLE_LIFE_STRIDE;
                Stats passInStats = curPass == 0 ? stats : null;
                streamLives(inFile, passInStats, lifeBursts -> {
                    List<Burst> kept = filterLife(lifeBursts, cfg, passInStats, curPass == 0);
                    for (Burst b : kept) {
                        int mult = isValFile ? 1 : multForClass(b.charClass(), cfg);
                        if (curPass >= mult) continue;
                        try {
                            if (writerHolder[0] == null) {
                                Files.createDirectories(outFile.toAbsolutePath().getParent());
                                writerHolder[0] = new TraceWriter(outFile);
                            }
                            writeBurst(writerHolder[0], b, cfg.maxContext(), lifeOffset);
                        } catch (IOException e) {
                            throw new java.io.UncheckedIOException(e);
                        }
                        if (curPass == 0) {
                            stats.burstsKeptUnique.incrementAndGet();
                        } else {
                            stats.burstsUpsampledExtra.incrementAndGet();
                        }
                        stats.burstsWrittenTotal.incrementAndGet();
                        stats.labeledOut.addAndGet(b.labeled.size());
                        stats.contextOut.addAndGet(trimmedContextCount(b.context.size(), cfg.maxContext()));
                        recordClassCount(b.charClass(), stats.warriorBurstsOut, stats.hybridBurstsOut, stats.casterBurstsOut, 1);
                        if (isInDanger(b.firstSnap())) stats.dangerBurstsOut.addAndGet(1);
                    }
                });
                if (curPass == 0 && writerHolder[0] == null) {
                    break;
                }
            }
        } catch (java.io.UncheckedIOException ue) {
            throw ue.getCause();
        } finally {
            if (writerHolder[0] != null) {
                writerHolder[0].close();
                stats.filesWritten.incrementAndGet();
            }
        }
    }

    private static List<Burst> filterLife(List<Burst> lifeBursts, Config cfg, Stats stats, boolean countInputs) {
        if (lifeBursts.isEmpty()) return List.of();
        long lifeLabeled = 0;
        for (Burst b : lifeBursts) lifeLabeled += b.labeled.size();
        boolean survivedCap = cfg.capThreshold() > 0 && lifeLabeled >= cfg.capThreshold();
        Burst lastBurst = lifeBursts.get(lifeBursts.size() - 1);
        boolean lifeDoomed = !survivedCap && isDoomedFinalBurst(lastBurst);
        int finalTurn = lastBurst.lastTurn();

        if (countInputs && stats != null) {
            stats.livesSeen.incrementAndGet();
            if (survivedCap) stats.livesCapped.incrementAndGet();
            if (lifeDoomed) stats.livesDoomed.incrementAndGet();
        }

        List<Burst> kept = new ArrayList<>(lifeBursts.size());
        for (int idx = 0; idx < lifeBursts.size(); idx++) {
            Burst b = lifeBursts.get(idx);
            if (countInputs && stats != null) {
                stats.burstsIn.incrementAndGet();
                stats.labeledIn.addAndGet(b.labeled.size());
                stats.contextIn.addAndGet(b.context.size());
                recordClassCount(b.charClass(), stats.warriorBurstsIn, stats.hybridBurstsIn, stats.casterBurstsIn, 1);
                if (isInDanger(b.firstSnap())) stats.dangerBurstsIn.incrementAndGet();
            }

            boolean isDoomedTail = lifeDoomed && (idx == lifeBursts.size() - 1
                    || (cfg.deathTailTurns() > 0
                        && finalTurn >= b.lastTurn()
                        && (finalTurn - b.lastTurn()) <= cfg.deathTailTurns()
                        && isInDanger(b.lastSnap())));
            if (cfg.dropDeathBursts() && isDoomedTail) {
                if (countInputs && stats != null) stats.droppedDeathBurst.incrementAndGet();
                continue;
            }

            if (cfg.minBurstLen() > 1 && b.labeled.size() < cfg.minBurstLen() && !isTacticalShortBurst(b)) {
                if (countInputs && stats != null) stats.droppedMicroBurst.incrementAndGet();
                continue;
            }

            if (cfg.dropColdUturns() && isColdExplorationUturn(b)) {
                if (countInputs && stats != null) stats.droppedColdUturn.incrementAndGet();
                continue;
            }

            if (cfg.maxRestFrac() < 1.0 && isRestHeavyNonDangerBurst(b, cfg.maxRestFrac())) {
                if (countInputs && stats != null) stats.droppedRestHeavy.incrementAndGet();
                continue;
            }

            kept.add(b);
        }
        return kept;
    }

    /** Streams bursts grouped per contiguous {@code life} so only one game's snapshots sit in RAM at a time. */
    static void streamLives(Path file, Stats stats, Consumer<List<Burst>> lifeConsumer) throws IOException {
        List<Burst> lifeBursts = new ArrayList<>();
        List<Record> ctx = new ArrayList<>();
        List<Record> lab = new ArrayList<>();
        long curLife = -1;
        long prevSeq = -1;
        boolean started = false;

        try (TraceReader reader = new TraceReader(file)) {
            Record r;
            while ((r = reader.next()) != null) {
                boolean isCtx = isContextRecord(r);
                boolean lifeChanged = started && r.life() != curLife;
                boolean newBurst = !started
                        || lifeChanged
                        || Math.abs(r.seq() - prevSeq) > SEQ_RESET_GAP
                        || (!lab.isEmpty() && isCtx);
                if (newBurst && started) {
                    if (!lab.isEmpty()) {
                        lifeBursts.add(new Burst(curLife, List.copyOf(ctx), List.copyOf(lab)));
                    } else if (!ctx.isEmpty() && stats != null) {
                        stats.orphanContextDropped.incrementAndGet();
                    }
                    ctx.clear();
                    lab.clear();
                }
                if (lifeChanged && !lifeBursts.isEmpty()) {
                    lifeConsumer.accept(lifeBursts);
                    lifeBursts.clear();
                }
                started = true;
                curLife = r.life();
                prevSeq = r.seq();
                if (isCtx) {
                    ctx.add(r);
                } else {
                    lab.add(r);
                }
            }
        }
        if (started) {
            if (!lab.isEmpty()) {
                lifeBursts.add(new Burst(curLife, List.copyOf(ctx), List.copyOf(lab)));
            } else if (!ctx.isEmpty() && stats != null) {
                stats.orphanContextDropped.incrementAndGet();
            }
            if (!lifeBursts.isEmpty()) {
                lifeConsumer.accept(lifeBursts);
                lifeBursts.clear();
            }
        }
    }

    /** Convenience helper for tests on small trace files. */
    static List<Burst> readBursts(Path file, Stats stats) throws IOException {
        List<Burst> all = new ArrayList<>();
        streamLives(file, stats, all::addAll);
        return all;
    }

    private static void writeBurst(TraceWriter writer, Burst b, int maxContext, long lifeOffset) throws IOException {
        writer.advanceSeq(OUT_SEQ_GAP);
        long outLife = b.life + lifeOffset;
        int ctxSize = b.context.size();
        int keepCtx = trimmedContextCount(ctxSize, maxContext);
        for (int i = ctxSize - keepCtx; i < ctxSize; i++) {
            writer.writeContext(outLife, b.context.get(i).snapshot());
        }
        for (Record r : b.labeled) {
            writer.write(outLife, r.snapshot(), r.keys(), r.queuedDirection());
        }
    }

    private static int trimmedContextCount(int available, int maxContext) {
        if (maxContext < 0) return available;
        return Math.min(available, maxContext);
    }

    static boolean isContextRecord(Record r) {
        return r.keys().length == 0 && r.queuedDirection() == 0;
    }

    /** Matches {@link BcPlay} danger trigger: {@code CHP < 50% MHP} or active bad status / hunger flag. */
    static boolean isInDanger(Snapshot s) {
        if (s.isDead()) return true;
        int mhp = s.stat(Snapshot.MHP);
        int chp = s.stat(Snapshot.CHP);
        if (mhp > 0 && chp * 2 < mhp) return true;
        return StatusParser.parse(s, new float[StatusParser.COUNT], 0);
    }

    /**
     * Heuristic identifying the final burst of a life that ended in death or failed danger recovery,
     * while sparing lives stopped cleanly by {@code --decisions} target during healthy dungeon play.
     */
    static boolean isDoomedFinalBurst(Burst lastBurst) {
        Snapshot last = lastBurst.lastSnap();
        if (last.isDead() || isInDanger(last)) return true;
        boolean hadDanger = false;
        for (Record r : lastBurst.labeled) {
            if (isInDanger(r.snapshot())) {
                hadDanger = true;
                break;
            }
        }
        int mhp = last.stat(Snapshot.MHP);
        int chp = last.stat(Snapshot.CHP);
        if (hadDanger && mhp > 0 && chp * 5 < mhp * 3) return true;
        return lastBurst.labeled.size() < 8 && last.stat(Snapshot.DEPTH) > 0;
    }

    /**
     * Preserves short 1..3-step bursts when they perform an actual tactical transition:
     * stairs, healing/escape consumables, spells, devices, or successfully clearing danger.
     */
    static boolean isTacticalShortBurst(Burst b) {
        boolean startDanger = isInDanger(b.firstSnap());
        boolean endDanger = isInDanger(b.lastSnap());
        if (startDanger && !endDanger && !b.lastSnap().isDead()) return true;
        for (Record r : b.labeled) {
            int cmd = leadingCommandKey(r.keys());
            if (cmd == '<' || cmd == '>' || cmd == 'q' || cmd == 'r' || cmd == 'E'
                    || cmd == 'm' || cmd == 'p' || cmd == 'u' || cmd == 'z' || cmd == 'a') {
                return true;
            }
        }
        return false;
    }

    private static int leadingCommandKey(int[] keys) {
        if (keys == null) return 0;
        for (int k : keys) {
            if (k != Keys.ESCAPE && k != Keys.ENTER) return k;
        }
        return 0;
    }

    /**
     * Detects cold-handoff exploration U-turns: burst starts out of danger with no recent HP loss,
     * student stepped in direction {@code (dx, dy)} into the burst, and the Borg's very first action
     * is a single-key walk in exact opposite direction {@code (-dx, -dy)}.
     */
    static boolean isColdExplorationUturn(Burst b) {
        if (b.context.isEmpty() || b.labeled.isEmpty()) return false;
        Snapshot entry = b.firstSnap();
        if (isInDanger(entry)) return false;

        int entryChp = entry.stat(Snapshot.CHP);
        for (int i = Math.max(0, b.context.size() - 3); i < b.context.size(); i++) {
            if (b.context.get(i).snapshot().stat(Snapshot.CHP) > entryChp) {
                return false;
            }
        }

        Record first = b.labeled.get(0);
        int[] keys = first.keys();
        if (first.queuedDirection() != 0 || keys.length != 1) return false;
        int borgDir = keys[0];
        if (borgDir < '1' || borgDir > '9' || borgDir == '5') return false;
        int[] borgDelta = keypadDelta(borgDir);
        if (borgDelta == null) return false;

        int[] studentDelta = inferLastStudentStep(b.context, entry);
        if (studentDelta == null) return false;

        return borgDelta[0] == -studentDelta[0] && borgDelta[1] == -studentDelta[1];
    }

    private static int[] inferLastStudentStep(List<Record> context, Snapshot entry) {
        List<Snapshot> seq = new ArrayList<>(context.size() + 1);
        for (Record r : context) seq.add(r.snapshot());
        seq.add(entry);

        for (int i = seq.size() - 1; i >= 1; i--) {
            Snapshot prev = seq.get(i - 1);
            Snapshot curr = seq.get(i);
            if (prev.stat(Snapshot.DEPTH) != curr.stat(Snapshot.DEPTH)) return null;
            int[] p0 = ObservationEncoder.findPlayer(prev);
            int[] p1 = ObservationEncoder.findPlayer(curr);
            if (p0 == null || p1 == null) continue;
            int dx = p1[0] - p0[0];
            int dy = p1[1] - p0[1];
            if (dx == 0 && dy == 0) continue;
            if (Math.abs(dx) <= 1 && Math.abs(dy) <= 1) {
                return new int[] {dx, dy};
            }
            return null;
        }
        return null;
    }

    private static int[] keypadDelta(int dirKey) {
        return switch (dirKey) {
            case '1' -> new int[] {-1, 1};
            case '2' -> new int[] {0, 1};
            case '3' -> new int[] {1, 1};
            case '4' -> new int[] {-1, 0};
            case '6' -> new int[] {1, 0};
            case '7' -> new int[] {-1, -1};
            case '8' -> new int[] {0, -1};
            case '9' -> new int[] {1, -1};
            default -> null;
        };
    }

    static boolean isRestHeavyNonDangerBurst(Burst b, double maxRestFrac) {
        if (b.labeled.size() < 4 || isInDanger(b.firstSnap())) return false;
        int restSteps = 0;
        for (Record r : b.labeled) {
            if (isRestOrWait(r.keys(), r.queuedDirection())) restSteps++;
        }
        return restSteps > maxRestFrac * b.labeled.size();
    }

    static boolean isRestOrWait(int[] keys, int qdir) {
        if (qdir != 0 || keys == null || keys.length == 0) return false;
        int k0 = keys[0];
        if (k0 == 'R') return true;
        return keys.length == 1 && (k0 == '.' || k0 == ',' || k0 == '5');
    }

    /** True for pure caster classes (1=Mage, 2=Druid, 3=Priest, 4=Necromancer). */
    static boolean isCasterClass(int cls) {
        return cls >= 1 && cls <= 4;
    }

    /** True for hybrid classes (5=Paladin, 6=Rogue, 7=Ranger, 8=Blackguard). */
    static boolean isHybridClass(int cls) {
        return cls >= 5 && cls <= 8;
    }

    private static int multForClass(int cls, Config cfg) {
        if (isCasterClass(cls)) return Math.max(1, cfg.casterMult());
        if (isHybridClass(cls)) return Math.max(1, cfg.hybridMult());
        return 1;
    }

    private static void recordClassCount(int cls, AtomicLong warrior, AtomicLong hybrid, AtomicLong caster, long delta) {
        if (isCasterClass(cls)) caster.addAndGet(delta);
        else if (isHybridClass(cls)) hybrid.addAndGet(delta);
        else warrior.addAndGet(delta);
    }

    private DaggerFilter() {
    }
}
