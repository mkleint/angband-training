package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Per-trace life manifest ({@code <trace>.lives}) caching each character life's starting raw
 * record offset, record count, maximum depth/level, and class/race.
 *
 * <p>Allows {@link BatchLoader} early-game lanes to sample only qualifying lives (e.g.
 * {@code maxDepth >= 5}) uniformly across each file without repeating doomed clvl-1 deaths or
 * biasing toward each file's first life.
 */
public final class LifeIndex {

    private static final String HEADER_PREFIX = "# life-index v1 fileSize=";

    public record Entry(long life, long startRec, long records, int maxDepth, int maxLev, int cls, int race) {}

    public static Path sidecarPath(Path trace) {
        return trace.resolveSibling(trace.getFileName() + ".lives");
    }

    /** Loads the cached life index for {@code trace}, scanning and caching it if missing or stale. */
    public static List<Entry> loadOrBuild(Path trace) throws IOException {
        long fileSize = Files.size(trace);
        Path sidecar = sidecarPath(trace);
        List<Entry> cached = tryRead(sidecar, fileSize);
        if (cached != null) return cached;

        List<Entry> entries = scan(trace);
        tryWrite(sidecar, fileSize, entries);
        return entries;
    }

    /**
     * Loads life indexes for all {@code files}, building any missing or stale sidecars in parallel.
     */
    public static Map<Path, List<Entry>> loadAll(List<Path> files) {
        Map<Path, List<Entry>> result = new ConcurrentHashMap<>(files.size() * 2);
        List<Path> toBuild = new ArrayList<>();
        for (Path f : files) {
            try {
                long fileSize = Files.size(f);
                List<Entry> cached = tryRead(sidecarPath(f), fileSize);
                if (cached != null) {
                    result.put(f, cached);
                } else {
                    toBuild.add(f);
                }
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
        if (!toBuild.isEmpty()) {
            int threads = Math.max(1, Math.min(Math.min(12, Runtime.getRuntime().availableProcessors()), toBuild.size()));
            System.out.printf("LifeIndex: scanning %d/%d trace files on %d threads (one-time cache)...%n",
                    toBuild.size(), files.size(), threads);
            long t0 = System.nanoTime();
            AtomicInteger done = new AtomicInteger();
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            try {
                List<Future<?>> futs = new ArrayList<>(toBuild.size());
                for (Path f : toBuild) {
                    futs.add(pool.submit(() -> {
                        try {
                            long fileSize = Files.size(f);
                            List<Entry> entries = scan(f);
                            tryWrite(sidecarPath(f), fileSize, entries);
                            result.put(f, entries);
                            int n = done.incrementAndGet();
                            if (n % 20 == 0 || n == toBuild.size()) {
                                System.out.printf("  LifeIndex: %d/%d files (%.1fs)%n",
                                        n, toBuild.size(), (System.nanoTime() - t0) / 1e9);
                            }
                        } catch (IOException e) {
                            throw new UncheckedIOException(e);
                        }
                    }));
                }
                for (Future<?> fut : futs) {
                    fut.get();
                }
            } catch (Exception e) {
                throw new RuntimeException("LifeIndex build failed", e);
            } finally {
                pool.shutdownNow();
            }
        }
        Map<Path, List<Entry>> ordered = new LinkedHashMap<>(files.size() * 2);
        for (Path f : files) ordered.put(f, result.get(f));
        return ordered;
    }

    /** Scans one trace file without allocating Snapshots or key arrays. */
    public static List<Entry> scan(Path trace) throws IOException {
        List<Entry> entries = new ArrayList<>();
        long[] seqLife = new long[2];
        int[] stats = new int[Snapshot.NSTATS];
        long recIdx = 0;
        long curLife = -1, startRec = 0, recs = 0;
        int maxDepth = 0, maxLev = 0, cls = 0, race = 0;
        try (TraceReader r = new TraceReader(trace)) {
            while (r.nextHeader(seqLife, stats)) {
                long life = seqLife[1];
                int d = Math.max(stats[Snapshot.DEPTH], stats[Snapshot.MAX_DEPTH]);
                int lv = Math.max(stats[Snapshot.LEV], stats[Snapshot.MAX_LEV]);
                if (life != curLife) {
                    if (curLife >= 0) {
                        entries.add(new Entry(curLife, startRec, recs, maxDepth, maxLev, cls, race));
                    }
                    curLife = life;
                    startRec = recIdx;
                    recs = 0;
                    maxDepth = d;
                    maxLev = lv;
                    cls = stats[Snapshot.CLASS];
                    race = stats[Snapshot.RACE];
                } else {
                    if (d > maxDepth) maxDepth = d;
                    if (lv > maxLev) maxLev = lv;
                }
                recs++;
                recIdx++;
            }
        }
        if (curLife >= 0) {
            entries.add(new Entry(curLife, startRec, recs, maxDepth, maxLev, cls, race));
        }
        return entries;
    }

    private static List<Entry> tryRead(Path sidecar, long expectedSize) {
        if (!Files.isRegularFile(sidecar)) return null;
        try (BufferedReader br = Files.newBufferedReader(sidecar)) {
            String first = br.readLine();
            if (first == null || !first.startsWith(HEADER_PREFIX)) return null;
            long size = Long.parseLong(first.substring(HEADER_PREFIX.length()).trim());
            if (size != expectedSize) return null;
            List<Entry> list = new ArrayList<>();
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isEmpty() || line.charAt(0) == '#') continue;
                String[] parts = line.split("\t");
                if (parts.length < 7) return null;
                list.add(new Entry(
                        Long.parseLong(parts[0]),
                        Long.parseLong(parts[1]),
                        Long.parseLong(parts[2]),
                        Integer.parseInt(parts[3]),
                        Integer.parseInt(parts[4]),
                        Integer.parseInt(parts[5]),
                        Integer.parseInt(parts[6])));
            }
            return list;
        } catch (IOException | NumberFormatException e) {
            return null;
        }
    }

    private static void tryWrite(Path sidecar, long fileSize, List<Entry> entries) {
        Path tmp = sidecar.resolveSibling(sidecar.getFileName() + ".tmp." + ProcessHandle.current().pid()
                + "." + Thread.currentThread().getId());
        try {
            try (BufferedWriter bw = Files.newBufferedWriter(tmp)) {
                bw.write(HEADER_PREFIX + fileSize + "\n");
                bw.write("# life\tstartRec\trecords\tmaxDepth\tmaxLev\tcls\trace\n");
                for (Entry e : entries) {
                    bw.write(e.life + "\t" + e.startRec + "\t" + e.records + "\t"
                            + e.maxDepth + "\t" + e.maxLev + "\t" + e.cls + "\t" + e.race + "\n");
                }
            }
            Files.move(tmp, sidecar, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            try {
                Files.move(tmp, sidecar, StandardCopyOption.REPLACE_EXISTING);
            } catch (IOException ignored) {
                try { Files.deleteIfExists(tmp); } catch (IOException ignored2) {}
            }
        }
    }

    /** CLI tool: builds/loads sidecars for all traces under the given roots and prints life stats. */
    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            System.err.println("usage: LifeIndex <trace files or directories>...");
            System.exit(2);
        }
        List<Path> roots = new ArrayList<>();
        for (String a : args) roots.add(Path.of(a));
        List<Path> files = BatchLoader.findTraces(roots);
        long t0 = System.nanoTime();
        Map<Path, List<Entry>> all = loadAll(files);
        double secs = (System.nanoTime() - t0) / 1e9;

        long totalLives = 0, totalRecs = 0;
        int[] depthThresholds = {1, 3, 5, 8, 10, 15, 20};
        long[] depthCounts = new long[depthThresholds.length];
        Map<Integer, long[]> byClass = new TreeMap<>(); // cls -> [total, d>=3, d>=5, d>=10]
        for (List<Entry> list : all.values()) {
            for (Entry e : list) {
                totalLives++;
                totalRecs += e.records();
                for (int i = 0; i < depthThresholds.length; i++) {
                    if (e.maxDepth() >= depthThresholds[i]) depthCounts[i]++;
                }
                long[] c = byClass.computeIfAbsent(e.cls(), k -> new long[4]);
                c[0]++;
                if (e.maxDepth() >= 3) c[1]++;
                if (e.maxDepth() >= 5) c[2]++;
                if (e.maxDepth() >= 10) c[3]++;
            }
        }
        System.out.printf("files: %d  lives: %,d  records: %,d  (%.2fs)%n", files.size(), totalLives, totalRecs, secs);
        System.out.println("lives reaching maxDepth:");
        for (int i = 0; i < depthThresholds.length; i++) {
            System.out.printf("  d >= %2d: %5d (%.1f%%)%n",
                    depthThresholds[i], depthCounts[i], 100.0 * depthCounts[i] / Math.max(1, totalLives));
        }
        System.out.println("by class id (total / d>=3 / d>=5 / d>=10):");
        byClass.forEach((cls, c) -> System.out.printf("  class %2d: %4d / %4d / %4d / %4d (d>=5: %.1f%%)%n",
                cls, c[0], c[1], c[2], c[3], 100.0 * c[2] / Math.max(1, c[0])));
    }
}
