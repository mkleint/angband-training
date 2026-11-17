package angband.training;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.stream.Stream;

/**
 * Sanity check for collected traces: record counts, characters played,
 * depth distribution and which keys the Borg presses first.
 *
 * Usage: TraceStats [--show N] <trace files or directories>...
 */
public final class TraceStats {

    public static void main(String[] args) throws IOException {
        int show = 0;
        List<Path> files = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            if (args[i].equals("--show")) {
                show = Integer.parseInt(args[++i]);
            } else {
                collect(Path.of(args[i]), files);
            }
        }
        if (files.isEmpty()) {
            System.err.println("usage: TraceStats [--show N] <trace files or directories>...");
            System.exit(2);
        }

        long records = 0, lives = 0, keys = 0, withDir = 0;
        Map<Integer, Long> depth = new TreeMap<>();
        Map<Integer, Long> firstKey = new TreeMap<>();
        Map<Integer, Long> keyCount = new TreeMap<>();
        long start = System.nanoTime();

        for (Path f : files) {
            long lastLife = -1;
            try (TraceReader r = new TraceReader(f)) {
                for (TraceReader.Record rec : r) {
                    records++;
                    if (rec.life() != lastLife) {
                        lives++;
                        lastLife = rec.life();
                    }
                    keys += rec.keys().length;
                    if (rec.queuedDirection() != 0) withDir++;
                    depth.merge(rec.snapshot().stat(Snapshot.DEPTH), 1L, Long::sum);
                    firstKey.merge(rec.firstKey(), 1L, Long::sum);
                    keyCount.merge(rec.keys().length, 1L, Long::sum);
                    if (show > 0) {
                        show--;
                        System.out.println(rec.snapshot().text());
                        for (int p = 0; p < Snapshot.PANELS; p++) {
                            System.out.println("[" + Snapshot.PANEL_NAMES[p] + "]");
                            System.out.print(rec.snapshot().panelText(p));
                        }
                        System.out.println("keys: " + describe(rec.keys()) + "  queued dir: "
                                + (rec.queuedDirection() == 0 ? "-" : Keys.describe(rec.queuedDirection())));
                        System.out.println("-".repeat(Snapshot.COLS));
                    }
                }
            }
        }

        double secs = (System.nanoTime() - start) / 1e9;
        System.out.printf("files: %d  decisions: %,d  characters: %d  keys/decision: %.2f  (read at %,.0f/s)%n",
                files.size(), records, lives, records == 0 ? 0 : (double) keys / records, records / secs);
        System.out.printf("decisions with a queued direction: %.1f%%%n", pct(withDir, records));

        final long total = records;
        System.out.println("\ndepth distribution:");
        depth.forEach((d, n) -> System.out.printf("  L%-3d %6.2f%%%n", d, pct(n, total)));

        System.out.println("\nkeys per decision:");
        keyCount.forEach((k, n) -> System.out.printf("  %-3d %6.2f%%%n", k, pct(n, total)));

        System.out.println("\nfirst key of each decision (top 30):");
        firstKey.entrySet().stream()
                .sorted((a, b) -> Long.compare(b.getValue(), a.getValue()))
                .limit(30)
                .forEach(e -> System.out.printf("  %-8s %6.2f%%%n", Keys.describe(e.getKey()), pct(e.getValue(), total)));
    }

    private static void collect(Path p, List<Path> out) throws IOException {
        if (Files.isDirectory(p)) {
            try (Stream<Path> s = Files.walk(p)) {
                s.filter(f -> f.toString().endsWith(".btr") || f.toString().endsWith(".btr.zst"))
                        .sorted().forEach(out::add);
            }
        } else {
            out.add(p);
        }
    }

    private static String describe(int[] keys) {
        StringBuilder sb = new StringBuilder();
        for (int k : keys) sb.append(Keys.describe(k));
        return sb.toString();
    }

    private static double pct(long n, long total) {
        return total == 0 ? 0 : 100.0 * n / total;
    }
}
