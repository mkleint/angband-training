package angband.training.items;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.items.ItemActions.Pack;
import angband.training.items.ItemActions.Selection;
import angband.training.items.ItemActions.Source;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/**
 * How well {@link ItemActions} covers the Borg's item commands in traces: per command and item
 * list, how many selections became item symbols, which item descriptions were not recognised,
 * and whether resolving the symbols against the same snapshot gives back the Borg's keys.
 *
 * <p>Usage: ItemActionStats [--limit records-per-file] [--files N] traces-or-dirs...
 */
public final class ItemActionStats {

    public static void main(String[] args) throws IOException {
        long limit = Long.MAX_VALUE;
        int maxFiles = Integer.MAX_VALUE;
        List<Path> files = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--limit" -> limit = Long.parseLong(args[++i].replace("_", ""));
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                default -> collect(Path.of(args[i]), files);
            }
        }
        if (files.isEmpty()) {
            System.err.println("usage: ItemActionStats [--limit records-per-file] [--files N] traces-or-dirs...");
            System.exit(2);
        }
        files = files.subList(0, Math.min(maxFiles, files.size()));
        ItemCatalog cat = ItemCatalog.get();

        long records = 0, withSel = 0, symbolized = 0, sameBack = 0, differentBack = 0, failedBack = 0;
        Map<String, long[]> perCommand = new HashMap<>(); // selections, symbolized
        Map<String, Long> unparsed = new HashMap<>();
        Map<String, Long> items = new HashMap<>();
        Map<String, String> diffExamples = new HashMap<>();
        for (Path f : files) {
            System.err.println("reading " + f);
            long n = 0;
            try (TraceReader r = new TraceReader(f)) {
                for (Record rec : r) {
                    if (n++ >= limit) break;
                    records++;
                    Snapshot s = rec.snapshot();
                    boolean store = ItemActions.inStore(s);
                    int[] keys = ItemActions.stripNoRepeat(rec.keys(), store);
                    List<Selection> sel = ItemActions.selections(keys, store);
                    if (sel.isEmpty()) continue;
                    withSel++;
                    int[] sym = ItemActions.symbolize(s, keys);
                    Pack pack = null;
                    for (Selection x : sel) {
                        String key = Keys.describe(keys[x.command()]) + " " + x.source().name().toLowerCase();
                        long[] c = perCommand.computeIfAbsent(key, k -> new long[2]);
                        c[0]++;
                        if (ItemActions.isItem(sym[x.pos()])) {
                            c[1]++;
                            items.merge(cat.name(ItemActions.itemId(sym[x.pos()])), 1L, Long::sum);
                        } else if (x.source() == Source.INVENTORY || x.source() == Source.QUIVER) {
                            if (pack == null) pack = Pack.of(s);
                            unparsed.merge(Keys.describe(keys[x.command()]) + " " + describeRow(s, x.source(), keys[x.pos()]), 1L, Long::sum);
                        }
                    }
                    if (sym == keys) continue;
                    symbolized++;
                    ItemActions.Resolved back = ItemActions.resolve(s, sym);
                    if (!back.ok()) {
                        failedBack++;
                        diffExamples.putIfAbsent("failed: " + back.note(), ItemActions.describe(keys) + " -> " + ItemActions.describe(sym));
                    } else if (Arrays.equals(back.keys(), keys)) {
                        sameBack++;
                    } else {
                        differentBack++;
                        diffExamples.putIfAbsent(ItemActions.describe(keys) + " -> " + ItemActions.describe(back.keys()),
                                ItemActions.describe(sym));
                    }
                }
            }
        }

        System.out.printf("records %,d; with an item selection %,d (%.2f%%); actions with item symbols %,d%n",
                records, withSel, 100.0 * withSel / Math.max(records, 1), symbolized);
        System.out.printf("resolved back against the same screen: same keys %,d, other keys %,d, failed %,d%n",
                sameBack, differentBack, failedBack);
        System.out.println("\nselections by command and list (symbolized / all):");
        perCommand.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[0], a.getValue()[0]))
                .forEach(e -> System.out.printf("  %-14s %,10d / %,10d  %6.2f%%%n", e.getKey(), e.getValue()[1],
                        e.getValue()[0], 100.0 * e.getValue()[1] / e.getValue()[0]));
        System.out.println("\nnot recognised (command + panel row), top 40:");
        top(unparsed, 40).forEach(e -> System.out.printf("  %,9d  %s%n", e.getValue(), e.getKey()));
        System.out.println("\nitems selected, top 60:");
        top(items, 60).forEach(e -> System.out.printf("  %,9d  %s%n", e.getValue(), e.getKey()));
        System.out.println("\nround-trip differences (examples):");
        diffExamples.entrySet().stream().limit(30).forEach(e -> System.out.println("  " + e.getKey() + "   [" + e.getValue() + "]"));
    }

    private static String describeRow(Snapshot s, Source src, int key) {
        if (src == Source.QUIVER) {
            for (int y = 0; y < Snapshot.ROWS; y++) {
                String r = s.panelRow(Snapshot.EQUIP, y);
                if (r.charAt(0) == key && r.charAt(1) == ')') return r.strip();
            }
            return "(no quiver slot " + Keys.describe(key) + ")";
        }
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.charAt(0) == key && r.charAt(1) == ')') return r.strip();
        }
        return "(no inventory row " + Keys.describe(key) + ")";
    }

    private static Stream<Map.Entry<String, Long>> top(Map<String, Long> m, int n) {
        return m.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue(), a.getValue())).limit(n);
    }

    private static void collect(Path p, List<Path> out) throws IOException {
        if (Files.isDirectory(p)) {
            try (Stream<Path> s = Files.walk(p)) {
                s.filter(f -> f.toString().endsWith(".btr") || f.toString().endsWith(".btr.zst")).sorted().forEach(out::add);
            }
        } else {
            out.add(p);
        }
    }
}
