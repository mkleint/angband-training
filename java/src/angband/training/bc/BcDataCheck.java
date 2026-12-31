package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.items.ItemActions;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Checks the behavior-cloning input pipeline: action round trip, batch contents, value ranges,
 * a decoded sample, and throughput with and without the copy to the device.
 *
 * <p>Usage: BcDataCheck [--lanes 32] [--steps 32] [--batches 200] [--device mps|cpu]
 * [--show 3] [--val] traces-or-dirs...
 */
public final class BcDataCheck {

    static final String[] STAT_NAMES = {
            "depth", "max_depth", "lev", "max_lev", "exp", "max_exp", "hp", "mhp", "sp", "msp",
            "au", "food", "dead", "has_@", "caster",
            "poisoned", "cut", "stun", "blind", "confused", "afraid", "paralyzed", "halluc",
            "amnesiac", "speed", "recall", "study_rdy", "dtrap", "ac", "mon_hp", "hunger",
            "lf_known", "lf_danger", "lf_stuff",
            "delta_hp", "delta_sp", "delta_dep", "cur_on_@",
            "los_breeders", "floor_max_breeders", "floor_poison_breeder"
    };

    public static void main(String[] args) throws Exception {
        int lanes = 32, steps = 64, batches = 200, show = 3;
        float earlyFrac = BatchLoader.DEFAULT_EARLY_FRAC;
        int earlyMinDepth = BatchLoader.DEFAULT_EARLY_MIN_DEPTH;
        String device = "mps";
        boolean val = false;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--lanes" -> lanes = Integer.parseInt(args[++i]);
                case "--steps" -> steps = Integer.parseInt(args[++i]);
                case "--batches" -> batches = Integer.parseInt(args[++i]);
                case "--early-frac" -> earlyFrac = Float.parseFloat(args[++i]);
                case "--early-min-depth" -> earlyMinDepth = Integer.parseInt(args[++i]);
                case "--show" -> show = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                case "--val" -> val = true;
                default -> roots.add(Path.of(args[i]));
            }
        }
        List<Path> all = BatchLoader.findTraces(roots);
        List<Path> train = BatchLoader.split(all, false, 5), valid = BatchLoader.split(all, true, 5);
        System.out.printf("trace files: %d (train %d, validation %d)%n", all.size(), train.size(), valid.size());
        if (all.isEmpty()) System.exit(2);

        roundTrip(all.get(0), 200_000);

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        long masked = 0, resets = 0, steps0 = 0;
        int lastFullPanels = 0, lastSpellPanels = 0;
        long[] lengths = new long[ActionCodec.MAX_LEN + 1];
        float[] min = new float[ObservationEncoder.STATS], max = new float[ObservationEncoder.STATS];
        Arrays.fill(min, Float.MAX_VALUE);
        Arrays.fill(max, -Float.MAX_VALUE);
        long[] tokenCounts = new long[ActionCodec.VOCAB];
        double weightSum = 0;

        long t0 = System.nanoTime(), loaderNanos = 0, deviceNanos = 0;
        try (BatchLoader loader = new BatchLoader(val ? valid : train, lanes, steps, 1,
                        BatchLoader.DEFAULT_MAX_FROZEN_RUN, val ? 0 : BatchLoader.DEFAULT_DEATH_TAIL,
                        BatchLoader.DEFAULT_NON_MOVE_WEIGHT, BatchLoader.DEFAULT_DANGER_MULT,
                        !val, val ? 0.0f : earlyFrac, BatchLoader.DEFAULT_EARLY_MAX_LEV, earlyMinDepth, 4);
                NDManager manager = NDManager.newBaseManager(dev)) {
            Batch first = loader.next();
            System.out.printf("first batch after %.1f s (lanes start at random offsets)%n", (System.nanoTime() - t0) / 1e9);
            show(first, show);

            for (int k = 0; k < batches; k++) {
                long a = System.nanoTime();
                Batch b = k == 0 ? first : loader.next();
                long c = System.nanoTime();
                try (NDManager sub = manager.newSubManager()) {
                    NDList nd = BatchTensors.toNDList(sub, b);
                    NDArray out = nd.get(BatchTensors.ACTION_OUT);
                    if (k == 0) {
                        for (NDArray x : nd) {
                            System.out.printf("  %-18s %-18s %-6s %s%n", x.getName(), x.getShape(), x.getDataType(), x.getDevice());
                        }
                    }
                    out.sum().getLong(); // wait for the copy to finish
                }
                long d = System.nanoTime();
                if (k > 0) {
                    loaderNanos += c - a;
                    deviceNanos += d - c;
                }

                lastFullPanels = b.fullPanelCount;
                lastSpellPanels = b.spellPanelCount;
                for (int i = 0; i < b.size(); i++) {
                    steps0++;
                    if (b.actionMask[i] == 0) masked++;
                    else weightSum += b.actionWeight[i];
                    if (b.reset[i] != 0) resets++;
                    int off = i * ActionCodec.MAX_LEN, n = 0;
                    while (n < ActionCodec.MAX_LEN && b.actionOut[off + n] != ActionCodec.PAD) {
                        tokenCounts[b.actionOut[off + n]]++;
                        n++;
                    }
                    lengths[n]++;
                    for (int s = 0; s < ObservationEncoder.STATS; s++) {
                        float v = b.stats[i * ObservationEncoder.STATS + s];
                        min[s] = Math.min(min[s], v);
                        max[s] = Math.max(max[s], v);
                    }
                }
            }
            double secs = (System.nanoTime() - t0) / 1e9;
            System.out.printf("%n%d batches of %dx%d = %,d decisions in %.1f s%n", batches, lanes, steps, steps0, secs);
            System.out.printf("steady state: waiting for loader %.1f ms/batch, copy to %s %.1f ms/batch -> %,.0f decisions/s%n",
                    loaderNanos / 1e6 / (batches - 1), dev, deviceNanos / 1e6 / (batches - 1),
                    (batches - 1) * (double) lanes * steps / ((loaderNanos + deviceNanos) / 1e9));
            System.out.printf("distinct panels (last): full %d/%d, spells %d/%d; mean actionWeight %.3f%n",
                    lastFullPanels, lanes * steps * ObservationEncoder.FULL_PANELS,
                    lastSpellPanels, lanes * steps, weightSum / Math.max(1, steps0 - masked));
            System.out.printf("masked (dead, too long or unknown key): %.2f%%, rejected actions: %,d, resets: %,d, epoch %d%n",
                    100.0 * masked / steps0, loader.tooLongActions(), resets, loader.epoch());
            System.out.println("filter: " + loader.filterReport());
        }

        System.out.println("tokens per action incl. EOS (0 = masked):");
        for (int n = 0; n <= ActionCodec.MAX_LEN; n++) {
            if (lengths[n] > 0) System.out.printf("  %2d: %.3f%%%n", n, 100.0 * lengths[n] / steps0);
        }
        System.out.println("stats ranges:");
        for (int s = 0; s < ObservationEncoder.STATS; s++) {
            System.out.printf("  %-10s %7.3f .. %7.3f%n", STAT_NAMES[s], min[s], max[s]);
        }
        int unseen = 0, unseenItems = 0;
        long itemTokens = 0;
        for (int t = ActionCodec.UNK + 1; t < ActionCodec.VOCAB; t++) {
            if (ActionCodec.isItemToken(t)) {
                itemTokens += tokenCounts[t];
                if (tokenCounts[t] == 0) unseenItems++;
            } else if (tokenCounts[t] == 0) {
                unseen++;
            }
        }
        System.out.println("never-seen key tokens: " + unseen + " of " + (ActionCodec.ITEM_TOKEN_BASE - ActionCodec.UNK - 1));
        System.out.printf("item tokens: %,d; never-seen item kinds: %d of %d%n", itemTokens, unseenItems, ActionCodec.ITEMS);
    }

    /**
     * Checks that encode/decode reproduces the item-symbol actions exactly, and how often
     * resolving the item symbols against the same screen gives back the Borg's keys (it can't
     * when the pack holds two stacks of the same kind).
     */
    private static void roundTrip(Path file, int limit) throws Exception {
        int[] buf = new int[ActionCodec.MAX_LEN];
        long ok = 0, rejected = 0, n = 0, items = 0, sameKeys = 0, otherKeys = 0, unresolved = 0;
        try (TraceReader r = new TraceReader(file)) {
            for (TraceReader.Record rec : r) {
                if (n++ >= limit) break;
                int[] norm = ItemActions.stripNoRepeat(rec.keys(), ItemActions.inStore(rec.snapshot()));
                int[] keys = ItemActions.symbolize(rec.snapshot(), norm);
                int len = ActionCodec.encode(keys, rec.queuedDirection(), buf, 0);
                if (len < 0) {
                    rejected++;
                    continue;
                }
                int[] expect = rec.queuedDirection() != 0 ? appended(keys, rec.queuedDirection()) : keys;
                if (!Arrays.equals(expect, ActionCodec.decode(buf, 0))) {
                    throw new AssertionError("round trip failed for " + ActionCodec.describe(expect));
                }
                ok++;
                if (keys != norm) {
                    items++;
                    ItemActions.Resolved back = ItemActions.resolve(rec.snapshot(), keys);
                    if (!back.ok()) unresolved++;
                    else if (Arrays.equals(back.keys(), norm)) sameKeys++;
                    else otherKeys++;
                }
            }
        }
        System.out.printf("action round trip: %,d ok, %,d rejected (too long or unknown key)%n", ok, rejected);
        System.out.printf("actions with item tokens: %,d; resolved to the Borg's keys %,d, to other letters %,d, failed %,d%n",
                items, sameKeys, otherKeys, unresolved);
    }

    private static int[] appended(int[] keys, int k) {
        int[] r = Arrays.copyOf(keys, keys.length + 1);
        r[keys.length] = k;
        return r;
    }

    /** Prints the first steps of lane 0: the crop, a few stats and the target keys. */
    private static void show(Batch b, int count) {
        int c = ObservationEncoder.CROP;
        for (int t = 0; t < Math.min(count, b.steps); t++) {
            int i = t; // lane 0
            System.out.printf("%nlane 0 step %d  seq %d  reset %s  mask %s  file %s%n", t, b.seq[i],
                    b.reset[i] != 0, b.actionMask[i] != 0, b.laneFile[0]);
            System.out.println("message: " + screenRow(b, i, 0).strip());
            for (int y = 0; y < c; y++) {
                StringBuilder sb = new StringBuilder("  ");
                for (int x = 0; x < c; x++) {
                    int id = b.cropChars[i * c * c + y * c + x];
                    sb.append(id == ObservationEncoder.CHAR_PAD ? '░' : id == ObservationEncoder.CHAR_OTHER ? '?' : (char) (id + 0x20));
                }
                System.out.println(sb);
            }
            for (int p = 0; p < ObservationEncoder.FULL_PANELS; p++) {
                System.out.println("[" + Snapshot.PANEL_NAMES[p] + "]");
                for (int y = 0; y < Snapshot.ROWS; y++) {
                    String row = idRow(b.fullPanelChars, b.fullPanelIndex[i * ObservationEncoder.FULL_PANELS + p] * Snapshot.CELLS + y * Snapshot.COLS, Snapshot.COLS).stripTrailing();
                    if (!row.isEmpty()) System.out.println("  " + row);
                }
            }
            System.out.println("[" + Snapshot.PANEL_NAMES[Snapshot.SPELLS] + "]");
            int sBase = b.spellPanelIndex[i] * ObservationEncoder.SPELL_ENTRIES * ObservationEncoder.SPELL_WIDTH;
            for (int e = 0; e < ObservationEncoder.SPELL_ENTRIES; e++) {
                String row = idRow(b.spellPanelChars, sBase + e * ObservationEncoder.SPELL_WIDTH, ObservationEncoder.SPELL_WIDTH).stripTrailing();
                if (!row.isEmpty()) System.out.println("  " + row);
            }
            int so = i * ObservationEncoder.STATS;
            System.out.printf("depth %.0f  lev %.0f  hp %.2f  ac %.0f  race %d  class %d  weight %.2f%n",
                    b.stats[so] * 50, b.stats[so + 2] * 50, b.stats[so + 6], b.stats[so + ObservationEncoder.CORE_STATS + StatusParser.IDX_AC] * 100,
                    b.race[i], b.cls[i], b.actionWeight[i]);
            System.out.println("target: " + ActionCodec.describe(ActionCodec.decode(b.actionOut, i * ActionCodec.MAX_LEN))
                    + "   decoder input starts with BOS: " + (b.actionIn[i * ActionCodec.MAX_LEN] == ActionCodec.BOS));
        }
    }

    private static String screenRow(Batch b, int i, int y) {
        return idRow(b.screenChars, i * Snapshot.CELLS + y * Snapshot.COLS, Snapshot.COLS);
    }

    /** Decodes one row of char ids starting at off. */
    private static String idRow(byte[] ids, int off, int width) {
        StringBuilder sb = new StringBuilder();
        for (int x = 0; x < width; x++) {
            int id = ids[off + x];
            sb.append(id == ObservationEncoder.CHAR_OTHER ? '?' : (char) (id + 0x20));
        }
        return sb.toString();
    }
}
