package angband.training.store;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BatchLoader;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import ai.djl.Device;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Extracts labeled store decision examples ({@code BUY(w)}, {@code SELL(m)}, natural {@code LEAVE},
 * and synthesized post-visit {@code LEAVE}) from Borg traces into {@code .sdec.gz} files.
 *
 * <p>Post-visit {@code LEAVE} synthesis solves the Borg pre-filtering bias: the Borg only walks
 * into a store when its internal shop memory says there is a transaction to make (so raw traces
 * are ~97% buy/sell and only ~3% Esc). Whenever the Borg finishes a shop visit and walks away
 * without re-entering, we capture the exact post-transaction inventory/gold/equipment paired with
 * that store's remaining wares as a ground-truth {@code LEAVE} example.
 *
 * <p>Usage: StoreExampleExtractor [options] &lt;trace files or dirs&gt;...
 */
public final class StoreExampleExtractor {

    public static final int MAGIC = 0x53444543; // "SDEC"
    public static final int KIND_BUY = 0;
    public static final int KIND_SELL = 1;
    public static final int KIND_LEAVE_NATURAL = 2;
    public static final int KIND_LEAVE_POST = 3;
    public static final String[] KIND_NAMES = {"buy", "sell", "leave_nat", "leave_post"};

    /** One serialized store decision example. */
    public record StoreExample(int kind, int actionIdx, int storeType,
            List<Ware> wares, List<InvEntry> inven, int quiverArrows, int quiverBolts, int quiverShots,
            String[] equipRaw, CharContext ctx,
            float[][] wareGearScores, float[][] sellGearScores) {}

    private static void usage() {
        System.err.println("""
                usage: StoreExampleExtractor [options] <trace files or dirs>...
                  --out DIR            output dir (writes train.sdec.gz & val.sdec.gz)
                  --gear-model PATH    optional Module A GearScorer dir/params to precompute gear scores
                  --device mps|cpu     device for --gear-model (default mps)
                  --val-percent P      files held out for validation (default 10)
                  --files N            limit total trace files scanned (default all)
                  --threads T          worker threads (default 8)
                  --buy-cap N          max repeated buys of same item per shop visit (default 6; 0 = unlimited)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path out = Path.of("runs/store-data");
        Path gearModel = null;
        String device = "mps";
        int valPercent = 10, maxFiles = Integer.MAX_VALUE, threads = 8, buyCap = 6;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--gear-model" -> gearModel = Path.of(args[++i]);
                case "--device" -> device = args[++i];
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--buy-cap" -> buyCap = Integer.parseInt(args[++i]);
                case "-h", "--help" -> usage();
                default -> {
                    if (args[i].startsWith("--")) usage();
                    roots.add(Path.of(args[i]));
                }
            }
        }
        if (roots.isEmpty()) usage();

        List<Path> all = BatchLoader.findTraces(roots);
        if (all.size() > maxFiles) all = new ArrayList<>(all.subList(0, maxFiles));
        List<Path> trainFiles = BatchLoader.split(all, false, valPercent);
        List<Path> valFiles = BatchLoader.split(all, true, valPercent);
        if (valFiles.isEmpty() && trainFiles.size() > 1) {
            valFiles = List.of(trainFiles.remove(trainFiles.size() - 1));
        }

        Device dev = "mps".equals(device) ? Device.of("mps", 0) : Device.fromName(device);
        Files.createDirectories(out);
        try (GearEvaluator gearEval = gearModel != null ? GearEvaluator.load(gearModel, dev) : null) {
            System.out.printf("extracting store decisions from %d train + %d val files (threads=%d, buyCap=%d, gearModel=%s)...%n",
                    trainFiles.size(), valFiles.size(), threads, buyCap, gearModel);
            long t0 = System.nanoTime();
            extractSplit(trainFiles, out.resolve("train.sdec.gz"), threads, buyCap, gearEval, "train");
            extractSplit(valFiles, out.resolve("val.sdec.gz"), threads, buyCap, gearEval, "val");
            System.out.printf("done in %.1fs%n", (System.nanoTime() - t0) / 1e9);
        }
    }

    private static final int WRITE_BATCH = 256;

    @FunctionalInterface
    private interface ExampleSink {
        void writeBatch(List<StoreExample> batch) throws IOException;
    }

    private static void extractSplit(List<Path> files, Path dest, int threads, int buyCap,
            GearEvaluator gearEval, String label) throws Exception {
        Path tmp = dest.resolveSibling(dest.getFileName() + ".tmp");
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, Math.min(threads, Math.max(1, files.size()))));
        AtomicInteger done = new AtomicInteger();
        long[] counts = new long[4];
        long decisions = 0;
        boolean ok = false;
        try {
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(
                    new GZIPOutputStream(Files.newOutputStream(tmp), 65536), 65536))) {
                out.writeInt(MAGIC);
                ExampleSink sink = batch -> {
                    synchronized (out) {
                        for (StoreExample ex : batch) {
                            writeExample(out, ex);
                            counts[ex.kind]++;
                        }
                    }
                };
                List<Future<Long>> futures = new ArrayList<>(files.size());
                for (Path f : files) {
                    futures.add(pool.submit(() -> {
                        long dec = extractFile(f, buyCap, gearEval, sink);
                        int n = done.incrementAndGet();
                        if (n % 10 == 0 || n == files.size()) {
                            System.err.printf("  [%s] %d/%d files...%n", label, n, files.size());
                        }
                        return dec;
                    }));
                }
                for (Future<Long> fut : futures) {
                    decisions += fut.get();
                }
            }
            Files.move(tmp, dest, StandardCopyOption.REPLACE_EXISTING);
            ok = true;
        } finally {
            pool.shutdownNow();
            if (!ok) Files.deleteIfExists(tmp);
        }
        long tot = counts[0] + counts[1] + counts[2] + counts[3];
        System.out.printf("%s: %,d examples from %,d decisions -> %s (buy=%,d, sell=%,d, leave_nat=%,d, leave_post=%,d)%n",
                label, tot, decisions, dest, counts[0], counts[1], counts[2], counts[3]);
    }

    private static final class PendingLeave {
        int storeType;
        List<Ware> remainingWares;
        Snapshot postSnap;
        float[] postStats;
        boolean hasPostStats;
        int stepsSinceStore;
    }

    private static void emitExample(List<StoreExample> buf, StoreExample ex, ExampleSink sink) throws IOException {
        buf.add(ex);
        if (buf.size() >= WRITE_BATCH) {
            sink.writeBatch(buf);
            buf.clear();
        }
    }

    private static long extractFile(Path file, int buyCap, GearEvaluator gearEval, ExampleSink sink) throws IOException {
        GearCatalog gc = GearCatalog.get();
        List<StoreExample> buf = new ArrayList<>(WRITE_BATCH);
        long decisions = 0, lastLife = -1;
        float[] lastStats = new float[5];
        boolean hasLastStats = false;
        PendingLeave pending = null;
        int lastStoreType = -1, lastBoughtItemId = -1, repeatBuyCount = 0;

        TraceReader tr;
        try {
            tr = new TraceReader(file);
        } catch (IOException e) {
            System.err.println("warning: error reading " + file + ": " + e.getMessage());
            return 0;
        }
        try (tr) {
            while (true) {
                TraceReader.Record rec;
                try {
                    rec = tr.next();
                } catch (IOException e) {
                    System.err.println("warning: error reading " + file + ": " + e.getMessage());
                    break;
                }
                if (rec == null) break;
                decisions++;
                if (rec.life() != lastLife) {
                    lastLife = rec.life();
                    hasLastStats = false;
                    pending = null;
                    lastStoreType = -1;
                    lastBoughtItemId = -1;
                    repeatBuyCount = 0;
                }
                Snapshot s = rec.snapshot();
                int[] k = rec.keys();

                if (s.row(8).startsWith("STR:")) {
                    CharContext tmp = GearCatalog.parseCharContext(s);
                    lastStats[0] = tmp.str();
                    lastStats[1] = tmp.intel();
                    lastStats[2] = tmp.wis();
                    lastStats[3] = tmp.dex();
                    lastStats[4] = tmp.con();
                    hasLastStats = true;
                }

                int storeType = StoreScreen.parseStoreType(s);
                if (storeType < 0) {
                    if (pending != null) {
                        if (pending.postSnap == null) {
                            pending.postSnap = s;
                            pending.postStats = lastStats.clone();
                            pending.hasPostStats = hasLastStats;
                        }
                        pending.stepsSinceStore++;
                        boolean leftTown = s.stat(Snapshot.DEPTH) > 0;
                        boolean inHome = s.row(3).contains("Home Inventory") || s.row(2).contains("Home Inventory");
                        if (leftTown || inHome || pending.stepsSinceStore >= 4) {
                            emitPostLeave(buf, pending, gc, gearEval, sink);
                            pending = null;
                            lastStoreType = -1;
                            lastBoughtItemId = -1;
                            repeatBuyCount = 0;
                        }
                    }
                    continue;
                }

                // We are inside a real store!
                if (pending != null && pending.storeType != storeType) {
                    // Borg moved to a DIFFERENT store -> finished with the previous store!
                    emitPostLeave(buf, pending, gc, gearEval, sink);
                    pending = null;
                    lastBoughtItemId = -1;
                    repeatBuyCount = 0;
                }
                if (storeType != lastStoreType) {
                    lastStoreType = storeType;
                    lastBoughtItemId = -1;
                    repeatBuyCount = 0;
                }

                if (k.length == 0) continue;
                int i = 0;
                while (i < k.length && (k[i] == Keys.ESCAPE || k[i] == Keys.ENTER)) i++;

                StoreScreen sc = StoreScreen.parse(s);
                if (sc == null) continue;
                CharContext ctx = withCachedStats(s, lastStats, hasLastStats);
                GearItem[] eq = gc.parseEquipment(s);

                if (i >= k.length) {
                    // Natural LEAVE (<Esc>)
                    emitExample(buf, buildExample(KIND_LEAVE_NATURAL, StoreFeatureEncoder.LEAVE_ACTION, sc, eq, ctx, gearEval), sink);
                    pending = null;
                    continue;
                }

                int c = k[i];
                if (c == 's' && i + 1 < k.length && k[i + 1] != 'p') {
                    int invIdx = sc.findInvenByLetter((char) k[i + 1]);
                    if (invIdx >= 0) {
                        boolean[] legal = sc.legalSells(ctx.cls());
                        if (legal[invIdx]) {
                            emitExample(buf, buildExample(KIND_SELL, StoreFeatureEncoder.MAX_WARES + invIdx, sc, eq, ctx, gearEval), sink);
                            pending = new PendingLeave();
                            pending.storeType = storeType;
                            pending.remainingWares = sc.wares;
                        }
                    }
                    lastBoughtItemId = -1;
                    repeatBuyCount = 0;
                } else if (Character.isLetter(c) && i + 1 < k.length && k[i + 1] == 'p') {
                    int wIdx = sc.findWareByLetter((char) c);
                    if (wIdx >= 0) {
                        boolean[] legal = sc.legalBuys(ctx.au());
                        if (legal[wIdx]) {
                            Ware w = sc.wares.get(wIdx);
                            if (w.itemId() >= 0 && w.itemId() == lastBoughtItemId) {
                                repeatBuyCount++;
                            } else {
                                lastBoughtItemId = w.itemId();
                                repeatBuyCount = 1;
                            }
                            // Cap huge 40x arrow/scroll streaks so they don't dominate training,
                            // while always keeping the first `buyCap` buys AND updating pendingLeave!
                            if (buyCap <= 0 || repeatBuyCount <= buyCap) {
                                emitExample(buf, buildExample(KIND_BUY, wIdx, sc, eq, ctx, gearEval), sink);
                            }
                            pending = new PendingLeave();
                            pending.storeType = storeType;
                            pending.remainingWares = StoreScreen.afterBuyingOne(sc.wares, wIdx);
                        }
                    }
                }
            }
        }
        if (!buf.isEmpty()) {
            sink.writeBatch(buf);
            buf.clear();
        }
        return decisions;
    }

    private static void emitPostLeave(List<StoreExample> buf, PendingLeave p, GearCatalog gc,
            GearEvaluator gearEval, ExampleSink sink) throws IOException {
        if (p.postSnap == null) return;
        Snapshot ps = p.postSnap;
        List<InvEntry> inv = StoreScreen.parseInven(ps);
        int[] q = StoreScreen.parseQuiverCounts(ps);
        StoreScreen postSc = new StoreScreen(p.storeType, p.remainingWares, inv, q[0], q[1], q[2]);
        CharContext ctx = withCachedStats(ps, p.postStats, p.hasPostStats);
        GearItem[] eq = gc.parseEquipment(ps);
        emitExample(buf, buildExample(KIND_LEAVE_POST, StoreFeatureEncoder.LEAVE_ACTION, postSc, eq, ctx, gearEval), sink);
    }

    private static StoreExample buildExample(int kind, int actionIdx, StoreScreen sc, GearItem[] eq,
            CharContext ctx, GearEvaluator gearEval) {
        String[] eqRaw = new String[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eqRaw[i] = eq[i].present ? eq[i].raw : "";
        float[][] wScores = StoreFeatureEncoder.scoreGearEntries(sc.wares, eq, ctx, gearEval, true);
        float[][] sScores = StoreFeatureEncoder.scoreGearEntries(sc.inven, eq, ctx, gearEval, false);
        return new StoreExample(kind, actionIdx, sc.storeType, sc.wares, sc.inven,
                sc.quiverArrows, sc.quiverBolts, sc.quiverShots, eqRaw, ctx, wScores, sScores);
    }

    private static CharContext withCachedStats(Snapshot s, float[] lastStats, boolean hasLastStats) {
        CharContext c = GearCatalog.parseCharContext(s);
        if (c.hasSidebarStats() || !hasLastStats) return c;
        return new CharContext(c.race(), c.cls(), c.clvl(), c.depth(), c.maxDepth(),
                c.mhp(), c.msp(), c.au(), c.caster(),
                lastStats[0], lastStats[1], lastStats[2], lastStats[3], lastStats[4], true, c.burdenLb(), c.ammoMask());
    }

    // --- Binary serialization ---

    public static void writeExample(DataOutputStream out, StoreExample ex) throws IOException {
        out.writeByte(ex.kind);
        out.writeByte(ex.actionIdx);
        out.writeByte(ex.storeType);
        out.writeShort(ex.quiverArrows);
        out.writeShort(ex.quiverBolts);
        out.writeShort(ex.quiverShots);

        out.writeByte(ex.wares.size());
        for (int i = 0; i < ex.wares.size(); i++) {
            Ware w = ex.wares.get(i);
            out.writeByte(w.letter());
            out.writeUTF(w.rawDesc());
            out.writeShort(w.stackCount());
            out.writeFloat(w.weightLb());
            out.writeInt(w.price());
            float[] gs = ex.wareGearScores[i];
            if (gs != null) {
                out.writeByte(1);
                out.writeFloat(gs[0]);
                out.writeFloat(gs[1]);
                out.writeFloat(gs[2]);
            } else {
                out.writeByte(0);
            }
        }

        out.writeByte(ex.inven.size());
        for (int i = 0; i < ex.inven.size(); i++) {
            InvEntry e = ex.inven.get(i);
            out.writeByte(e.letter());
            out.writeUTF(e.rawDesc());
            out.writeShort(e.stackCount());
            out.writeFloat(e.weightLb());
            float[] gs = ex.sellGearScores[i];
            if (gs != null) {
                out.writeByte(1);
                out.writeFloat(gs[0]);
                out.writeFloat(gs[1]);
                out.writeFloat(gs[2]);
            } else {
                out.writeByte(0);
            }
        }

        for (int i = 0; i < GearProps.NUM_EQUIP; i++) out.writeUTF(ex.equipRaw[i]);

        CharContext c = ex.ctx;
        out.writeByte(c.race());
        out.writeByte(c.cls());
        out.writeShort(c.clvl());
        out.writeShort(c.depth());
        out.writeShort(c.maxDepth());
        out.writeInt(c.mhp());
        out.writeInt(c.msp());
        out.writeInt(c.au());
        out.writeByte((c.caster() ? 1 : 0) | (c.hasSidebarStats() ? 2 : 0) | ((c.ammoMask() & 0xF) << 2));
        out.writeFloat(c.str());
        out.writeFloat(c.intel());
        out.writeFloat(c.wis());
        out.writeFloat(c.dex());
        out.writeFloat(c.con());
        out.writeFloat(c.burdenLb());
    }

    /** Streaming reader over a {@code .sdec.gz} dataset so training does not need to hold millions of examples in heap. */
    public static final class ExampleReader implements AutoCloseable {
        private final DataInputStream in;
        private final angband.training.items.ItemCatalog ic = angband.training.items.ItemCatalog.get();
        private final GearCatalog gc = GearCatalog.get();

        public ExampleReader(Path file) throws IOException {
            DataInputStream dis = new DataInputStream(new BufferedInputStream(
                    new GZIPInputStream(Files.newInputStream(file), 65536), 65536));
            try {
                int magic = dis.readInt();
                if (magic != MAGIC) throw new IOException("bad sdec magic: " + Integer.toHexString(magic));
            } catch (IOException | RuntimeException e) {
                dis.close();
                throw e;
            }
            this.in = dis;
        }

        /** Reads the next example, or returns {@code null} at EOF. */
        public StoreExample next() throws IOException {
            int kind;
            try {
                kind = in.readUnsignedByte();
            } catch (EOFException eof) {
                return null;
            }
            int actionIdx = in.readUnsignedByte();
            int storeType = in.readUnsignedByte();
            int qA = in.readUnsignedShort();
            int qB = in.readUnsignedShort();
            int qS = in.readUnsignedShort();

            int nw = in.readUnsignedByte();
            List<Ware> wares = new ArrayList<>(nw);
            float[][] wScores = new float[nw][];
            for (int i = 0; i < nw; i++) {
                char let = (char) in.readUnsignedByte();
                String desc = in.readUTF();
                int cnt = in.readUnsignedShort();
                float wt = in.readFloat();
                int price = in.readInt();
                wares.add(new Ware(let, desc, cnt, wt, price, ic.parse(desc), gc.parse(desc)));
                if (in.readUnsignedByte() != 0) {
                    wScores[i] = new float[] {in.readFloat(), in.readFloat(), in.readFloat()};
                }
            }

            int ni = in.readUnsignedByte();
            List<InvEntry> inv = new ArrayList<>(ni);
            float[][] sScores = new float[ni][];
            for (int i = 0; i < ni; i++) {
                char let = (char) in.readUnsignedByte();
                String desc = in.readUTF();
                int cnt = in.readUnsignedShort();
                float wt = in.readFloat();
                inv.add(new InvEntry(let, desc, cnt, wt, ic.parse(desc), gc.parse(desc)));
                if (in.readUnsignedByte() != 0) {
                    sScores[i] = new float[] {in.readFloat(), in.readFloat(), in.readFloat()};
                }
            }

            String[] eqRaw = new String[GearProps.NUM_EQUIP];
            for (int i = 0; i < GearProps.NUM_EQUIP; i++) eqRaw[i] = in.readUTF();

            int race = in.readByte();
            int cls = in.readByte();
            int clvl = in.readShort();
            int depth = in.readShort();
            int maxDepth = in.readShort();
            int mhp = in.readInt();
            int msp = in.readInt();
            int au = in.readInt();
            int flags = in.readUnsignedByte();
            float str = in.readFloat(), intel = in.readFloat(), wis = in.readFloat(),
                    dex = in.readFloat(), con = in.readFloat(), burden = in.readFloat();
            CharContext ctx = new CharContext(race, cls, clvl, depth, maxDepth, mhp, msp, au,
                    (flags & 1) != 0, str, intel, wis, dex, con, (flags & 2) != 0, burden, (flags >>> 2) & 0xF);
            return new StoreExample(kind, actionIdx, storeType, wares, inv, qA, qB, qS,
                    eqRaw, ctx, wScores, sScores);
        }

        /** Skips the next example without decoding strings or parsing items; returns {@code false} at EOF. */
        public boolean skipNext() throws IOException {
            try {
                in.readUnsignedByte(); // kind
            } catch (EOFException eof) {
                return false;
            }
            in.skipNBytes(8); // actionIdx(1) + storeType(1) + 3 quiver shorts(6)
            int nw = in.readUnsignedByte();
            for (int i = 0; i < nw; i++) {
                in.skipNBytes(1); // letter
                int utfLen = in.readUnsignedShort();
                in.skipNBytes(utfLen + 10L); // desc + stackCount(2) + weightLb(4) + price(4)
                if (in.readUnsignedByte() != 0) in.skipNBytes(12);
            }
            int ni = in.readUnsignedByte();
            for (int i = 0; i < ni; i++) {
                in.skipNBytes(1); // letter
                int utfLen = in.readUnsignedShort();
                in.skipNBytes(utfLen + 6L); // desc + stackCount(2) + weightLb(4)
                if (in.readUnsignedByte() != 0) in.skipNBytes(12);
            }
            for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
                int utfLen = in.readUnsignedShort();
                in.skipNBytes(utfLen);
            }
            // CharContext: race(1)+cls(1)+clvl(2)+depth(2)+maxDepth(2)+mhp(4)+msp(4)+au(4)+flags(1)+6*float(24) = 45
            in.skipNBytes(45);
            return true;
        }

        @Override
        public void close() throws IOException {
            in.close();
        }
    }

    public static ExampleReader openReader(Path file) throws IOException {
        return new ExampleReader(file);
    }

    public static List<StoreExample> readExamples(Path file) throws IOException {
        List<StoreExample> out = new ArrayList<>();
        try (ExampleReader r = openReader(file)) {
            StoreExample ex;
            while ((ex = r.next()) != null) out.add(ex);
        }
        return out;
    }
}
