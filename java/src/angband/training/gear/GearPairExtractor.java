package angband.training.gear;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BatchLoader;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.items.ItemActions;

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
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Extracts labeled pairwise gear-preference examples from Borg trace files and saves/loads them
 * in a compact gzipped binary format ({@code .gpair.gz}).
 *
 * <p>Each pair records:
 * <ul>
 *   <li>the physical equipment slot being decided ({@code 0..11}),</li>
 *   <li>the winning item description and the losing item description (or {@code ""} for empty slot),</li>
 *   <li>all 11 other equipped items worn at that moment (for kit synergy / resistance coverage),</li>
 *   <li>character context (race, class, clvl, depth, HP, SP, gold, STR..CON, burden),</li>
 *   <li>source type ({@link #SRC_WIELD_SWAP}, {@link #SRC_WIELD_EMPTY}, {@link #SRC_BUY_GEAR},
 *       {@link #SRC_DROP_GEAR}, {@link #SRC_SELL_GEAR}, {@link #SRC_LIGHT_SWAP}).</li>
 * </ul>
 *
 * <p>Usage: GearPairExtractor [options] &lt;trace files or dirs&gt;...
 */
public final class GearPairExtractor {

    public static final int MAGIC = 0x47505231; // "GPR1"
    public static final int SRC_WIELD_SWAP = 0;
    public static final int SRC_WIELD_EMPTY = 1;
    public static final int SRC_BUY_GEAR = 2;
    public static final int SRC_DROP_GEAR = 3;
    public static final int SRC_SELL_GEAR = 4;
    public static final int SRC_LIGHT_SWAP = 5;
    public static final int NUM_SOURCES = 6;
    public static final String[] SOURCE_NAMES = {
            "wield_swap", "wield_empty", "buy_gear", "drop_gear", "sell_gear", "light_swap"
    };

    private static final Pattern STORE_LINE = Pattern.compile("^\\s*([a-z])\\)\\s+(.+?)\\s+(\\d+\\.\\d)\\s+lb\\s+(\\d+)\\s*$");

    /** One extracted preference pair (strings are parsed lazily via {@link GearCatalog#parse}). */
    public record GearPair(int source, int eqSlot, String winner, String loser, String[] otherEquip, CharContext ctx) {
        public int slot() {
            return GearProps.EQUIP_TO_SLOT[eqSlot];
        }
    }

    private static void usage() {
        System.err.println("""
                usage: GearPairExtractor [options] <trace files or dirs>...
                  --out DIR            output directory (writes train.gpair.gz & val.gpair.gz)
                  --val-percent P      files held out for validation (default 10)
                  --files N            limit total trace files scanned (default all)
                  --threads T          worker threads (default 8)
                  --drop-keep-pct P    percent of drop/sell pairs to keep (default 35, to balance swaps)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path out = Path.of("runs/gear-data");
        int valPercent = 10, maxFiles = Integer.MAX_VALUE, threads = 8, dropKeepPct = 35;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--drop-keep-pct" -> dropKeepPct = Integer.parseInt(args[++i]);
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

        Files.createDirectories(out);
        System.out.printf("extracting gear pairs from %d train + %d val files using %d threads (drop-keep %d%%)...%n",
                trainFiles.size(), valFiles.size(), threads, dropKeepPct);

        long t0 = System.nanoTime();
        extractSplit(trainFiles, out.resolve("train.gpair.gz"), threads, dropKeepPct, "train");
        extractSplit(valFiles, out.resolve("val.gpair.gz"), threads, 100, "val");
        System.out.printf("done in %.1fs%n", (System.nanoTime() - t0) / 1e9);
    }

    private static final int WRITE_BATCH = 512;

    @FunctionalInterface
    private interface PairSink {
        void writeBatch(List<GearPair> batch) throws IOException;
    }

    private static void extractSplit(List<Path> files, Path dest, int threads, int dropKeepPct, String label)
            throws Exception {
        Path tmp = dest.resolveSibling(dest.getFileName() + ".tmp");
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, Math.min(threads, Math.max(1, files.size()))));
        AtomicInteger doneFiles = new AtomicInteger();
        long[] counts = new long[NUM_SOURCES];
        long decisions = 0;
        boolean ok = false;
        try {
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(
                    new GZIPOutputStream(Files.newOutputStream(tmp), 65536), 65536))) {
                out.writeInt(MAGIC);
                PairSink sink = batch -> {
                    synchronized (out) {
                        for (GearPair p : batch) {
                            writePair(out, p);
                            counts[p.source]++;
                        }
                    }
                };
                List<Future<Long>> futures = new ArrayList<>(files.size());
                for (Path f : files) {
                    futures.add(pool.submit(() -> {
                        long dec = extractFile(f, dropKeepPct, sink);
                        int n = doneFiles.incrementAndGet();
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
        long total = 0;
        for (long c : counts) total += c;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < NUM_SOURCES; i++) {
            if (i > 0) sb.append(", ");
            sb.append(SOURCE_NAMES[i]).append('=').append(String.format("%,d", counts[i]));
        }
        System.out.printf("%s: %,d pairs from %,d decisions -> %s (%s)%n",
                label, total, decisions, dest, sb);
    }

    private static long extractFile(Path file, int dropKeepPct, PairSink sink) throws IOException {
        GearCatalog gc = GearCatalog.get();
        List<GearPair> pairs = new ArrayList<>(WRITE_BATCH);
        long decisions = 0;
        long lastLife = -1;
        float[] lastStats = new float[5];
        boolean hasLastStats = false;
        Set<String> seenInLife = new HashSet<>();
        int dropCounter = 0;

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
                    seenInLife.clear();
                }
                Snapshot s = rec.snapshot();
                int[] k = rec.keys();
                if (k.length == 0) continue;

                // Keep sidebar STR..CON cached across store screens where the sidebar is hidden
                String r8 = s.row(8);
                if (r8.startsWith("STR:")) {
                    CharContext tmp = GearCatalog.parseCharContext(s);
                    lastStats[0] = tmp.str();
                    lastStats[1] = tmp.intel();
                    lastStats[2] = tmp.wis();
                    lastStats[3] = tmp.dex();
                    lastStats[4] = tmp.con();
                    hasLastStats = true;
                }

                String header = storeHeader(s);
                boolean inStore = header != null && header.contains("Store Inventory");
                boolean inHome = header != null && header.contains("Home Inventory");
                if (inHome) continue;

                // Fast pre-check before parsing equipment/context
                int i = 0;
                while (i < k.length && (k[i] == Keys.ESCAPE || k[i] == Keys.ENTER)) i++;
                if (i >= k.length) continue;
                int c = k[i];

                if (inStore) {
                    // Store buy: <wareLetter>p...
                    if (c >= 'a' && c <= 'z' && i + 1 < k.length && k[i + 1] == 'p') {
                        String wareDesc = findStoreWare(s, (char) c);
                        if (wareDesc == null) continue;
                        GearItem bought = gc.parse(wareDesc);
                        if (bought == null || bought.unknown || bought.isDigger() || bought.slot == GearProps.SLOT_LIGHT) {
                            continue;
                        }
                        GearItem[] eq = gc.parseEquipment(s);
                        int eqSlot = buyEquipSlot(bought.slot, eq);
                        if (eqSlot < 0) continue;
                        GearItem old = eq[eqSlot];
                        if (old.unknown || sameItem(bought, old)) continue;
                        emit(pairs, seenInLife, SRC_BUY_GEAR, eqSlot, bought, old, eq, charCtx(s, lastStats, hasLastStats), sink);
                    } else if (c == 's' && i + 1 < k.length && k[i + 1] != 'p') {
                        // Store sell: s<invLetter>
                        String invDesc = invDesc(s, k[i + 1]);
                        if (invDesc == null) continue;
                        GearItem sold = gc.parse(invDesc);
                        if (sold == null || sold.unknown || sold.isDigger() || sold.slot == GearProps.SLOT_LIGHT) {
                            continue;
                        }
                        if ((dropCounter++ % 100) >= dropKeepPct) continue;
                        GearItem[] eq = gc.parseEquipment(s);
                        int eqSlot = dropEquipSlot(sold.slot, eq, dropCounter);
                        if (eqSlot < 0) continue;
                        GearItem worn = eq[eqSlot];
                        if (!worn.present || worn.unknown || sameItem(worn, sold)) continue;
                        emit(pairs, seenInLife, SRC_SELL_GEAR, eqSlot, worn, sold, eq, charCtx(s, lastStats, hasLastStats), sink);
                    }
                    continue;
                }

                // Outside store: wield ('w') or drop ('d', including after '{...borg ignore<Enter>d...')
                if (c == 'w' && i + 1 < k.length) {
                    String invDesc = invDesc(s, k[i + 1]);
                    if (invDesc == null) continue;
                    GearItem cand = gc.parse(invDesc);
                    if (cand == null || cand.unknown || cand.isDigger()) continue;
                    GearItem[] eq = gc.parseEquipment(s);
                    int eqSlot = wieldEquipSlot(cand.slot, eq, k, i + 2);
                    if (eqSlot < 0) continue;
                    GearItem old = eq[eqSlot];
                    if (old.unknown) continue;
                    if (!old.present) {
                        emit(pairs, seenInLife, SRC_WIELD_EMPTY, eqSlot, cand, old, eq, charCtx(s, lastStats, hasLastStats), sink);
                    } else if (cand.slot == GearProps.SLOT_LIGHT) {
                        boolean diffKind = cand.kindId != old.kindId || cand.egoId != old.egoId || cand.artId != old.artId;
                        if (diffKind || cand.fuelTurns > old.fuelTurns + 500) {
                            emit(pairs, seenInLife, SRC_LIGHT_SWAP, eqSlot, cand, old, eq, charCtx(s, lastStats, hasLastStats), sink);
                        }
                    } else if (!sameItem(cand, old)) {
                        emit(pairs, seenInLife, SRC_WIELD_SWAP, eqSlot, cand, old, eq, charCtx(s, lastStats, hasLastStats), sink);
                    }
                } else if (c == 'd' || c == '{') {
                    // Use ItemActions.selections to catch both plain 'd' and '{<x>borg ignore<Enter>d<x>'
                    List<ItemActions.Selection> sels = ItemActions.selections(k, false);
                    for (ItemActions.Selection sel : sels) {
                        if (k[sel.command()] != 'd' || sel.source() != ItemActions.Source.INVENTORY) continue;
                        String invDesc = invDesc(s, k[sel.pos()]);
                        if (invDesc == null) continue;
                        GearItem dropped = gc.parse(invDesc);
                        if (dropped == null || dropped.unknown || dropped.isDigger() || dropped.slot == GearProps.SLOT_LIGHT) {
                            continue;
                        }
                        if ((dropCounter++ % 100) >= dropKeepPct) continue;
                        GearItem[] eq = gc.parseEquipment(s);
                        int eqSlot = dropEquipSlot(dropped.slot, eq, dropCounter);
                        if (eqSlot < 0) continue;
                        GearItem worn = eq[eqSlot];
                        if (!worn.present || worn.unknown || sameItem(worn, dropped)) continue;
                        emit(pairs, seenInLife, SRC_DROP_GEAR, eqSlot, worn, dropped, eq, charCtx(s, lastStats, hasLastStats), sink);
                    }
                }
            }
        }
        if (!pairs.isEmpty()) {
            sink.writeBatch(pairs);
            pairs.clear();
        }
        return decisions;
    }

    private static void emit(List<GearPair> pairs, Set<String> seenInLife, int src, int eqSlot,
            GearItem winner, GearItem loser, GearItem[] eq, CharContext ctx, PairSink sink) throws IOException {
        String wStr = winner.present ? winner.raw : "";
        String lStr = loser.present ? loser.raw : "";
        String dedupKey = src + "|" + eqSlot + "|" + wStr + "|" + lStr;
        if (!seenInLife.add(dedupKey)) return;
        String[] other = new String[GearFeatureEncoder.NUM_OTHER];
        int j = 0;
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            if (i != eqSlot) other[j++] = eq[i].present ? eq[i].raw : "";
        }
        pairs.add(new GearPair(src, eqSlot, wStr, lStr, other, ctx));
        if (pairs.size() >= WRITE_BATCH) {
            sink.writeBatch(pairs);
            pairs.clear();
        }
    }

    private static CharContext charCtx(Snapshot s, float[] lastStats, boolean hasLastStats) {
        CharContext c = GearCatalog.parseCharContext(s);
        if (c.hasSidebarStats() || !hasLastStats) return c;
        return new CharContext(c.race(), c.cls(), c.clvl(), c.depth(), c.maxDepth(),
                c.mhp(), c.msp(), c.au(), c.caster(),
                lastStats[0], lastStats[1], lastStats[2], lastStats[3], lastStats[4], true, c.burdenLb(), c.ammoMask());
    }

    private static int wieldEquipSlot(int slot, GearItem[] eq, int[] k, int nextIdx) {
        if (slot != GearProps.SLOT_RING) return GearProps.primaryEquipSlot(slot);
        if (!eq[GearProps.EQ_RIGHT].present) return GearProps.EQ_RIGHT;
        if (!eq[GearProps.EQ_LEFT].present) return GearProps.EQ_LEFT;
        if (nextIdx < k.length) {
            if (k[nextIdx] == GearProps.EQUIP_LETTERS[GearProps.EQ_RIGHT]) return GearProps.EQ_RIGHT;
            if (k[nextIdx] == GearProps.EQUIP_LETTERS[GearProps.EQ_LEFT]) return GearProps.EQ_LEFT;
        }
        return -1;
    }

    private static int buyEquipSlot(int slot, GearItem[] eq) {
        if (slot != GearProps.SLOT_RING) return GearProps.primaryEquipSlot(slot);
        if (!eq[GearProps.EQ_RIGHT].present) return GearProps.EQ_RIGHT;
        if (!eq[GearProps.EQ_LEFT].present) return GearProps.EQ_LEFT;
        return -1; // ambiguous which ring it will replace until wielded
    }

    private static int dropEquipSlot(int slot, GearItem[] eq, int counter) {
        if (slot != GearProps.SLOT_RING) return GearProps.primaryEquipSlot(slot);
        boolean r = eq[GearProps.EQ_RIGHT].present && !eq[GearProps.EQ_RIGHT].unknown;
        boolean l = eq[GearProps.EQ_LEFT].present && !eq[GearProps.EQ_LEFT].unknown;
        if (r && l) return (counter & 1) == 0 ? GearProps.EQ_RIGHT : GearProps.EQ_LEFT;
        return -1; // only compare dropped ring when both ring slots are occupied
    }

    private static boolean sameItem(GearItem a, GearItem b) {
        if (!a.present && !b.present) return true;
        if (!a.present || !b.present) return false;
        return a.kindId == b.kindId && a.egoId == b.egoId && a.artId == b.artId
                && a.dd == b.dd && a.ds == b.ds && a.bowMult == b.bowMult
                && a.toHit == b.toHit && a.toDam == b.toDam
                && a.baseAc == b.baseAc && a.toAc == b.toAc
                && a.cursed == b.cursed
                && Float.compare(a.pvalFirst, b.pvalFirst) == 0
                && Float.compare(a.pvalMax, b.pvalMax) == 0;
    }

    private static String storeHeader(Snapshot s) {
        for (int y = 0; y < 5; y++) {
            String r = s.row(y);
            if (r.contains("Store Inventory") || r.contains("Home Inventory")) return r;
        }
        return null;
    }

    private static String findStoreWare(Snapshot s, char letter) {
        for (int y = 4; y < 22; y++) {
            Matcher m = STORE_LINE.matcher(s.row(y));
            if (m.find() && m.group(1).charAt(0) == letter) return m.group(2).strip();
        }
        return null;
    }

    private static String invDesc(Snapshot s, int key) {
        if (key < 'A' || key > 'z') return null;
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.charAt(0) == key && r.charAt(1) == ')') return r.substring(3).strip();
        }
        return null;
    }

    // --- Binary serialization ---

    public static void writePair(DataOutputStream out, GearPair p) throws IOException {
        out.writeByte(p.source);
        out.writeByte(p.eqSlot);
        out.writeUTF(p.winner);
        out.writeUTF(p.loser);
        for (int i = 0; i < GearFeatureEncoder.NUM_OTHER; i++) out.writeUTF(p.otherEquip[i]);
        CharContext c = p.ctx;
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

    public static List<GearPair> readPairs(Path file) throws IOException {
        List<GearPair> out = new ArrayList<>();
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(
                new GZIPInputStream(Files.newInputStream(file), 65536)))) {
            int magic = in.readInt();
            if (magic != MAGIC) throw new IOException("bad gpair magic: " + Integer.toHexString(magic));
            while (true) {
                int src;
                try {
                    src = in.readUnsignedByte();
                } catch (EOFException eof) {
                    break;
                }
                int eqSlot = in.readUnsignedByte();
                String winner = in.readUTF();
                String loser = in.readUTF();
                String[] other = new String[GearFeatureEncoder.NUM_OTHER];
                for (int i = 0; i < other.length; i++) other[i] = in.readUTF();
                int race = in.readByte();
                int cls = in.readByte();
                int clvl = in.readShort();
                int depth = in.readShort();
                int maxDepth = in.readShort();
                int mhp = in.readInt();
                int msp = in.readInt();
                int au = in.readInt();
                int flags = in.readUnsignedByte();
                float str = in.readFloat();
                float intel = in.readFloat();
                float wis = in.readFloat();
                float dex = in.readFloat();
                float con = in.readFloat();
                float burden = in.readFloat();
                CharContext ctx = new CharContext(race, cls, clvl, depth, maxDepth, mhp, msp, au,
                        (flags & 1) != 0, str, intel, wis, dex, con, (flags & 2) != 0, burden, (flags >>> 2) & 0xF);
                out.add(new GearPair(src, eqSlot, winner, loser, other, ctx));
            }
        }
        return out;
    }
}
