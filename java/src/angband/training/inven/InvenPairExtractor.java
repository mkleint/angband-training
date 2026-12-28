package angband.training.inven;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.bc.BatchLoader;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenCatalog.QuiverSummary;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.items.ItemActions;
import angband.training.items.ItemCatalog;
import angband.training.store.StoreScreen;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * Extracts labeled marginal and pairwise inventory-preference examples from Borg trace files
 * into compact gzipped binary files ({@code .ipair.gz}).
 *
 * <p>Sources extracted (all sharing the exact same pre-addition {@link PackState} symmetry):
 * <ol>
 *   <li>{@link #SRC_DUNGEON_DROP}: {@code EMPTY > dropped} on {@code Pack_{-dropped}}</li>
 *   <li>{@link #SRC_PACK_RANK}: {@code kept > dropped} on common {@code Pack_{-kept,-dropped}}</li>
 *   <li>{@link #SRC_FLOOR_SWAP}: {@code picked > dropped} when drop follows pickup within &le;15 steps</li>
 *   <li>{@link #SRC_DUNGEON_PICKUP}: {@code picked > EMPTY} on pre-pickup pack (kept &ge;30 steps)</li>
 *   <li>{@link #SRC_STORE_BUY}: {@code bought > EMPTY} on pre-buy pack</li>
 *   <li>{@link #SRC_STORE_LEAVE_SAT}: {@code EMPTY > remaining_ware} when leaving a normal store with gold &amp; space</li>
 *   <li>{@link #SRC_STORE_SELL}: {@code EMPTY > sold} on {@code Pack_{-sold}}</li>
 * </ol>
 *
 * <p>Usage: InvenPairExtractor [options] &lt;trace files or dirs&gt;...
 */
public final class InvenPairExtractor {

    public static final int MAGIC = 0x49505231; // "IPR1"

    public static final int SRC_DUNGEON_DROP = 0;
    public static final int SRC_PACK_RANK = 1;
    public static final int SRC_FLOOR_SWAP = 2;
    public static final int SRC_DUNGEON_PICKUP = 3;
    public static final int SRC_STORE_BUY = 4;
    public static final int SRC_STORE_LEAVE_SAT = 5;
    public static final int SRC_STORE_SELL = 6;
    public static final int NUM_SOURCES = 7;

    public static final String[] SOURCE_NAMES = {
            "dungeon_drop", "pack_rank", "floor_swap", "dungeon_pickup",
            "store_buy", "store_leave_sat", "store_sell"
    };

    private static final int WRITE_BATCH = 512;
    private static final int PICKUP_CONFIRM_STEPS = 80;
    private static final int SWAP_WINDOW_STEPS = 15;

    /** One serialized inventory preference pair on a common baseline {@link PackState}. */
    public record InvenPair(
            int source,
            String winnerRaw,
            String loserRaw,
            String[] packRaw,
            int quiverArrows,
            int quiverBolts,
            int quiverShots,
            int quiverSlotsUsed,
            EquipSummary equip,
            long spellCapMask,
            int statusMask,
            CharContext ctx) {
    }

    private record ExtractOpts(int dropKeepPct, int pickupKeepPct, int satKeepPct, int buyCap) {}

    private static void usage() {
        System.err.println("""
                usage: InvenPairExtractor [options] <trace files or dirs>...
                  --out DIR             output directory (writes train.ipair.gz & val.ipair.gz)
                  --val-percent P       files held out for validation (default 10)
                  --files N             limit total trace files scanned (default all)
                  --threads T           worker threads (default 8)
                  --drop-keep-pct P     percent of dungeon drop/sell pairs to keep in train (default 70)
                  --pickup-keep-pct P   percent of dungeon pickup pairs to keep in train (default 50)
                  --sat-keep-pct P      percent of store leave saturation pairs to keep in train (default 50)
                  --buy-cap N           max repeated buys of same item per shop visit (default 4)
                """);
        System.exit(2);
    }

    public static void main(String[] args) throws Exception {
        Path out = Path.of("runs/inven-data");
        int valPercent = 10, maxFiles = Integer.MAX_VALUE, threads = 8;
        int dropKeepPct = 70, pickupKeepPct = 50, satKeepPct = 100, buyCap = 4;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--val-percent" -> valPercent = Integer.parseInt(args[++i]);
                case "--files" -> maxFiles = Integer.parseInt(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--drop-keep-pct" -> dropKeepPct = Integer.parseInt(args[++i]);
                case "--pickup-keep-pct" -> pickupKeepPct = Integer.parseInt(args[++i]);
                case "--sat-keep-pct" -> satKeepPct = Integer.parseInt(args[++i]);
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

        Files.createDirectories(out);
        ExtractOpts trainOpts = new ExtractOpts(dropKeepPct, pickupKeepPct, satKeepPct, buyCap);
        ExtractOpts valOpts = new ExtractOpts(100, 100, 100, buyCap);

        System.out.printf("extracting inven pairs from %d train + %d val files using %d threads (drop=%d%%, pickup=%d%%, sat=%d%%, buyCap=%d)...%n",
                trainFiles.size(), valFiles.size(), threads, dropKeepPct, pickupKeepPct, satKeepPct, buyCap);

        long t0 = System.nanoTime();
        extractSplit(trainFiles, out.resolve("train.ipair.gz"), threads, trainOpts, "train");
        extractSplit(valFiles, out.resolve("val.ipair.gz"), threads, valOpts, "val");
        System.out.printf("done in %.1fs%n", (System.nanoTime() - t0) / 1e9);
    }

    @FunctionalInterface
    private interface PairSink {
        void writeBatch(List<InvenPair> batch) throws IOException;
    }

    private static void extractSplit(List<Path> files, Path dest, int threads, ExtractOpts opts, String label)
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
                        for (InvenPair p : batch) {
                            writePair(out, p);
                            counts[p.source]++;
                        }
                    }
                };
                List<Future<Long>> futures = new ArrayList<>(files.size());
                for (Path f : files) {
                    futures.add(pool.submit(() -> {
                        long dec = extractFile(f, opts, sink);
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

    private record PendingPickup(int itemId, InvenItem item, PackState preState, long decisionIdx, int depth) {}

    private record RecentPickup(int itemId, InvenItem item, long decisionIdx, int depth) {}

    private static long extractFile(Path file, ExtractOpts opts, PairSink sink) throws IOException {
        GearCatalog gc = GearCatalog.get();
        InvenCatalog ic = InvenCatalog.get();
        int numItems = ItemCatalog.get().size();
        int[] prevCounts = new int[numItems];
        int[] curCounts = new int[numItems];

        List<InvenPair> pairs = new ArrayList<>(WRITE_BATCH);
        Set<String> seenInLife = new HashSet<>();
        Deque<PendingPickup> pendingPickups = new ArrayDeque<>();
        Deque<RecentPickup> recentPickups = new ArrayDeque<>();
        // Last-seen wares per normal store (0..5) during the current town visit; flushed ONLY when
        // descending into the dungeon (depth 0 -> >0) so mid-visit store hops and sell-only visits
        // never emit false saturation negatives!
        @SuppressWarnings("unchecked")
        List<Ware>[] townVisitedWares = new List[StoreScreen.NUM_STORES];
        boolean hasTownVisitedWares = false;

        long decisions = 0;
        long lastLife = -1;
        float[] lastStats = new float[5];
        boolean hasLastStats = false;
        Snapshot prevSnap = null;
        float[] prevStats = new float[5];
        boolean prevHasStats = false;
        boolean prevInStoreOrHome = false;
        int prevCmd = 0;
        int prevDepth = -1;

        int lastStoreType = -1;
        int lastBoughtItemId = -1;
        int repeatBuyCount = 0;
        int dropCounter = 0;
        int pickupCounter = 0;
        int satCounter = 0;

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
                    pendingPickups.clear();
                    recentPickups.clear();
                    Arrays.fill(townVisitedWares, null);
                    hasTownVisitedWares = false;
                    prevSnap = null;
                    prevHasStats = false;
                    prevInStoreOrHome = false;
                    prevCmd = 0;
                    prevDepth = -1;
                    lastStoreType = -1;
                    lastBoughtItemId = -1;
                    repeatBuyCount = 0;
                }

                Snapshot s = rec.snapshot();
                int[] k = rec.keys();
                int depth = s.stat(Snapshot.DEPTH);

                // Fast zero-allocation check: dungeon/town map screen always has "LEVEL" at row 4 and "STR:" at row 8
                boolean hasSidebar = s.charAt(0, 8) == 'S' && s.charAt(1, 8) == 'T' && s.charAt(2, 8) == 'R' && s.charAt(3, 8) == ':';
                boolean fastMapScreen = hasSidebar && s.charAt(0, 4) == 'L' && s.charAt(1, 4) == 'E';

                // Cache sidebar STR..CON (update when needed: first time, every 25 steps, or when equip/level changes)
                if (hasSidebar && (!hasLastStats || (decisions % 25 == 0) || depth != prevDepth
                        || (prevSnap != null && !s.samePanelChars(Snapshot.EQUIP, prevSnap)))) {
                    CharContext tmp = GearCatalog.parseCharContext(s);
                    lastStats[0] = tmp.str();
                    lastStats[1] = tmp.intel();
                    lastStats[2] = tmp.wis();
                    lastStats[3] = tmp.dex();
                    lastStats[4] = tmp.con();
                    hasLastStats = true;
                }

                int storeType = fastMapScreen ? -1 : StoreScreen.parseStoreType(s);
                boolean inStore = storeType >= 0;
                boolean inHome = !fastMapScreen && !inStore && isHomeScreen(s);

                // Flush confirmed dungeon pickups (>= 80 steps survived without drop/sell, or descended deeper).
                // Intentionally do NOT flush when returning to town (depth == 0) so vendor-trash sold in town is cancelled!
                if (!pendingPickups.isEmpty()) {
                    Iterator<PendingPickup> it = pendingPickups.iterator();
                    while (it.hasNext()) {
                        PendingPickup pp = it.next();
                        if (decisions - pp.decisionIdx >= PICKUP_CONFIRM_STEPS || (depth > pp.depth && depth > 0)) {
                            if ((pickupCounter++ % 100) < opts.pickupKeepPct) {
                                emit(pairs, seenInLife, SRC_DUNGEON_PICKUP, pp.item, InvenItem.EMPTY, pp.preState, sink);
                            }
                            it.remove();
                        }
                    }
                }

                // Flush town-exit saturation negatives ONLY when Borg actually descends into the dungeon (depth 0 -> >0)!
                if (hasTownVisitedWares && depth > 0 && prevDepth == 0 && !inStore && !inHome) {
                    CharContext exitCtx = withCachedStats(s, lastStats, hasLastStats);
                    GearItem[] exitEq = gc.parseEquipment(s);
                    PackState exitState = PackState.fromSnapshot(s, exitCtx, exitEq);
                    for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                        if (st != StoreScreen.STORE_BLACK && townVisitedWares[st] != null) {
                            satCounter = emitStoreLeaveSat(pairs, seenInLife, townVisitedWares[st],
                                    exitState, opts.satKeepPct, satCounter, ic, sink);
                            townVisitedWares[st] = null;
                        }
                    }
                    hasTownVisitedWares = false;
                }

                // Detect dungeon pickups via zero-alloc panel diff check (exclude use/cast/wield/take-off turns)
                if (!inStore && !inHome && depth > 0 && prevSnap != null && !prevInStoreOrHome
                        && prevDepth == depth && !isUseOrEquipCmd(prevCmd)) {
                    boolean invChanged = !s.samePanelChars(Snapshot.INVEN, prevSnap);
                    boolean eqChanged = !s.samePanelChars(Snapshot.EQUIP, prevSnap);
                    if (invChanged || eqChanged) {
                        detectDungeonPickups(prevSnap, s, prevStats, prevHasStats, decisions, depth,
                                gc, ic, prevCounts, curCounts, pendingPickups, recentPickups);
                    }
                }

                // Determine primary command key
                int i = 0;
                while (i < k.length && (k[i] == Keys.ESCAPE || k[i] == Keys.ENTER)) i++;
                int cmd = i < k.length ? k[i] : 0;

                if (inStore) {
                    if (storeType != lastStoreType) {
                        lastStoreType = storeType;
                        lastBoughtItemId = -1;
                        repeatBuyCount = 0;
                    }

                    if (k.length > 0) {
                        StoreScreen sc = StoreScreen.parse(s);
                        if (sc != null) {
                            CharContext ctx = withCachedStats(s, lastStats, hasLastStats);
                            GearItem[] eq = gc.parseEquipment(s);

                            if (i >= k.length) {
                                // Natural <Esc> leave: record remaining wares for town-exit saturation
                                if (storeType != StoreScreen.STORE_BLACK) {
                                    townVisitedWares[storeType] = sc.wares;
                                    hasTownVisitedWares = true;
                                }
                            } else if (cmd == 's' && i + 1 < k.length && k[i + 1] != 'p') {
                                // Store sell: s<invLetter>[qty]<Enter>
                                int invIdx = sc.findInvenByLetter((char) k[i + 1]);
                                if (invIdx >= 0) {
                                    boolean[] legal = sc.legalSells(ctx.cls());
                                    if (legal[invIdx]) {
                                        InvEntry e = sc.inven.get(invIdx);
                                        InvenItem sold = ic.parse(e.rawDesc());
                                        // Cancel any pending dungeon pickup that was carried back to town just to sell!
                                        if (sold.itemId >= 0 && !pendingPickups.isEmpty()) {
                                            int soldId = sold.itemId;
                                            pendingPickups.removeIf(pp -> pp.itemId == soldId);
                                        }
                                        if (sold.isManagedCandidate() && !sold.unknown) {
                                            if ((dropCounter++ % 100) < opts.dropKeepPct) {
                                                int qty = parseActionQty(k, i + 2, sold.stackCount);
                                                PackState full = PackState.fromSnapshot(s, ctx, eq);
                                                if (invIdx < full.packItems.size()) {
                                                    PackState base = full.withoutPackUnits(invIdx, qty);
                                                    emit(pairs, seenInLife, SRC_STORE_SELL, InvenItem.EMPTY,
                                                            sold.singleUnit(), base, sink);
                                                }
                                            }
                                        }
                                        if (storeType != StoreScreen.STORE_BLACK) {
                                            townVisitedWares[storeType] = sc.wares;
                                            hasTownVisitedWares = true;
                                        }
                                    }
                                }
                                lastBoughtItemId = -1;
                                repeatBuyCount = 0;
                            } else if (Character.isLetter(cmd) && i + 1 < k.length && k[i + 1] == 'p') {
                                // Store buy: <wareLetter>p...
                                int wIdx = sc.findWareByLetter((char) cmd);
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
                                        InvenItem bought = parseStoreWare(w, ic);
                                        if (bought.isManagedCandidate() && !bought.unknown
                                                && (opts.buyCap <= 0 || repeatBuyCount <= opts.buyCap)) {
                                            PackState pre = PackState.fromSnapshot(s, ctx, eq);
                                            emit(pairs, seenInLife, SRC_STORE_BUY, bought.singleUnit(),
                                                    InvenItem.EMPTY, pre, sink);
                                        }
                                        if (storeType != StoreScreen.STORE_BLACK) {
                                            townVisitedWares[storeType] = StoreScreen.afterBuyingOne(sc.wares, wIdx);
                                            hasTownVisitedWares = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (!inHome && (cmd == 'd' || cmd == '{')) {
                    // Outside store/home: check for drop ('d' or '{...borg ignore<Enter>d...')
                    List<ItemActions.Selection> sels = ItemActions.selections(k, false);
                    for (ItemActions.Selection sel : sels) {
                        if (k[sel.command()] != 'd') continue;
                        if (sel.source() != ItemActions.Source.INVENTORY && sel.source() != ItemActions.Source.QUIVER) {
                            continue;
                        }
                        CharContext ctx = withCachedStats(s, lastStats, hasLastStats);
                        GearItem[] eq = gc.parseEquipment(s);
                        PackState full = PackState.fromSnapshot(s, ctx, eq);

                        InvenItem dropped = null;
                        PackState base = null;
                        int droppedSlotIdx = -1;

                        if (sel.source() == ItemActions.Source.INVENTORY) {
                            List<InvenCatalog.PackSlot> slots = ic.parsePackSlots(s);
                            int selKey = k[sel.pos()];
                            for (int si = 0; si < slots.size(); si++) {
                                if (slots.get(si).letter() == selKey) {
                                    dropped = slots.get(si).item();
                                    droppedSlotIdx = si;
                                    break;
                                }
                            }
                            if (dropped != null && droppedSlotIdx >= 0 && droppedSlotIdx < full.packItems.size()) {
                                int qty = parseActionQty(k, sel.pos() + 1, dropped.stackCount);
                                base = full.withoutPackUnits(droppedSlotIdx, qty);
                            }
                        } else {
                            // Quiver drop
                            int qIdx = k[sel.pos()] - '0';
                            QuiverSummary qs = ic.parseQuiver(s);
                            if (qIdx >= 0 && qIdx < qs.entries().size()) {
                                dropped = qs.entries().get(qIdx);
                                int qty = parseActionQty(k, sel.pos() + 1, dropped.stackCount);
                                base = full.withoutQuiverUnits(dropped.def.ammoType(), qty,
                                        dropped.unitWeightLb, qty >= dropped.stackCount);
                            }
                        }

                        if (dropped == null || base == null) continue;

                        // Cancel any pending pickup for the dropped item kind
                        if (dropped.itemId >= 0) {
                            int dropId = dropped.itemId;
                            pendingPickups.removeIf(pp -> pp.itemId == dropId);
                        }

                        if (!dropped.isManagedCandidate() || dropped.unknown) continue;

                        InvenItem droppedUnit = dropped.singleUnit();

                        // 1. Check direct floor swap (pickup A followed within <= 15 steps by drop X)
                        boolean emittedSwap = false;
                        while (!recentPickups.isEmpty()
                                && (decisions - recentPickups.peekFirst().decisionIdx > SWAP_WINDOW_STEPS
                                || recentPickups.peekFirst().depth != depth)) {
                            recentPickups.pollFirst();
                        }
                        for (RecentPickup rp : recentPickups) {
                            if (rp.itemId != dropped.itemId && rp.item.isManagedCandidate() && !rp.item.unknown
                                    && hasItemInState(base, rp.item)) {
                                PackState common = base.withoutOneOfItem(rp.item);
                                emit(pairs, seenInLife, SRC_FLOOR_SWAP, rp.item.singleUnit(), droppedUnit, common, sink);
                                emittedSwap = true;
                                break;
                            }
                        }

                        // 2. Marginal negative drop: EMPTY > dropped on Pack_{-dropped}
                        boolean keepDrop = (dropCounter++ % 100) < opts.dropKeepPct;
                        if (keepDrop) {
                            emit(pairs, seenInLife, SRC_DUNGEON_DROP, InvenItem.EMPTY, droppedUnit, base, sink);

                            // 3. Pairwise pack ranking against a kept managed item when pack is tight (or periodically)
                            if (!emittedSwap && (base.freePackSlots() <= 5 || (dropCounter & 3) == 0)) {
                                InvenItem kept = pickKeptManaged(base, dropped.itemId, dropCounter);
                                if (kept != null) {
                                    PackState common = base.withoutOneOfItem(kept);
                                    emit(pairs, seenInLife, SRC_PACK_RANK, kept.singleUnit(), droppedUnit, common, sink);
                                }
                            }
                        }
                    }
                }

                // Update previous-step state for pickup detection
                prevSnap = s;
                System.arraycopy(lastStats, 0, prevStats, 0, 5);
                prevHasStats = hasLastStats;
                prevInStoreOrHome = inStore || inHome;
                prevCmd = cmd;
                prevDepth = depth;
            }
        }

        if (!pairs.isEmpty()) {
            sink.writeBatch(pairs);
            pairs.clear();
        }
        return decisions;
    }

    private static void detectDungeonPickups(Snapshot prevSnap, Snapshot curSnap,
            float[] prevStats, boolean prevHasStats, long decisionIdx, int depth,
            GearCatalog gc, InvenCatalog ic, int[] prevCounts, int[] curCounts,
            Deque<PendingPickup> pendingPickups, Deque<RecentPickup> recentPickups) {
        Arrays.fill(prevCounts, 0);
        Arrays.fill(curCounts, 0);

        List<InvenItem> prevPack = ic.parsePack(prevSnap);
        QuiverSummary prevQ = ic.parseQuiver(prevSnap);
        int prevUnknown = 0;
        for (InvenItem it : prevPack) {
            if (it.itemId >= 0) prevCounts[it.itemId] += it.stackCount;
            if (it.unknown) prevUnknown += it.stackCount;
        }
        for (InvenItem it : prevQ.entries()) {
            if (it.itemId >= 0) prevCounts[it.itemId] += it.stackCount;
        }

        List<InvenItem> curPack = ic.parsePack(curSnap);
        QuiverSummary curQ = ic.parseQuiver(curSnap);
        int curUnknown = 0;
        List<InvenItem> added = null;
        for (InvenItem it : curPack) {
            if (it.itemId >= 0) curCounts[it.itemId] += it.stackCount;
            if (it.unknown) curUnknown += it.stackCount;
        }
        for (InvenItem it : curQ.entries()) {
            if (it.itemId >= 0) curCounts[it.itemId] += it.stackCount;
        }
        // If an unknown flavored item disappeared, this turn was an identification (e.g. quaff/read to ID), not a pickup!
        if (curUnknown < prevUnknown) return;

        // Check pack additions first, then quiver additions (never treat harmful or cursed items as positive pickups)
        for (InvenItem it : curPack) {
            if (it.itemId >= 0 && curCounts[it.itemId] > prevCounts[it.itemId]
                    && it.isManagedCandidate() && !it.unknown && !it.def.isHarmful() && !it.cursed) {
                prevCounts[it.itemId] = curCounts[it.itemId]; // emit once per itemId
                if (added == null) added = new ArrayList<>(2);
                added.add(it);
            }
        }
        for (InvenItem it : curQ.entries()) {
            if (it.itemId >= 0 && curCounts[it.itemId] > prevCounts[it.itemId]
                    && it.isManagedCandidate() && !it.unknown && !it.def.isHarmful() && !it.cursed) {
                prevCounts[it.itemId] = curCounts[it.itemId];
                if (added == null) added = new ArrayList<>(2);
                added.add(it);
            }
        }
        if (added == null) return;

        CharContext preCtx = withCachedStats(prevSnap, prevStats, prevHasStats);
        GearItem[] preEq = gc.parseEquipment(prevSnap);
        PackState preState = new PackState(preCtx, InvenCatalog.summarizeEquip(preEq, preCtx),
                prevPack, prevQ.arrows(), prevQ.bolts(), prevQ.shots(), prevQ.slotsUsed(),
                InvenCatalog.parseSpellCapMask(prevSnap), InvenCatalog.parseStatusMask(prevSnap));

        for (InvenItem it : added) {
            InvenItem unit = it.singleUnit();
            if (pendingPickups.size() < 16) {
                pendingPickups.addLast(new PendingPickup(it.itemId, unit, preState, decisionIdx, depth));
            }
            if (recentPickups.size() >= 8) recentPickups.pollFirst();
            recentPickups.addLast(new RecentPickup(it.itemId, unit, decisionIdx, depth));
        }
    }

    private static boolean isUseOrEquipCmd(int cmd) {
        return cmd == 't' || cmd == 'w' || cmd == 'q' || cmd == 'r' || cmd == 'u'
                || cmd == 'a' || cmd == 'z' || cmd == 'E' || cmd == 'm' || cmd == 'G' || cmd == '{';
    }

    private static int emitStoreLeaveSat(List<InvenPair> pairs, Set<String> seenInLife,
            List<Ware> wares, PackState postState, int satKeepPct, int satCounter,
            InvenCatalog ic, PairSink sink) throws IOException {
        CharContext ctx = postState.ctx;
        for (Ware w : wares) {
            if (w.price() <= 0) continue;
            // Require abundant gold so affordability isn't the reason the ware was left behind
            int minGold = w.price() <= 25 ? Math.max(w.price() * 2, w.price() + 10)
                    : Math.max(w.price() * 4, w.price() + 50);
            if (ctx.au() < minGold) continue;
            InvenItem item = parseStoreWare(w, ic);
            if (!item.isManagedCandidate() || item.unknown) continue;
            // Skip enchanted ammo below clvl 35 (borg_good_buy hard filter in borg-store-buy.c:75)
            if (item.def.ammoType() != 0 && ctx.clvl() < 35 && (item.toHit != 0 || item.toDam != 0)) {
                continue;
            }
            // Require pack/quiver space (either >= 1 free pack slot, ammo, or stacks with existing pack kind)
            boolean canFit = postState.freePackSlots() >= 1 || item.def.ammoType() != 0
                    || hasItemInPack(postState, item.itemId);
            if (!canFit) continue;

            if ((satCounter++ % 100) < satKeepPct) {
                emit(pairs, seenInLife, SRC_STORE_LEAVE_SAT, InvenItem.EMPTY, item.singleUnit(), postState, sink);
            }
        }
        return satCounter;
    }

    private static void emit(List<InvenPair> pairs, Set<String> seenInLife, int src,
            InvenItem winner, InvenItem loser, PackState base, PairSink sink) throws IOException {
        int wId = winner.present ? winner.itemId : -1;
        int lId = loser.present ? loser.itemId : -1;
        InvenItem primary = winner.present ? winner : loser;
        int preCnt = countOfItem(base, primary);
        int cntBucket = preCnt <= 10 ? preCnt : (preCnt < 20 ? 15 : (preCnt < 40 ? 25 : 40));
        int clvlBucket = base.ctx.clvl() / 10;
        String dedupKey = src + "|" + wId + "|" + lId + "|" + cntBucket + "|" + clvlBucket
                + "|" + base.equip.lightKind() + "|" + base.equip.bowAmmoBit();
        if (!seenInLife.add(dedupKey)) return;

        String[] packRaw = new String[base.packItems.size()];
        for (int j = 0; j < base.packItems.size(); j++) {
            packRaw[j] = base.packItems.get(j).raw;
        }
        pairs.add(new InvenPair(src, winner.present ? winner.raw : "", loser.present ? loser.raw : "",
                packRaw, base.quiverArrows, base.quiverBolts, base.quiverShots, base.quiverSlotsUsed,
                base.equip, base.spellCapMask, base.statusMask, base.ctx));
        if (pairs.size() >= WRITE_BATCH) {
            sink.writeBatch(pairs);
            pairs.clear();
        }
    }

    private static InvenItem parseStoreWare(Ware w, InvenCatalog ic) {
        InvenItem parsed = ic.parse(w.rawDesc());
        if (!parsed.present) return parsed;
        if (w.weightLb() > 0f && Math.abs(parsed.unitWeightLb - w.weightLb()) > 0.05f) {
            return new InvenItem(true, parsed.itemId, parsed.def, w.stackCount(), parsed.charges,
                    parsed.chargingCount, w.weightLb(), parsed.fuelTurns, parsed.dd, parsed.ds,
                    parsed.toHit, parsed.toDam, parsed.egoAmmo, parsed.egoLight,
                    parsed.unknown, parsed.cursed, parsed.raw);
        }
        return parsed;
    }

    private static int parseActionQty(int[] k, int startIdx, int stackCount) {
        if (stackCount <= 1) return 1;
        int qty = 0;
        boolean sawDigit = false;
        for (int i = startIdx; i < k.length; i++) {
            int c = k[i];
            if (c >= '0' && c <= '9') {
                sawDigit = true;
                qty = qty * 10 + (c - '0');
            } else {
                break;
            }
        }
        if (!sawDigit || qty <= 0) return 1; // Angband 4.2 Borg defaults to 1 on Enter
        return Math.min(stackCount, qty);
    }

    private static InvenItem pickKeptManaged(PackState base, int excludeItemId, int seed) {
        List<InvenItem> cands = new ArrayList<>();
        for (InvenItem it : base.packItems) {
            if (it.itemId != excludeItemId && it.isManagedCandidate() && !it.unknown
                    && !it.def.isHarmful() && !it.cursed) {
                cands.add(it);
            }
        }
        if (cands.isEmpty()) return null;
        return cands.get(Math.floorMod(seed, cands.size()));
    }

    private static boolean hasItemInPack(PackState ps, int itemId) {
        if (itemId < 0) return false;
        for (InvenItem it : ps.packItems) {
            if (it.itemId == itemId) return true;
        }
        return false;
    }

    private static boolean hasItemInState(PackState ps, InvenItem target) {
        if (hasItemInPack(ps, target.itemId)) return true;
        return target.def.ammoType() != 0 && ps.ammoCount(target.def.ammoType()) > 0;
    }

    private static int countOfItem(PackState ps, InvenItem target) {
        if (target == null || !target.present) return 0;
        int c = 0;
        for (InvenItem it : ps.packItems) {
            if (it.itemId == target.itemId) c += it.stackCount;
        }
        if (target.def.ammoType() != 0) c += ps.ammoCount(target.def.ammoType());
        return c;
    }

    private static boolean isHomeScreen(Snapshot s) {
        for (int y = 0; y < 5; y++) {
            if (s.row(y).contains("Home Inventory")) return true;
        }
        return false;
    }

    private static CharContext withCachedStats(Snapshot s, float[] lastStats, boolean hasLastStats) {
        CharContext c = GearCatalog.parseCharContext(s);
        if (c.hasSidebarStats() || !hasLastStats) return c;
        return new CharContext(c.race(), c.cls(), c.clvl(), c.depth(), c.maxDepth(),
                c.mhp(), c.msp(), c.au(), c.caster(),
                lastStats[0], lastStats[1], lastStats[2], lastStats[3], lastStats[4], true, c.burdenLb(), c.ammoMask());
    }

    // --- Binary serialization ---

    public static void writePair(DataOutputStream out, InvenPair p) throws IOException {
        out.writeByte(p.source);
        out.writeUTF(p.winnerRaw);
        out.writeUTF(p.loserRaw);
        out.writeByte(p.packRaw.length);
        for (String r : p.packRaw) out.writeUTF(r);
        out.writeShort(p.quiverArrows);
        out.writeShort(p.quiverBolts);
        out.writeShort(p.quiverShots);
        out.writeByte(p.quiverSlotsUsed);

        EquipSummary eq = p.equip;
        out.writeLong(eq.resMask());
        out.writeLong(eq.immMask());
        out.writeLong(eq.flagMask());
        out.writeByte(eq.lightKind());
        out.writeInt(eq.lightFuelTurns());
        out.writeByte(eq.bowAmmoBit());
        out.writeByte(eq.bowMult());
        out.writeShort(eq.equipFlags());

        out.writeLong(p.spellCapMask);
        out.writeShort(p.statusMask);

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

    public static List<InvenPair> readPairs(Path file) throws IOException {
        List<InvenPair> out = new ArrayList<>();
        forEachPair(file, out::add);
        return out;
    }

    /** Streams every {@link InvenPair} from {@code file} without holding all raw records in heap. */
    public static void forEachPair(Path file, java.util.function.Consumer<InvenPair> consumer) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(
                new GZIPInputStream(Files.newInputStream(file), 65536), 65536))) {
            int magic = in.readInt();
            if (magic != MAGIC) throw new IOException("bad ipair magic: " + Integer.toHexString(magic));
            while (true) {
                int src;
                try {
                    src = in.readUnsignedByte();
                } catch (EOFException eof) {
                    break;
                }
                String wRaw = in.readUTF();
                String lRaw = in.readUTF();
                int nPack = in.readUnsignedByte();
                String[] packRaw = new String[nPack];
                for (int i = 0; i < nPack; i++) packRaw[i] = in.readUTF();
                int qA = in.readUnsignedShort();
                int qB = in.readUnsignedShort();
                int qS = in.readUnsignedShort();
                int qSlots = in.readUnsignedByte();

                long resMask = in.readLong();
                long immMask = in.readLong();
                long flagMask = in.readLong();
                int lightKind = in.readUnsignedByte();
                int lightFuel = in.readInt();
                int bowAmmoBit = in.readUnsignedByte();
                int bowMult = in.readUnsignedByte();
                int eqFlags = in.readUnsignedShort();
                EquipSummary eq = new EquipSummary(resMask, immMask, flagMask, lightKind, lightFuel,
                        bowAmmoBit, bowMult, eqFlags);

                long spellCapMask = in.readLong();
                int statusMask = in.readUnsignedShort();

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

                consumer.accept(new InvenPair(src, wRaw, lRaw, packRaw, qA, qB, qS, qSlots, eq, spellCapMask, statusMask, ctx));
            }
        }
    }
}
