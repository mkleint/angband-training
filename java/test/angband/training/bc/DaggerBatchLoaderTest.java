package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceWriter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DaggerBatchLoaderTest {

    private static Snapshot makeSnap(int turn, int depth, int clvl) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.CHP] = 10;
        stats[Snapshot.MHP] = 30;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 8000;
        for (int s : stats) b.putInt(s);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (int i = 0; i < Snapshot.CELLS; i++) b.putChar(i == 5 * 80 + 20 ? '@' : ' ');
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void daggerLanesMixCleanlyAndKeepDeathTails(@TempDir Path dir) throws Exception {
        Path offline = dir.resolve("offline.btr");
        Path dagger = dir.resolve("dagger.btr");

        // Offline file: life 0 (30 records, depth 1 -> trimmed completely when deathTail=50) + life 1 (100 records)
        try (TraceWriter w = new TraceWriter(offline)) {
            for (int i = 0; i < 30; i++) w.write(0, makeSnap(i + 1, 1, 1), new int[] {'6'}, 0);
            for (int i = 0; i < 100; i++) w.write(1, makeSnap(i + 1, 5, 6), new int[] {'4'}, 0);
        }

        // DAgger file: two short lives (20 records each) where death tail MUST be preserved!
        try (TraceWriter w = new TraceWriter(dagger)) {
            for (int i = 0; i < 20; i++) w.write(0, makeSnap(i + 1, 1, 1), new int[] {'2'}, 0);
            for (int i = 0; i < 20; i++) w.write(1, makeSnap(i + 1, 2, 2), new int[] {'8'}, 0);
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(offline), List.of(dagger), 0.5f, 4, 8, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            assertEquals(2, loader.daggerLanes(), "expected 2/4 DAgger lanes");
            assertEquals(0, loader.earlyLanes());

            // Pull several batches and confirm DAgger lanes emit both lives ('2' and '8') without death-tail trimming.
            boolean sawDaggerLife0 = false, sawDaggerLife1 = false, sawOffline = false;
            int tok2 = ActionCodec.encode(new int[] {'2'}, 0, new int[ActionCodec.MAX_LEN], 0) > 0
                    ? '2' - 0x20 + 4 : -1;
            int tok8 = '8' - 0x20 + 4;
            int tok4 = '4' - 0x20 + 4;

            for (int b = 0; b < 10; b++) {
                Batch batch = loader.next();
                for (int lane = 0; lane < 4; lane++) {
                    for (int t = 0; t < 8; t++) {
                        int idx = lane * 8 + t;
                        int firstOut = batch.actionOut[idx * ActionCodec.MAX_LEN];
                        if (lane < 2) {
                            if (firstOut == tok2) sawDaggerLife0 = true;
                            if (firstOut == tok8) sawDaggerLife1 = true;
                        } else if (firstOut == tok4) {
                            sawOffline = true;
                        }
                    }
                }
            }
            assertTrue(sawDaggerLife0, "DAgger lane should preserve life 0 records even though length < deathTail");
            assertTrue(sawDaggerLife1, "DAgger lane should preserve life 1 records");
            assertTrue(sawOffline, "Offline replay lane should emit offline records");
            assertTrue(loader.filterReport().contains("dagger-lanes: 2/4"),
                    "filterReport should include dagger-lanes summary: " + loader.filterReport());
        }
    }

    @Test
    void daggerLanesResetAtBurstSeqGapsAndFilterRestLoops(@TempDir Path dir) throws Exception {
        Path dagger = dir.resolve("dagger-bursts.btr");
        try (TraceWriter w = new TraceWriter(dagger)) {
            // Burst 1: 4 steps ('6')
            for (int i = 0; i < 4; i++) w.write(0, makeSnap(i + 1, 1, 2), new int[] {'6'}, 0);
            // Burst gap -> should force reset=1 on step 4
            w.advanceSeq(100);
            // Burst 2: 4 steps ('4')
            for (int i = 0; i < 4; i++) w.write(0, makeSnap(100 + i, 1, 2), new int[] {'4'}, 0);
            // Rest loop (64 consecutive R&<Enter>) -> BorgLoopFilter should drop most of it on DAgger lanes too
            w.advanceSeq(100);
            for (int i = 0; i < 64; i++) w.write(0, makeSnap(200 + i, 1, 2), new int[] {'R', '&', '\n'}, 0);
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(), List.of(dagger), 1.0f, 1, 8, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            boolean sawBurstGapReset = false;
            for (int b = 0; b < 6; b++) {
                Batch batch = loader.next();
                for (int t = 1; t < 8; t++) {
                    if (batch.reset[t] == 1 && batch.seq[t] - batch.seq[t - 1] > 20) {
                        sawBurstGapReset = true;
                    }
                }
            }
            assertTrue(sawBurstGapReset, "expected BatchLoader to emit reset=1 across burst seq gap");
            assertTrue(loader.filterReport().contains("dropped rest") && !loader.filterReport().contains("dropped rest 0 (0 loops)"),
                    "expected BorgLoopFilter to filter rest loops on DAgger lanes: " + loader.filterReport());
        }
    }

    @Test
    void splitByPathGuaranteesValidationSplitAndSeparatesIterations() {
        List<Path> files = List.of(
                Path.of("data-dagger/iter-01/worker-00.btr.zst"),
                Path.of("data-dagger/iter-01/worker-01.btr.zst"),
                Path.of("data-dagger/iter-02/worker-00.btr.zst"),
                Path.of("data-dagger/iter-02/worker-01.btr.zst"));
        List<Path> train = BatchLoader.splitByPath(files, false, 10);
        List<Path> val = BatchLoader.splitByPath(files, true, 10);
        assertFalse(train.isEmpty(), "train split must not be empty");
        assertFalse(val.isEmpty(), "val split must guarantee >= 1 file for >= 2 files");
        assertEquals(files.size(), train.size() + val.size());
    }
}
