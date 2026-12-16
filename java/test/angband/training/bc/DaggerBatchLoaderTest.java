package angband.training.bc;

import angband.training.Keys;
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

    @Test
    void inscribeLoopFilteredWhileLegitimateInscribesKept(@TempDir Path dir) throws Exception {
        Path dagger = dir.resolve("dagger-inscribe.btr");
        int[] inscribe = {'{', 'a', 'b', 'o', 'r', 'g', ' ', 'i', 'g', 'n', 'o', 'r', 'e', Keys.ENTER, 'd', 'a'};
        try (TraceWriter w = new TraceWriter(dagger)) {
            // 4 legitimate inscribes followed by normal walking -> should be kept.
            for (int i = 0; i < 4; i++) w.write(0, makeSnap(i + 1, 1, 2), inscribe, 0);
            for (int i = 0; i < 30; i++) w.write(0, makeSnap(10 + i, 1, 2), new int[] {'6'}, 0);
            // Pathological 2-step {..d + move loop (24 cycles = 48 records) -> must trigger inscribe loop drop.
            for (int i = 0; i < 24; i++) {
                w.write(0, makeSnap(100 + i * 2, 1, 2), inscribe, 0);
                w.write(0, makeSnap(101 + i * 2, 1, 2), new int[] {'8'}, 0);
            }
            for (int i = 0; i < 20; i++) w.write(0, makeSnap(300 + i, 1, 2), new int[] {'4'}, 0);
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(), List.of(dagger), 1.0f, 1, 8, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            int inscribeKept = 0;
            int inscribeTok = '{' - 0x20 + 4;
            // Stream >2 full passes over the 102-record file (first pass starts at a random offset).
            for (int b = 0; b < 30; b++) {
                Batch batch = loader.next();
                for (int t = 0; t < 8; t++) {
                    if (batch.actionOut[t * ActionCodec.MAX_LEN] == inscribeTok) inscribeKept++;
                }
            }
            String report = loader.filterReport();
            assertTrue(inscribeKept > 0, "expected legitimate short inscribe bursts to be kept");
            assertTrue(report.contains("inscribe ") && !report.contains("inscribe 0 (0 loops)"),
                    "expected BorgLoopFilter to catch pathological inscribe-drop loop: " + report);
        }
    }

    @Test
    void contextWarmupRecordsMaskLossWithoutResettingBurstEntry(@TempDir Path dir) throws Exception {
        Path dagger = dir.resolve("dagger-ctx.btr");
        try (TraceWriter w = new TraceWriter(dagger)) {
            // 2 bursts, each with 4 context-only warm-up frames followed by 4 labeled Borg steps.
            for (int burst = 0; burst < 2; burst++) {
                w.advanceSeq(100);
                for (int i = 0; i < 4; i++) w.writeContext(0, makeSnap(burst * 50 + i + 1, 1, 2));
                for (int i = 0; i < 4; i++) w.write(0, makeSnap(burst * 50 + i + 5, 1, 2), new int[] {'6'}, 0);
            }
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(), List.of(dagger), 1.0f, 1, 16, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            boolean sawContextToLabeledTransition = false;
            int contextCount = 0;
            int labeledCount = 0;
            for (int b = 0; b < 6; b++) {
                Batch batch = loader.next();
                for (int t = 0; t < 16; t++) {
                    if (batch.actionMask[t] == 0) {
                        contextCount++;
                        assertEquals(0f, batch.actionWeight[t]);
                    } else {
                        labeledCount++;
                    }
                    if (t > 0 && batch.actionMask[t - 1] == 0 && batch.actionMask[t] == 1 && batch.reset[t] == 0) {
                        sawContextToLabeledTransition = true;
                    }
                }
            }
            assertTrue(contextCount > 0, "expected masked context-only warm-up steps");
            assertTrue(labeledCount > 0, "expected labeled Borg burst steps");
            assertTrue(sawContextToLabeledTransition,
                    "expected contiguous reset=0 transition from context warm-up into Step 0 of Borg burst");
            assertEquals(0L, loader.tooLongActions(), "context-only records must not count as tooLongActions");
        }
    }

    @Test
    void tunnelSpamLoopFilteredByTightenedBorgLoopFilter(@TempDir Path dir) throws Exception {
        Path dagger = dir.resolve("dagger-tunnel.btr");
        try (TraceWriter w = new TraceWriter(dagger)) {
            for (int i = 0; i < 24; i++) w.write(0, makeSnap(i + 1, 1, 2), new int[] {'T', '8'}, 0);
            for (int i = 0; i < 20; i++) w.write(0, makeSnap(30 + i, 1, 2), new int[] {'6'}, 0);
        }

        try (BatchLoader loader = new BatchLoader(
                List.of(), List.of(dagger), 1.0f, 1, 8, 1L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f,
                true, 0.0f, 8, 0, 2)) {
            for (int b = 0; b < 12; b++) loader.next();
            String report = loader.filterReport();
            assertTrue(report.contains("tunnel ") && !report.contains("tunnel 0 (0 loops)"),
                    "expected BorgLoopFilter to catch 24-step tunnel spam burst: " + report);
        }
    }
}
