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

class DaggerFilterTest {

    private static int[] keys(String s) {
        return s.chars().map(c -> c == '\u009c' ? Keys.ENTER : c).toArray();
    }

    private static Snapshot makeSnap(int depth, int chp, int mhp, int turn, int cls, int atX, int atY, boolean dead) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = Math.max(depth, 1);
        stats[Snapshot.LEV] = 2;
        stats[Snapshot.MAX_LEV] = 2;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 10_000;
        stats[Snapshot.CLASS] = cls;
        stats[Snapshot.IS_DEAD] = dead ? 1 : 0;
        for (int v : stats) b.putInt(v);
        b.putShort((short) atX);
        b.putShort((short) atY);
        int atIdx = atY * Snapshot.COLS + atX;
        for (int i = 0; i < Snapshot.CELLS; i++) {
            b.putChar(i == atIdx ? '@' : ' ');
        }
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void survivedPresetDropsDoomedFinalAndMicroWalksWhileKeepingTacticalShortRescues(@TempDir Path tmp) throws Exception {
        Path inDir = tmp.resolve("in");
        Path inFile = inDir.resolve("worker-00.btr");
        try (TraceWriter w = new TraceWriter(inFile)) {
            // Life 1, Burst 1: 2-step potion rescue from danger (3/20 HP -> 18/20 HP) -> MUST KEEP
            w.advanceSeq(100);
            w.writeContext(1, makeSnap(1, 5, 20, 100, 0, 20, 10, false));
            w.write(1, makeSnap(1, 3, 20, 101, 0, 20, 10, false), keys("qa"), 0);
            w.write(1, makeSnap(1, 18, 20, 102, 0, 20, 10, false), keys("6"), 0);

            // Life 1, Burst 2: 2-step trivial safe walk micro-burst -> MUST DROP (< 4 steps, non-tactical)
            w.advanceSeq(100);
            w.writeContext(1, makeSnap(1, 20, 20, 140, 0, 22, 10, false));
            w.write(1, makeSnap(1, 20, 20, 141, 0, 23, 10, false), keys("6"), 0);
            w.write(1, makeSnap(1, 20, 20, 142, 0, 24, 10, false), keys("6"), 0);

            // Life 1, Burst 3 (final burst of life 1): ends at 2/20 HP in danger -> DOOMED -> MUST DROP
            w.advanceSeq(100);
            w.writeContext(1, makeSnap(2, 8, 20, 200, 0, 25, 10, false));
            for (int t = 0; t < 5; t++) {
                w.write(1, makeSnap(2, 2, 20, 201 + t, 0, 25 + t, 10, false), keys("4"), 0);
            }
        }

        Path outDir = tmp.resolve("out-survived");
        DaggerFilter.Config cfg = DaggerFilter.Config.defaults().withPreset(DaggerFilter.Preset.SURVIVED);
        DaggerFilter.Stats stats = DaggerFilter.run(inDir, outDir, cfg, 1);

        assertEquals(3, stats.burstsIn.get());
        assertEquals(1, stats.droppedMicroBurst.get());
        assertEquals(1, stats.droppedDeathBurst.get());
        assertEquals(1, stats.burstsKeptUnique.get());
        assertEquals(2, stats.labeledOut.get());
        assertEquals(1, stats.contextOut.get());

        List<DaggerFilter.Burst> outBursts = DaggerFilter.readBursts(outDir.resolve("worker-00.btr"), null);
        assertEquals(1, outBursts.size());
        assertEquals('q', outBursts.get(0).labeled.get(0).firstKey());
    }

    @Test
    void ctx0PresetStripsContextFramesAndPreservesBurstBoundaries(@TempDir Path tmp) throws Exception {
        Path inDir = tmp.resolve("in");
        Path inFile = inDir.resolve("worker-00.btr");
        try (TraceWriter w = new TraceWriter(inFile)) {
            for (int b = 0; b < 2; b++) {
                w.advanceSeq(100);
                for (int c = 0; c < 4; c++) {
                    w.writeContext(1, makeSnap(1, 20, 20, b * 50 + c, 1, 20 + c, 10, false));
                }
                for (int k = 0; k < 8; k++) {
                    w.write(1, makeSnap(1, 20, 20, b * 50 + 10 + k, 1, 24 + k, 10, false), keys("6"), 0);
                }
            }
        }

        Path outDir = tmp.resolve("out-ctx0");
        DaggerFilter.Config cfg = DaggerFilter.Config.defaults().withPreset(DaggerFilter.Preset.CTX0);
        DaggerFilter.Stats stats = DaggerFilter.run(inDir, outDir, cfg, 1);

        assertEquals(2, stats.burstsKeptUnique.get());
        assertEquals(8, stats.contextIn.get());
        assertEquals(0, stats.contextOut.get());
        assertEquals(16, stats.labeledOut.get());

        List<DaggerFilter.Burst> outBursts = DaggerFilter.readBursts(outDir.resolve("worker-00.btr"), null);
        assertEquals(2, outBursts.size());
        assertTrue(outBursts.get(0).context.isEmpty());
        assertTrue(outBursts.get(1).context.isEmpty());
    }

    @Test
    void denoisedAndCaster2xDetectColdUturnsRestBurstsAndUpsampleTrainCastersOnly(@TempDir Path tmp) throws Exception {
        Path inDir = tmp.resolve("in");
        // Write 3 worker files so splitByPath(10%) assigns 1 val file and 2 train files.
        for (int wf = 0; wf < 3; wf++) {
            Path inFile = inDir.resolve(String.format("worker-%02d.btr", wf));
            try (TraceWriter w = new TraceWriter(inFile)) {
                // Burst 1 (Mage, cls=1): Cold exploration U-turn! Student walked East (20->21->22), Borg steps West ('4')
                w.advanceSeq(100);
                w.writeContext(1, makeSnap(1, 20, 20, 10, 1, 20, 10, false));
                w.writeContext(1, makeSnap(1, 20, 20, 11, 1, 21, 10, false));
                for (int t = 0; t < 8; t++) {
                    w.write(1, makeSnap(1, 20, 20, 12 + t, 1, 22 - t, 10, false), keys("4"), 0);
                }

                // Burst 2 (Warrior, cls=0): Non-danger rest-heavy burst (6 of 8 steps are R&\n) -> DROP
                w.advanceSeq(100);
                w.writeContext(1, makeSnap(1, 20, 20, 40, 0, 20, 10, false));
                for (int t = 0; t < 8; t++) {
                    String act = t < 6 ? "R&\u009c" : "6";
                    w.write(1, makeSnap(1, 20, 20, 41 + t, 0, 20, 10, false), keys(act), 0);
                }

                // Burst 3 (Mage, cls=1): Coherent Eastward burst (student 20->21->22, Borg continues '6' x 8) -> KEEP (& 2x in train!)
                w.advanceSeq(100);
                w.writeContext(1, makeSnap(1, 20, 20, 80, 1, 20, 10, false));
                w.writeContext(1, makeSnap(1, 20, 20, 81, 1, 21, 10, false));
                for (int t = 0; t < 8; t++) {
                    w.write(1, makeSnap(1, 20, 20, 82 + t, 1, 22 + t, 10, false), keys("6"), 0);
                }
            }
        }

        Path outDir = tmp.resolve("out-caster2x");
        DaggerFilter.Config cfg = DaggerFilter.Config.defaults().withPreset(DaggerFilter.Preset.CASTER2X);
        DaggerFilter.Stats stats = DaggerFilter.run(inDir, outDir, cfg, 2);

        assertEquals(9, stats.burstsIn.get());
        assertEquals(3, stats.droppedColdUturn.get());
        assertEquals(3, stats.droppedRestHeavy.get());
        assertEquals(3, stats.burstsKeptUnique.get());
        // Out of 3 files with valPercent=10, splitByPath guarantees 1 val file (1x) and 2 train files (2x) => 2 extra bursts!
        assertEquals(2, stats.burstsUpsampledExtra.get());
        assertEquals(5, stats.burstsWrittenTotal.get());

        List<Path> outFiles = BatchLoader.findTraces(List.of(outDir));
        List<Path> valFiles = BatchLoader.splitByPath(outFiles, true, 10);
        List<Path> trainFiles = BatchLoader.splitByPath(outFiles, false, 10);
        assertEquals(1, valFiles.size());
        assertEquals(2, trainFiles.size());

        // Val file has 1 burst (unweighted); train files have 2 bursts with distinct life IDs!
        assertEquals(1, DaggerFilter.readBursts(valFiles.get(0), null).size());
        List<DaggerFilter.Burst> trainBursts = DaggerFilter.readBursts(trainFiles.get(0), null);
        assertEquals(2, trainBursts.size());
        assertFalse(trainBursts.get(0).life == trainBursts.get(1).life);

        // Verify BatchLoader streams filtered DAgger files cleanly with expected resets & actionMasks
        try (BatchLoader loader = new BatchLoader(List.of(), trainFiles, 1.0f, 2, 16, 42L,
                BatchLoader.DEFAULT_MAX_FROZEN_RUN, 50, 1.0f, 1.0f, true, 0.0f, 8, 0, 2)) {
            Batch batch = loader.next();
            assertEquals(32, batch.size());
            int contextSteps = 0, labeledSteps = 0, resets = 0;
            for (int i = 0; i < batch.size(); i++) {
                if (batch.reset[i] == 1) resets++;
                if (batch.actionMask[i] == 0) contextSteps++;
                else labeledSteps++;
            }
            assertTrue(resets >= 2, "expected resets at burst boundaries");
            assertTrue(contextSteps > 0, "expected preserved context frames");
            assertTrue(labeledSteps > 0, "expected labeled Borg frames");
        }
    }
}
