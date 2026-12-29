package angband.training;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class TraceWriterTest {

    private static Snapshot makeSnapshot(int turn, int depth, int clvl, int cx, int cy, String row0) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = clvl;
        stats[Snapshot.MAX_LEV] = clvl;
        stats[Snapshot.CHP] = 25;
        stats[Snapshot.MHP] = 30;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 8000;
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (int i = 0; i < Snapshot.CELLS; i++) {
            char ch = i < row0.length() ? row0.charAt(i) : ' ';
            b.putChar(ch);
        }
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) (i % 16));
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar((i % 80 == 0) ? 'a' : ' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void roundTripsUncompressedAndZstdTraces(@TempDir Path dir) throws Exception {
        Snapshot s0 = makeSnapshot(10, 0, 1, 20, 5, "Welcome to Angband.");
        Snapshot s1 = makeSnapshot(20, 1, 2, 21, 5, "You hit the kobold.");

        for (String name : new String[] {"sample.btr", "sample.btr.zst"}) {
            Path file = dir.resolve(name);
            try (TraceWriter w = new TraceWriter(file)) {
                w.write(0, s0, new int[] {'6'}, 0);
                w.write(0, s1, new int[] {'f', 'a'}, '5');
                w.write(1, s0, new int[] {Keys.ESCAPE}, 0);
                assertEquals(3, w.recordsWritten());
            }

            List<TraceReader.Record> read = new ArrayList<>();
            try (TraceReader r = new TraceReader(file)) {
                for (TraceReader.Record rec : r) read.add(rec);
            }
            assertEquals(3, read.size(), "record count mismatch for " + name);
            assertEquals(0, read.get(0).seq());
            assertEquals(0, read.get(0).life());
            assertArrayEquals(new int[] {'6'}, read.get(0).keys());
            assertEquals(0, read.get(0).queuedDirection());
            assertArrayEquals(s0.chars(), read.get(0).snapshot().chars());
            assertArrayEquals(s0.attrs(), read.get(0).snapshot().attrs());
            assertArrayEquals(s0.stats(), read.get(0).snapshot().stats());
            assertEquals(s0.panelText(Snapshot.INVEN), read.get(0).snapshot().panelText(Snapshot.INVEN));

            assertEquals(1, read.get(1).seq());
            assertArrayEquals(new int[] {'f', 'a'}, read.get(1).keys());
            assertEquals('5', read.get(1).queuedDirection());
            assertArrayEquals(s1.chars(), read.get(1).snapshot().chars());

            assertEquals(2, read.get(2).seq());
            assertEquals(1, read.get(2).life());
            assertArrayEquals(new int[] {Keys.ESCAPE}, read.get(2).keys());
        }
    }

    @Test
    void advanceSeqCreatesResetGapWithoutInflatingRecordCount(@TempDir Path dir) throws Exception {
        Snapshot s0 = makeSnapshot(10, 1, 2, 20, 5, "Burst 1.");
        Snapshot s1 = makeSnapshot(20, 1, 2, 21, 5, "Burst 2.");
        Path file = dir.resolve("bursts.btr");
        try (TraceWriter w = new TraceWriter(file)) {
            w.advanceSeq(100); // no-op when count == 0
            w.write(0, s0, new int[] {'6'}, 0);
            w.write(0, s0, new int[] {'6'}, 0);
            w.advanceSeq(100);
            w.write(0, s1, new int[] {'4'}, 0);
            assertEquals(3, w.recordsWritten(), "advanceSeq must not inflate recordsWritten()");
        }
        List<TraceReader.Record> read = new ArrayList<>();
        try (TraceReader r = new TraceReader(file)) {
            for (TraceReader.Record rec : r) read.add(rec);
        }
        assertEquals(3, read.size());
        assertEquals(0, read.get(0).seq());
        assertEquals(1, read.get(1).seq());
        assertEquals(102, read.get(2).seq());
        String progress = java.nio.file.Files.readString(dir.resolve("bursts.btr.progress"));
        assertEquals(true, progress.contains("decisions=3 "), "progress should report exact record count: " + progress);
    }

    @Test
    void writeContextRoundTripsEmptyKeysContiguously(@TempDir Path dir) throws Exception {
        Snapshot s0 = makeSnapshot(10, 1, 2, 20, 5, "Student step 0.");
        Snapshot s1 = makeSnapshot(20, 1, 2, 21, 5, "Student step 1.");
        Snapshot s2 = makeSnapshot(30, 1, 2, 21, 6, "Borg burst step 0.");
        Path file = dir.resolve("ctx.btr");
        try (TraceWriter w = new TraceWriter(file)) {
            w.writeContext(0, s0);
            w.writeContext(0, s1);
            w.write(0, s2, new int[] {'q', 'a'}, 0);
            assertEquals(3, w.recordsWritten());
        }
        List<TraceReader.Record> read = new ArrayList<>();
        try (TraceReader r = new TraceReader(file)) {
            for (TraceReader.Record rec : r) read.add(rec);
        }
        assertEquals(3, read.size());
        assertEquals(0, read.get(0).seq());
        assertEquals(0, read.get(0).keys().length);
        assertEquals(0, read.get(0).queuedDirection());
        assertEquals(1, read.get(1).seq());
        assertEquals(0, read.get(1).keys().length);
        assertEquals(2, read.get(2).seq());
        assertArrayEquals(new int[] {'q', 'a'}, read.get(2).keys());
    }

    @Test
    void roundTripsPackedPanelOffsetsAndLegacyZero(@TempDir Path dir) throws Exception {
        Snapshot s0 = makeSnapshot(10, 0, 1, 20, 5, "Town.");
        Snapshot s1 = makeSnapshot(20, 1, 2, 21, 5, "Dungeon panel (33, 11).");
        Snapshot s2 = makeSnapshot(30, 1, 2, 22, 6, "Dungeon panel (132, 44).");
        Snapshot s3 = makeSnapshot(40, 1, 2, 23, 6, "Boundary panel (255, 127).");

        // Bit-packing helpers
        assertEquals(0, TraceReader.packPanelOffset(-1, 0));
        assertEquals(0, TraceReader.packPanelOffset(256, 0));
        assertEquals(0, TraceReader.packPanelOffset(0, 128));
        assertEquals(false, TraceReader.hasPanelOffset(0));
        assertEquals(-1, TraceReader.panelOffsetX(0));
        assertEquals(-1, TraceReader.panelOffsetY(0));

        int p00 = TraceReader.packPanelOffset(0, 0);
        assertEquals(true, TraceReader.hasPanelOffset(p00));
        assertEquals(0, TraceReader.panelOffsetX(p00));
        assertEquals(0, TraceReader.panelOffsetY(p00));

        AngbandEnv.PanelOffset po = new AngbandEnv.PanelOffset(true, 132, 44);
        assertEquals(po, AngbandEnv.PanelOffset.fromPackedShort(po.toPackedShort()));
        assertEquals(AngbandEnv.PanelOffset.INVALID, AngbandEnv.PanelOffset.fromPackedShort(0));

        Path file = dir.resolve("panels.btr.zst");
        try (TraceWriter w = new TraceWriter(file)) {
            w.write(0, s0, new int[] {'6'}, 0); // legacy default = 0
            w.write(0, s1, new int[] {'2'}, 0, TraceReader.packPanelOffset(33, 11));
            w.writeContext(0, s2, TraceReader.packPanelOffset(132, 44));
            w.write(0, s3, new int[] {'4'}, 0, TraceReader.packPanelOffset(255, 127));
        }

        List<TraceReader.Record> read = new ArrayList<>();
        try (TraceReader r = new TraceReader(file)) {
            for (TraceReader.Record rec : r) read.add(rec);
        }
        assertEquals(4, read.size());

        assertEquals(false, read.get(0).hasPanelOffset());
        assertEquals(0, read.get(0).packedPanelOffset());
        assertEquals(-1, read.get(0).panelOffsetX());
        assertEquals(-1, read.get(0).panelOffsetY());

        assertEquals(true, read.get(1).hasPanelOffset());
        assertEquals(33, read.get(1).panelOffsetX());
        assertEquals(11, read.get(1).panelOffsetY());

        assertEquals(true, read.get(2).hasPanelOffset());
        assertEquals(132, read.get(2).panelOffsetX());
        assertEquals(44, read.get(2).panelOffsetY());
        assertEquals(0, read.get(2).keys().length);

        assertEquals(true, read.get(3).hasPanelOffset());
        assertEquals(255, read.get(3).panelOffsetX());
        assertEquals(127, read.get(3).panelOffsetY());
    }
}
