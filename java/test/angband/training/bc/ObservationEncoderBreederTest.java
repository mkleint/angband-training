package angband.training.bc;

import angband.training.Snapshot;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ObservationEncoderBreederTest {

    private static Snapshot snap(int depth, String... monlistRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = depth;
        stats[Snapshot.LEV] = 3;
        stats[Snapshot.CHP] = 30;
        stats[Snapshot.MHP] = 30;
        stats[Snapshot.FOOD] = 5000;
        stats[Snapshot.TURN] = 10;
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        // Player at (20, 5) on the map area.
        chars[5 * Snapshot.COLS + 20] = '@';
        for (int i = 0; i < monlistRows.length; i++) {
            int base = Snapshot.MONLIST * Snapshot.CELLS + i * Snapshot.COLS;
            String row = monlistRows[i];
            for (int x = 0; x < Snapshot.COLS && x < row.length(); x++) pchars[base + x] = row.charAt(x);
        }
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) 20).putShort((short) 5);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static float breederStat(Snapshot s, ObservationEncoder.StepState st, boolean reset, int idx) {
        Batch b = new Batch(1, 1);
        ObservationEncoder.encode(s, st, reset, b, 0);
        return b.stats[idx];
    }

    @Test
    void statsAre41AndZeroWithoutBreeders() {
        assertEquals(41, ObservationEncoder.STATS);
        Batch b = new Batch(1, 1);
        ObservationEncoder.encode(snap(1, "You can see no monsters."), null, true, b, 0);
        assertEquals(0f, b.stats[ObservationEncoder.BREEDER_OFFSET]);
        assertEquals(0f, b.stats[ObservationEncoder.BREEDER_OFFSET + 1]);
        assertEquals(0f, b.stats[ObservationEncoder.BREEDER_OFFSET + 2]);
    }

    @Test
    void losCountAndFloorMemoryAreLagFree() {
        ObservationEncoder.StepState st = new ObservationEncoder.StepState();
        Snapshot breederFrame = snap(1,
                "You can see 4 monsters:",
                "w   4 white worm masses");
        float los = breederStat(breederFrame, st, true, ObservationEncoder.BREEDER_OFFSET);
        assertEquals((float) (Math.log1p(4) / Math.log1p(12)), los, 1e-6f);
        float floorFirst = breederStat(breederFrame, st, true, ObservationEncoder.BREEDER_OFFSET + 1);
        assertEquals(los, floorFirst, 1e-6f, "floor feature folds in the current frame, no 1-frame lag");
        assertEquals(1f, breederStat(breederFrame, st, true, ObservationEncoder.BREEDER_OFFSET + 2));

        st.update(breederFrame);
        // Next frame: no monsters in LOS, same floor. LOS count drops, floor memory persists.
        Snapshot clearFrame = snap(1, "You can see no monsters.");
        assertEquals(0f, breederStat(clearFrame, st, false, ObservationEncoder.BREEDER_OFFSET));
        assertEquals(floorFirst, breederStat(clearFrame, st, false, ObservationEncoder.BREEDER_OFFSET + 1), 1e-6f);
        assertEquals(1f, breederStat(clearFrame, st, false, ObservationEncoder.BREEDER_OFFSET + 2),
                "poison-breeder floor memory persists after LOS clears");
    }

    @Test
    void espOnlyCountsTowardFloorButNotLosAndDepthChangeResets() {
        ObservationEncoder.StepState st = new ObservationEncoder.StepState();
        Snapshot espFrame = snap(1,
                "You can see no monsters.",
                "",
                "You are aware of 2 other monsters:",
                "w   2 giant white rats");
        assertEquals(0f, breederStat(espFrame, st, true, ObservationEncoder.BREEDER_OFFSET));
        assertTrue(breederStat(espFrame, st, true, ObservationEncoder.BREEDER_OFFSET + 1) > 0f,
                "ESP detections feed floor memory");
        assertEquals(1f, breederStat(espFrame, st, true, ObservationEncoder.BREEDER_OFFSET + 2));

        st.update(espFrame);
        Snapshot nextDepth = snap(2, "You can see no monsters.");
        assertEquals(0f, breederStat(nextDepth, st, false, ObservationEncoder.BREEDER_OFFSET + 1),
                "floor memory resets on depth change");
        assertEquals(0f, breederStat(nextDepth, st, false, ObservationEncoder.BREEDER_OFFSET + 2));
    }

    @Test
    void townFramesHaveZeroBreederFeatures() {
        ObservationEncoder.StepState st = new ObservationEncoder.StepState();
        Snapshot town = snap(0,
                "You can see 1 monster:",
                "w   1 white worm mass");
        assertEquals(0f, breederStat(town, st, true, ObservationEncoder.BREEDER_OFFSET + 1));
        assertEquals(0f, breederStat(town, st, true, ObservationEncoder.BREEDER_OFFSET + 2));
        assertTrue(breederStat(town, st, true, ObservationEncoder.BREEDER_OFFSET) > 0f,
                "immediate LOS count is still reported in town");
    }
}
