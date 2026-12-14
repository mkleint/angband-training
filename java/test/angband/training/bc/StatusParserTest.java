package angband.training.bc;

import angband.training.Snapshot;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StatusParserTest {

    private static Snapshot snap(int food, String statusBar, int statusAttr, String... sidebarRows) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) {
            int v = switch (i) {
                case Snapshot.CHP, Snapshot.MHP -> 50;
                case Snapshot.FOOD -> food;
                default -> 0;
            };
            b.putInt(v);
        }
        b.putShort((short) 20).putShort((short) 5);

        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        java.util.Arrays.fill(chars, ' ');
        chars[5 * Snapshot.COLS + 20] = '@';

        for (int i = 0; i < sidebarRows.length; i++) {
            String line = sidebarRows[i];
            int y = 12 + i;
            for (int x = 0; x < Math.min(line.length(), Snapshot.COLS); x++) {
                chars[y * Snapshot.COLS + x] = line.charAt(x);
                attrs[y * Snapshot.COLS + x] = 1;
            }
        }
        if (statusBar != null) {
            int y = Snapshot.ROWS - 1;
            for (int x = 0; x < Math.min(statusBar.length(), Snapshot.COLS); x++) {
                chars[y * Snapshot.COLS + x] = statusBar.charAt(x);
                attrs[y * Snapshot.COLS + x] = (byte) statusAttr;
            }
        }

        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (int p = 0; p < Snapshot.PANELS; p++) {
            for (int i = 0; i < Snapshot.CELLS; i++) b.putChar(' ');
            b.position(b.position() + Snapshot.CELLS);
        }
        b.position(0);
        return Snapshot.read(b);
    }

    @Test
    void hungerGradesFromFoodStat() {
        float[] out = new float[StatusParser.COUNT];

        assertFalse(StatusParser.parse(snap(9500, "             Full 95 %", 1), out, 0));
        assertEquals(0f, out[StatusParser.IDX_HUNGER]);

        assertFalse(StatusParser.parse(snap(5000, "             Fed 50 %", 1), out, 0));
        assertEquals(0f, out[StatusParser.IDX_HUNGER]);

        // Borg triggers BI_ISHUNGRY strictly below 1500
        assertFalse(StatusParser.parse(snap(1500, "             Hungry 15 %", 1), out, 0));
        assertEquals(0f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(1499, "             Hungry 14 %", 1), out, 0));
        assertEquals(0.40f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(800, "             Weak 8 %", 1), out, 0));
        assertEquals(0.40f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(799, "             Weak 7 %", 1), out, 0));
        assertEquals(0.65f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(399, "             Faint 3 %", 1), out, 0));
        assertEquals(0.85f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(99, "             Starving 0 %", 1), out, 0));
        assertEquals(1.0f, out[StatusParser.IDX_HUNGER]);
    }

    @Test
    void hungerStillDetectedWhenStatusBarIsHiddenByStoreOrMenu() {
        float[] out = new float[StatusParser.COUNT];
        // Store footer on Row 23 has no hunger text, but Snapshot.FOOD is still populated.
        assertTrue(StatusParser.parse(snap(1200, " ESC) Exit from Building.     p) Purchase", 1), out, 0));
        assertEquals(0.40f, out[StatusParser.IDX_HUNGER]);
    }

    @Test
    void hungerFallsBackToStatusBarWhenFoodStatIsZero() {
        float[] out = new float[StatusParser.COUNT];

        assertFalse(StatusParser.parse(snap(0, "             Fed 50 %", 1), out, 0));
        assertEquals(0f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(0, "             Hungry 14 %", 1), out, 0));
        assertEquals(0.40f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(0, "             Weak 7 %", 1), out, 0));
        assertEquals(0.65f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(0, "             Faint 3 %", 1), out, 0));
        assertEquals(0.85f, out[StatusParser.IDX_HUNGER]);

        assertTrue(StatusParser.parse(snap(0, "             Starving 0 %", 1), out, 0));
        assertEquals(1.0f, out[StatusParser.IDX_HUNGER]);
    }

    @Test
    void parsesRow23FlagsAndSidebarCues() {
        float[] out = new float[StatusParser.COUNT];
        Snapshot s = snap(5000,
                "             Study (2) Poisoned Bad Cut Heavy Stun DTrap Recall", 1,
                "Cur AC   42",
                "Fast (+10)",
                "[****------]");

        assertTrue(StatusParser.parse(s, out, 0));
        assertEquals(1f, out[StatusParser.IDX_POISONED]);
        assertEquals(0.45f, out[StatusParser.IDX_CUT]);
        assertEquals(0.75f, out[StatusParser.IDX_STUN]);
        assertEquals(0f, out[StatusParser.IDX_BLIND]);
        assertEquals(0.5f, out[StatusParser.IDX_SPEED]);
        assertEquals(1f, out[StatusParser.IDX_RECALL]);
        assertEquals(1f, out[StatusParser.IDX_STUDY_READY]);
        assertEquals(1f, out[StatusParser.IDX_DTRAP]);
        assertEquals(0.42f, out[StatusParser.IDX_AC], 1e-6f);
        assertEquals(0.40f, out[StatusParser.IDX_MON_HP], 1e-6f);
        assertEquals(0f, out[StatusParser.IDX_HUNGER]);

        // Dark-grey Study (attr != 1) means no spell learnable from carried books
        Snapshot sGrey = snap(5000, "             Study (1)", 8);
        assertFalse(StatusParser.parse(sGrey, out, 0));
        assertEquals(0f, out[StatusParser.IDX_STUDY_READY]);
    }

    @Test
    void observationEncoderWritesHungerAndFeatureNameTablesMatchStatsCount() {
        assertEquals(ObservationEncoder.STATS, BcDataCheck.STAT_NAMES.length);
        assertEquals(ObservationEncoder.STATS, BcExamples.FEATURE_NAMES.length);

        Batch b = new Batch(1, 2);
        ObservationEncoder.StepState st = new ObservationEncoder.StepState();
        Snapshot fed = snap(5000, "             Fed 50 %", 1);
        Snapshot hungry = snap(1400, "             Hungry 14 %", 1);

        assertFalse(ObservationEncoder.encode(fed, st, true, b, 0));
        st.update(fed);
        assertTrue(ObservationEncoder.encode(hungry, st, false, b, 1));

        int hungerIdx = ObservationEncoder.CORE_STATS + StatusParser.IDX_HUNGER;
        assertEquals(0f, b.stats[hungerIdx]);
        assertEquals(0.40f, b.stats[ObservationEncoder.STATS + hungerIdx]);
    }
}
