package angband.training.rl;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RlSidecarTest {

    @Test
    void roundTripLookupAcrossGapsAndBinarySearch(@TempDir Path dir) throws Exception {
        Path trace = dir.resolve("worker-00.btr.zst");
        Path rlw = RlSidecar.forTrace(trace);

        try (RlSidecar.Writer w = new RlSidecar.Writer(rlw)) {
            w.write(0, 1.5f, 12.25f);
            w.write(1, 0.0f, -3.5f);
            w.write(2, 2.75f, Float.NaN);
            w.write(105, 3.0f, 20.0f);
            w.write(250, 0.5f, 5.0f);
            assertEquals(5, w.count());
        }

        RlSidecar.Table t = RlSidecar.Table.load(rlw);
        assertEquals(5, t.size());

        // Monotonic sequential lookup
        int i0 = t.findIndex(0);
        assertEquals(0, i0);
        assertEquals(1.5f, t.restWeight(i0), 1e-6f);
        assertEquals(12.25f, t.mcReturn(i0), 1e-6f);

        int i1 = t.findIndex(1);
        assertEquals(1, i1);
        assertEquals(0.0f, t.restWeight(i1), 1e-6f);
        assertEquals(-3.5f, t.mcReturn(i1), 1e-6f);

        int i2 = t.findIndex(2);
        assertEquals(2, i2);
        assertTrue(Float.isNaN(t.mcReturn(i2)));

        // Missing seq inside gap
        assertEquals(-1, t.findIndex(50));

        // Jump ahead past sequential scan window -> binary search
        int i250 = t.findIndex(250);
        assertEquals(4, i250);
        assertEquals(0.5f, t.restWeight(i250), 1e-6f);
        assertEquals(5.0f, t.mcReturn(i250), 1e-6f);

        // Seek backwards -> binary search
        int i105 = t.findIndex(105);
        assertEquals(3, i105);
        assertEquals(3.0f, t.restWeight(i105), 1e-6f);
        assertEquals(20.0f, t.mcReturn(i105), 1e-6f);
    }
}
