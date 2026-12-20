package angband.training;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TelemetryTest {

    private static final Path ANGBAND_DIR = Path.of("../angband");

    @Test
    void telemetryQueriesHaveZeroSideEffectsAndValidInitialFields() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        int[] script = {'4', '6', '2', '8', '.', '6', '2', '4', '8', '5'};
        try (AngbandEnv plain = new AngbandEnv(ANGBAND_DIR, "tlmt1", true, true, true);
             AngbandEnv queried = new AngbandEnv(ANGBAND_DIR, "tlmt2", true, true, true)) {
            Snapshot s1 = plain.reset(12345L);
            Snapshot s2 = queried.reset(12345L);
            assertArrayEquals(s1.chars(), s2.chars());

            AngbandEnv.Telemetry t0 = queried.queryTelemetry();
            assertEquals(0, t0.uniquesKilled());
            assertEquals(0, t0.maxUniqueDepth());
            assertEquals(0, t0.uniqueDepthSum());
            assertEquals(AngbandEnv.Telemetry.NUM_ELEMS, t0.resLevel().length);
            assertTrue(t0.numBlows() >= 100, "expected >= 1.00 blows, got " + t0.numBlows());
            assertTrue(t0.ac() >= 0, "expected non-negative AC, got " + t0.ac());
            assertEquals(-1, t0.lfDanger(), "town should report unknown (-1) lfDanger");
            assertEquals(-1, t0.lfStuff(), "town should report unknown (-1) lfStuff");

            for (int step = 0; step < script.length; step++) {
                AngbandEnv.Telemetry t = queried.queryTelemetry();
                assertEquals(0, t.uniquesKilled());
                s1 = plain.step(script[step]);
                s2 = queried.step(script[step]);
                assertArrayEquals(s1.chars(), s2.chars(), "screen mismatch at step " + step);
                assertArrayEquals(s1.attrs(), s2.attrs(), "attr mismatch at step " + step);
                assertArrayEquals(s1.stats(), s2.stats(), "stats mismatch at step " + step);
            }
        }
    }
}
