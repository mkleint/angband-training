package angband.training;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class AngbandEnvDeterminismTest {

    private static final Path ANGBAND_DIR = Path.of("../angband");

    @Test
    void resetAndSteppingAreDeterministicForSameSeed() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        try (AngbandEnv e1 = new AngbandEnv(ANGBAND_DIR, "seedcheck1", false, true, true);
             AngbandEnv e2 = new AngbandEnv(ANGBAND_DIR, "seedcheck2", false, true, true)) {
            for (long seed : new long[] {42L, 123456789L, 0xDEADBEEFL}) {
                Snapshot s1 = e1.reset(seed);
                Snapshot s2 = e2.reset(seed);
                assertArrayEquals(s1.chars(), s2.chars(), "screen mismatch for seed " + seed);
                assertEquals(s1.panelText(Snapshot.INVEN), s2.panelText(Snapshot.INVEN), "inven mismatch for seed " + seed);
                assertEquals(s1.panelText(Snapshot.EQUIP), s2.panelText(Snapshot.EQUIP), "equip mismatch for seed " + seed);
            }

            Snapshot a = e1.reset(999L);
            Snapshot b = e2.reset(999L);
            for (int key : new int[] {'4', '6', '2', '8', '>'}) {
                a = e1.step(key);
                b = e2.step(key);
                assertArrayEquals(a.chars(), b.chars(), "step mismatch after key " + (char) key);
            }
        }
    }
}
