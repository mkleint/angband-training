package angband.training;

import angband.training.bc.ActionCodec;
import angband.training.items.ItemActions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BorgOracleTest {

    private static final Path ANGBAND_DIR = Path.of("../angband");

    @Test
    void oracleQueriesHaveZeroSideEffectsOnDeterminismAndScreen() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        int[] script = {'4', '4', '6', '2', '8', '.', '6', '6', '2', '2', '4', '8', '5', '1', '3', '7', '9'};
        try (AngbandEnv plain = new AngbandEnv(ANGBAND_DIR, "oracledet1", false, true, true);
             AngbandEnv queried = new AngbandEnv(ANGBAND_DIR, "oracledet2", false, true, true)) {
            for (long seed : new long[] {42L, 777L}) {
                Snapshot s1 = plain.reset(seed);
                Snapshot s2 = queried.reset(seed);
                assertArrayEquals(s1.chars(), s2.chars(), "initial screen mismatch for seed " + seed);

                int okCount = 0;
                for (int step = 0; step < script.length; step++) {
                    AngbandEnv.OracleResult or = queried.queryOracle();
                    if (or.isOk()) okCount++;
                    s1 = plain.step(script[step]);
                    s2 = queried.step(script[step]);
                    assertArrayEquals(s1.chars(), s2.chars(),
                            "screen mismatch after oracle query at seed=" + seed + " step=" + step);
                    assertArrayEquals(s1.attrs(), s2.attrs(),
                            "attr mismatch after oracle query at seed=" + seed + " step=" + step);
                    assertArrayEquals(s1.stats(), s2.stats(),
                            "stats mismatch after oracle query at seed=" + seed + " step=" + step);
                    assertEquals(s1.panelText(Snapshot.INVEN), s2.panelText(Snapshot.INVEN),
                            "inven mismatch at seed=" + seed + " step=" + step);
                    assertEquals(s1.panelText(Snapshot.EQUIP), s2.panelText(Snapshot.EQUIP),
                            "equip mismatch at seed=" + seed + " step=" + step);
                    assertEquals(s1.panelText(Snapshot.MONLIST), s2.panelText(Snapshot.MONLIST),
                            "monlist mismatch at seed=" + seed + " step=" + step);
                    assertEquals(s1.panelText(Snapshot.SPELLS), s2.panelText(Snapshot.SPELLS),
                            "spells mismatch at seed=" + seed + " step=" + step);
                }
                assertTrue(okCount > 0, "expected oracle to return OK decisions for seed " + seed);
            }
        }
    }

    @Test
    void oracleDrivesGameAndEncodesCleanly() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        try (AngbandEnv env = new AngbandEnv(ANGBAND_DIR, "oracledrive", true, true, true)) {
            Snapshot snap = env.reset(12345L);
            int initialTurn = snap.stat(Snapshot.TURN);
            int okDecisions = 0;
            int encodable = 0;
            int[] tokenBuf = new int[ActionCodec.MAX_LEN];

            for (int step = 0; step < 150 && !snap.isDead(); step++) {
                AngbandEnv.OracleResult or = env.queryOracle();
                assertTrue(or.keys().length > 0 || or.status() == AngbandEnv.OracleStatus.SKIP,
                        "non-SKIP oracle result must return keys");
                if (or.keys().length == 1) {
                    assertTrue(or.keys()[0] != ' ',
                            "oracle must not emit dummy spacebar clear key on command boundary; row0=" + snap.row(0));
                }
                if (or.isOk()) {
                    okDecisions++;
                    int[] sym = ItemActions.symbolize(snap, or.keys());
                    int n = ActionCodec.encode(sym, or.queuedDirection(), tokenBuf, 0);
                    if (n > 0) encodable++;
                }
                if (or.keys().length > 0) {
                    snap = env.step(or.keys());
                    if (or.queuedDirection() != 0 && !snap.isDead()
                            && snap.row(0).toLowerCase().contains("direction")) {
                        snap = env.step(or.queuedDirection());
                    }
                } else {
                    snap = env.step(Keys.ESCAPE);
                }
            }

            assertTrue(okDecisions >= 100, "expected mostly OK oracle decisions, got " + okDecisions);
            assertTrue(encodable >= okDecisions - 2,
                    "expected nearly all oracle decisions to encode cleanly: " + encodable + "/" + okDecisions);
            assertTrue(snap.stat(Snapshot.TURN) > initialTurn,
                    "expected game turn to advance under oracle actions");
        }
    }

    @Test
    void oracleDetectsMidPromptAndReturnsSafeRecoveryKey() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        try (AngbandEnv env = new AngbandEnv(ANGBAND_DIR, "oracleprompt", true, true, true)) {
            Snapshot snap = env.reset(54321L);
            // Open an unanswered item prompt ('d' = Drop which item?).
            snap = env.step('d');
            AngbandEnv.OracleResult or = env.queryOracle();
            assertEquals(AngbandEnv.OracleStatus.PROMPT, or.status(),
                    "expected PROMPT status at drop-item prompt, row0=" + snap.row(0));
            assertEquals(1, or.keys().length);
            assertEquals(Keys.ESCAPE, or.keys()[0], "expected ESCAPE recovery key at unexpected prompt");

            // Escaping should restore a normal OK command boundary.
            env.step(or.keys());
            AngbandEnv.OracleResult after = env.queryOracle();
            assertEquals(AngbandEnv.OracleStatus.OK, after.status(), "expected OK after escaping prompt");
        }
    }

    @Test
    void oracleResetBurstHasZeroSideEffectsAndProducesCleanDecisions() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        int[] studentMoves = {'4', '6', '2', '8', '4', '4', '6', '6', '1', '9', '3', '7'};
        try (AngbandEnv plain = new AngbandEnv(ANGBAND_DIR, "oraclerst1", true, true, true);
             AngbandEnv queried = new AngbandEnv(ANGBAND_DIR, "oraclerst2", true, true, true)) {
            Snapshot s1 = plain.reset(999L);
            Snapshot s2 = queried.reset(999L);
            assertArrayEquals(s1.chars(), s2.chars());

            int okCount = 0;
            for (int step = 0; step < studentMoves.length; step++) {
                // Alternate oracle_reset (burst start) and oracle (mid-burst).
                AngbandEnv.OracleResult or = queried.queryOracle(step % 3 == 0);
                if (or.isOk()) okCount++;
                s1 = plain.step(studentMoves[step]);
                s2 = queried.step(studentMoves[step]);
                assertArrayEquals(s1.chars(), s2.chars(), "screen mismatch after oracle_reset at step " + step);
                assertArrayEquals(s1.stats(), s2.stats(), "stats mismatch after oracle_reset at step " + step);
            }
            assertTrue(okCount >= studentMoves.length - 1, "expected clean OK decisions with oracle_reset, got " + okCount);
        }
    }

    @Test
    void inscribeCommandDoesNotLoseFirstCharacterToMorePrompt() throws Exception {
        Assumptions.assumeTrue(Files.isExecutable(ANGBAND_DIR.resolve("angband")),
                "headless angband binary not built at " + ANGBAND_DIR.toAbsolutePath());

        try (AngbandEnv env = new AngbandEnv(ANGBAND_DIR, "inscribecheck", true, true, true)) {
            Snapshot snap = env.reset(12345L);
            // Send a full multi-key inscribe sequence as the Borg oracle does: {aborg ignore<Enter>
            String seq = "{aborg ignore";
            int[] keys = new int[seq.length() + 1];
            for (int i = 0; i < seq.length(); i++) keys[i] = seq.charAt(i);
            keys[seq.length()] = Keys.ENTER;

            snap = env.step(keys);
            String inven = snap.panelText(Snapshot.INVEN);
            assertTrue(inven.contains("{borg ignore}"),
                    "expected intact {borg ignore} inscription (not truncated by -more-), got:\n" + inven);
        }
    }
}
