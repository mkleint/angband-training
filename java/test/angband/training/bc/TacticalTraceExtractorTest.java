package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.TraceWriter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TacticalTraceExtractorTest {

    /** Minimal waitsForCommand-true snapshot builder (mirrors NavExecutorTest.SnapBuilder). */
    static final class SnapBuilder {
        final int[] stats = new int[Snapshot.NSTATS];
        int cx = 13, cy = 1;
        final char[] chars = new char[Snapshot.CELLS];
        final byte[] attrs = new byte[Snapshot.CELLS];
        final char[] panelChars = new char[Snapshot.PANELS * Snapshot.CELLS];
        final byte[] panelAttrs = new byte[Snapshot.PANELS * Snapshot.CELLS];

        SnapBuilder(int depth, int turn) {
            stats[Snapshot.DEPTH] = depth;
            stats[Snapshot.MAX_DEPTH] = Math.max(depth, 0);
            stats[Snapshot.LEV] = 3;
            stats[Snapshot.MAX_LEV] = 3;
            stats[Snapshot.CHP] = 40;
            stats[Snapshot.MHP] = 40;
            stats[Snapshot.FOOD] = 8000;
            stats[Snapshot.TURN] = turn;
            stats[Snapshot.CLASS] = 0;
            Arrays.fill(chars, ' ');
            Arrays.fill(attrs, (byte) 1);
            Arrays.fill(panelChars, ' ');
            Arrays.fill(panelAttrs, (byte) 1);
            putRow(4, "LEVEL      3");
            putRow(23, "             Light 2");
            putPanelRow(Snapshot.MONLIST, 0, "You can see no monsters.");
            putPanelRow(Snapshot.EQUIP, 0, "a) Wielding      a Dagger (1d4) (+0,+0)");
            putPanelRow(Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (3500 turns)");
            putPanelRow(Snapshot.INVEN, 1, "a) 2 Rations of Food                                  1.6 lb");
            putMap(0, 0, '@'); // cursor lands on '@'
        }

        SnapBuilder stat(int idx, int val) {
            stats[idx] = val;
            return this;
        }

        SnapBuilder putRow(int y, String text) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                chars[y * Snapshot.COLS + x] = x < text.length() ? text.charAt(x) : ' ';
            }
            return this;
        }

        SnapBuilder putPanelRow(int panel, int y, String text) {
            int base = panel * Snapshot.CELLS + y * Snapshot.COLS;
            for (int x = 0; x < Snapshot.COLS; x++) {
                panelChars[base + x] = x < text.length() ? text.charAt(x) : ' ';
            }
            return this;
        }

        SnapBuilder clearPanel(int panel) {
            Arrays.fill(panelChars, panel * Snapshot.CELLS, (panel + 1) * Snapshot.CELLS, ' ');
            return this;
        }

        SnapBuilder putMap(int vx, int vy, char ch) {
            int sx = 13 + vx, sy = 1 + vy;
            chars[sy * Snapshot.COLS + sx] = ch;
            if (ch == '@') {
                cx = sx;
                cy = sy;
            }
            return this;
        }

        SnapBuilder monlist(String... rows) {
            clearPanel(Snapshot.MONLIST);
            for (int i = 0; i < rows.length; i++) putPanelRow(Snapshot.MONLIST, i, rows[i]);
            return this;
        }

        Snapshot build() {
            ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (int s : stats) b.putInt(s);
            b.putShort((short) cx).putShort((short) cy);
            for (char c : chars) b.putChar(c);
            b.put(attrs);
            for (char c : panelChars) b.putChar(c);
            b.put(panelAttrs);
            b.flip();
            return Snapshot.read(b);
        }
    }

    private static Record rec(long seq, long life, SnapBuilder sb, int... keys) {
        return new Record(seq, life, sb.build(), keys, 0);
    }

    static Record monsterRec(long seq, long life, int turn, int... keys) {
        return rec(seq, life, new SnapBuilder(1, turn).monlist(
                "You can see 1 monster:", "k   1 kobold  1 N 1 E"), keys);
    }

    static Record corridorRec(long seq, long life, int turn, int... keys) {
        return rec(seq, life, new SnapBuilder(1, turn), keys);
    }

    private static long labeledCount(TacticalTraceExtractor.Clip clip) {
        return clip.entries().stream().filter(TacticalTraceExtractor.Entry::labeled).count();
    }

    @Test
    void guard3FormsClipWithWarmupAndBridgedGap() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 3; i++) input.add(corridorRec(i, 0, i * 10, '6'));
        input.add(monsterRec(3, 0, 30, '6'));
        input.add(monsterRec(4, 0, 40, '9'));
        input.add(corridorRec(5, 0, 50, '6'));
        input.add(corridorRec(6, 0, 60, '6'));
        input.add(monsterRec(7, 0, 70, '6'));
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size(), "2-frame gap must bridge into one clip");
        assertEquals(8, clips.get(0).entries().size());
        assertEquals(3, labeledCount(clips.get(0)));
        assertEquals(5, clips.get(0).entries().stream().filter(e -> !e.labeled()).count(),
                "3 warm-up + 2 bridged-gap frames are context-only");
        assertEquals(TacticalTraceExtractor.Category.EARLY, clips.get(0).category(), "clvl 3");
    }

    @Test
    void normalGapOverThreeSplitsClipsButBreederGapBridges() {
        List<Record> normal = new ArrayList<>();
        normal.add(monsterRec(0, 0, 0, '6'));
        for (int i = 1; i <= 4; i++) normal.add(corridorRec(i, 0, i * 10, '6'));
        normal.add(monsterRec(5, 0, 50, '6'));
        assertEquals(2, TacticalTraceExtractor.extractClips(normal, false, 0, 1L).size(),
                "4-frame gap exceeds GAP_NORMAL=3");

        List<Record> breeder = new ArrayList<>();
        breeder.add(rec(0, 0, new SnapBuilder(1, 0).monlist(
                "You can see 4 monsters:", "w   4 white worm masses"), '6'));
        // Rest keys (not disengagement actions) so the gap is bridged by GAP_BREEDER, not the tail.
        for (int i = 1; i <= 4; i++) breeder.add(corridorRec(i, 0, i * 10, 'R'));
        breeder.add(rec(5, 0, new SnapBuilder(1, 50).monlist(
                "You can see 4 monsters:", "w   4 white worm masses"), '6'));
        List<TacticalTraceExtractor.Clip> breederClips =
                TacticalTraceExtractor.extractClips(breeder, false, 0, 1L);
        assertEquals(1, breederClips.size(), "breeder floor bridges up to 12 frames");
        assertEquals(TacticalTraceExtractor.Category.BREEDER, breederClips.get(0).category());
        assertEquals(2, labeledCount(breederClips.get(0)));
    }

    @Test
    void helperOwnedFramesNeverBecomeLabeled() {
        List<Record> input = List.of(
                monsterRec(0, 0, 0, 'w'),           // gear management
                monsterRec(1, 0, 10, 'k'),          // Borg housekeeping
                monsterRec(2, 0, 20, 'G'),          // auto-study
                monsterRec(3, 0, 30, '6'));         // genuine Guard 3
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(1, labeledCount(clips.get(0)));
        assertEquals(3, clips.get(0).entries().stream().filter(e -> !e.labeled()).count(),
                "helper-owned frames may only warm up the LSTM, never teach");
    }

    @Test
    void guard1PromptGuard2DamageAndGuard5HungryWithFood() {
        // Guard 1: menu/prompt screen (!waitsForCommand).
        List<TacticalTraceExtractor.Clip> g1 = TacticalTraceExtractor.extractClips(List.of(
                rec(0, 0, new SnapBuilder(1, 0).putRow(23, "Press '?' for help."), 'a')), false, 0, 1L);
        assertEquals(1, g1.size());
        assertEquals(1, labeledCount(g1.get(0)));

        // Guard 2: CHP drop with no visible threat (not pure starvation drain).
        List<TacticalTraceExtractor.Clip> g2 = TacticalTraceExtractor.extractClips(List.of(
                corridorRec(0, 0, 0, '6'),
                rec(1, 0, new SnapBuilder(1, 10).stat(Snapshot.CHP, 39), '6')), false, 0, 1L);
        assertEquals(1, g2.size());
        assertEquals(1, labeledCount(g2.get(0)));

        // Guard 5: hungry (food < 2000) while carrying rations.
        List<TacticalTraceExtractor.Clip> g5 = TacticalTraceExtractor.extractClips(List.of(
                rec(0, 0, new SnapBuilder(1, 0).stat(Snapshot.FOOD, 1000), '6')), false, 0, 1L);
        assertEquals(1, g5.size());
        assertEquals(1, labeledCount(g5.get(0)));
    }

    @Test
    void guard4TownLowHpAndAdjacentAggressiveEnemy() {
        List<TacticalTraceExtractor.Clip> lowHp = TacticalTraceExtractor.extractClips(List.of(
                rec(0, 0, new SnapBuilder(0, 0).stat(Snapshot.CHP, 10), '6')), false, 0, 1L);
        assertEquals(1, lowHp.size(), "town low HP is tactical");

        List<TacticalTraceExtractor.Clip> adjacent = TacticalTraceExtractor.extractClips(List.of(
                rec(0, 0, new SnapBuilder(0, 0).monlist(
                        "You can see 1 monster:", "F   1 Fang, Farmer Maggot's Dog  0 N 1 E"), '6')),
                false, 0, 1L);
        assertEquals(1, adjacent.size(), "adjacent aggressive town enemy is tactical");

        List<TacticalTraceExtractor.Clip> calm = TacticalTraceExtractor.extractClips(List.of(
                rec(0, 0, new SnapBuilder(0, 0).monlist(
                        "You can see 1 monster:", "F   1 Fang, Farmer Maggot's Dog  3 N 2 E"), '6')),
                false, 0, 1L);
        assertEquals(0, calm.size(), "non-adjacent town enemy at full HP is navigation");
    }

    @Test
    void breederDisengagementTailKeepsDoorCloseAndStepsAway() {
        List<Record> input = List.of(
                rec(0, 0, new SnapBuilder(1, 0).monlist(
                        "You can see 4 monsters:", "w   4 white worm masses"), '6'),
                rec(1, 0, new SnapBuilder(1, 10), 'c', '6'), // close door
                rec(2, 0, new SnapBuilder(1, 20), '6'),       // step away
                rec(3, 0, new SnapBuilder(1, 30), '6'));      // still in tail window
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(4, labeledCount(clips.get(0)),
                "Guard 3 frame + 3 disengagement steps stay labeled on a breeder floor");
    }

    @Test
    void breederClipsAreUpsampledThreefoldInTrainButNeverInVal() {
        List<Record> input = List.of(
                rec(0, 0, new SnapBuilder(1, 0).monlist(
                        "You can see 4 monsters:", "w   4 white worm masses"), '6'));
        assertEquals(1, TacticalTraceExtractor.extractClips(input, false, 0, 1L).size());
        assertEquals(1, TacticalTraceExtractor.extractClips(input, false, 1, 1L).size());
        assertEquals(1, TacticalTraceExtractor.extractClips(input, false, 2, 1L).size());
        assertEquals(0, TacticalTraceExtractor.extractClips(input, false, 3, 1L).size());
        assertEquals(0, TacticalTraceExtractor.extractClips(input, true, 1, 1L).size(),
                "val split is 100% natural");
    }

    @Test
    void deathTailFilterAppliesToRawLivesBeforeClipping() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 10; i++) input.add(corridorRec(i, 0, i * 10, '6'));
        for (int i = 10; i < 70; i++) input.add(monsterRec(i, 0, i * 10, '6'));
        for (int i = 0; i < 5; i++) input.add(corridorRec(70 + i, 1, i * 10, '6'));
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(10, labeledCount(clips.get(0)),
                "DeathTailFilter(50) trims the last 50 of the raw life, leaving 10 monster frames");
    }

    @Test
    void borgLoopFilterDropsRestSpamBeforeClipping() {
        // Alternating R / R+Enter keys defeat the identical-non-move repeat cap so the
        // 40-of-64 rest window gate is what fires; a single EOF life avoids the death tail.
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 80; i++) {
            if (i % 2 == 0) input.add(monsterRec(i, 0, i * 10, 'R'));
            else input.add(monsterRec(i, 0, i * 10, 'R', angband.training.Keys.ENTER));
        }
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(39, labeledCount(clips.get(0)),
                "BorgLoopFilter drops rest-spam once rests reach 40/64");
    }

    @Test
    void longNonTacticalDungeonRunIsSampledAsFallbackAnchor() {
        long seed = 1;
        while (Math.floorMod(TacticalTraceExtractor.hash(seed, 0), 20) != 0) seed++;
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 18; i++) input.add(corridorRec(i, 0, i * 10, '6'));
        input.add(monsterRec(18, 0, 180, '6'));
        List<TacticalTraceExtractor.Clip> clips =
                TacticalTraceExtractor.extractClips(input, false, 0, seed);
        assertEquals(2, clips.size(), "fallback anchor precedes the tactical clip");
        assertEquals(TacticalTraceExtractor.Category.FALLBACK, clips.get(0).category());
        assertEquals(8, labeledCount(clips.get(0)));
        assertEquals(1, labeledCount(clips.get(1)));
        // Extra passes never re-emit fallback anchors.
        assertEquals(0, TacticalTraceExtractor.extractClips(input, false, 1, seed).size());
    }

    @Test
    void noTacticalFramesProducesNoClips() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 20; i++) input.add(corridorRec(i, 0, i * 10, '6'));
        assertTrue(TacticalTraceExtractor.extractClips(input, false, 0, 1L).isEmpty());
        assertTrue(TacticalTraceExtractor.extractClips(List.of(), false, 0, 1L).isEmpty());
    }

    @Test
    void distantAggressiveTownEnemyDoesNotMaskAdjacentOne() {
        Snapshot s = new SnapBuilder(0, 0).monlist(
                "You can see 2 monsters:",
                "F   1 Fang, Farmer Maggot's Dog  5 N 4 E",
                "t   1 filthy street urchin  0 N 1 E"
        ).build();
        assertTrue(TacticalTraceExtractor.hasAdjacentAggressiveTownEnemy(s),
                "distant aggressive town enemy on row 1 must not short-circuit before adjacent row 2");

        Snapshot espHeader = new SnapBuilder(0, 0).monlist(
                "You can see no monsters.",
                "",
                "You are aware of 1 other monster:",
                "F   1 Fang, Farmer Maggot's Dog  1 S 0 E"
        ).build();
        assertTrue(TacticalTraceExtractor.hasAdjacentAggressiveTownEnemy(espHeader),
                "ESP header is skipped cleanly so adjacent enemy beneath it is detected");

        Snapshot allDistant = new SnapBuilder(0, 0).monlist(
                "You can see 2 monsters:",
                "F   1 Fang, Farmer Maggot's Dog  5 N 4 E",
                "t   1 filthy street urchin  2 S 3 E"
        ).build();
        assertFalse(TacticalTraceExtractor.hasAdjacentAggressiveTownEnemy(allDistant));
    }

    @Test
    void disengagementActionExcludesHoldWaitKeysAndTailResetsOnReenteringLos() {
        assertTrue(TacticalTraceExtractor.isDisengagementAction(new int[] {'c', '6'}));
        assertTrue(TacticalTraceExtractor.isDisengagementAction(new int[] {'>'}));
        assertTrue(TacticalTraceExtractor.isDisengagementAction(new int[] {'<'}));
        assertTrue(TacticalTraceExtractor.isDisengagementAction(new int[] {'4'}));
        assertTrue(TacticalTraceExtractor.isDisengagementAction(new int[] {'9'}));
        assertFalse(TacticalTraceExtractor.isDisengagementAction(new int[] {'5'}), "hold/stay key excluded");
        assertFalse(TacticalTraceExtractor.isDisengagementAction(new int[] {'.'}), "run/wait '.' excluded");
        assertFalse(TacticalTraceExtractor.isDisengagementAction(new int[] {','}), "stay/pickup ',' excluded");

        // Re-entering LOS mid-tail resets disengageTailRemaining so the second disengage gets a full 3-step tail.
        SnapBuilder breeder = new SnapBuilder(1, 0).monlist(
                "You can see 4 monsters:", "w   4 white worm masses");
        List<Record> input = List.of(
                rec(0, 0, breeder, '6'),                        // Guard 3 (labeled)
                corridorRec(1, 0, 10, '6'),                     // tail step 1/3 (labeled)
                rec(2, 0, new SnapBuilder(1, 20).monlist(
                        "You can see 4 monsters:", "w   4 white worm masses"), '6'), // re-enter LOS! resets tail
                corridorRec(3, 0, 30, 'c', '4'),                // new tail 1/3 (labeled)
                corridorRec(4, 0, 40, '6'),                     // new tail 2/3 (labeled)
                corridorRec(5, 0, 50, '6'),                     // new tail 3/3 (labeled)
                corridorRec(6, 0, 60, '6'));                    // beyond 3-step tail (non-tactical)
        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(6, labeledCount(clips.get(0)),
                "Guard 3 + 1st tail step + re-entry Guard 3 + full 3-step 2nd tail = 6 labeled frames");
        assertEquals(6, clips.get(0).entries().size(), "7th frame is outside the 3-step tail");
    }

    @Test
    void peakAndPoisonBreederSightingsReproduceFloorFeaturesInNewClip() {
        // Case 1: 1 non-poison breeder early, later 6 breeders including poison breeder, then gap > 12, then kobold.
        List<Record> combined = new ArrayList<>();
        combined.add(rec(0, 0, new SnapBuilder(1, 0).monlist(
                "You can see 1 monster:", "r   1 giant white mouse  1 N 1 E"), '6'));
        combined.add(rec(1, 0, new SnapBuilder(1, 10).monlist(
                "You can see 6 monsters:", "w   6 white worm masses"), '6'));
        // 3 rest frames (clear the 3-step disengagement tail without triggering BorgLoopFilter's
        // identical-non-move cap) + 13 movement frames = 16 non-tactical gap frames (> GAP_BREEDER=12).
        for (int i = 2; i <= 4; i++) combined.add(corridorRec(i, 0, i * 10, 'R'));
        for (int i = 5; i <= 17; i++) combined.add(corridorRec(i, 0, i * 10, '6'));
        combined.add(monsterRec(18, 0, 180, '6'));

        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(combined, false, 0, 1L);
        assertEquals(2, clips.size());
        verifyClipFloorBreederFeatures(clips.get(1), 6, true);

        // Case 2: poison breeder (1) and peak non-poison breeders (6) occur on different frames.
        List<Record> split = new ArrayList<>();
        split.add(rec(0, 0, new SnapBuilder(1, 0).monlist(
                "You can see 1 monster:", "r   1 giant white rat  1 N 1 E"), '6'));
        split.add(rec(1, 0, new SnapBuilder(1, 10).monlist(
                "You can see 6 monsters:", "r   6 giant white mice"), '6'));
        for (int i = 2; i <= 4; i++) split.add(corridorRec(i, 0, i * 10, 'R'));
        for (int i = 5; i <= 17; i++) split.add(corridorRec(i, 0, i * 10, '6'));
        split.add(monsterRec(18, 0, 180, '6'));

        List<TacticalTraceExtractor.Clip> splitClips = TacticalTraceExtractor.extractClips(split, false, 0, 1L);
        assertEquals(2, splitClips.size());
        verifyClipFloorBreederFeatures(splitClips.get(1), 6, true);
    }

    private static void verifyClipFloorBreederFeatures(TacticalTraceExtractor.Clip clip,
                                                       int expectedFloorMax, boolean expectedPoison) {
        ObservationEncoder.StepState st = new ObservationEncoder.StepState();
        float lastFloorMax = -1f;
        float lastFloorPoison = -1f;
        boolean sawLabeled = false;
        for (int i = 0; i < clip.entries().size(); i++) {
            TacticalTraceExtractor.Entry e = clip.entries().get(i);
            Batch b = new Batch(1, 1);
            ObservationEncoder.encode(e.record().snapshot(), st, i == 0, b, 0);
            if (e.labeled()) {
                sawLabeled = true;
                lastFloorMax = b.stats[ObservationEncoder.BREEDER_OFFSET + 1];
                lastFloorPoison = b.stats[ObservationEncoder.BREEDER_OFFSET + 2];
            }
            st.update(e.record().snapshot());
        }
        assertTrue(sawLabeled);
        float expectedEncodedMax = (float) (Math.log1p(expectedFloorMax) / Math.log1p(12));
        assertEquals(expectedEncodedMax, lastFloorMax, 1e-5f,
                "prepended peak breeder sighting must reproduce floorMaxBreeders=" + expectedFloorMax);
        assertEquals(expectedPoison ? 1f : 0f, lastFloorPoison, 1e-5f,
                "prepended poison breeder sighting must reproduce floorPoisonBreederSeen=" + expectedPoison);
    }

    @Test
    void frozenTurnFilterDropsLongFrozenRunBeforeClipping() {
        List<Record> input = new ArrayList<>();
        // 205 consecutive frames at turn=100 (> DEFAULT_MAX_FROZEN_RUN=200) must be dropped.
        for (int i = 0; i < 205; i++) {
            input.add(monsterRec(i, 0, 100, '6'));
        }
        // Followed by 2 normal time-advancing frames.
        input.add(monsterRec(205, 0, 110, '6'));
        input.add(monsterRec(206, 0, 120, '9'));

        List<TacticalTraceExtractor.Clip> clips = TacticalTraceExtractor.extractClips(input, false, 0, 1L);
        assertEquals(1, clips.size());
        assertEquals(2, labeledCount(clips.get(0)),
                "205-step frozen run must be dropped by FrozenTurnFilter before clipping");
    }

    @Test
    void valNeverEmitsFallbackAndSurvivalPoisonRequiresStatusBar() {
        long seed = 1;
        while (Math.floorMod(TacticalTraceExtractor.hash(seed, 0), 20) != 0) seed++;
        List<Record> fallbackInput = new ArrayList<>();
        for (int i = 0; i < 18; i++) fallbackInput.add(corridorRec(i, 0, i * 10, '6'));
        fallbackInput.add(monsterRec(18, 0, 180, '6'));
        List<TacticalTraceExtractor.Clip> valClips =
                TacticalTraceExtractor.extractClips(fallbackInput, true, 0, seed);
        assertEquals(1, valClips.size(), "val must not emit fallback anchor clips");
        assertTrue(valClips.get(0).category() != TacticalTraceExtractor.Category.FALLBACK);

        // 1 lone poison breeder at clvl 10 without "Poisoned" status is GENERAL (not SURVIVAL).
        Record lonePoisonBreeder = rec(0, 0, new SnapBuilder(1, 0)
                .stat(Snapshot.LEV, 10)
                .monlist("You can see 1 monster:", "r   1 giant white rat  1 N 1 E"), '6');
        List<TacticalTraceExtractor.Clip> generalClips =
                TacticalTraceExtractor.extractClips(List.of(lonePoisonBreeder), false, 0, 1L);
        assertEquals(1, generalClips.size());
        assertEquals(TacticalTraceExtractor.Category.GENERAL, generalClips.get(0).category());

        // Actual "Poisoned" on row 23 is SURVIVAL.
        Record poisoned = rec(0, 0, new SnapBuilder(1, 0)
                .stat(Snapshot.LEV, 10)
                .putRow(23, "Poisoned     Light 2")
                .monlist("You can see 1 monster:", "k   1 kobold  1 N 1 E"), '6');
        List<TacticalTraceExtractor.Clip> survClips =
                TacticalTraceExtractor.extractClips(List.of(poisoned), false, 0, 1L);
        assertEquals(1, survClips.size());
        assertEquals(TacticalTraceExtractor.Category.SURVIVAL, survClips.get(0).category());
    }

    @Test
    void endToEndRunWritesPresplitLayoutAndMatchesStatsAndBcTrainResolution(@TempDir Path tmp) throws Exception {
        Path rawDir = tmp.resolve("raw");
        Files.createDirectories(rawDir);
        // Write 4 synthetic raw .btr files so split(10%) produces both train and val files.
        for (int f = 0; f < 4; f++) {
            Path file = rawDir.resolve(String.format("worker-%02d.btr", f));
            try (TraceWriter tw = new TraceWriter(file)) {
                int turn = 10;
                // Warmup corridor frames
                for (int i = 0; i < 3; i++) {
                    tw.write(0, new SnapBuilder(1, turn += 10).stat(Snapshot.LEV, 10).build(), new int[] {'6'}, 0);
                }
                // Helper-owned frame during monster encounter (must become context-only, never labeled)
                tw.write(0, new SnapBuilder(1, turn += 10).stat(Snapshot.LEV, 10)
                        .monlist("You can see 4 monsters:", "w   4 white worm masses").build(),
                        new int[] {'w'}, 0);
                // Genuine breeder clip (3x in train across 3 distinct shards, 1x in val)
                tw.write(0, new SnapBuilder(1, turn += 10).stat(Snapshot.LEV, 10)
                        .stat(Snapshot.AU, 1000 + f) // unique per input file
                        .monlist("You can see 4 monsters:", "w   4 white worm masses").build(),
                        new int[] {'6'}, 0);
                // Gap > GAP_BREEDER=12 using rest keys so clip 1 closes cleanly
                for (int i = 0; i < 15; i++) {
                    tw.write(0, new SnapBuilder(1, turn += 10).stat(Snapshot.LEV, 10).build(), new int[] {'R'}, 0);
                }
                // Second clip on a new floor: GENERAL (1x in both train and val)
                tw.write(0, new SnapBuilder(2, turn += 10).stat(Snapshot.LEV, 10)
                        .stat(Snapshot.AU, 2000 + f)
                        .monlist("You can see 1 monster:", "k   1 kobold  1 N 1 E").build(),
                        new int[] {'6'}, 0);
            }
        }

        Path outDir = tmp.resolve("tactical-out");
        TacticalTraceExtractor.Config cfg = new TacticalTraceExtractor.Config(
                outDir, 10, 2, 6, 1L, 0, Integer.MAX_VALUE);
        TacticalTraceExtractor.Stats stats = TacticalTraceExtractor.run(List.of(rawDir), cfg);

        Path trainDir = outDir.resolve("train");
        Path valDir = outDir.resolve("val");
        assertTrue(Files.isDirectory(trainDir), "train/ directory created");
        assertTrue(Files.isDirectory(valDir), "val/ directory created");

        List<Path> trainShards = BatchLoader.findTraces(List.of(trainDir));
        List<Path> valShards = BatchLoader.findTraces(List.of(valDir));
        assertFalse(trainShards.isEmpty(), "train shards non-empty");
        assertFalse(valShards.isEmpty(), "val shards non-empty");
        for (Path p : trainShards) {
            assertTrue(p.getFileName().toString().matches("worker-\\d{2}\\.btr\\.zst"),
                    "train shard naming: " + p);
        }
        for (Path p : valShards) {
            assertTrue(p.getFileName().toString().matches("worker-\\d{2}\\.btr\\.zst"),
                    "val shard naming: " + p);
        }

        // Read back every record from train and val shards and verify exact accounting.
        long readLabeled = 0;
        long readContext = 0;
        long readClips = 0;
        Map<Integer, List<Path>> trainBreederClipShards = new HashMap<>();
        Map<Integer, Integer> valBreederClipCounts = new HashMap<>();

        for (Path shard : trainShards) {
            Set<Integer> breederTagsInShard = new HashSet<>();
            long prevLife = -1;
            try (TraceReader tr = new TraceReader(shard)) {
                for (Record r : tr) {
                    if (r.life() != prevLife) {
                        readClips++;
                        prevLife = r.life();
                    }
                    if (r.keys().length > 0) {
                        readLabeled++;
                        assertFalse(TacticalTraceExtractor.isHelperOwned(r.snapshot(), r.keys()),
                                "zero helper-owned labeled records in train");
                        int au = r.snapshot().stat(Snapshot.AU);
                        if (au >= 1000 && au < 2000) {
                            assertTrue(breederTagsInShard.add(au),
                                    "same breeder clip must never be duplicated inside shard " + shard);
                            trainBreederClipShards.computeIfAbsent(au, k -> new ArrayList<>()).add(shard);
                        }
                    } else {
                        readContext++;
                    }
                }
            }
        }
        for (Path shard : valShards) {
            long prevLife = -1;
            try (TraceReader tr = new TraceReader(shard)) {
                for (Record r : tr) {
                    if (r.life() != prevLife) {
                        readClips++;
                        prevLife = r.life();
                    }
                    if (r.keys().length > 0) {
                        readLabeled++;
                        assertFalse(TacticalTraceExtractor.isHelperOwned(r.snapshot(), r.keys()),
                                "zero helper-owned labeled records in val");
                        int au = r.snapshot().stat(Snapshot.AU);
                        if (au >= 1000 && au < 2000) {
                            valBreederClipCounts.merge(au, 1, Integer::sum);
                        }
                    } else {
                        readContext++;
                    }
                }
            }
        }

        // Verify Stats match exact read-back counts 1-to-1.
        assertEquals(4L, stats.filesRead.get());
        assertEquals(readClips, stats.clipsWritten.get(), "clipsWritten matches read-back clip count");
        assertEquals(stats.clipsUnique.get() + stats.clipsUpsampledExtra.get(), stats.clipsWritten.get());
        assertEquals(readLabeled, stats.labeledOut.get(), "labeledOut matches read-back labeled records");
        assertEquals(readContext, stats.contextOut.get(), "contextOut matches read-back context records");

        // Verify train upsamples every breeder clip 3x across 3 distinct shards, while val is 1x.
        assertFalse(trainBreederClipShards.isEmpty());
        for (Map.Entry<Integer, List<Path>> e : trainBreederClipShards.entrySet()) {
            assertEquals(3, e.getValue().size(), "breeder clip must appear 3x in train: " + e.getKey());
            assertEquals(3, new HashSet<>(e.getValue()).size(),
                    "all 3 copies of breeder clip must land in distinct shards: " + e.getKey());
        }
        assertFalse(valBreederClipCounts.isEmpty());
        for (Map.Entry<Integer, Integer> e : valBreederClipCounts.entrySet()) {
            assertEquals(1, e.getValue(), "val breeder clip must be 1x unweighted: " + e.getKey());
        }

        // Verify BcTrain file-resolution helper keeps train/val disjoint with non-empty val.
        BcTrain.SplitFiles splits = BcTrain.resolveFiles(
                List.of(trainDir), List.of(valDir), 5,
                List.of(rawDir), 5, List.of(), 10);
        assertEquals(trainShards, splits.trainFiles());
        assertEquals(valShards, splits.valFiles());
        Set<Path> trainSet = new HashSet<>(splits.trainFiles());
        for (Path v : splits.valFiles()) {
            assertFalse(trainSet.contains(v), "train and val must be disjoint");
        }
    }
}
