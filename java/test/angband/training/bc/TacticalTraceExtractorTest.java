package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader.Record;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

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
}
