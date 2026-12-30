package angband.training.skill;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.nav.FloorMemory;
import angband.training.nav.NavSkill;
import angband.training.skill.SkillExampleExtractor.ExtractionStats;
import angband.training.skill.SkillExampleExtractor.SkillExample;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.zip.GZIPOutputStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SkillExampleExtractorTest {

    private static final int PANEL_10_10 = TraceReader.packPanelOffset(10, 10);
    private static final int PANEL_0_0 = TraceReader.packPanelOffset(0, 0);

    private static Snapshot makeSnap(int depth, int turn, int chp, int mhp, int au,
            String[] invenRows, String... mapLines) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = depth;
        stats[Snapshot.MAX_DEPTH] = Math.max(depth, 1);
        stats[Snapshot.LEV] = 5;
        stats[Snapshot.MAX_LEV] = 5;
        stats[Snapshot.CHP] = chp;
        stats[Snapshot.MHP] = mhp;
        stats[Snapshot.AU] = au;
        stats[Snapshot.TURN] = turn;
        stats[Snapshot.FOOD] = 8000;
        stats[Snapshot.RACE] = 0;
        stats[Snapshot.CLASS] = 0;

        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);

        putRow(chars, 1, "Human       ");
        putRow(chars, 3, "Warrior     ");
        putRow(chars, 4, "LEVEL      5");
        putPanelRow(pchars, Snapshot.MONLIST, 0, "You can see no monsters.");
        putPanelRow(pchars, Snapshot.EQUIP, 0, "a) Wielding      a Dagger (1d4) (+0,+0)");
        putPanelRow(pchars, Snapshot.EQUIP, 5, "f) Light source  a Wooden Torch (4000 turns)");
        if (invenRows != null) {
            for (int i = 0; i < invenRows.length; i++) {
                putPanelRow(pchars, Snapshot.INVEN, i + 1, invenRows[i]);
            }
        } else {
            putPanelRow(pchars, Snapshot.INVEN, 1, "a) 3 Rations of Food                                  2.4 lb");
        }

        int cx = 0, cy = 0;
        for (int vy = 0; vy < mapLines.length; vy++) {
            String line = mapLines[vy];
            for (int vx = 0; vx < line.length(); vx++) {
                char c = line.charAt(vx);
                int sx = FloorMemory.COL_MAP + vx;
                int sy = FloorMemory.ROW_MAP + vy;
                chars[sy * Snapshot.COLS + sx] = c;
                if (c == '@') {
                    cx = sx;
                    cy = sy;
                }
            }
        }

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) cx);
        b.putShort((short) cy);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static Snapshot makeStoreSnap(int turn, String storeTitle, int au) {
        Snapshot base = makeSnap(0, turn, 40, 40, au, null, "###", "#@#", "###");
        // Overwrite rows to look like General Store screen
        int[] stats = base.stats();
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        Arrays.fill(chars, ' ');
        Arrays.fill(attrs, (byte) 1);
        Arrays.fill(pchars, ' ');
        Arrays.fill(pattrs, (byte) 1);
        putRow(chars, 1, "  Bilbo the Halfling                      " + storeTitle);
        putRow(chars, 3, "  Store Inventory");
        putRow(chars, 4, "  Item Description                                  Weight       Price");
        putRow(chars, 6, "a) 40 Rations of Food                               0.8 lb           3");
        putRow(chars, 21, "Gold Remaining:     " + au);

        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int s : stats) b.putInt(s);
        b.putShort((short) 0);
        b.putShort((short) 0);
        for (char c : chars) b.putChar(c);
        b.put(attrs);
        for (char c : pchars) b.putChar(c);
        b.put(pattrs);
        b.flip();
        return Snapshot.read(b);
    }

    private static void putRow(char[] chars, int y, String s) {
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            chars[y * Snapshot.COLS + x] = s.charAt(x);
        }
    }

    private static void putPanelRow(char[] pchars, int panel, int y, String s) {
        int base = panel * Snapshot.CELLS + y * Snapshot.COLS;
        for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
            pchars[base + x] = s.charAt(x);
        }
    }

    private static TraceReader.Record rec(long seq, Snapshot s, int packedPanel, int... keys) {
        return new TraceReader.Record(seq, 1L, s, keys, 0, packedPanel);
    }

    @Test
    void causalLegalitySwitchesFromExploreToGotoDownStairsWhenStairsEnterView() {
        List<TraceReader.Record> trace = new ArrayList<>();
        // Steps 0..1: '<' is known behind '@', unexplored space to the east, '>' NOT yet visible!
        // Legal skills at step 0: EXPLORE, GOTO_UP_STAIRS, STAGE_AT_UP_STAIRS (GOTO_DOWN_STAIRS is FALSE!)
        trace.add(rec(0, makeSnap(1, 10, 40, 40, 100, null,
                "###########",
                "#<@..      ",
                "###########"), PANEL_10_10, '6'));
        trace.add(rec(1, makeSnap(1, 20, 40, 40, 100, null,
                "###########",
                "#<.@..     ",
                "###########"), PANEL_10_10, '6'));
        // Step 2: '>' enters view! Now GOTO_DOWN_STAIRS becomes legal -> label MUST switch to GOTO_DOWN_STAIRS!
        trace.add(rec(2, makeSnap(1, 30, 40, 40, 100, null,
                "###########",
                "#<..@..>.  ",
                "###########"), PANEL_10_10, '6'));
        trace.add(rec(3, makeSnap(1, 40, 40, 40, 100, null,
                "###########",
                "#<...@.>.  ",
                "###########"), PANEL_10_10, '6'));
        trace.add(rec(4, makeSnap(1, 50, 40, 40, 100, null,
                "###########",
                "#<....@>.  ",
                "###########"), PANEL_10_10, '6'));
        // Step 5: Standing on '>', presses '>' to descend
        trace.add(rec(5, makeSnap(1, 60, 40, 40, 100, null,
                "###########",
                "#<.....@.  ",
                "###########"), PANEL_10_10, '>'));
        // Step 6: Depth 2 reached
        trace.add(rec(6, makeSnap(2, 70, 40, 40, 100, null,
                "#####",
                "#@.. ",
                "#####"), PANEL_10_10, '6'));

        ExtractionStats stats = new ExtractionStats();
        List<SkillExample> exs = SkillExampleExtractor.extractFromRecords(trace, 0, 200, 8, stats);

        assertFalse(exs.isEmpty(), "Should extract hindsight examples");
        for (SkillExample ex : exs) {
            assertTrue(ex.isLabelLegal(), "Every emitted example MUST satisfy causal legality");
            assertEquals(0, (ex.legalMaskBits() >>> NavSkill.TACTICAL.ordinal()) & 1,
                    "TACTICAL must be masked out during safe navigation extraction");
        }
        // First example (when '>' was still unseen) MUST be EXPLORE
        assertEquals(NavSkill.EXPLORE.ordinal(), exs.get(0).label(),
                "Before '>' enters FloorMemory, walking east must be labeled EXPLORE");
        // Subsequent decision boundary once '>' entered view MUST include GOTO_DOWN_STAIRS
        boolean sawDown = exs.stream().anyMatch(e -> e.label() == NavSkill.GOTO_DOWN_STAIRS.ordinal());
        assertTrue(sawDown, "After '>' enters view and Borg descends, must emit GOTO_DOWN_STAIRS");
    }

    @Test
    void oscillationLoopAchievingNothingIsDropped() {
        List<TraceReader.Record> trace = new ArrayList<>();
        // Fully explored room with '<' and '>' so 2+ skills are legal, but Borg ping-pongs 6,4,6,4,6,4 and stops.
        String[] posA = {
                "########",
                "#<@..>.#",
                "########"
        };
        String[] posB = {
                "########",
                "#<.@.>.#",
                "########"
        };
        for (int t = 0; t < 6; t++) {
            boolean even = (t % 2 == 0);
            trace.add(rec(t, makeSnap(1, 10 + t * 10, 40, 40, 100, null, even ? posA : posB),
                    PANEL_10_10, even ? '6' : '4'));
        }
        // Terminate with a non-nav command (e.g. wait '5')
        trace.add(rec(6, makeSnap(1, 70, 40, 40, 100, null, posA), PANEL_10_10, '5'));

        ExtractionStats stats = new ExtractionStats();
        List<SkillExample> exs = SkillExampleExtractor.extractFromRecords(trace, 0, 200, 8, stats);

        assertEquals(1, stats.oscillationChainsDropped, "Pure back-and-forth oscillation chain must be dropped");
        assertTrue(exs.isEmpty(), "Oscillation chain must emit zero examples");
    }

    @Test
    void townShopSafeRestAndBinaryRoundTrip(@TempDir Path tmp) throws Exception {
        List<TraceReader.Record> trace = new ArrayList<>();
        // Town: walk 2 tiles to General Store '1' and enter it
        trace.add(rec(0, makeSnap(0, 10, 40, 40, 100, null,
                "##########",
                "#1..@..>.#",
                "##########"), PANEL_0_0, '4'));
        trace.add(rec(1, makeSnap(0, 20, 40, 40, 100, null,
                "##########",
                "#1.@...>.#",
                "##########"), PANEL_0_0, '4'));
        trace.add(rec(2, makeSnap(0, 30, 40, 40, 100, null,
                "##########",
                "#1@....>.#",
                "##########"), PANEL_0_0, '4'));
        trace.add(rec(3, makeStoreSnap(40, "General Store", 100), PANEL_0_0, Keys.ESCAPE));
        // Dungeon L1 already wounded from earlier fight (chp 28 -> 28, no fresh HP drop) -> SAFE_REST
        trace.add(rec(4, makeSnap(1, 50, 28, 40, 100, null,
                "##########",
                "#<..@.... ",
                "##########"), PANEL_10_10, '5'));
        trace.add(rec(5, makeSnap(1, 60, 28, 40, 100, null,
                "##########",
                "#<..@.... ",
                "##########"), PANEL_10_10, 'R', Keys.ENTER));

        ExtractionStats stats = new ExtractionStats();
        List<SkillExample> exs = SkillExampleExtractor.extractFromRecords(trace, 0, 200, 8, stats);

        assertTrue(exs.stream().anyMatch(e -> e.label() == NavSkill.TOWN_SHOP_0.ordinal()),
                "Walking into General Store must emit TOWN_SHOP_0");
        assertTrue(exs.stream().anyMatch(e -> e.label() == NavSkill.SAFE_REST.ordinal()),
                "Pressing R& when wounded on safe tile must emit SAFE_REST");
        SkillExample restEx = exs.stream()
                .filter(e -> e.label() == NavSkill.SAFE_REST.ordinal())
                .findFirst().orElseThrow();
        assertEquals(SkillFeatureEncoder.FEAT_DIM, restEx.feats().length);
        // 28/40 HP -> hpDeficit = 0.30, hpDeficitSq = 0.09, woundedAndStocked = 1.0
        assertEquals(0.30f, restEx.feats()[SkillFeatureEncoder.OFF_PHASE31], 1e-3f);
        assertEquals(0.09f, restEx.feats()[SkillFeatureEncoder.OFF_PHASE31 + 1], 1e-3f);
        assertEquals(1.0f, restEx.feats()[SkillFeatureEncoder.OFF_PHASE31 + 3], 1e-3f);
        for (float v : restEx.feats()) {
            assertTrue(Float.isFinite(v), "Every encoded Phase 3.1 feature must be finite");
        }

        // Verify .skil.gz write -> read binary round-trip
        Path file = tmp.resolve("test.skil.gz");
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(
                new GZIPOutputStream(Files.newOutputStream(file))))) {
            SkillExampleExtractor.writeHeader(dos);
            for (SkillExample ex : exs) {
                SkillExampleExtractor.writeExample(dos, ex);
            }
        }
        try (SkillExampleExtractor.ExampleReader r = SkillExampleExtractor.openReader(file)) {
            assertEquals(SkillFeatureEncoder.FEAT_DIM, r.featDim());
            assertEquals(NavSkill.NUM_SKILLS, r.numSkills());
            for (SkillExample expected : exs) {
                SkillExample got = r.next();
                assertNotNull(got);
                assertEquals(expected.raceId(), got.raceId());
                assertEquals(expected.classId(), got.classId());
                assertEquals(expected.legalMaskBits(), got.legalMaskBits());
                assertEquals(expected.label(), got.label());
                assertEquals(expected.feats().length, got.feats().length);
                for (int i = 0; i < expected.feats().length; i++) {
                    assertEquals(expected.feats()[i], got.feats()[i], 0f);
                }
            }
            assertNull(r.next());
        }
    }
}
