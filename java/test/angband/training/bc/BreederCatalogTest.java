package angband.training.bc;

import angband.training.Snapshot;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BreederCatalogTest {

    private static final Path ANGBAND_DIR = Path.of("../angband");

    private static Snapshot snapWithMonlist(String... monlistRows) {
        int[] stats = new int[Snapshot.NSTATS];
        stats[Snapshot.DEPTH] = 1;
        stats[Snapshot.MHP] = 30;
        stats[Snapshot.CHP] = 30;
        char[] chars = new char[Snapshot.CELLS];
        byte[] attrs = new byte[Snapshot.CELLS];
        char[] pchars = new char[Snapshot.PANELS * Snapshot.CELLS];
        byte[] pattrs = new byte[Snapshot.PANELS * Snapshot.CELLS];
        java.util.Arrays.fill(chars, ' ');
        java.util.Arrays.fill(attrs, (byte) 1);
        java.util.Arrays.fill(pchars, ' ');
        java.util.Arrays.fill(pattrs, (byte) 1);
        for (int i = 0; i < monlistRows.length; i++) {
            int base = Snapshot.MONLIST * Snapshot.CELLS + i * Snapshot.COLS;
            String s = monlistRows[i];
            for (int x = 0; x < Snapshot.COLS && x < s.length(); x++) {
                pchars[base + x] = s.charAt(x);
            }
        }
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

    @Test
    void losCountsPluralsSleepAndNonBreeders() {
        BreederCatalog.BreederStats st = BreederCatalog.parse(snapWithMonlist(
                "You can see 5 monsters:",
                "w   1 white worm mass                                    1 N 2 W",
                "w   4 white worm masses",
                "k   1 kobold (asleep)  0 S 1 E",
                "w   2 giant white rats (1 asleep)"));
        assertEquals(7, st.losTotal(), "1 + 4 + 2 breeders in LOS");
        assertEquals(6, st.losAwake(), "all awake except the 1 asleep rat");
        assertEquals(7, st.allDetectedTotal());
        assertTrue(st.losPoisonBreeder());
        assertTrue(st.anyPoisonBreeder());
        assertEquals(1, st.losNonBreeders(), "single asleep kobold");
    }

    @Test
    void espSectionCountsTowardAllDetectedButNotLos() {
        BreederCatalog.BreederStats st = BreederCatalog.parse(snapWithMonlist(
                "You can see 1 monster:",
                "k   1 kobold  1 N 1 E",
                "",
                "You are aware of 2 other monsters:",
                "w   2 giant white rats"));
        assertEquals(0, st.losTotal());
        assertEquals(0, st.losAwake());
        assertEquals(2, st.allDetectedTotal());
        assertFalse(st.losPoisonBreeder(), "ESP-only poison breeders must not set losPoisonBreeder");
        assertTrue(st.anyPoisonBreeder());
        assertEquals(1, st.losNonBreeders());
    }

    @Test
    void insectBaseBreedersAndPoisonSubset() {
        BreederCatalog.BreederStats st = BreederCatalog.parse(snapWithMonlist(
                "You can see 4 monsters:",
                "I   3 giant white lice",
                "I   1 neekerbreeker (asleep)  1 S 0 E"));
        assertEquals(4, st.losTotal());
        assertEquals(3, st.losAwake(), "neekerbreeker is asleep");
        assertTrue(st.losPoisonBreeder(), "neekerbreeker deals POISON");
        assertTrue(st.anyPoisonBreeder());

        BreederCatalog.BreederStats acidOnly = BreederCatalog.parse(snapWithMonlist(
                "You can see 5 monsters:",
                "w   3 green worm masses",
                "y   2 yellow worm masses"));
        assertEquals(5, acidOnly.losTotal());
        assertFalse(acidOnly.losPoisonBreeder(), "ACID / LOSE_DEX worm masses are not poison breeders");
        assertFalse(acidOnly.anyPoisonBreeder());
    }

    @Test
    void uniquesOverflowHallucinationAndEmptyPanelsAreIgnored() {
        BreederCatalog.BreederStats st = BreederCatalog.parse(snapWithMonlist(
                "You can see 2 monsters:",
                "F   [U] Fang, Farmer Maggot's Dog  0 N 0 E",
                "      ...and 3 others."));
        assertEquals(0, st.losTotal());
        assertEquals(0, st.losNonBreeders(), "[U] uniques carry no count and must be skipped");

        assertEquals(BreederCatalog.BreederStats.empty(),
                BreederCatalog.parse(snapWithMonlist("You can see no monsters.")));
        assertEquals(BreederCatalog.BreederStats.empty(),
                BreederCatalog.parse(snapWithMonlist(
                        "Your hallucinations are too wild to see things clearly.")));
        assertEquals(BreederCatalog.BreederStats.empty(), BreederCatalog.parse(null));
    }

    @Test
    void parseReturnsEmptySingletonOnEmptyNoMonsterAndHallucinationPanels() {
        assertSame(BreederCatalog.BreederStats.EMPTY, BreederCatalog.BreederStats.empty());
        assertSame(BreederCatalog.BreederStats.EMPTY, BreederCatalog.EMPTY);
        // All-blank panel (no rows supplied).
        assertSame(BreederCatalog.BreederStats.EMPTY, BreederCatalog.parse(snapWithMonlist()));
        assertSame(BreederCatalog.BreederStats.EMPTY, BreederCatalog.parse(snapWithMonlist("", "  ", "")));
        // Fast-exit path: row 0 "no monsters", rows 1 and 2 blank.
        assertSame(BreederCatalog.BreederStats.EMPTY,
                BreederCatalog.parse(snapWithMonlist("You can see no monsters.")));
        assertSame(BreederCatalog.BreederStats.EMPTY,
                BreederCatalog.parse(snapWithMonlist("You can see no monsters.", "", "")));
        assertSame(BreederCatalog.BreederStats.EMPTY, BreederCatalog.parse(null));
        // Hallucination path: only that line is printed.
        assertSame(BreederCatalog.BreederStats.EMPTY,
                BreederCatalog.parse(snapWithMonlist(
                        "Your hallucinations are too wild to see things clearly.")));
        // Non-monster header-only panels also collapse to the singleton
        // via the all-zero final check.
        assertSame(BreederCatalog.BreederStats.EMPTY,
                BreederCatalog.parse(snapWithMonlist("You can see 1 monster:",
                        "F   [U] Fang, Farmer Maggot's Dog  0 N 0 E")));
    }

    @Test
    void espOnlyPanelAfterNoMonstersHeaderIsNotFastExited() {
        BreederCatalog.BreederStats st = BreederCatalog.parse(snapWithMonlist(
                "You can see no monsters.",
                "",
                "You are aware of 2 monsters:",
                "w   2 giant white rats"));
        assertEquals(0, st.losTotal());
        assertEquals(0, st.losAwake());
        assertEquals(2, st.allDetectedTotal());
        assertFalse(st.losPoisonBreeder());
        assertTrue(st.anyPoisonBreeder());
        assertEquals(0, st.losNonBreeders());
    }

    private static String padTo80(String s) {
        return s.length() >= Snapshot.COLS ? s : s + " ".repeat(Snapshot.COLS - s.length());
    }

    private static String rightAlignedLocation(String base) {
        // "1 N 2 W" occupies the last 7 columns (indices 73..79).
        return base + " ".repeat(73 - base.length()) + "1 N 2 W";
    }

    private static String entry(int count, String name, String suffix) {
        return String.format("%c %3d %s%s", 'w', count, name, suffix);
    }

    @Test
    void parseMatchesParseRowsForAll23SingularsAndPlurals() {
        Set<String> displayNames = BreederCatalog.breederDisplayNames();
        assertEquals(46, displayNames.size(), "23 singulars + 23 plurals");
        for (String name : displayNames) {
            boolean poison = BreederCatalog.isPoisonBreederName(name);
            // count == 1, "(asleep)", right-aligned location ending at col 79.
            String row1 = rightAlignedLocation(entry(1, name, " (asleep)"));
            assertEquals(80, row1.length(), name);
            List<String> rows1 = List.of("You can see 1 monster:", row1);
            BreederCatalog.BreederStats viaParse = BreederCatalog.parse(snapWithMonlist(rows1.toArray(new String[0])));
            BreederCatalog.BreederStats viaRows = BreederCatalog.parseRows(rows1);
            assertEquals(viaRows, viaParse, "count=1 asleep+location parity: " + name);
            assertEquals(1, viaParse.losTotal(), name);
            assertEquals(0, viaParse.losAwake(), name);
            assertEquals(1, viaParse.allDetectedTotal(), name);
            assertEquals(poison, viaParse.losPoisonBreeder(), name);
            assertEquals(poison, viaParse.anyPoisonBreeder(), name);
            assertEquals(0, viaParse.losNonBreeders(), name);
            // count == 5, "(2 asleep)", right-padded to 80 cols.
            String row5 = padTo80(entry(5, name, " (2 asleep)"));
            assertEquals(80, row5.length(), name);
            List<String> rows5 = List.of("You can see 5 monsters:", row5);
            BreederCatalog.BreederStats viaParse5 = BreederCatalog.parse(snapWithMonlist(rows5.toArray(new String[0])));
            BreederCatalog.BreederStats viaRows5 = BreederCatalog.parseRows(rows5);
            assertEquals(viaRows5, viaParse5, "count=5 many-asleep parity: " + name);
            assertEquals(5, viaParse5.losTotal(), name);
            assertEquals(3, viaParse5.losAwake(), name);
            assertEquals(5, viaParse5.allDetectedTotal(), name);
            assertEquals(poison, viaParse5.losPoisonBreeder(), name);
            assertEquals(poison, viaParse5.anyPoisonBreeder(), name);
            assertEquals(0, viaParse5.losNonBreeders(), name);
        }
    }

    @Test
    void parseMatchesParseRowsForMixedCaseUniquesOverflowAndDirectionLikeNames() {
        List<String> mixedCase = List.of(
                "You can see 4 monsters:",
                "W   1 GIANT WHITE RAT (asleep)  1 N 2 W",
                "w   2 Giant White Rats",
                "y   1 SILVER MICE (asleep)  0 S 1 E",
                "I   1 gIaNt WhItE LiCe");
        assertEquals(BreederCatalog.parseRows(mixedCase),
                BreederCatalog.parse(snapWithMonlist(mixedCase.toArray(new String[0]))));
        BreederCatalog.BreederStats mc = BreederCatalog.parse(snapWithMonlist(mixedCase.toArray(new String[0])));
        assertEquals(5, mc.losTotal());
        assertEquals(3, mc.losAwake());
        assertEquals(5, mc.allDetectedTotal());
        assertTrue(mc.losPoisonBreeder());
        assertEquals(0, mc.losNonBreeders());

        // Non-breeder names ending in digits / N / S / E / W-like tokens
        // must survive location stripping untouched; a genuine location
        // after such a name must still be stripped.
        List<String> rows = List.of(
                "You can see 10 monsters:",
                "F   [U] Fang, Farmer Maggot's Dog  0 N 0 E",
                "w   1 giant white rat (asleep)  1 N 2 W",
                "o   2 orc 2",
                "e   3 elf N",
                "t   1 troll S",
                "g   2 giant E",
                "d   1 dragon W",
                "s   4 skeleton 2",
                "m   1 monster 2 W",
                "o   1 orc 2  1 N 2 W",
                "",
                "You are aware of 2 other monsters:",
                "w   2 giant white rats",
                "o   1 orc 2",
                "      ...and 3 others.");
        BreederCatalog.BreederStats viaRows = BreederCatalog.parseRows(rows);
        BreederCatalog.BreederStats viaParse = BreederCatalog.parse(snapWithMonlist(rows.toArray(new String[0])));
        assertEquals(viaRows, viaParse, "parse / parseRows parity on direction-like names");
        assertEquals(viaRows, BreederCatalog.parseRows(rows.toArray(new String[0])),
                "parseRows(String[]) overload parity");
        assertEquals(1, viaParse.losTotal());
        assertEquals(0, viaParse.losAwake());
        assertEquals(3, viaParse.allDetectedTotal(), "1 LOS rat + 2 ESP rats");
        assertTrue(viaParse.losPoisonBreeder());
        assertTrue(viaParse.anyPoisonBreeder());
        // 2 + 3 + 1 + 2 + 1 + 4 + 1 + 1 (the "orc 2" with a real location)
        assertEquals(15, viaParse.losNonBreeders());
    }

    @Test
    void parseRowsHandlesCountOneWithoutLocationAndManyAsleep() {
        BreederCatalog.BreederStats st = BreederCatalog.parseRows(List.of(
                "You can see 9 monsters:",
                "w   1 white worm mass",
                "w   5 white worm masses (3 asleep)"));
        assertEquals(6, st.losTotal());
        assertEquals(3, st.losAwake(), "1 awake + (5 - 3 asleep)");
    }

    private record GamedataEntry(String name, String plural, String base,
                                 Set<String> flags, List<String> blows) {}

    private static List<GamedataEntry> parseGamedata(Path file) throws IOException {
        List<GamedataEntry> out = new ArrayList<>();
        String name = null, plural = null, base = null;
        Set<String> flags = new HashSet<>();
        List<String> blows = new ArrayList<>();
        for (String line : Files.readAllLines(file)) {
            if (line.isBlank()) {
                if (name != null) {
                    out.add(new GamedataEntry(name, plural, base, Set.copyOf(flags), List.copyOf(blows)));
                }
                name = null; plural = null; base = null;
                flags = new HashSet<>(); blows = new ArrayList<>();
            } else if (line.startsWith("name:")) {
                name = line.substring(5).trim();
            } else if (line.startsWith("plural:")) {
                plural = line.substring(7).trim();
            } else if (line.startsWith("base:")) {
                base = line.substring(5).trim();
            } else if (line.startsWith("flags:")) {
                for (String f : line.substring(6).split("\\|")) flags.add(f.trim());
            } else if (line.startsWith("blow:")) {
                blows.add(line.substring(5).trim());
            }
        }
        if (name != null) out.add(new GamedataEntry(name, plural, base, Set.copyOf(flags), List.copyOf(blows)));
        return out;
    }

    private static String pluralAux(String name) {
        return name.endsWith("s") ? name + "es" : name + "s";
    }

    @Test
    void catalogCoversExactlyAll23MultiplySpeciesAndPoisonSubset() throws IOException {
        Path monsterTxt = ANGBAND_DIR.resolve("lib/gamedata/monster.txt");
        Path baseTxt = ANGBAND_DIR.resolve("lib/gamedata/monster_base.txt");
        Assumptions.assumeTrue(Files.isRegularFile(monsterTxt) && Files.isRegularFile(baseTxt),
                "Angband gamedata not present at " + ANGBAND_DIR.toAbsolutePath());

        Set<String> multiplyBases = new HashSet<>();
        for (GamedataEntry e : parseGamedata(baseTxt)) {
            if (e.flags().contains("MULTIPLY")) multiplyBases.add(e.name());
        }
        assertEquals(Set.of("insect"), multiplyBases, "only the insect base should carry MULTIPLY");

        Map<String, GamedataEntry> breeders = new LinkedHashMap<>();
        for (GamedataEntry e : parseGamedata(monsterTxt)) {
            if (e.flags().contains("MULTIPLY") || multiplyBases.contains(e.base())) {
                breeders.put(e.name(), e);
            }
        }
        assertEquals(23, breeders.size(), "expected 23 MULTIPLY species (16 explicit + 7 base:insect)");
        assertEquals(breeders.keySet(), BreederCatalog.breederSingulars(),
                "BreederCatalog must cover exactly the gamedata MULTIPLY species");

        Set<String> expectedPoison = new HashSet<>();
        for (GamedataEntry e : breeders.values()) {
            boolean poison = e.blows().stream().anyMatch(bl -> {
                String[] parts = bl.split(":");
                return parts.length >= 2 && parts[1].equals("POISON");
            });
            if (poison) expectedPoison.add(e.name());
        }
        assertEquals(6, expectedPoison.size());
        assertEquals(expectedPoison, BreederCatalog.poisonBreederSingulars(),
                "poison subset must match blow: effects in monster.txt");

        for (GamedataEntry e : breeders.values()) {
            assertTrue(BreederCatalog.isBreederName(e.name()), "singular: " + e.name());
            String plural = e.plural() != null ? e.plural() : pluralAux(e.name());
            assertTrue(BreederCatalog.isBreederName(plural), "plural: " + plural);
        }
    }
}
