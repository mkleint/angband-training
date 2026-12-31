package angband.training.bc;

import angband.training.Snapshot;

import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Legal-player perception of Angband 4.2.6 {@code MULTIPLY} ("breeder") monsters,
 * parsed only from the {@code MONLIST} panel ({@code Snapshot.MONLIST}) — the same
 * information a human player sees in the monster list. No oracle state is used.
 *
 * <p>Covers all 23 breeder species: 16 explicit {@code MULTIPLY} flags in
 * {@code lib/gamedata/monster.txt} plus the 7 species inheriting {@code base:insect}
 * ({@code lib/gamedata/monster_base.txt}, which carries {@code MULTIPLY}).
 * The poison subset (6) is exactly the breeders whose {@code blow:} effects include
 * {@code POISON}; acid/fire/dex breeders are counted as breeders but never as poison.
 *
 * <p>MONLIST format (see {@code src/ui-mon-list.c} / {@code mon-desc.c:get_mon_name}):
 * entries render as {@code "<glyph> %3d <name>[ (<n> asleep)] [<dy> N/S <dx> E/W]"},
 * with a location suffix only when {@code count == 1}, a {@code "(asleep)"} tag when
 * exactly one monster is asleep, and {@code "(<n> asleep)"} for partial sleep when
 * {@code count > 1}. Sections are headed {@code "You can see ..."} ({@code SECTION_LOS})
 * and {@code "You are aware of ..."} ({@code SECTION_ESP}).
 */
public final class BreederCatalog {

    /** Parsed breeder counts for one snapshot's MONLIST panel. */
    public record BreederStats(
            int losTotal,
            int losAwake,
            int allDetectedTotal,
            boolean losPoisonBreeder,
            boolean anyPoisonBreeder,
            int losNonBreeders) {
        /** Shared empty singleton returned by {@link BreederCatalog#parse(Snapshot)} on empty panels. */
        public static final BreederStats EMPTY = new BreederStats(0, 0, 0, false, false, 0);

        public static BreederStats empty() {
            return EMPTY;
        }
    }

    /** Alias for {@link BreederStats#EMPTY}. */
    public static final BreederStats EMPTY = BreederStats.EMPTY;

    /** Singular gamedata names of all 23 MULTIPLY breeders. */
    private static final String[] BREEDER_SINGULARS = {
            // 16 explicit MULTIPLY in monster.txt
            "giant white mouse", "white worm mass", "green worm mass", "yellow worm mass",
            "clear worm mass", "giant white rat", "blue worm mass", "silver mouse",
            "red worm mass", "giant grey rat", "clear mushroom patch", "nether worm mass",
            "blue icky thing", "black ooze", "abyss worm mass", "disenchanter worm mass",
            // 7 inheriting base:insect (MULTIPLY in monster_base.txt)
            "giant white louse", "giant black louse", "giant fruit fly", "giant flea",
            "hummerhorn", "neekerbreeker", "giant firefly"
    };

    /** Non-default {@code plural:} forms from monster.txt for the breeder species. */
    private static final Map<String, String> PLURALS = new LinkedHashMap<>();
    static {
        PLURALS.put("giant white mouse", "giant white mice");
        PLURALS.put("silver mouse", "silver mice");
        PLURALS.put("clear mushroom patch", "clear mushroom patches");
        PLURALS.put("giant white louse", "giant white lice");
        PLURALS.put("giant black louse", "giant black lice");
        PLURALS.put("giant fruit fly", "giant fruit flies");
        PLURALS.put("giant firefly", "giant fireflies");
    }

    /** Breeder singular names whose blow effects include {@code POISON}. */
    private static final Set<String> POISON_BREEDERS = Set.of(
            "white worm mass", "clear worm mass", "giant white rat",
            "giant grey rat", "blue icky thing", "neekerbreeker");

    /** Display-name (lower-cased) -> singular gamedata name, for singular and plural forms. */
    private static final Map<String, String> NAME_TO_SINGULAR = new LinkedHashMap<>();

    static {
        for (String singular : BREEDER_SINGULARS) {
            NAME_TO_SINGULAR.put(singular, singular);
            String plural = PLURALS.get(singular);
            if (plural == null) {
                // mon-desc.c plural_aux: append "es" after a trailing 's', else "s".
                plural = singular.endsWith("s") ? singular + "es" : singular + "s";
            }
            NAME_TO_SINGULAR.put(plural, singular);
        }
    }

    /**
     * Zero-allocation display-name lookup built from {@link #NAME_TO_SINGULAR}:
     * lower-cased display names as char arrays, parallel to whether the
     * corresponding singular is a poison breeder. Matching a
     * {@code [nameStart, nameEnd)} slice of a {@link Snapshot} row against
     * these tables allocates no objects.
     */
    private static final char[][] DISPLAY_NAME_CHARS;
    private static final boolean[] DISPLAY_IS_POISON;

    static {
        int n = NAME_TO_SINGULAR.size();
        DISPLAY_NAME_CHARS = new char[n][];
        DISPLAY_IS_POISON = new boolean[n];
        int i = 0;
        for (Map.Entry<String, String> e : NAME_TO_SINGULAR.entrySet()) {
            DISPLAY_NAME_CHARS[i] = e.getKey().toCharArray();
            DISPLAY_IS_POISON[i] = POISON_BREEDERS.contains(e.getValue());
            i++;
        }
    }

    private static final Pattern ENTRY = Pattern.compile("^(\\S)\\s+(\\d+)\\s+(.+)$");
    private static final Pattern LOCATION = Pattern.compile("\\s+\\d+\\s+[NS]\\s+\\d+\\s+[EW]\\s*$");
    private static final Pattern ASLEEP_ONE = Pattern.compile("\\s+\\(asleep\\)$");
    private static final Pattern ASLEEP_MANY = Pattern.compile("\\s+\\((\\d+) asleep\\)$");

    private BreederCatalog() {
    }

    /** All 23 breeder singular names. */
    public static Set<String> breederSingulars() {
        return new LinkedHashSet<>(List.of(BREEDER_SINGULARS));
    }

    /** All 23 breeder display names (singular + plural forms). */
    public static Set<String> breederDisplayNames() {
        return new LinkedHashSet<>(NAME_TO_SINGULAR.keySet());
    }

    /** The 6 poison-dealing breeder singular names. */
    public static Set<String> poisonBreederSingulars() {
        return new LinkedHashSet<>(POISON_BREEDERS);
    }

    /** True if {@code name} (singular or plural, any case) is a MULTIPLY breeder. */
    public static boolean isBreederName(String name) {
        return name != null && NAME_TO_SINGULAR.containsKey(name.toLowerCase(Locale.ROOT));
    }

    /** True if the singular breeder {@code name} deals POISON blows. */
    public static boolean isPoisonBreederName(String name) {
        if (name == null) return false;
        String singular = NAME_TO_SINGULAR.get(name.toLowerCase(Locale.ROOT));
        return singular != null && POISON_BREEDERS.contains(singular);
    }

    /**
     * Parses breeder stats from {@code s}'s MONLIST panel directly via
     * {@link Snapshot#panelCharAt(int, int, int)}. The common path allocates
     * no {@code String}, {@code char[]}, {@code List}, or regex
     * {@code Matcher}: headers, entries, locations, asleep tags, and display
     * names are all matched on index ranges {@code [start, end)} of the
     * panel's char grid. Empty / no-monster / hallucination panels return
     * the shared {@link BreederStats#EMPTY} singleton.
     */
    public static BreederStats parse(Snapshot s) {
        if (s == null) return BreederStats.EMPTY;
        // Fast exit: no monsters in LOS and rows 1-2 blank. Row 2 must be
        // checked: an ESP-only "You are aware of ..." header follows a
        // blank row 1, so blank row 1 alone is not proof of an empty panel.
        if (rowStartsWithTrimmed(s, 0, "You can see no monsters.")
                && isRowBlank(s, 1) && isRowBlank(s, 2)) {
            return BreederStats.EMPTY;
        }
        int losTotal = 0, losAwake = 0, allTotal = 0, losNonBreeders = 0;
        boolean losPoison = false, anyPoison = false;
        boolean inEsp = false;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            // Trim leading whitespace (<= ' ') via index bounds.
            int start = 0;
            while (start < Snapshot.COLS && s.panelCharAt(Snapshot.MONLIST, start, y) <= ' ') start++;
            int end = Snapshot.COLS;
            while (end > start && s.panelCharAt(Snapshot.MONLIST, end - 1, y) <= ' ') end--;
            if (start >= end) continue;
            if (startsWithSlice(s, y, start, end, "You can see")) {
                inEsp = false;
                continue;
            }
            if (startsWithSlice(s, y, start, end, "You are aware of")) {
                inEsp = true;
                continue;
            }
            if (containsSlice(s, y, start, end, "Your hallucinations are too wild")) {
                // monster_list_format_special prints only this line.
                return BreederStats.EMPTY;
            }
            if (containsSlice(s, y, start, end, "...and")
                    && containsSlice(s, y, start, end, "others.")) {
                continue;
            }
            // Entry: <glyph> <count> <name>... ; "[U]" uniques fail the
            // digit check below and are skipped, like parseRows.
            int i = start + 1; // glyph is the single non-whitespace char at start
            if (i >= end) continue;
            while (i < end && s.panelCharAt(Snapshot.MONLIST, i, y) <= ' ') i++;
            if (i >= end) continue;
            int countStart = i;
            int count = 0;
            boolean overflow = false;
            while (i < end) {
                char c = s.panelCharAt(Snapshot.MONLIST, i, y);
                if (c < '0' || c > '9') break;
                int digit = c - '0';
                if (count > (Integer.MAX_VALUE - digit) / 10) overflow = true;
                else count = count * 10 + digit;
                i++;
            }
            if (i == countStart || overflow) continue;
            if (i >= end) continue;
            while (i < end && s.panelCharAt(Snapshot.MONLIST, i, y) <= ' ') i++;
            if (i >= end) continue;
            int nameStart = i;
            int nameEnd = end;
            nameEnd = stripLocation(s, y, nameStart, nameEnd);
            nameEnd = trimTrailing(s, y, nameStart, nameEnd);
            int asleep = 0;
            if (stripAsleepOne(s, y, nameStart, nameEnd)) {
                asleep = 1;
                nameEnd = trimTrailing(s, y, nameStart, nameEnd - 9);
            } else {
                int manyEnd = stripAsleepMany(s, y, nameStart, nameEnd);
                if (manyEnd >= 0) {
                    asleep = parseAsleepManyCount(s, y, nameStart, nameEnd);
                    nameEnd = trimTrailing(s, y, nameStart, manyEnd);
                }
            }
            int awake = Math.max(0, count - asleep);
            int lookup = lookupDisplay(s, y, nameStart, nameEnd);
            if (lookup < 0) {
                if (!inEsp) losNonBreeders += count;
                continue;
            }
            allTotal += count;
            if (!inEsp) {
                losTotal += count;
                losAwake += awake;
                if (lookup == 1) losPoison = true;
            }
            if (lookup == 1) anyPoison = true;
        }
        if (losTotal == 0 && losAwake == 0 && allTotal == 0
                && !losPoison && !anyPoison && losNonBreeders == 0) {
            return BreederStats.EMPTY;
        }
        return new BreederStats(losTotal, losAwake, allTotal, losPoison, anyPoison, losNonBreeders);
    }

    private static boolean isRowBlank(Snapshot s, int y) {
        for (int x = 0; x < Snapshot.COLS; x++) {
            if (s.panelCharAt(Snapshot.MONLIST, x, y) > ' ') return false;
        }
        return true;
    }

    private static boolean rowStartsWithTrimmed(Snapshot s, int y, String prefix) {
        int x = 0;
        while (x < Snapshot.COLS && s.panelCharAt(Snapshot.MONLIST, x, y) <= ' ') x++;
        return startsWithSlice(s, y, x, Snapshot.COLS, prefix);
    }

    private static boolean startsWithSlice(Snapshot s, int y, int start, int end, String prefix) {
        int len = prefix.length();
        if (len > end - start) return false;
        for (int i = 0; i < len; i++) {
            if (s.panelCharAt(Snapshot.MONLIST, start + i, y) != prefix.charAt(i)) return false;
        }
        return true;
    }

    private static boolean containsSlice(Snapshot s, int y, int start, int end, String needle) {
        int len = needle.length();
        if (len > end - start) return false;
        outer:
        for (int i = start; i + len <= end; i++) {
            for (int j = 0; j < len; j++) {
                if (s.panelCharAt(Snapshot.MONLIST, i + j, y) != needle.charAt(j)) continue outer;
            }
            return true;
        }
        return false;
    }

    private static int trimTrailing(Snapshot s, int y, int nameStart, int nameEnd) {
        while (nameEnd > nameStart && s.panelCharAt(Snapshot.MONLIST, nameEnd - 1, y) <= ' ') nameEnd--;
        return nameEnd;
    }

    /**
     * Returns the new {@code nameEnd} (index of the whitespace preceding
     * the location) if {@code [nameStart, nameEnd)} ends with
     * {@code \s+\d+\s+[NS]\s+\d+\s+[EW]}, else returns {@code nameEnd}
     * unchanged. Scanning backwards requires every component, including
     * the leading whitespace run, so names merely ending in a digit or a
     * {@code N}/{@code S}/{@code E}/{@code W} letter are not corrupted.
     */
    private static int stripLocation(Snapshot s, int y, int nameStart, int nameEnd) {
        int p = nameEnd;
        if (p <= nameStart) return nameEnd;
        char last = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
        if (last != 'E' && last != 'W') return nameEnd;
        p--;
        int ws = p;
        while (p > nameStart && s.panelCharAt(Snapshot.MONLIST, p - 1, y) <= ' ') p--;
        if (p == ws) return nameEnd; // no whitespace before dx
        int ds = p;
        while (p > nameStart) {
            char c = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
            if (c < '0' || c > '9') break;
            p--;
        }
        if (p == ds) return nameEnd; // no dx digits
        ws = p;
        while (p > nameStart && s.panelCharAt(Snapshot.MONLIST, p - 1, y) <= ' ') p--;
        if (p == ws) return nameEnd; // no whitespace before N/S
        if (p <= nameStart) return nameEnd;
        char ns = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
        if (ns != 'N' && ns != 'S') return nameEnd;
        p--;
        ws = p;
        while (p > nameStart && s.panelCharAt(Snapshot.MONLIST, p - 1, y) <= ' ') p--;
        if (p == ws) return nameEnd; // no whitespace before dy
        ds = p;
        while (p > nameStart) {
            char c = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
            if (c < '0' || c > '9') break;
            p--;
        }
        if (p == ds) return nameEnd; // no dy digits
        ws = p;
        while (p > nameStart && s.panelCharAt(Snapshot.MONLIST, p - 1, y) <= ' ') p--;
        if (p == ws) return nameEnd; // no preceding space before dy
        return p;
    }

    /** True if {@code [nameStart, nameEnd)} ends with {@code " (asleep)"}. */
    private static boolean stripAsleepOne(Snapshot s, int y, int nameStart, int nameEnd) {
        // "(asleep)" is 8 chars; a whitespace must precede '('.
        if (nameEnd - nameStart < 9) return false;
        if (s.panelCharAt(Snapshot.MONLIST, nameEnd - 9, y) > ' ') return false;
        return s.panelCharAt(Snapshot.MONLIST, nameEnd - 8, y) == '('
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 7, y) == 'a'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 6, y) == 's'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 5, y) == 'l'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 4, y) == 'e'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 3, y) == 'e'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 2, y) == 'p'
                && s.panelCharAt(Snapshot.MONLIST, nameEnd - 1, y) == ')';
    }

    /**
     * If {@code [nameStart, nameEnd)} ends with {@code " (<digits> asleep)"}
     * (a space before {@code '('}), returns the index of that whitespace;
     * otherwise returns -1.
     */
    private static int stripAsleepMany(Snapshot s, int y, int nameStart, int nameEnd) {
        // Suffix " asleep)" is 8 chars, preceded by the digit run.
        if (nameEnd - nameStart < 10) return -1;
        if (s.panelCharAt(Snapshot.MONLIST, nameEnd - 8, y) != ' '
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 7, y) != 'a'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 6, y) != 's'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 5, y) != 'l'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 4, y) != 'e'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 3, y) != 'e'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 2, y) != 'p'
                || s.panelCharAt(Snapshot.MONLIST, nameEnd - 1, y) != ')') {
            return -1;
        }
        int p = nameEnd - 8; // index of the space before the digit run
        int ds = p;
        while (p > nameStart) {
            char c = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
            if (c < '0' || c > '9') break;
            p--;
        }
        if (p == ds) return -1; // no digits
        if (p <= nameStart || s.panelCharAt(Snapshot.MONLIST, p - 1, y) != '(') return -1;
        p--; // now at '('
        if (p <= nameStart || s.panelCharAt(Snapshot.MONLIST, p - 1, y) > ' ') return -1;
        return p - 1;
    }

    /**
     * Parses the digit run of a {@code "(<digits> asleep)"} suffix already
     * validated by {@link #stripAsleepMany}. Returns 0 on overflow (the
     * caller has already validated the shape).
     */
    private static int parseAsleepManyCount(Snapshot s, int y, int nameStart, int nameEnd) {
        int p = nameEnd - 8;
        int start = p;
        while (p > nameStart) {
            char c = s.panelCharAt(Snapshot.MONLIST, p - 1, y);
            if (c < '0' || c > '9') break;
            p--;
        }
        int value = 0;
        for (int i = p; i < start; i++) {
            int digit = s.panelCharAt(Snapshot.MONLIST, i, y) - '0';
            if (value > (Integer.MAX_VALUE - digit) / 10) return 0;
            value = value * 10 + digit;
        }
        return value;
    }

    /**
     * Looks up {@code [nameStart, nameEnd)} case-insensitively (ASCII) in
     * the static display-name table. Returns 1 if found and poison,
     * 0 if found and not poison, -1 if not found.
     */
    private static int lookupDisplay(Snapshot s, int y, int nameStart, int nameEnd) {
        int len = nameEnd - nameStart;
        for (int i = 0; i < DISPLAY_NAME_CHARS.length; i++) {
            char[] disp = DISPLAY_NAME_CHARS[i];
            if (disp.length != len) continue;
            boolean match = true;
            for (int j = 0; j < len; j++) {
                char c = s.panelCharAt(Snapshot.MONLIST, nameStart + j, y);
                if (c >= 'A' && c <= 'Z') c = (char) (c + 'a' - 'A');
                if (c != disp[j]) { match = false; break; }
            }
            if (match) return DISPLAY_IS_POISON[i] ? 1 : 0;
        }
        return -1;
    }

    /**
     * Parses breeder stats from raw MONLIST rows. Section tracking switches to
     * {@code SECTION_ESP} after the {@code "You are aware of"} header; rows before
     * any header are treated as {@code SECTION_LOS}.
     */
    public static BreederStats parseRows(Collection<String> rows) {
        int losTotal = 0, losAwake = 0, allTotal = 0, losNonBreeders = 0;
        boolean losPoison = false, anyPoison = false;
        boolean inEsp = false;
        if (rows != null) {
            for (String raw : rows) {
                if (raw == null) continue;
                String row = raw.stripTrailing();
                if (row.isBlank()) continue;
                String trimmed = row.strip();
                if (trimmed.startsWith("You can see")) {
                    inEsp = false;
                    continue;
                }
                if (trimmed.startsWith("You are aware of")) {
                    inEsp = true;
                    continue;
                }
                if (trimmed.contains("Your hallucinations are too wild")) continue;
                if (trimmed.contains("...and") && trimmed.contains("others.")) continue;
                Matcher m = ENTRY.matcher(row.strip());
                if (!m.matches()) continue; // "[U]" uniques have no count; headers, etc.
                int count;
                try {
                    count = Integer.parseInt(m.group(2));
                } catch (NumberFormatException e) {
                    continue;
                }
                String name = LOCATION.matcher(m.group(3)).replaceFirst("");
                name = name.stripTrailing();
                int asleep = 0;
                if (ASLEEP_ONE.matcher(name).find()) {
                    asleep = 1;
                    name = ASLEEP_ONE.matcher(name).replaceFirst("").stripTrailing();
                } else {
                    Matcher many = ASLEEP_MANY.matcher(name);
                    if (many.find()) {
                        asleep = Integer.parseInt(many.group(1));
                        name = many.replaceFirst("").stripTrailing();
                    }
                }
                int awake = Math.max(0, count - asleep);
                String singular = NAME_TO_SINGULAR.get(name.toLowerCase(Locale.ROOT));
                if (singular == null) {
                    if (!inEsp) losNonBreeders += count;
                    continue;
                }
                allTotal += count;
                if (!inEsp) {
                    losTotal += count;
                    losAwake += awake;
                    if (POISON_BREEDERS.contains(singular)) losPoison = true;
                }
                if (POISON_BREEDERS.contains(singular)) anyPoison = true;
            }
        }
        return new BreederStats(losTotal, losAwake, allTotal, losPoison, anyPoison, losNonBreeders);
    }

    /** Convenience overload accepting a row array. */
    public static BreederStats parseRows(String[] rows) {
        return parseRows(List.of(rows));
    }
}
