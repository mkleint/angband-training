package angband.training.items;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.spells.SpellPanel;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ItemActionsTest {

    private static final ItemCatalog CAT = ItemCatalog.get();

    private static final String[] SAMPLE_INV = {
            "Burden 10.0 lb",
            "a) 5 Potions of Cure Serious Wounds       2.0 lb",
            "b) 3 Blue Mushrooms                       0.3 lb",
            "c) a Staff of Teleportation (5 charges)    5.0 lb",
            "d) 2 Scrolls of Phase Door {@r1}            1.0 lb",
            "e) 4 Azure Potions                    1.6 lb",
            "f) a Book of Magic Spells [First Spells]   3.0 lb",
            "g) the Long Bow 'Belthronding' (x3) (+20,+22) <+3>   4.0 lb"
    };

    private static final String[] SAMPLE_EQ = {
            "a) Wielding      a Dagger (1d4) (+0,+0)        1.2 lb",
            "b) Shooting      a Long Bow (x3) (+5,+2)   4.0 lb",
            "In quiver",
            "0) Slot 0        : 20 Seeker Arrows (4d4) (+0,+0)   3.0 lb"
    };

    @Test
    void symbolizeActions() {
        Snapshot s = snap(new String[] {"", "Human"}, SAMPLE_INV, SAMPLE_EQ);
        Snapshot store = snap(new String[] {"", " Bob (Human)", "", " Store Inventory     Weight   Price"}, SAMPLE_INV, SAMPLE_EQ);

        assertEquals("q<Potion of Cure Serious Wounds>", ItemActions.describe(ItemActions.symbolize(s, k("qa"))));
        assertEquals("E<unknown mushroom>", ItemActions.describe(ItemActions.symbolize(s, k("Eb"))));
        assertEquals("m<Book of Magic Spells [First Spells]>a", ItemActions.describe(ItemActions.symbolize(s, k("mfa"))));
        assertEquals("w<Long Bow>", ItemActions.describe(ItemActions.symbolize(s, k("wg"))));
        assertEquals("*p445f<Seeker Arrow>5", ItemActions.describe(ItemActions.symbolize(s, k("*p445f05"))));
        assertEquals("ta", ItemActions.describe(ItemActions.symbolize(s, k("ta"))));
        assertEquals("s<Potion of Cure Serious Wounds><Enter>", ItemActions.describe(ItemActions.symbolize(store, k("sa\u009c"))));
        assertEquals("qp<Enter><Enter>", ItemActions.describe(ItemActions.symbolize(store, k("qp\u009c\u009c"))));
        assertEquals("{<Scroll of Phase Door>borg ignore<Enter>d<Scroll of Phase Door>",
                ItemActions.describe(ItemActions.symbolize(s, k("{dborg ignore\u009cdd"))));
    }

    @Test
    void resolveExactAndSubstitutes() {
        Snapshot s = snap(new String[] {"", "Human"}, SAMPLE_INV, SAMPLE_EQ);

        assertResolved(s, "q", "potion:Cure Serious Wounds", "", "qa", 0);
        assertResolved(s, "q", "potion:Cure Light Wounds", "", "qa", 1);
        assertResolved(s, "r", "scroll:Teleportation", "", "uc", 1);
        assertResolved(s, "q", "scroll:Phase Door", "", "rd", 0);
        assertResolved(s, "q", "unknown:potion", "", "qe", 0);
        assertNotResolved(s, "q", "potion:Speed", "");
        assertNotResolved(s, "E", "food:Ration of Food", "");

        int[] fire = k("*p445f05");
        fire[6] = ItemActions.symbol(CAT.id("arrow:Arrow"));
        ItemActions.Resolved r = ItemActions.resolve(s, fire);
        assertTrue(r.ok(), () -> "failed: " + r.note());
        assertEquals("*p445f05", ItemActions.describe(r.keys()));
        assertEquals(1, r.substitutions());
    }

    @Test
    void expectedPromptSources() {
        assertEquals(ItemActions.Source.INVENTORY, ItemActions.expected(k("q"), 1, false).source());
        assertEquals(ItemActions.Source.QUIVER, ItemActions.expected(k("\u00ff*p44f"), 6, false).source());
        assertEquals(ItemActions.Source.INVENTORY, ItemActions.expected(k("{aab\u009cd"), 6, false).source());
        assertNull(ItemActions.expected(k("qa"), 2, false));
        assertNull(ItemActions.expected(k("4"), 1, false));
        assertNull(ItemActions.expected(k("T"), 1, false));
        assertEquals(ItemActions.Source.EQUIPMENT, ItemActions.expected(k("t"), 1, false).source());
        assertEquals(ItemActions.Source.INVENTORY, ItemActions.expected(k("s"), 1, true).source());
        assertNull(ItemActions.expected(k("q"), 1, true));
    }

    @Test
    void availableMasksClassBooksAndWearables() {
        Snapshot s = snap(new String[] {"", "Human"}, SAMPLE_INV, SAMPLE_EQ);
        assertNotNull(ItemActions.available(s).after(k("q"), 1));
        assertNull(ItemActions.available(s).after(k("t"), 1));

        boolean[] avail = ItemActions.available(s).usable();
        boolean[] quiver = ItemActions.available(s).fireable();
        assertFalse(avail[CAT.id("magic book:[First Spells]")]);
        assertTrue(ItemActions.available(s).after(k("m"), 1)[CAT.id("magic book:[First Spells]")]);
        assertTrue(avail[CAT.id("potion:Cure Light Wounds")]);
        assertFalse(avail[CAT.id("potion:Speed")]);
        assertTrue(quiver[CAT.id("arrow:Mithril Arrow")]);
        assertFalse(avail[CAT.id("arrow:Mithril Arrow")]);

        // Mage (class 1) with one First Spells, two Magical Defences, a foreign prayer book, and oil.
        String[] mageInv = {
                "Burden 10.0 lb",
                "a) a Book of Magic Spells [First Spells]   3.0 lb",
                "b) 2 Books of Magic Spells [Magical Defences]   6.0 lb",
                "c) a Holy Book of Prayers [Novice's Handbook]   3.0 lb",
                "d) a Flask of oil   1.0 lb"
        };
        Snapshot mage = snap(new String[] {"", "Human"}, mageInv, SAMPLE_EQ, 1);
        Snapshot mageStore = snap(new String[] {"", " Bob (Human)", "", " Store Inventory     Weight   Price"}, mageInv, SAMPLE_EQ, 1);
        int first = CAT.id("magic book:[First Spells]");
        int defences = CAT.id("magic book:[Magical Defences]");
        int prayer = CAT.id("prayer book:[Novice's Handbook]");
        int oil = CAT.id("flask:Flask of oil");

        ItemActions.Available ma = ItemActions.available(mage);
        assertTrue(CAT.isClassBook(1, first));
        assertFalse(CAT.isClassBook(5, CAT.id("prayer book:[Cleansing Power]")));
        assertTrue(ma.after(k("m"), 1)[first]);
        assertFalse(ma.after(k("m"), 1)[prayer]);
        assertTrue(ma.after(k("G"), 1)[first]);
        assertEquals("G<Book of Magic Spells [First Spells]>a", ItemActions.describe(ItemActions.symbolize(mage, k("Gaa"))));
        assertTrue(ma.after(k("b"), 1)[prayer]);
        assertFalse(ma.after(k("*p445v"), 6)[first]);
        assertFalse(ma.after(k("v"), 1)[defences]);
        assertTrue(ma.after(k("v"), 1)[prayer]);
        assertTrue(ma.after(k("v"), 1)[oil]);
        assertFalse(ma.after(k("k"), 1)[first]);
        assertFalse(ma.after(k("d"), 1)[first]);
        assertTrue(ma.after(k("d"), 1)[defences]);
        assertFalse(ma.after(k("{aab\u009cd"), 6)[first]);
        assertTrue(ma.after(k("d"), 1)[prayer]);
        assertFalse(ItemActions.available(mageStore).after(k("s"), 1)[first]);
        assertTrue(ItemActions.available(mageStore).after(k("s"), 1)[defences]);

        assertFalse(ma.after(k("w"), 1)[first]);
        assertFalse(ma.after(k("w"), 1)[oil]);
        assertTrue(ma.after(k("I"), 1)[first]);
        assertTrue(ItemActions.available(s).after(k("w"), 1)[CAT.id("bow:Long Bow")]);
        assertFalse(ItemActions.available(s).after(k("w"), 1)[CAT.id("potion:Cure Serious Wounds")]);
        assertFalse(ItemActions.available(s).after(k("w|"), 2)[CAT.id("arrow:Seeker Arrow")]);

        String[] ringInv = {"Burden 10.0 lb", "a) a Gold Ring   0.2 lb", "b) a Wooden Torch (4000 turns)   3.0 lb"};
        String[] daggerEq = {"In quiver", "0) Slot 0        : 3 Daggers (1d4) (+0,+0)   3.6 lb"};
        Snapshot ringSnap = snap(new String[] {"", "Human"}, ringInv, daggerEq);
        ItemActions.Available ra = ItemActions.available(ringSnap);
        assertTrue(ra.after(k("w"), 1)[CAT.id("unknown:ring")]);
        assertTrue(ra.after(k("w"), 1)[CAT.id("light:Wooden Torch")]);
        assertTrue(ra.after(k("w|"), 2)[CAT.id("sword:Dagger")]);

        assertNotResolved(mage, "w", "magic book:[First Spells]", "");
        assertResolved(s, "w", "bow:Long Bow", "", "wg", 0);
        assertTrue(ItemActions.available(snap(new String[] {"", "Human"}, mageInv, SAMPLE_EQ, 0)).after(k("m"), 1)[prayer]);

        boolean[] blocked = ma.blockedLetters(k("v"), 1);
        assertTrue(blocked['a']);
        assertTrue(blocked['d']);
        assertTrue(blocked['e']);
        assertTrue(blocked['5']);
        assertFalse(blocked['/']);
        assertNull(ma.blockedLetters(k("t"), 1));
        assertNull(ma.blockedLetters(k("4"), 1));

        boolean[] qb = ItemActions.available(s).blockedLetters(k("f"), 1);
        assertTrue(qb['0']);
        assertTrue(qb['1']);
        assertFalse(qb['-']);
        assertTrue(qb['/']);
    }

    @Test
    void launcherMatchedFireableAndCommandStartMasks() {
        String[] eqNoBow = {
                "a) Wielding      a Dagger (1d4) (+0,+0)   1.2 lb",
                "b) Shooting      (nothing)",
                "In quiver",
                "0) Slot 0        : 20 Seeker Arrows (4d4) (+0,+0)   3.0 lb"
        };
        String[] eqBowPebbles = {
                "b) Shooting      a Short Bow (x2) (+0,+0)   3.0 lb",
                "In quiver",
                "0) Slot 0        : 10 Rounded Pebbles (1d2) (+0,+0)   4.0 lb"
        };
        String[] eqSlingPebbles = {
                "b) Shooting      a Sling (x2) (+0,+0)   0.5 lb",
                "In quiver",
                "0) Slot 0        : 10 Rounded Pebbles (1d2) (+0,+0)   4.0 lb"
        };

        assertFalse(ItemActions.available(snap(new String[] {"", "Human"}, SAMPLE_INV, eqNoBow))
                .fireable()[CAT.id("arrow:Seeker Arrow")]);
        assertFalse(ItemActions.available(snap(new String[] {"", "Human"}, SAMPLE_INV, eqBowPebbles))
                .fireable()[CAT.id("shot:Rounded Pebble")]);
        assertTrue(ItemActions.available(snap(new String[] {"", "Human"}, SAMPLE_INV, eqSlingPebbles))
                .fireable()[CAT.id("shot:Rounded Pebble")]);
        assertNotResolved(snap(new String[] {"", "Human"}, SAMPLE_INV, eqBowPebbles), "*p445f", "shot:Rounded Pebble", "5");
        assertResolved(snap(new String[] {"", "Human"}, SAMPLE_INV, eqSlingPebbles), "*p445f", "shot:Rounded Pebble", "5", "*p445f05", 0);

        String[] atScreen = new String[24];
        Arrays.fill(atScreen, "");
        atScreen[4] = "LEVEL      1";
        atScreen[5] = "               @";
        Snapshot atNoStudyNoBow = snapAt(atScreen, SAMPLE_INV, eqNoBow, 15, 5, false);
        assertTrue(ItemActions.waitsForCommand(atNoStudyNoBow));
        ItemActions.Available avAt = ItemActions.available(atNoStudyNoBow);

        boolean[] cmd0 = avAt.blockedLetters(new int[0], 0);
        assertTrue(cmd0['f']);
        assertTrue(cmd0['G']);
        assertFalse(cmd0['4']);
        assertFalse(cmd0['R']);
        assertFalse(cmd0['*']);

        boolean[] afterStar = avAt.blockedLetters(k("*"), 1);
        assertFalse(afterStar['p']);
        assertTrue(afterStar['*']);
        assertTrue(afterStar['f']);

        boolean[] afterStarP = avAt.blockedLetters(k("*p445"), 5);
        assertTrue(afterStarP['*']);
        assertTrue(afterStarP['f']);
        assertFalse(afterStarP['v']);
        assertNull(avAt.blockedLetters(k("R"), 1));

        Snapshot atStudyBow = snapAt(atScreen, SAMPLE_INV, SAMPLE_EQ, 15, 5, true);
        assertNull(ItemActions.available(atStudyBow).blockedLetters(new int[0], 0));
    }

    @Test
    void spellPanelAndSpellSubstitutions() {
        String[] panel = {
                spell(1, 'a', 'a', "Magic Missile", 1, 1, 13, 'L'),
                spell(1, 'a', 'b', "Light Room", 1, 2, 40, 'U'),
                spell(1, 'a', 'c', "Find Traps, Doors & Stairs", 1, 1, 11, 'N'),
                spell(1, 'a', 'd', "Phase Door", 2, 2, 16, 'L'),
                spell(1, 'a', 'e', "Electric Arc", 2, 2, 28, '-'),
                spell(2, '-', 'a', "Recharging", 5, 5, 31, '-')
        };
        String[] inv = {
                "Burden 10.0 lb",
                "a) a Book of Magic Spells [First Spells]   3.0 lb",
                "b) 2 Potions of Cure Light Wounds   1.0 lb"
        };
        String[] invScroll = {
                "Burden 10.0 lb",
                "a) a Book of Magic Spells [First Spells]   3.0 lb",
                "b) 2 Potions of Cure Light Wounds   1.0 lb",
                "c) 3 Scrolls of Phase Door   1.5 lb"
        };
        String[] screen = {"", "Human"};
        Snapshot mage = snap(screen, inv, SAMPLE_EQ, 1, panel, 5);
        Snapshot noMana = snap(screen, invScroll, SAMPLE_EQ, 1, panel, 0);
        Snapshot noManaNoScroll = snap(screen, inv, SAMPLE_EQ, 1, panel, 0);
        String[] blindScreen = new String[24];
        Arrays.fill(blindScreen, "");
        blindScreen[23] = "             Blind  Light 1  Fed 89 %";
        Snapshot blind = snap(blindScreen, invScroll, SAMPLE_EQ, 1, panel, 5);
        Snapshot blindNoScroll = snap(blindScreen, inv, SAMPLE_EQ, 1, panel, 5);
        int book = CAT.id("magic book:[First Spells]");
        int phase = CAT.id("scroll:Phase Door");

        assertEquals(6, SpellPanel.parse(mage).size());
        assertResolved(mage, "r", "scroll:Phase Door", "", "mad", 1);
        assertResolved(mage, "a", "wand:Magic Missile", "5", "maa5", 1);
        assertResolved(mage, "*p445a", "wand:Magic Missile", "5", "*p445maa5", 1);
        assertResolved(noMana, "r", "scroll:Phase Door", "", "rc", 0);
        assertNotResolved(mage, "r", "scroll:Light", "");
        assertNotResolved(noManaNoScroll, "r", "scroll:Phase Door", "");
        assertNotResolved(blindNoScroll, "r", "scroll:Phase Door", "");
        assertResolved(mage, "m", "magic book:[First Spells]", "a", "maa", 0);
        assertResolved(mage, "*p44m", "magic book:[First Spells]", "a5", "*p44maa5", 0);
        assertResolved(mage, "m", "magic book:[First Spells]", "b", "mab", 0);
        assertResolved(noMana, "m", "magic book:[First Spells]", "d", "rc", 1);
        assertResolved(blind, "m", "magic book:[First Spells]", "d", "rc", 1);
        assertNotResolved(noManaNoScroll, "m", "magic book:[First Spells]", "d");
        assertResolved(mage, "m", "magic book:[First Spells]", "e", "maa", 1);
        assertNotResolved(mage, "m", "magic book:[First Spells]", "c");
        assertNotResolved(mage, "m", "magic book:[Attacks and Knowledge]", "a");
        assertResolved(mage, "m", "magic book:[First Spells]", "", "ma", 0);

        ItemActions.Resolved r = ItemActions.resolve(mage, sym("r", "scroll:Phase Door", ""));
        assertTrue(r.ok());
        assertEquals(1, r.substitutions());
        assertEquals(1, r.spellSubstitutions());
        assertEquals("spell Phase Door instead of Scroll of Phase Door", r.note());

        ItemActions.Available a = ItemActions.available(mage);
        assertTrue(a.usable()[phase]);
        assertFalse(ItemActions.available(noManaNoScroll).usable()[phase]);
        assertFalse(a.usable()[CAT.id("scroll:Light")]);

        int[] mBook = {'m', ItemActions.symbol(book)};
        boolean[] bl = a.blockedLetters(mBook, 2);
        assertFalse(bl['a']);
        assertFalse(bl['b']);
        assertTrue(bl['c']);
        assertFalse(bl['d']);
        assertFalse(bl['e']);
        assertTrue(bl['z']);

        boolean[] blNoMana = ItemActions.available(noMana).blockedLetters(mBook, 2);
        assertTrue(blNoMana['a']);
        assertFalse(blNoMana['d']);

        assertTrue(a.blockedLetters(new int[] {'m'}, 1)['5']);
        assertTrue(bl['5']);
        assertNull(a.blockedLetters(new int[] {'m', ItemActions.symbol(book), 'a'}, 3));
    }

    @Test
    void borgNoRepeatPrefixIsNormalizedAndSymbolized() {
        String[] inv = {
                "Burden 15.0 lb",
                "a) a Staff of Teleportation (5 charges)    5.0 lb",
                "b) a Rod of Light                          1.5 lb",
                "c) a Wand of Magic Missile (6 charges)     1.0 lb"
        };
        Snapshot s = snap(new String[] {"", "Human"}, inv, SAMPLE_EQ);
        Snapshot store = snap(new String[] {"", " Bob (Human)", "", " Store Inventory     Weight   Price"}, inv, SAMPLE_EQ);

        // Staff, rod, wand, activation with Borg's 0 1 <Enter> no-repeat prefix
        assertEquals("u<Staff of Teleportation>",
                ItemActions.describe(ItemActions.symbolize(s, k("01\u009cua"))));
        assertEquals("z<Rod of Light>",
                ItemActions.describe(ItemActions.symbolize(s, k("01\u009czb"))));
        assertEquals("a<Wand of Magic Missile>5",
                ItemActions.describe(ItemActions.symbolize(s, k("01\u009cac5"))));
        assertEquals("Aa",
                ItemActions.describe(ItemActions.symbolize(s, k("01\u009cAa"))));

        // Targeting prefix or leading Escape before 0 1 <Enter>
        assertEquals("*p445a<Wand of Magic Missile>",
                ItemActions.describe(ItemActions.symbolize(s, k("*p44501\u009cac"))));
        assertEquals("*p445ta<Wand of Magic Missile>",
                ItemActions.describe(ItemActions.symbolize(s, k("*p445t01\u009cac"))));
        assertEquals("<Esc>u<Staff of Teleportation><Esc>",
                ItemActions.describe(ItemActions.symbolize(s, k("\u00ff01\u009cua\u00ff"))));

        // selections() and expected() also understand raw unstripped sequences
        assertEquals(1, ItemActions.selections(k("01\u009cua"), false).size());
        assertEquals(ItemActions.Source.INVENTORY, ItemActions.expected(k("01\u009cu"), 4, false).source());
        assertEquals(ItemActions.Source.EQUIPMENT, ItemActions.expected(k("01\u009cA"), 4, false).source());

        // Non-device commands, rest, and store screens are left untouched
        assertEquals("01<Enter>qa", ItemActions.describe(ItemActions.stripNoRepeat(k("01\u009cqa"))));
        assertEquals("R100<Enter>", ItemActions.describe(ItemActions.stripNoRepeat(k("R100\u009c"))));
        assertEquals("01<Enter>ua", ItemActions.describe(ItemActions.stripNoRepeat(k("01\u009cua"), true)));
        assertEquals("01<Enter>ua", ItemActions.describe(ItemActions.symbolize(store, k("01\u009cua"))));
    }

    private static String spell(int book, char inv, char letter, String name, int lev, int mana, int fail, char status) {
        return String.format("%d%c%c %-20.20s %2d %3d %3d%% %c", book, inv, letter, name, lev, mana, fail, status);
    }

    private static int[] sym(String cmd, String item, String rest) {
        int[] keys = new int[cmd.length() + 1 + rest.length()];
        int p = 0;
        for (char c : cmd.toCharArray()) keys[p++] = c;
        keys[p++] = ItemActions.symbol(CAT.id(item));
        for (char c : rest.toCharArray()) keys[p++] = c;
        return keys;
    }

    private static void assertResolved(Snapshot s, String cmd, String item, String rest, String expectedKeys, int expectedSubs) {
        ItemActions.Resolved r = ItemActions.resolve(s, sym(cmd, item, rest));
        assertTrue(r.ok(), () -> "expected resolve to succeed for " + cmd + "<" + item + ">" + rest + ", note=" + r.note());
        assertEquals(expectedKeys, ItemActions.describe(r.keys()));
        assertEquals(expectedSubs, r.substitutions());
    }

    private static void assertNotResolved(Snapshot s, String cmd, String item, String rest) {
        ItemActions.Resolved r = ItemActions.resolve(s, sym(cmd, item, rest));
        assertFalse(r.ok(), () -> "expected resolve to fail for " + cmd + "<" + item + ">" + rest
                + ", got " + ItemActions.describe(r.keys()));
    }

    private static int[] k(String s) {
        int[] r = new int[s.length()];
        for (int i = 0; i < r.length; i++) {
            char c = s.charAt(i);
            r[i] = c == '\u009c' ? Keys.ENTER : c == '\u00ff' ? Keys.ESCAPE : c;
        }
        return r;
    }

    private static Snapshot snap(String[] screen, String[] inv, String[] eq) {
        return snap(screen, inv, eq, 0);
    }

    private static Snapshot snap(String[] screen, String[] inv, String[] eq, int cls) {
        return snap(screen, inv, eq, cls, new String[0], 0);
    }

    private static Snapshot snap(String[] screen, String[] inv, String[] eq, int cls, String[] spells, int csp) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) b.putInt(i == Snapshot.CLASS ? cls : i == Snapshot.CSP ? csp : 0);
        b.putShort((short) 0).putShort((short) 0);
        putText(b, screen);
        b.position(b.position() + Snapshot.CELLS);
        putText(b, inv);
        putText(b, eq);
        putText(b, new String[0]);
        putText(b, spells);
        b.position(0);
        return Snapshot.read(b);
    }

    private static Snapshot snapAt(String[] screen, String[] inv, String[] eq, int cx, int cy, boolean whiteStudy) {
        String[] sc = screen.clone();
        if (whiteStudy) sc[23] = "             Study (1)  Fed 80 %";
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) b.putInt(0);
        b.putShort((short) cx).putShort((short) cy);
        putText(b, sc);
        int attrStart = b.position();
        b.position(attrStart + Snapshot.CELLS);
        if (whiteStudy) {
            int idx = sc[23].indexOf("Study");
            for (int x = idx; x < idx + 9; x++) b.put(attrStart + 23 * Snapshot.COLS + x, (byte) 1);
        }
        putText(b, inv);
        putText(b, eq);
        putText(b, new String[0]);
        putText(b, new String[0]);
        b.position(0);
        return Snapshot.read(b);
    }

    private static void putText(ByteBuffer b, String[] rows) {
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = y < rows.length ? rows[y] : "";
            for (int x = 0; x < Snapshot.COLS; x++) b.putChar(x < r.length() ? r.charAt(x) : ' ');
        }
    }
}
