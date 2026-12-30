package angband.training.spells;

import angband.training.Snapshot;
import angband.training.items.ItemCatalog;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reads the snapshot's spells panel (drawn by angband/src/ui-snapshot.c): every spell of the
 * player's class in book order, rows 0-23 of columns 0-39, then of columns 40-79. One entry:
 *
 * <pre>
 * 1aa Magic Missile         1   1  17% L
 * ||| name (20)            lv mana fail status
 * ||spell letter in the book's menu (the key after the book when casting)
 * |inventory letter of the book, '-' if not carried
 * book number, 1-based, in the class's book order
 * </pre>
 *
 * The fail rate leaves out the penalty for missing mana. Status: L learned, U learned but
 * untried, S learnable now, N level reached but no new spell slot, F forgotten, - level too high.
 */
public final class SpellPanel {

    public static final int COL_WIDTH = 40;
    /** Names are cut to this many characters in the panel. */
    public static final int NAME_WIDTH = 20;
    /** Highest fail rate at which a spell stands in for an item or another spell. */
    public static final int MAX_SUBSTITUTE_FAIL = 35;

    private static final Pattern CANT_CAST = Pattern.compile("\\b(Blind|Confused)\\b");

    private static final Pattern ENTRY = Pattern.compile(
            "^([1-9])([a-zA-Z-])([a-zA-Z]) (.{20}) +(\\d+) +(\\d+) +(\\d+)% ([LUSNF-])");

    /** One spell of the class. */
    public record Spell(int book, char bookLetter, char letter, String name, int level, int mana, int fail,
            char status) {
        public boolean learned() {
            return status == 'L' || status == 'U';
        }

        public boolean learnable() {
            return status == 'S';
        }

        public boolean bookCarried() {
            return bookLetter != '-';
        }

        /** Item id of the book, from the class's book list, or {@link ItemCatalog#NONE}. */
        public int bookItem(int cls) {
            return ItemCatalog.get().classBook(cls, book - 1);
        }

        /** Keys that cast it: 'm', book letter, spell letter (aimed spells then want a direction). */
        public int[] castKeys() {
            return new int[] {'m', bookLetter, letter};
        }
    }

    private SpellPanel() {
    }

    /** True if a full spell name (as in spells.txt) is the one shown, cut to NAME_WIDTH, in the panel. */
    public static boolean sameName(String panelName, String fullName) {
        String cut = fullName.length() > NAME_WIDTH ? fullName.substring(0, NAME_WIDTH).strip() : fullName;
        return panelName.equals(cut);
    }

    /** Offensive damage spell names across all Angband 4.2.6 book classes (class.txt). */
    private static final String[] ATTACK_SPELLS = {
            // Mage
            "Magic Missile", "Electric Arc", "Fire Ball", "Frost Bolt", "Acid Spray",
            "Mana Bolt", "Thrust Away", "Shock Wave", "Explosion", "Mana Storm",
            // Druid
            "Stinking Cloud", "Lightning Strike", "Earth Rising", "Tremor", "Meteor Swarm",
            "Rift", "Ice Storm", "Volcanic Eruption", "River of Lightning",
            // Priest & Paladin
            "Orb of Draining", "Spear of Light", "Dispel Undead", "Dispel Evil",
            "Smite Evil", "Demon Bane", "Holy Word", "Spear of Oromë", "Light of Varda",
            // Necromancer
            "Nether Bolt", "Crush", "Vampire Strike", "Dispel Life", "Dark Spear",
            "Annihilate", "Grond's Blow", "Unleash Chaos", "Fume of Mordor", "Storm of Darkness",
            // Blackguard
            "Whirlwind Attack", "Maim Foe", "Forceful Blow", "Quake"
    };

    /** Monster/trap/stair/mapping detection spell names across all Angband 4.2.6 book classes. */
    private static final String[] DETECT_SPELLS = {
            "Find Traps, Doors & Stairs", "Detect Monsters", "Treasure Detection",
            "Reveal Monsters", "Detection", "Detect Life", "Sense Surroundings",
            "Detect Evil", "Sense Invisible", "Clairvoyance", "Read Minds",
            "Object Detection", "Detect Stairs", "Seek Battle"
    };

    /** True if {@code panelName} matches an offensive combat spell from {@code class.txt}. */
    public static boolean isAttackSpell(String panelName) {
        if (panelName == null || panelName.isEmpty()) return false;
        for (String full : ATTACK_SPELLS) {
            if (sameName(panelName, full)) return true;
        }
        return false;
    }

    /** True if {@code panelName} matches a detection/mapping/sense spell from {@code class.txt}. */
    public static boolean isDetectSpell(String panelName) {
        if (panelName == null || panelName.isEmpty()) return false;
        for (String full : DETECT_SPELLS) {
            if (sameName(panelName, full)) return true;
        }
        return false;
    }

    /** The spells of one snapshot, with what the player can cast right now. */
    public static final class Spells {
        private final List<Spell> list;
        private final int cls, csp;
        private final boolean cantCast;

        private Spells(Snapshot s) {
            list = parse(s);
            cls = s.stat(Snapshot.CLASS);
            csp = s.stat(Snapshot.CSP);
            cantCast = CANT_CAST.matcher(s.row(Snapshot.ROWS - 1)).find();
        }

        public List<Spell> list() {
            return list;
        }

        /** The spell with this letter in the class's book with this item id, or null. */
        public Spell at(int bookItem, int letter) {
            for (Spell sp : list) if (sp.letter() == letter && sp.bookItem(cls) == bookItem) return sp;
            return null;
        }

        /** The spells in the class's book with this item id. */
        public List<Spell> inBook(int bookItem) {
            List<Spell> out = new ArrayList<>();
            for (Spell sp : list) if (sp.bookItem(cls) == bookItem) out.add(sp);
            return out;
        }

        /** The spell with this full name, or null. */
        public Spell named(String fullName) {
            for (Spell sp : list) if (sameName(sp.name(), fullName)) return sp;
            return null;
        }

        /** Null if the spell can be cast now, else why not. */
        public String whyNot(Spell sp) {
            if (!sp.learned()) return "not learned";
            if (!sp.bookCarried()) return "book not carried";
            if (cantCast) return "blind or confused";
            if (sp.mana() > csp) return "not enough mana";
            return null;
        }

        public boolean canCast(Spell sp) {
            return whyNot(sp) == null;
        }

        /** The spell with this full name if it can be cast now with a fail rate of at most MAX_SUBSTITUTE_FAIL. */
        public Spell substitute(String fullName) {
            Spell sp = named(fullName);
            return sp != null && canCast(sp) && sp.fail() <= MAX_SUBSTITUTE_FAIL ? sp : null;
        }
    }

    /** The spells in a snapshot's panel plus the player's mana and blindness/confusion. */
    public static Spells spells(Snapshot s) {
        return new Spells(s);
    }

    /** The spells listed in the snapshot's spells panel (empty for classes without spells). */
    public static List<Spell> parse(Snapshot s) {
        List<Spell> out = new ArrayList<>();
        for (int col = 0; col + COL_WIDTH <= Snapshot.COLS; col += COL_WIDTH) {
            for (int y = 0; y < Snapshot.ROWS; y++) {
                String entry = s.panelRow(Snapshot.SPELLS, y).substring(col, col + COL_WIDTH);
                Matcher m = ENTRY.matcher(entry);
                if (!m.find()) return out;
                out.add(new Spell(m.group(1).charAt(0) - '0', m.group(2).charAt(0), m.group(3).charAt(0),
                        m.group(4).strip(), Integer.parseInt(m.group(5)), Integer.parseInt(m.group(6)),
                        Integer.parseInt(m.group(7)), m.group(8).charAt(0)));
            }
        }
        return out;
    }
}
