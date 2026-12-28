package angband.training.inven;

import java.util.List;
import java.util.Map;

/**
 * Shared constants, item categories, functional capability bit indices, spell capability bits,
 * and status flags for Angband 4.2 inventory items (consumables, devices, fuel, books, ammo,
 * backup diggers).
 */
public final class InvenProps {

    private InvenProps() {
    }

    /** Maximum number of inventory slots in Angband's pack. */
    public static final int MAX_PACK = 23;

    // --- Item categories (14) ---
    public static final int CAT_POTION = 0;
    public static final int CAT_SCROLL = 1;
    public static final int CAT_ROD = 2;
    public static final int CAT_WAND = 3;
    public static final int CAT_STAFF = 4;
    public static final int CAT_FOOD = 5;
    public static final int CAT_MUSHROOM = 6;
    public static final int CAT_FLASK = 7;
    public static final int CAT_LIGHT_FUEL = 8;
    public static final int CAT_BOOK = 9;
    public static final int CAT_ARROW = 10;
    public static final int CAT_BOLT = 11;
    public static final int CAT_SHOT = 12;
    public static final int CAT_OTHER = 13;
    public static final int NUM_CATS = 14;

    public static final String[] CAT_NAMES = {
            "potion", "scroll", "rod", "wand", "staff", "food", "mushroom",
            "flask", "light_fuel", "book", "arrow", "bolt", "shot", "other"
    };

    public static int categoryForType(String tval) {
        if (tval == null) return CAT_OTHER;
        return switch (tval) {
            case "potion" -> CAT_POTION;
            case "scroll" -> CAT_SCROLL;
            case "rod" -> CAT_ROD;
            case "wand" -> CAT_WAND;
            case "staff" -> CAT_STAFF;
            case "food" -> CAT_FOOD;
            case "mushroom" -> CAT_MUSHROOM;
            case "flask" -> CAT_FLASK;
            case "light" -> CAT_LIGHT_FUEL;
            case "magic book", "prayer book", "nature book", "shadow book", "other book" -> CAT_BOOK;
            case "arrow" -> CAT_ARROW;
            case "bolt" -> CAT_BOLT;
            case "shot" -> CAT_SHOT;
            default -> CAT_OTHER;
        };
    }

    public static boolean isAmmoCategory(int cat) {
        return cat == CAT_ARROW || cat == CAT_BOLT || cat == CAT_SHOT;
    }

    // --- Functional capability bits (52 bits, stored in a long) ---
    // Healing & cures
    public static final int CAP_HEAL = 0;
    public static final int CAP_REUSABLE = 1;
    public static final int CAP_CURE_POISON = 2;
    public static final int CAP_CURE_CUT = 3;
    public static final int CAP_CURE_STUN = 4;
    public static final int CAP_CURE_CONF = 5;
    public static final int CAP_CURE_BLIND = 6;
    public static final int CAP_CURE_FEAR = 7;
    public static final int CAP_RESTORE_LIFE = 8;
    public static final int CAP_RESTORE_MANA = 9;
    public static final int CAP_RESTORE_STATS = 10;

    // Food & light
    public static final int CAP_FOOD_HI = 11;
    public static final int CAP_FOOD_LO = 12;
    public static final int CAP_FUEL_TORCH = 13;
    public static final int CAP_FUEL_OIL = 14;
    public static final int CAP_LIGHT_AREA = 15;

    // Escapes & recall
    public static final int CAP_PHASE_DOOR = 16;
    public static final int CAP_TELEPORT = 17;
    public static final int CAP_TELEPORT_LEVEL = 18;
    public static final int CAP_TELEPORT_OTHER = 19;
    public static final int CAP_BANISH = 20;
    public static final int CAP_MASS_BANISH = 21;
    public static final int CAP_RECALL = 22;

    // Speed & buffs
    public static final int CAP_SPEED = 23;
    public static final int CAP_HERO_BERSERK = 24;
    public static final int CAP_BLESS = 25;
    public static final int CAP_PROT_EVIL = 26;
    public static final int CAP_GLYPH = 27;
    public static final int CAP_TEMP_RES_FIRE = 28;
    public static final int CAP_TEMP_RES_COLD = 29;
    public static final int CAP_TEMP_RES_POIS = 30;
    public static final int CAP_STONESKIN = 31;

    // Detection & mapping
    public static final int CAP_DETECT_TRAP_DOOR = 32;
    public static final int CAP_DETECT_INVIS = 33;
    public static final int CAP_DETECT_MONSTER = 34;
    public static final int CAP_MAGIC_MAPPING = 35;
    public static final int CAP_DETECT_OBJECT = 36;

    // Utility / ID / enchant / stat-gain
    public static final int CAP_IDENTIFY = 37;
    public static final int CAP_REMOVE_CURSE = 38;
    public static final int CAP_STAR_REMOVE_CURSE = 39;
    public static final int CAP_RECHARGE = 40;
    public static final int CAP_DESTRUCTION = 41;
    public static final int CAP_ENCHANT_WEP = 42;
    public static final int CAP_ENCHANT_ARM = 43;
    public static final int CAP_STAT_GAIN = 44;
    public static final int CAP_BRAWN_SWAP = 45;
    public static final int CAP_ACQUIRE_EXP = 46;

    // Ranged combat / crowd control / digging / traps / harmful
    public static final int CAP_ATTACK_DEVICE = 47;
    public static final int CAP_CC_DEVICE = 48;
    public static final int CAP_DIG_TUNNEL = 49;
    public static final int CAP_DISABLE_TRAPS = 50;
    public static final int CAP_HARMFUL = 51;

    public static final int NUM_CAPS = 52;

    public static long capBit(int cap) {
        return 1L << cap;
    }

    public static boolean hasCap(long mask, int cap) {
        return ((mask >>> cap) & 1L) != 0L;
    }

    // --- Castable spell capability bits (24 bits, stored in a long) ---
    public static final int SP_HEAL_LIGHT = 0;
    public static final int SP_HEAL_BIG = 1;
    public static final int SP_CURE_POISON = 2;
    public static final int SP_PHASE_DOOR = 3;
    public static final int SP_TELEPORT = 4;
    public static final int SP_TELEPORT_LEVEL = 5;
    public static final int SP_TELEPORT_OTHER = 6;
    public static final int SP_RECALL = 7;
    public static final int SP_REMOVE_HUNGER = 8;
    public static final int SP_HASTE = 9;
    public static final int SP_DETECT_TRAP_DOOR = 10;
    public static final int SP_DETECT_MON = 11;
    public static final int SP_MAPPING = 12;
    public static final int SP_LIGHT = 13;
    public static final int SP_SEE_INVIS = 14;
    public static final int SP_IDENTIFY = 15;
    public static final int SP_RECHARGE = 16;
    public static final int SP_REMOVE_CURSE = 17;
    public static final int SP_PFE = 18;
    public static final int SP_GLYPH = 19;
    public static final int SP_BANISH = 20;
    public static final int SP_DESTRUCTION = 21;
    public static final int SP_STONE_TO_MUD = 22;
    public static final int SP_ENCHANT = 23;
    public static final int NUM_SPELL_CAPS = 24;

    public static long spBit(int sp) {
        return 1L << sp;
    }

    public static boolean hasSpellCap(long mask, int sp) {
        return ((mask >>> sp) & 1L) != 0L;
    }

    // --- Equipped light type ---
    public static final int LIGHT_NONE = 0;
    public static final int LIGHT_TORCH = 1;
    public static final int LIGHT_LANTERN = 2;
    public static final int LIGHT_PERM = 3;

    // --- Player transient status bitmask (stored in an int) ---
    public static final int ST_HUNGRY = 1 << 0;
    public static final int ST_WEAK = 1 << 1;
    public static final int ST_POISONED = 1 << 2;
    public static final int ST_CUT = 1 << 3;
    public static final int ST_BLIND = 1 << 4;
    public static final int ST_CONFUSED = 1 << 5;
    public static final int ST_DRAINED_EXP = 1 << 6;
    public static final int NUM_STATUS_BITS = 7;

    // --- EquipSummary flags bitmask ---
    public static final int EQF_CURSED_EQUIP = 1 << 0;
    public static final int EQF_UNID_EQUIP = 1 << 1;
    public static final int EQF_NEED_ENCH_TOH = 1 << 2;
    public static final int EQF_NEED_ENCH_TOD = 1 << 3;
    public static final int EQF_NEED_ENCH_TOA = 1 << 4;
    public static final int EQF_WIELDING_DIGGER = 1 << 5;

    /** Maximum number of class book slots tracked per class (Angband 4.2 has up to 5 books per class). */
    public static final int MAX_CLASS_BOOKS = 5;

    /** Dungeon-only spellbook keys from angband/lib/gamedata/class.txt (not sold in town Store 3). */
    public static final List<String> DUNGEON_BOOK_KEYS = List.of(
            "magic book:[Arcane Control]",
            "magic book:[Wizard's Tome of Power]",
            "nature book:[Creature Dominion]",
            "nature book:[Nature Craft]",
            "nature book:[Wild Forces]",
            "prayer book:[Healing and Sanctuary]",
            "prayer book:[Battle Blessings]",
            "prayer book:[Wrath of the Valar]",
            "shadow book:[Deadly Powers]",
            "shadow book:[Corruption of Spirit]");

    /** Approximate minimum spell level to start using each book (from class.txt). */
    public static final Map<String, Integer> BOOK_MIN_LEVEL = Map.ofEntries(
            Map.entry("magic book:[First Spells]", 1),
            Map.entry("magic book:[Attacks and Knowledge]", 5),
            Map.entry("magic book:[Magical Defences]", 10),
            Map.entry("magic book:[Arcane Control]", 15),
            Map.entry("magic book:[Wizard's Tome of Power]", 25),
            Map.entry("nature book:[Lesser Charms]", 1),
            Map.entry("nature book:[Gifts of Nature]", 5),
            Map.entry("nature book:[Creature Dominion]", 12),
            Map.entry("nature book:[Nature Craft]", 18),
            Map.entry("nature book:[Wild Forces]", 30),
            Map.entry("prayer book:[Novice's Handbook]", 1),
            Map.entry("prayer book:[Cleansing Power]", 5),
            Map.entry("prayer book:[Healing and Sanctuary]", 15),
            Map.entry("prayer book:[Battle Blessings]", 20),
            Map.entry("prayer book:[Wrath of the Valar]", 30),
            Map.entry("shadow book:[Into the Shadows]", 1),
            Map.entry("shadow book:[Dark Rituals]", 5),
            Map.entry("shadow book:[Fear and Torment]", 10),
            Map.entry("shadow book:[Deadly Powers]", 18),
            Map.entry("shadow book:[Corruption of Spirit]", 30));
}
