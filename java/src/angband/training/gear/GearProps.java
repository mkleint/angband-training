package angband.training.gear;

import java.util.List;
import java.util.Map;

/**
 * Shared constants and property indexing for Angband 4.2 wearable gear: equipment slots, wearable
 * tvals, elemental resistances, object modifiers, flags, brands, and slays.
 */
public final class GearProps {

    private GearProps() {
    }

    /** 11 logical gear slot categories (rings share slot RING). */
    public static final int SLOT_WEAPON = 0, SLOT_BOW = 1, SLOT_RING = 2, SLOT_AMULET = 3,
            SLOT_LIGHT = 4, SLOT_BODY = 5, SLOT_CLOAK = 6, SLOT_SHIELD = 7,
            SLOT_HAT = 8, SLOT_GLOVES = 9, SLOT_BOOTS = 10;
    public static final int NUM_SLOTS = 11;
    public static final String[] SLOT_NAMES = {
            "weapon", "bow", "ring", "amulet", "light", "body", "cloak", "shield", "hat", "gloves", "boots"
    };

    /** 12 physical equipment slots in Angband's standard body (rows 0..11 of the equipment panel). */
    public static final int EQ_WEAPON = 0, EQ_BOW = 1, EQ_RIGHT = 2, EQ_LEFT = 3,
            EQ_NECK = 4, EQ_LIGHT = 5, EQ_BODY = 6, EQ_BACK = 7,
            EQ_ARM = 8, EQ_HEAD = 9, EQ_HANDS = 10, EQ_FEET = 11;
    public static final int NUM_EQUIP = 12;

    /** Maps each of the 12 physical equipment slots to its logical slot category (0..10). */
    public static final int[] EQUIP_TO_SLOT = {
            SLOT_WEAPON, SLOT_BOW, SLOT_RING, SLOT_RING, SLOT_AMULET, SLOT_LIGHT,
            SLOT_BODY, SLOT_CLOAK, SLOT_SHIELD, SLOT_HAT, SLOT_GLOVES, SLOT_BOOTS
    };

    /** Equipment panel letters for the 12 physical slots (Angband skips h, j, k, l). */
    public static final char[] EQUIP_LETTERS = {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'i', 'm', 'n', 'o', 'p'};

    /** 17 wearable tvals (object types). */
    public static final List<String> TVALS = List.of(
            "sword", "hafted", "polearm", "digger", "bow",
            "ring", "amulet", "light",
            "soft armor", "hard armor", "dragon armor",
            "cloak", "shield", "helm", "crown", "gloves", "boots");
    public static final int NUM_TVALS = TVALS.size();

    private static final Map<String, Integer> TVAL_INDEX = indexMap(TVALS);

    public static int tvalIndex(String tval) {
        return TVAL_INDEX.getOrDefault(tval, -1);
    }

    public static int slotForTval(String tval) {
        return switch (tval) {
            case "sword", "hafted", "polearm", "digger" -> SLOT_WEAPON;
            case "bow" -> SLOT_BOW;
            case "ring" -> SLOT_RING;
            case "amulet" -> SLOT_AMULET;
            case "light" -> SLOT_LIGHT;
            case "soft armor", "hard armor", "dragon armor" -> SLOT_BODY;
            case "cloak" -> SLOT_CLOAK;
            case "shield" -> SLOT_SHIELD;
            case "helm", "crown" -> SLOT_HAT;
            case "gloves" -> SLOT_GLOVES;
            case "boots" -> SLOT_BOOTS;
            default -> -1;
        };
    }

    /** First physical equipment slot for a logical slot (for RING, returns EQ_RIGHT; caller handles EQ_LEFT too). */
    public static int primaryEquipSlot(int slot) {
        return switch (slot) {
            case SLOT_WEAPON -> EQ_WEAPON;
            case SLOT_BOW -> EQ_BOW;
            case SLOT_RING -> EQ_RIGHT;
            case SLOT_AMULET -> EQ_NECK;
            case SLOT_LIGHT -> EQ_LIGHT;
            case SLOT_BODY -> EQ_BODY;
            case SLOT_CLOAK -> EQ_BACK;
            case SLOT_SHIELD -> EQ_ARM;
            case SLOT_HAT -> EQ_HEAD;
            case SLOT_GLOVES -> EQ_HANDS;
            case SLOT_BOOTS -> EQ_FEET;
            default -> -1;
        };
    }

    /** 13 resistible elements matching list-elements.h (RES_<ELEM>). */
    public static final List<String> ELEMENTS = List.of(
            "ACID", "ELEC", "FIRE", "COLD", "POIS",
            "LIGHT", "DARK", "SOUND", "SHARD", "NEXUS", "NETHER", "CHAOS", "DISEN");
    public static final int NUM_ELEMENTS = ELEMENTS.size();
    private static final Map<String, Integer> ELEM_INDEX = indexMap(ELEMENTS);

    public static int elemIndex(String name) {
        return ELEM_INDEX.getOrDefault(name, -1);
    }

    /** 16 object modifiers matching list-stats.h + list-object-modifiers.h in exact OBJ_MOD order. */
    public static final List<String> MODS = List.of(
            "STR", "INT", "WIS", "DEX", "CON",
            "STEALTH", "SEARCH", "INFRA", "TUNNEL", "SPEED",
            "BLOWS", "SHOTS", "MIGHT", "LIGHT", "DAM_RED", "MOVES");
    public static final int NUM_MODS = MODS.size();
    private static final Map<String, Integer> MOD_INDEX = indexMap(MODS);

    public static int modIndex(String name) {
        return MOD_INDEX.getOrDefault(name, -1);
    }

    /** 32 object flags from list-object-flags.h (bit indices 0..31). */
    public static final List<String> FLAGS = List.of(
            "SUST_STR", "SUST_INT", "SUST_WIS", "SUST_DEX", "SUST_CON",
            "PROT_FEAR", "PROT_BLIND", "PROT_CONF", "PROT_STUN",
            "SLOW_DIGEST", "FEATHER", "REGEN", "TELEPATHY", "SEE_INVIS", "FREE_ACT", "HOLD_LIFE",
            "IMPACT", "BLESSED", "BURNS_OUT", "TAKES_FUEL", "NO_FUEL",
            "IMPAIR_HP", "IMPAIR_MANA", "AFRAID", "NO_TELEPORT", "AGGRAVATE", "DRAIN_EXP",
            "STICKY", "FRAGILE", "TRAP_IMMUNE", "THROWING", "MULTIPLY_WEIGHT");
    public static final int NUM_FLAGS = FLAGS.size();
    private static final Map<String, Integer> FLAG_INDEX = indexMap(FLAGS);

    public static int flagIndex(String name) {
        return FLAG_INDEX.getOrDefault(name, -1);
    }

    /** 5 brand elements (ACID, ELEC, FIRE, COLD, POIS), storing max multiplier (0, 2, or 3). */
    public static final List<String> BRANDS = List.of("ACID", "ELEC", "FIRE", "COLD", "POIS");
    public static final int NUM_BRANDS = BRANDS.size();
    private static final Map<String, Integer> BRAND_INDEX = indexMap(BRANDS);

    /** Returns {brandIndex, multiplier} or null. */
    public static int[] parseBrand(String code) {
        int u = code.lastIndexOf('_');
        if (u <= 0) return null;
        Integer idx = BRAND_INDEX.get(code.substring(0, u));
        if (idx == null) return null;
        return new int[] {idx, Integer.parseInt(code.substring(u + 1))};
    }

    /** 8 slay monster categories, storing max multiplier (0, 2, 3, or 5). */
    public static final List<String> SLAYS = List.of(
            "EVIL", "ANIMAL", "ORC", "TROLL", "GIANT", "DEMON", "DRAGON", "UNDEAD");
    public static final int NUM_SLAYS = SLAYS.size();
    private static final Map<String, Integer> SLAY_INDEX = indexMap(SLAYS);

    /** Returns {slayIndex, multiplier} or null. */
    public static int[] parseSlay(String code) {
        int u = code.lastIndexOf('_');
        if (u <= 0) return null;
        Integer idx = SLAY_INDEX.get(code.substring(0, u));
        if (idx == null) return null;
        return new int[] {idx, Integer.parseInt(code.substring(u + 1))};
    }

    private static Map<String, Integer> indexMap(List<String> list) {
        var m = new java.util.HashMap<String, Integer>();
        for (int i = 0; i < list.size(); i++) m.put(list.get(i), i);
        return Map.copyOf(m);
    }
}
