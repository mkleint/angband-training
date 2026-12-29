package angband.training.nav;

import angband.training.store.StoreScreen;

/**
 * Terrain feature constants and classification helpers for {@link FloorMemory},
 * matching Angband 4.2.6 ASCII terrain symbols ({@code angband/lib/gamedata/terrain.txt}
 * and {@code trap.txt}).
 */
public final class FloorTile {

    public static final byte UNKNOWN = 0;
    public static final byte FLOOR = 1;
    public static final byte WALL = 2;
    public static final byte PERM_WALL = 3;
    public static final byte VEIN = 4;
    public static final byte RUBBLE = 5;
    public static final byte DOOR_CLOSED = 6;
    public static final byte DOOR_OPEN = 7;
    public static final byte STAIR_UP = 8;
    public static final byte STAIR_DOWN = 9;
    public static final byte TRAP = 10;
    public static final byte GLYPH = 11;
    public static final byte SHOP_1 = 12; // StoreScreen.STORE_GENERAL (0)
    public static final byte SHOP_2 = 13; // StoreScreen.STORE_ARMOR   (1)
    public static final byte SHOP_3 = 14; // StoreScreen.STORE_WEAPON  (2)
    public static final byte SHOP_4 = 15; // StoreScreen.STORE_BOOK    (3)
    public static final byte SHOP_5 = 16; // StoreScreen.STORE_ALCHEMY (4)
    public static final byte SHOP_6 = 17; // StoreScreen.STORE_MAGIC   (5)
    public static final byte SHOP_7 = 18; // StoreScreen.STORE_BLACK   (6)
    public static final byte SHOP_HOME = 19; // '8' Home entrance

    /** Angband colour ID for permanent wall ({@code COLOUR_BLUE_SLATE} in z-color.h). */
    public static final int COLOUR_BLUE_SLATE = 26;
    /** Angband colour ID for lava ({@code COLOUR_RED} / {@code COLOUR_L_RED}). */
    public static final int COLOUR_RED = 4;
    public static final int COLOUR_L_RED = 12;

    private FloorTile() {
    }

    /** True if the player can stand on or walk freely onto this tile without opening a door. */
    public static boolean isPassable(byte t) {
        return switch (t) {
            case FLOOR, DOOR_OPEN, STAIR_UP, STAIR_DOWN, TRAP, GLYPH,
                 SHOP_1, SHOP_2, SHOP_3, SHOP_4, SHOP_5, SHOP_6, SHOP_7, SHOP_HOME -> true;
            default -> false;
        };
    }

    /** True if normal navigation BFS can expand through this tile (passable non-shop tiles). */
    public static boolean isTraversable(byte t) {
        return switch (t) {
            case FLOOR, DOOR_OPEN, STAIR_UP, STAIR_DOWN, TRAP, GLYPH -> true;
            default -> false;
        };
    }

    /** True if stepping onto this tile enters a Town shop (stores 0..6) or Home ('8'). */
    public static boolean isAnyShop(byte t) {
        return t >= SHOP_1 && t <= SHOP_HOME;
    }

    /** True if this tile is one of the 7 real shops (StoreScreen 0..6, excluding Home). */
    public static boolean isRealShop(byte t) {
        return t >= SHOP_1 && t <= SHOP_7;
    }

    /** Returns {@link StoreScreen} store type (0..6) for SHOP_1..SHOP_7, or -1 otherwise. */
    public static int shopType(byte t) {
        return isRealShop(t) ? (t - SHOP_1) : -1;
    }

    /** Converts {@link StoreScreen} store type (0..6) to its terrain code (SHOP_1..SHOP_7). */
    public static byte shopTerrain(int storeType) {
        if (storeType < 0 || storeType >= StoreScreen.NUM_STORES) {
            throw new IllegalArgumentException("Invalid storeType: " + storeType);
        }
        return (byte) (SHOP_1 + storeType);
    }

    /** True if this terrain is a solid blocker (wall, permanent wall, vein, or rubble). */
    public static boolean isBlockingWall(byte t) {
        return t == WALL || t == PERM_WALL || t == VEIN || t == RUBBLE;
    }

    /** True if searching adjacent to this tile could reveal a secret door (granite wall or vein, not permanent rock). */
    public static boolean isSearchableWall(byte t) {
        return t == WALL || t == VEIN;
    }

    /**
     * True if this remembered terrain should never be downgraded to plain {@link #FLOOR}
     * when {@code @}, a monster, or an item temporarily covers the cell.
     */
    public static boolean isPersistentFeature(byte t) {
        return switch (t) {
            case DOOR_OPEN, STAIR_UP, STAIR_DOWN, TRAP, GLYPH,
                 SHOP_1, SHOP_2, SHOP_3, SHOP_4, SHOP_5, SHOP_6, SHOP_7, SHOP_HOME -> true;
            default -> false;
        };
    }

    /** True for standard Angband ASCII item glyphs (excluding ambiguous terrain glyphs). */
    public static boolean isItemGlyph(char ch) {
        return switch (ch) {
            case '!', '?', '/', '-', '_', '=', '"', '~', '[', '(', ')', ']', '{', '}', '\\', '|', '$', '&', ',' -> true;
            default -> false;
        };
    }

    public static String name(byte t) {
        return switch (t) {
            case UNKNOWN -> "UNKNOWN";
            case FLOOR -> "FLOOR";
            case WALL -> "WALL";
            case PERM_WALL -> "PERM_WALL";
            case VEIN -> "VEIN";
            case RUBBLE -> "RUBBLE";
            case DOOR_CLOSED -> "DOOR_CLOSED";
            case DOOR_OPEN -> "DOOR_OPEN";
            case STAIR_UP -> "STAIR_UP";
            case STAIR_DOWN -> "STAIR_DOWN";
            case TRAP -> "TRAP";
            case GLYPH -> "GLYPH";
            case SHOP_1 -> "SHOP_1";
            case SHOP_2 -> "SHOP_2";
            case SHOP_3 -> "SHOP_3";
            case SHOP_4 -> "SHOP_4";
            case SHOP_5 -> "SHOP_5";
            case SHOP_6 -> "SHOP_6";
            case SHOP_7 -> "SHOP_7";
            case SHOP_HOME -> "SHOP_HOME";
            default -> "TILE(" + t + ")";
        };
    }
}
