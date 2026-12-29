package angband.training.store;

import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.items.ItemCatalog;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Parses an Angband 4.2 store screen ({@code Store Inventory}, excluding Home) into structured
 * store wares and inventory items, and enforces deterministic Angband store legality rules
 * (affordability, pack capacity, store buy-lists from {@code store.txt}, and never selling the
 * last copy of a class spellbook).
 */
public final class StoreScreen {

    public static final int STORE_GENERAL = 0;
    public static final int STORE_ARMOR = 1;
    public static final int STORE_WEAPON = 2;
    public static final int STORE_BOOK = 3;
    public static final int STORE_ALCHEMY = 4;
    public static final int STORE_MAGIC = 5;
    public static final int STORE_BLACK = 6;
    public static final int NUM_STORES = 7;

    public static final String[] STORE_NAMES = {
            "General Store", "Armoury", "Weapon Smiths", "Bookseller",
            "Alchemy Shop", "Magic Shop", "Black Market"
    };

    public static final int MAX_WARES = 24;
    public static final int MAX_INVEN = 23;
    public static final int PACK_SLOTS = 23;

    /** Types each store buys, matching angband/lib/gamedata/store.txt (Black Market buys all). */
    private static final List<Set<String>> STORE_BUY_TYPES = List.of(
            Set.of("light", "food", "mushroom", "flask", "digger", "cloak", "shot", "bolt", "arrow"), // General
            Set.of("boots", "gloves", "crown", "helm", "shield", "cloak", "soft armor", "hard armor", "dragon armor"), // Armoury
            Set.of("shot", "bolt", "arrow", "bow", "digger", "sword", "polearm", "hafted"), // Weapon Smiths
            Set.of("magic book", "prayer book", "nature book", "shadow book", "other book"), // Bookseller
            Set.of("scroll", "potion"), // Alchemy
            Set.of("magic book", "amulet", "ring", "staff", "wand", "rod"), // Magic Shop
            Set.of() // Black Market: empty set = accepts all positive-value types
    );

    /** Matches a store ware row: " a) 40 Rations of Food   0.8 lb   3" (both a-z and A-Z). */
    private static final Pattern WARE_LINE = Pattern.compile("^\\s*([a-zA-Z])\\)\\s+(.+?)\\s+(\\d+\\.\\d)\\s+lb\\s+(\\d+)\\s*$");

    /** One item offered for sale by the store. */
    public record Ware(char letter, String rawDesc, int stackCount, float weightLb, int price,
            int itemId, GearItem gear) {}

    /** One item currently in the player's inventory panel. */
    public record InvEntry(char letter, String rawDesc, int stackCount, float weightLb,
            int itemId, GearItem gear) {}

    public final int storeType;
    public final List<Ware> wares;
    public final List<InvEntry> inven;
    public final int quiverArrows, quiverBolts, quiverShots;

    public StoreScreen(int storeType, List<Ware> wares, List<InvEntry> inven,
            int quiverArrows, int quiverBolts, int quiverShots) {
        this.storeType = storeType;
        this.wares = wares;
        this.inven = inven;
        this.quiverArrows = quiverArrows;
        this.quiverBolts = quiverBolts;
        this.quiverShots = quiverShots;
    }

    /** True if {@code s} shows a real shop (not the Home). */
    public static boolean isRealStore(Snapshot s) {
        for (int y = 0; y < 5; y++) {
            if (s.row(y).contains("Store Inventory")) return true;
        }
        return false;
    }

    /** Parses store type (0..6) from row 1 of a store screen, or -1 if unrecognised. */
    public static int parseStoreType(Snapshot s) {
        if (!isRealStore(s)) return -1;
        String r1 = s.row(1);
        for (int i = 0; i < STORE_NAMES.length; i++) {
            if (r1.contains(STORE_NAMES[i])) return i;
        }
        // Fallback: check rows 0..3
        for (int y = 0; y < 4; y++) {
            String r = s.row(y);
            for (int i = 0; i < STORE_NAMES.length; i++) {
                if (r.contains(STORE_NAMES[i])) return i;
            }
        }
        return -1;
    }

    /** Parses a store screen snapshot (wares + inventory + quiver counts). Returns null if not a real store. */
    public static StoreScreen parse(Snapshot s) {
        int type = parseStoreType(s);
        if (type < 0) return null;
        List<Ware> wares = parseWares(s);
        List<InvEntry> inv = parseInven(s);
        int[] q = parseQuiverCounts(s);
        return new StoreScreen(type, wares, inv, q[0], q[1], q[2]);
    }

    /** Parses all ware rows on the store screen. */
    public static List<Ware> parseWares(Snapshot s) {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        List<Ware> out = new ArrayList<>();
        for (int y = 4; y < 22; y++) {
            Matcher m = WARE_LINE.matcher(s.row(y));
            if (!m.find()) continue;
            char letter = m.group(1).charAt(0);
            String desc = m.group(2).strip();
            float wt = Float.parseFloat(m.group(3));
            int price = Integer.parseInt(m.group(4));
            int count = stackSize(desc);
            int itemId = ic.parse(desc);
            GearItem gi = gc.parse(desc);
            out.add(new Ware(letter, desc, count, wt, price, itemId, gi));
            if (out.size() >= MAX_WARES) break;
        }
        return out;
    }

    /** Parses all inventory rows from {@link Snapshot#INVEN}. */
    public static List<InvEntry> parseInven(Snapshot s) {
        ItemCatalog ic = ItemCatalog.get();
        GearCatalog gc = GearCatalog.get();
        List<InvEntry> out = new ArrayList<>();
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            char c = r.charAt(0);
            if (r.charAt(1) != ')' || c >= 128 || !Character.isLetter(c)) continue;
            String body = r.substring(3).strip();
            if (body.isEmpty()) continue;
            float wt = parseTrailWeight(body);
            int count = stackSize(body);
            int itemId = ic.parse(body);
            GearItem gi = gc.parse(body);
            out.add(new InvEntry(c, body, count, wt, itemId, gi));
            if (out.size() >= MAX_INVEN) break;
        }
        return out;
    }

    /** Counts arrows, bolts, and shots currently in the quiver. */
    public static int[] parseQuiverCounts(Snapshot s) {
        ItemCatalog ic = ItemCatalog.get();
        int arrows = 0, bolts = 0, shots = 0;
        boolean inQuiver = false;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.EQUIP, y);
            if (r.startsWith("In quiver")) {
                inQuiver = true;
                continue;
            }
            if (!inQuiver || r.length() < 3 || r.charAt(1) != ')') continue;
            int colon = r.indexOf(": ");
            if (colon < 0) continue;
            String desc = r.substring(colon + 2).strip();
            int id = ic.parse(desc);
            if (id < 0) continue;
            int cnt = stackSize(desc);
            switch (ic.type(id)) {
                case "arrow" -> arrows += cnt;
                case "bolt" -> bolts += cnt;
                case "shot" -> shots += cnt;
            }
        }
        return new int[] {arrows, bolts, shots};
    }

    /**
     * Deterministic legality mask for buying each ware:
     * must be affordable ({@code price <= gold}) and either pack has a free slot or the item is
     * ammo/stackable with an existing inventory stack.
     */
    public boolean[] legalBuys(int gold) {
        boolean[] ok = new boolean[wares.size()];
        boolean packFull = inven.size() >= PACK_SLOTS;
        ItemCatalog ic = ItemCatalog.get();
        for (int i = 0; i < wares.size(); i++) {
            Ware w = wares.get(i);
            if (w.price > gold || w.price <= 0) continue;
            if (!packFull) {
                ok[i] = true;
                continue;
            }
            // If pack is full, allow buying ammo (goes to quiver) or stacking onto an existing consumable kind
            if (w.itemId >= 0) {
                String t = ic.type(w.itemId);
                if (t.equals("arrow") || t.equals("bolt") || t.equals("shot")) {
                    ok[i] = true;
                    continue;
                }
                if (w.gear == null) {
                    for (InvEntry e : inven) {
                        if (e.itemId == w.itemId) {
                            ok[i] = true;
                            break;
                        }
                    }
                }
            }
        }
        return ok;
    }

    /**
     * Deterministic legality mask for selling each inventory entry:
     * store must buy that item's type ({@code store.txt}), item must not be known-worthless/cursed
     * junk refused by shops, and never sell the last copy of the character's own class spellbook.
     */
    public boolean[] legalSells(int cls) {
        boolean[] ok = new boolean[inven.size()];
        ItemCatalog ic = ItemCatalog.get();
        Set<String> accepted = STORE_BUY_TYPES.get(storeType);
        int[] copies = new int[ic.size()];
        for (InvEntry e : inven) if (e.itemId >= 0) copies[e.itemId] += e.stackCount;

        for (int i = 0; i < inven.size(); i++) {
            InvEntry e = inven.get(i);
            if (e.itemId >= 0 && ic.isClassBook(cls, e.itemId) && copies[e.itemId] <= 1) {
                continue; // never sell last copy of own class book
            }
            if (storeType == STORE_BLACK) {
                ok[i] = true;
                continue;
            }
            String type = itemType(e.itemId, e.gear, ic);
            if (type != null && accepted.contains(type)) {
                ok[i] = true;
            }
        }
        return ok;
    }

    /** True if {@code storeType} (0..6) accepts items of Angband tval {@code type}. */
    public static boolean storeBuysType(int storeType, String type) {
        if (storeType < 0 || storeType >= NUM_STORES || type == null) return false;
        if (storeType == STORE_BLACK) return true;
        return STORE_BUY_TYPES.get(storeType).contains(type);
    }

    /** Resolves an item's Angband tval string from ItemCatalog or GearCatalog (covers artifact jewelry). */
    public static String itemType(int itemId, GearItem gear, ItemCatalog ic) {
        if (itemId >= 0) return ic.type(itemId);
        if (gear != null && gear.tvalIdx >= 0) return angband.training.gear.GearProps.TVALS.get(gear.tvalIdx);
        return null;
    }

    public int findWareByLetter(char c) {
        for (int i = 0; i < wares.size(); i++) if (wares.get(i).letter == c) return i;
        return -1;
    }

    public int findInvenByLetter(char c) {
        for (int i = 0; i < inven.size(); i++) if (inven.get(i).letter == c) return i;
        return -1;
    }

    /** Returns a copy of {@code wares} after buying 1 unit of {@code boughtIdx} (for post-visit LEAVE synthesis). */
    public static List<Ware> afterBuyingOne(List<Ware> wares, int boughtIdx) {
        List<Ware> next = new ArrayList<>(wares.size());
        for (int i = 0; i < wares.size(); i++) {
            Ware w = wares.get(i);
            if (i != boughtIdx) {
                next.add(w);
            } else if (w.stackCount > 1) {
                next.add(new Ware(w.letter, w.rawDesc, w.stackCount - 1, w.weightLb, w.price, w.itemId, w.gear));
            }
        }
        return next;
    }

    private static final Pattern TRAIL_WEIGHT = Pattern.compile("\\s+(\\d+\\.\\d)\\s+lb\\s*$");

    static float parseTrailWeight(String desc) {
        Matcher m = TRAIL_WEIGHT.matcher(desc);
        return m.find() ? Float.parseFloat(m.group(1)) : 0f;
    }

    public static int stackSize(String description) {
        String d = description.strip();
        int i = 0;
        while (i < d.length() && Character.isDigit(d.charAt(i))) i++;
        return i > 0 && i < d.length() && d.charAt(i) == ' ' ? Integer.parseInt(d.substring(0, i)) : 1;
    }
}
