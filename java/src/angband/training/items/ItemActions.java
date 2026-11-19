package angband.training.items;

import angband.training.Keys;
import angband.training.Snapshot;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Turns the item letters in an action into item symbols and back.
 *
 * <p>The Borg selects items by inventory letter ("qd" = quaff the potion in slot d) or quiver
 * digit ("f05" = fire the ammo in quiver slot 0 at the target). Letters change as the pack
 * changes, so {@link #symbolize} replaces each one with a symbol for the item's kind, read from
 * the inventory/equipment panel of the same snapshot: "q &lt;Potion of Cure Light Wounds&gt;".
 * When playing, {@link #resolve} looks the kind up in the current pack and puts the current
 * letter back. If that kind is missing, a use command (quaff, read, use, aim, zap, eat) or a fire
 * command takes a substitute from {@link ItemGroups} instead, switching the command when the
 * substitute is used differently (Staff of Teleportation instead of a Scroll: 'u' instead of 'r').
 *
 * <p>Symbols are keycodes {@code ITEM_BASE + item id}, so they can sit in a key array.
 *
 * <p>Only these places are item selections: the item after an item command at the start of the
 * action (after any Esc/Enter and a targeting prefix "*p..."), optionally after the prompt's list
 * switches '/', '|', '-', and the next command after an inscription ("{" item text Enter). In a
 * store only selling ('s' item) is recognised; store wares and equipment slots stay letters
 * (equipment letters belong to fixed slots), as do floor items. Letters that cannot be matched
 * to a known item kind stay letters too.
 */
public final class ItemActions {

    public static final int ITEM_BASE = 0x100000;

    /** Item lists an item prompt can show. */
    public enum Source { INVENTORY, EQUIPMENT, QUIVER, FLOOR }

    /** Commands whose item prompt starts in the inventory. */
    private static final String INVENTORY_COMMANDS = "qrEFuazvwbIkd{}m";
    /** Commands that may take a substitute item. */
    private static final String USE_COMMANDS = "qruazE";

    private ItemActions() {
    }

    public static boolean isItem(int key) {
        return key >= ITEM_BASE;
    }

    public static int itemId(int key) {
        return key - ITEM_BASE;
    }

    public static int symbol(int id) {
        return ITEM_BASE + id;
    }

    /** One item selection: keys[pos] picks from source, for the command at keys[command]. */
    public record Selection(int pos, int command, Source source) {
    }

    /** True if the screen is a store or the home, where letters pick store wares. */
    public static boolean inStore(Snapshot s) {
        for (int y = 0; y < 4; y++) {
            String r = s.row(y);
            if (r.contains("Store Inventory") || r.contains("Home Inventory")) return true;
        }
        return false;
    }

    /** Finds the item selections in an action (keys may already contain item symbols). */
    public static List<Selection> selections(int[] k, boolean store) {
        List<Selection> out = new ArrayList<>(2);
        scan(k, k.length, store, out);
        return out;
    }

    /**
     * If the first {@code len} keys of an action end where an item prompt expects its item, that
     * selection (position len, its command and list); otherwise null.
     */
    public static Selection expected(int[] k, int len, boolean store) {
        return scan(k, len, store, null);
    }

    /** Parses k[0..n); returns the selection if it ends exactly where an item is expected. */
    private static Selection scan(int[] k, int n, boolean store, List<Selection> out) {
        int i = 0;
        while (i < n) {
            while (i < n && (k[i] == Keys.ESCAPE || k[i] == Keys.ENTER)) i++;
            if (i >= n) break;
            if (!store && k[i] == '*') {
                i++;
                while (i < n && isTargetKey(k[i])) i++;
                if (i >= n) break;
            }
            int cmd = i, c = k[i];
            Source src;
            if (store) {
                if (c != 's' || (i + 1 < n && k[i + 1] == 'p')) break;
                src = Source.INVENTORY;
            } else if (c < 0x80 && INVENTORY_COMMANDS.indexOf(c) >= 0) {
                src = Source.INVENTORY;
            } else if (c == 'f') {
                src = Source.QUIVER;
            } else if (c == 't' || c == 'A') {
                src = Source.EQUIPMENT;
            } else {
                break;
            }
            i++;
            if (i < n) {
                if (k[i] == '/') {
                    src = src == Source.EQUIPMENT ? Source.INVENTORY : Source.EQUIPMENT;
                    i++;
                } else if (k[i] == '|') {
                    src = Source.QUIVER;
                    i++;
                } else if (k[i] == '-') {
                    src = Source.FLOOR;
                    i++;
                }
            }
            if (i >= n) return new Selection(i, cmd, src);
            if (!isSelector(k[i], src)) break;
            if (out != null) out.add(new Selection(i, cmd, src));
            i++;
            if (c != '{' || store) break;
            while (i < n && k[i] != Keys.ENTER) i++;
            i++;
        }
        return null;
    }

    private static boolean isTargetKey(int k) {
        return k == 'p' || k == 't' || k == '\'' || (k >= '0' && k <= '9');
    }

    private static boolean isSelector(int k, Source src) {
        if (isItem(k)) return true;
        if (src == Source.QUIVER) return k >= '0' && k <= '9';
        return (k >= 'a' && k <= 'z') || (k >= 'A' && k <= 'Z');
    }

    /** Replaces the inventory letters and quiver digits of an action with item symbols. */
    public static int[] symbolize(Snapshot s, int[] keys) {
        if (keys.length < 2) return keys;
        List<Selection> sel = selections(keys, inStore(s));
        if (sel.isEmpty()) return keys;
        Pack pack = null;
        int[] out = keys;
        for (Selection x : sel) {
            if (x.source != Source.INVENTORY && x.source != Source.QUIVER) continue;
            if (pack == null) pack = Pack.of(s);
            int id = pack.at(x.source, keys[x.pos]);
            if (id == ItemCatalog.NONE) continue;
            if (out == keys) out = keys.clone();
            out[x.pos] = symbol(id);
        }
        return out;
    }

    /** Outcome of {@link #resolve}. */
    public record Resolved(int[] keys, boolean ok, int substitutions, String note) {
    }

    /**
     * Replaces the item symbols of an action with the letters (or quiver digits) of matching
     * items in the current pack, substituting items from {@link ItemGroups} where allowed.
     */
    public static Resolved resolve(Snapshot s, int[] keys) {
        boolean any = false;
        for (int k : keys) any |= isItem(k);
        if (!any) return new Resolved(keys, true, 0, null);
        ItemCatalog cat = ItemCatalog.get();
        List<Selection> sel = selections(keys, inStore(s));
        int[] out = keys.clone();
        Pack pack = Pack.of(s);
        int subs = 0;
        StringBuilder note = new StringBuilder();
        for (Selection x : sel) {
            if (!isItem(keys[x.pos])) continue;
            int id = itemId(keys[x.pos]);
            if (id < 0 || id >= cat.size()) return failed(keys, "bad item symbol");
            if (x.source != Source.INVENTORY && x.source != Source.QUIVER) {
                return failed(keys, cat.name(id) + " selected from the " + x.source.name().toLowerCase());
            }
            int cmd = keys[x.command];
            boolean use = x.source == Source.INVENTORY && cmd < 0x80 && USE_COMMANDS.indexOf(cmd) >= 0;
            boolean fire = x.source == Source.QUIVER && cmd == 'f';
            int got = id, letter = pack.find(x.source, id);
            if (letter == 0 && (use || fire)) {
                for (int alt : ItemGroups.get().alternatives(id)) {
                    letter = pack.find(x.source, alt);
                    if (letter != 0) {
                        got = alt;
                        break;
                    }
                }
            }
            if (letter == 0) return failed(keys, "no " + cat.name(id) + " in the " + x.source.name().toLowerCase());
            if (use) {
                int c = cat.useCommand(got);
                if (c == 0) return failed(keys, "can't " + Keys.describe(cmd) + " " + cat.name(got));
                if (c != cmd) out[x.command] = c;
            }
            if (got != id) {
                subs++;
                if (note.length() > 0) note.append("; ");
                note.append(cat.name(got)).append(" instead of ").append(cat.name(id));
            }
            out[x.pos] = letter;
        }
        for (int k : out) {
            if (isItem(k)) return failed(keys, "item symbol outside an item prompt");
        }
        return new Resolved(out, true, subs, note.length() == 0 ? null : note.toString());
    }

    private static Resolved failed(int[] keys, String why) {
        return new Resolved(keys, false, 0, why);
    }

    /**
     * Which items {@link #resolve} would accept right now, by kind of item prompt; arrays are
     * indexed by item id.
     *
     * @param inventory items in the inventory
     * @param usable items a use command can take: usable kinds in the inventory, or with a
     *        substitute there
     * @param books spell books in the inventory (cast, browse)
     * @param quiver ammo in the quiver
     * @param fireable ammo in the quiver or with a substitute there
     */
    public record Available(boolean store, boolean[] inventory, boolean[] usable, boolean[] books,
            boolean[] quiver, boolean[] fireable) {
        /** Items that may follow these keys of an action: null unless an item prompt is next. */
        public boolean[] after(int[] keys, int len) {
            Selection x = expected(keys, len, store);
            if (x == null) return null;
            int cmd = keys[x.command()];
            return switch (x.source()) {
                case QUIVER -> cmd == 'f' ? fireable : quiver;
                case INVENTORY -> cmd < 0x80 && USE_COMMANDS.indexOf(cmd) >= 0 ? usable
                        : cmd == 'm' || cmd == 'b' ? books : inventory;
                default -> null;
            };
        }
    }

    public static Available available(Snapshot s) {
        ItemCatalog cat = ItemCatalog.get();
        Pack pack = Pack.of(s);
        boolean[] inv = present(pack.inventory), quiver = present(pack.quiver);
        boolean[] usable = withSubstitutes(inv), books = new boolean[cat.size()];
        for (int id = 0; id < usable.length; id++) {
            usable[id] &= cat.useCommand(id) != 0;
            books[id] = inv[id] && cat.type(id).endsWith(" book");
        }
        return new Available(inStore(s), inv, usable, books, quiver, withSubstitutes(quiver));
    }

    private static boolean[] present(int[] slots) {
        boolean[] present = new boolean[ItemCatalog.get().size()];
        for (int id : slots) if (id >= 0) present[id] = true;
        return present;
    }

    private static boolean[] withSubstitutes(boolean[] present) {
        boolean[] ok = present.clone();
        for (int id = 0; id < ok.length; id++) {
            if (ok[id]) continue;
            for (int alt : ItemGroups.get().alternatives(id)) {
                if (present[alt]) {
                    ok[id] = true;
                    break;
                }
            }
        }
        return ok;
    }

    /** Readable form of keys that may contain item symbols. */
    public static String describe(int[] keys) {
        StringBuilder sb = new StringBuilder();
        for (int k : keys) sb.append(describe(k));
        return sb.toString();
    }

    public static String describe(int key) {
        if (key < 0) return "<?>";
        if (!isItem(key)) return Keys.describe(key);
        int id = itemId(key);
        return id < ItemCatalog.get().size() ? "<" + ItemCatalog.get().name(id) + ">" : "<item?>";
    }

    /** Item kinds by inventory letter and quiver slot, read from a snapshot's panels. */
    public static final class Pack {
        /** Indexed by letter; NONE where there is no recognised item. */
        final int[] inventory = new int[128];
        /** Indexed by quiver slot 0..9. */
        final int[] quiver = new int[10];

        private Pack() {
            Arrays.fill(inventory, ItemCatalog.NONE);
            Arrays.fill(quiver, ItemCatalog.NONE);
        }

        public static Pack of(Snapshot s) {
            ItemCatalog cat = ItemCatalog.get();
            Pack p = new Pack();
            for (int y = 1; y < Snapshot.ROWS; y++) {
                String r = s.panelRow(Snapshot.INVEN, y);
                char c = r.charAt(0);
                if (r.charAt(1) == ')' && c < 128 && Character.isLetter(c)) p.inventory[c] = cat.parse(r.substring(3));
            }
            boolean inQuiver = false;
            for (int y = 0; y < Snapshot.ROWS; y++) {
                String r = s.panelRow(Snapshot.EQUIP, y);
                if (r.startsWith("In quiver")) {
                    inQuiver = true;
                    continue;
                }
                char c = r.charAt(0);
                if (!inQuiver || r.charAt(1) != ')' || c < '0' || c > '9') continue;
                int colon = r.indexOf(": ");
                if (colon > 0) p.quiver[c - '0'] = cat.parse(r.substring(colon + 2));
            }
            return p;
        }

        /** Item id at a letter or quiver digit, or NONE. */
        public int at(Source src, int key) {
            if (src == Source.QUIVER) return key >= '0' && key <= '9' ? quiver[key - '0'] : ItemCatalog.NONE;
            return key > 0 && key < 128 ? inventory[key] : ItemCatalog.NONE;
        }

        /** Letter or quiver digit of the first item of this kind, or 0. */
        public int find(Source src, int id) {
            if (src == Source.QUIVER) {
                for (int i = 0; i < quiver.length; i++) if (quiver[i] == id) return '0' + i;
                return 0;
            }
            for (int c = 'a'; c <= 'z'; c++) if (inventory[c] == id) return c;
            for (int c = 'A'; c <= 'Z'; c++) if (inventory[c] == id) return c;
            return 0;
        }
    }
}
