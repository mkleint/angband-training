package angband.training.items;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.spells.SpellPanel;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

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
 * Groups can also hold spells, read from the snapshot's spells panel ({@link SpellPanel}): a
 * missing item can be replaced by a castable spell ("m" book spell-letter), and a cast of a
 * spell that can't be cast right now by an item or spell of its group.
 *
 * <p>Symbols are keycodes {@code ITEM_BASE + item id}, so they can sit in a key array.
 *
 * <p>Only these places are item selections: the item after an item command at the start of the
 * action (after any Esc/Enter and a targeting prefix "*p..."), optionally after the prompt's list
 * switches '/', '|', '-', and the next command after an inscription ("{" item text Enter). In a
 * store only selling ('s' item) is recognised; store wares and equipment slots stay letters
 * (equipment letters belong to fixed slots), as do floor items. Letters that cannot be matched
 * to a known item kind stay letters too.
 *
 * <p>{@link #available} gives the item masks for sampling. Besides keeping to items that are
 * there, they keep to items the command accepts: wear/wield ('w') only takes wearable kinds,
 * cast and study ('m', 'G') only take books the class casts from, throw and ignore ('v', 'k')
 * never take the class's own books, and drop and sell ('d', 's') only take spare copies of them.
 */
public final class ItemActions {

    public static final int ITEM_BASE = 0x100000;

    /** Item lists an item prompt can show. */
    public enum Source { INVENTORY, EQUIPMENT, QUIVER, FLOOR }

    /** Commands whose item prompt starts in the inventory. */
    private static final String INVENTORY_COMMANDS = "qrEFuazvwbIkd{}mG";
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
                while (i < n && isTargetKey(k[i]) && !isNoRepeatPrefix(k, i, n)) i++;
                if (i >= n) break;
            }
            if (!store && isNoRepeatPrefix(k, i, n)) {
                i += 3;
            }
            int cmd = i, c = k[i];
            Source src;
            if (store) {
                if (c != 's') break;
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

    private static boolean isNoRepeatCommand(int c) {
        return c == 'z' || c == 'u' || c == 'a' || c == 'A';
    }

    private static boolean isNoRepeatPrefix(int[] k, int i, int n) {
        return i + 3 < n && k[i] == '0' && k[i + 1] == '1' && k[i + 2] == Keys.ENTER
                && isNoRepeatCommand(k[i + 3]);
    }

    /**
     * Removes a Borg {@code 0 1 <Enter>} no-repeat prefix before {@code z}, {@code u}, {@code a},
     * or {@code A} (added by upstream Borg's {@code borg_no_repeat_action}) when it appears at the
     * dungeon command boundary (after any leading Esc/Enter and optional {@code *...} targeting
     * prefix). Returns {@code keys} unchanged if none is present.
     */
    public static int[] stripNoRepeat(int[] keys) {
        return stripNoRepeat(keys, false);
    }

    /** Store-aware overload of {@link #stripNoRepeat(int[])}; never modifies store actions. */
    public static int[] stripNoRepeat(int[] keys, boolean store) {
        if (store || keys == null || keys.length < 4) return keys;
        int n = keys.length;
        int i = 0;
        while (i < n && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
        if (i < n && keys[i] == '*') {
            i++;
            while (i < n && isTargetKey(keys[i]) && !isNoRepeatPrefix(keys, i, n)) i++;
        }
        if (!isNoRepeatPrefix(keys, i, n)) return keys;
        int[] out = new int[n - 3];
        System.arraycopy(keys, 0, out, 0, i);
        System.arraycopy(keys, i + 3, out, i, n - (i + 3));
        return out;
    }

    private static boolean isSelector(int k, Source src) {
        if (isItem(k)) return true;
        if (src == Source.QUIVER) return k >= '0' && k <= '9';
        return (k >= 'a' && k <= 'z') || (k >= 'A' && k <= 'Z');
    }

    /** Replaces the inventory letters and quiver digits of an action with item symbols. */
    public static int[] symbolize(Snapshot s, int[] keys) {
        boolean store = inStore(s);
        keys = stripNoRepeat(keys, store);
        if (keys.length < 2) return keys;
        List<Selection> sel = selections(keys, store);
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

    /**
     * Outcome of {@link #resolve}: the keys to send, or ok = false; how many items or spells were
     * replaced by substitutes and how many of those substitutes are spells.
     */
    public record Resolved(int[] keys, boolean ok, int substitutions, int spellSubstitutions, String note) {
    }

    /** Replace keys[from, to) with {@code with}. */
    private record Edit(int from, int to, int[] with) {
    }

    /**
     * Replaces the item symbols of an action with the letters (or quiver digits) of matching
     * items in the current pack, substituting items and spells from {@link ItemGroups} where
     * allowed:
     * <ul>
     * <li>a use command (quaff, read, use, aim, zap, eat) whose item is missing takes the closest
     * group member that is in the pack or a spell that can be cast ({@link SpellPanel.Spells#substitute}),
     * e.g. "r &lt;Scroll of Phase Door&gt;" becomes "m a d" for a mage with the spell;</li>
     * <li>a cast ("m" book spell-letter) of a spell that can't be cast now (not learned, not enough
     * mana, blind) takes the closest group member that can be used instead, e.g. the scroll;
     * without one the action fails;</li>
     * <li>fire ("f") takes other ammo of the group.</li>
     * </ul>
     */
    public static Resolved resolve(Snapshot s, int[] keys) {
        boolean any = false;
        for (int k : keys) any |= isItem(k);
        if (!any) return new Resolved(keys, true, 0, 0, null);
        ItemCatalog cat = ItemCatalog.get();
        List<Selection> sel = selections(keys, inStore(s));
        Pack pack = Pack.of(s);
        SpellPanel.Spells spells = SpellPanel.spells(s);
        List<Edit> edits = new ArrayList<>();
        int subs = 0, spellSubs = 0;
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
            boolean cast = x.source == Source.INVENTORY && cmd == 'm' && x.pos == x.command + 1 && x.pos + 1 < keys.length;

            if (cast) {
                int bookLetter = pack.find(Source.INVENTORY, id);
                SpellPanel.Spell sp = spells.at(id, keys[x.pos + 1]);
                if (sp == null) return failed(keys, "no spell " + Keys.describe(keys[x.pos + 1]) + " in " + cat.name(id));
                String why = bookLetter == 0 ? "book not carried" : spells.whyNot(sp);
                if (why == null) {
                    edits.add(new Edit(x.pos, x.pos + 1, new int[] {bookLetter}));
                    continue;
                }
                Substitute sub = substitute(ItemGroups.get().spellSubstitutesShown(sp.name()), pack, spells);
                if (sub == null) return failed(keys, "can't cast " + sp.name() + " (" + why + ")");
                edits.add(new Edit(x.command, x.pos + 2, sub.keys));
                subs++;
                if (sub.spell != null) spellSubs++;
                appendNote(note, sub.name + " instead of spell " + sp.name() + " (" + why + ")");
                continue;
            }

            int got = id, letter = pack.find(x.source, id);
            if (letter == 0 && use) {
                Substitute sub = substitute(ItemGroups.get().substitutes(id), pack, spells);
                if (sub != null && sub.spell != null) {
                    if (x.pos != x.command + 1) return failed(keys, "can't cast a spell for " + cat.name(id) + " here");
                    edits.add(new Edit(x.command, x.pos + 1, sub.keys));
                    subs++;
                    spellSubs++;
                    appendNote(note, sub.name + " instead of " + cat.name(id));
                    continue;
                }
                if (sub != null) {
                    got = sub.item;
                    letter = sub.keys[1];
                }
            } else if (letter == 0 && fire) {
                for (int alt : ItemGroups.get().alternatives(id)) {
                    letter = pack.find(x.source, alt);
                    if (letter != 0) {
                        got = alt;
                        break;
                    }
                }
            }
            if (letter == 0) return failed(keys, "no " + cat.name(id) + " in the " + x.source.name().toLowerCase());
            if (fire) {
                String ammoType = launcherAmmoType(s);
                if (ammoType == null || !ammoType.equals(cat.type(got))) {
                    return failed(keys, "no matching launcher for " + cat.name(got));
                }
            }
            if (use) {
                int c = cat.useCommand(got);
                if (c == 0) return failed(keys, "can't " + Keys.describe(cmd) + " " + cat.name(got));
                if (c != cmd) edits.add(new Edit(x.command, x.command + 1, new int[] {c}));
            } else if (cmd == 'w' && !cat.isWearable(got)) {
                return failed(keys, "can't wield " + cat.name(got));
            }
            if (got != id) {
                subs++;
                appendNote(note, cat.name(got) + " instead of " + cat.name(id));
            }
            edits.add(new Edit(x.pos, x.pos + 1, new int[] {letter}));
        }
        int[] out = apply(keys, edits);
        for (int k : out) {
            if (isItem(k)) return failed(keys, "item symbol outside an item prompt");
        }
        return new Resolved(out, true, subs, spellSubs, note.length() == 0 ? null : note.toString());
    }

    /** A usable group member: keys that use it (command + letter, or m + book + spell letter). */
    private record Substitute(int[] keys, int item, String spell, String name) {
    }

    /** The first member that can be used now: an item in the inventory with a use command, or a castable spell. */
    private static Substitute substitute(List<ItemGroups.Member> members, Pack pack, SpellPanel.Spells spells) {
        ItemCatalog cat = ItemCatalog.get();
        for (ItemGroups.Member m : members) {
            if (m.isSpell()) {
                SpellPanel.Spell sp = spells.substitute(m.spell());
                if (sp != null) return new Substitute(sp.castKeys(), ItemCatalog.NONE, m.spell(), "spell " + m.spell());
            } else {
                int c = cat.useCommand(m.item()), letter = pack.find(Source.INVENTORY, m.item());
                if (c != 0 && letter != 0) return new Substitute(new int[] {c, letter}, m.item(), null, cat.name(m.item()));
            }
        }
        return null;
    }

    private static int[] apply(int[] keys, List<Edit> edits) {
        edits.sort((a, b) -> Integer.compare(a.from, b.from));
        List<Integer> out = new ArrayList<>(keys.length + 2);
        int i = 0;
        for (Edit e : edits) {
            while (i < e.from) out.add(keys[i++]);
            for (int k : e.with) out.add(k);
            i = Math.max(i, e.to);
        }
        while (i < keys.length) out.add(keys[i++]);
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    private static void appendNote(StringBuilder note, String text) {
        if (note.length() > 0) note.append("; ");
        note.append(text);
    }

    private static Resolved failed(int[] keys, String why) {
        return new Resolved(keys, false, 0, 0, why);
    }

    /**
     * Which items {@link #resolve} would accept right now, by kind of item prompt; arrays are
     * indexed by item id.
     *
     * @param inventory items in the inventory
     * @param usable items a use command can take: usable kinds in the inventory, or with a
     *        substitute there or a spell substitute that can be cast
     * @param wearable wearable/wieldable items in the inventory ('w')
     * @param books spell books in the inventory that cast and study can take: the class's own
     *        books, or any book for a class without spells or an unknown class
     * @param anyBooks spell books in the inventory (browse)
     * @param unthrowable inventory items except the class's books (throw, ignore)
     * @param droppable inventory items except the last copy of a class book (drop, sell)
     * @param quiver ammo in the quiver
     * @param fireable ammo in the quiver or with a substitute there
     * @param wearableQuiver wearable/wieldable items in the quiver ('w|', e.g. throwing weapons)
     * @param spells the spells panel, for the spell letter after "m" + book
     */
    public record Available(boolean store, Pack pack, boolean[] inventory, boolean[] usable, boolean[] wearable,
            boolean[] books, boolean[] anyBooks, boolean[] unthrowable, boolean[] droppable, boolean[] quiver,
            boolean[] fireable, boolean[] wearableQuiver, SpellPanel.Spells spells,
            boolean waitsForCommand, boolean hasFireable, boolean canStudy) {
        /** Items that may follow these keys of an action: null unless an item prompt is next. */
        public boolean[] after(int[] keys, int len) {
            Selection x = expected(keys, len, store);
            if (x == null) return null;
            int cmd = keys[x.command()];
            return switch (x.source()) {
                case QUIVER -> cmd == 'f' ? fireable : cmd == 'w' ? wearableQuiver : quiver;
                case INVENTORY -> {
                    if (store) yield cmd == 's' ? droppable : inventory;
                    if (cmd >= 0x80) yield inventory;
                    if (USE_COMMANDS.indexOf(cmd) >= 0) yield usable;
                    yield switch (cmd) {
                        case 'w' -> wearable;
                        case 'm', 'G' -> books;
                        case 'b' -> anyBooks;
                        case 'v', 'k' -> unthrowable;
                        case 'd' -> droppable;
                        default -> inventory;
                    };
                }
                default -> null;
            };
        }

        /**
         * ASCII keycodes (0..127) that must not follow these keys, or null if none are blocked.
         *
         * <ul>
         * <li>After {@code m} + book: blocks all ASCII keys except the letters of that book's
         * spells that can be cast now or have a substitute.</li>
         * <li>At an inventory or quiver prompt: blocks all ASCII keys (digits, empty slots,
         * recognised item letters, commands) except occupied unrecognised slots and valid
         * initial list switches ({@code /}, {@code |}, {@code -} for inventory; {@code -} for
         * quiver; none in stores). {@code ESC} (&ge;128) remains allowed as a fallback.</li>
         * <li>At command start (when waiting for a command outside stores): blocks {@code f} if
         * no ammo matches the equipped launcher, and {@code G} if no spell can be studied.</li>
         * <li>Inside a leading {@code *p...} targeting prefix: blocks repeated {@code *}, non-target
         * keys immediately after {@code *}, and {@code f}/{@code G} when unavailable.</li>
         * </ul>
         */
        public boolean[] blockedLetters(int[] keys, int len) {
            boolean[] spellLetters = blockedSpellLetters(keys, len);
            if (spellLetters != null) return spellLetters;
            Selection x = expected(keys, len, store);
            if (x != null && (x.source() == Source.INVENTORY || x.source() == Source.QUIVER)) {
                boolean[] blocked = new boolean[128];
                Arrays.fill(blocked, true);
                for (int k = 0; k < 128; k++) {
                    if (isSelector(k, x.source()) && pack.occupied(x.source(), k)
                            && pack.at(x.source(), k) == ItemCatalog.NONE) {
                        blocked[k] = false;
                    }
                }
                if (!store && x.pos() == x.command() + 1) {
                    int cmd = keys[x.command()];
                    boolean useOrBook = cmd < 0x80 && (USE_COMMANDS.indexOf(cmd) >= 0 || cmd == 'm' || cmd == 'G' || cmd == 'b');
                    if (!useOrBook || (cmd < 0x80 && USE_COMMANDS.indexOf(cmd) >= 0)) {
                        blocked['-'] = false;
                    }
                    if (x.source() == Source.INVENTORY && !useOrBook) {
                        blocked['/'] = false;
                        blocked['|'] = false;
                    }
                }
                return blocked;
            }
            if (!store) {
                int i = 0;
                while (i < len && (keys[i] == Keys.ESCAPE || keys[i] == Keys.ENTER)) i++;
                if (i == len) {
                    if (waitsForCommand && (!hasFireable || !canStudy)) {
                        boolean[] blocked = new boolean[128];
                        if (!hasFireable) blocked['f'] = true;
                        if (!canStudy) blocked['G'] = true;
                        return blocked;
                    }
                } else if (keys[i] == '*') {
                    int j = i + 1;
                    while (j < len && isTargetKey(keys[j])) j++;
                    boolean[] blocked = new boolean[128];
                    if (j == len && j == i + 1) {
                        Arrays.fill(blocked, true);
                        for (int k = 0; k < 128; k++) if (isTargetKey(k)) blocked[k] = false;
                    } else {
                        blocked['*'] = true;
                        if (j == len && waitsForCommand) {
                            if (!hasFireable) blocked['f'] = true;
                            if (!canStudy) blocked['G'] = true;
                        }
                    }
                    return blocked;
                }
            }
            return null;
        }

        private boolean[] blockedSpellLetters(int[] keys, int len) {
            if (store || len < 2) return null;
            List<Selection> sel = selections(Arrays.copyOf(keys, len), false);
            if (sel.isEmpty()) return null;
            Selection x = sel.get(sel.size() - 1);
            if (x.source() != Source.INVENTORY || keys[x.command()] != 'm' || x.pos() != len - 1 || x.pos() != x.command() + 1) {
                return null;
            }
            int k = keys[len - 1];
            int book = isItem(k) ? itemId(k) : pack.at(Source.INVENTORY, k);
            boolean[] blocked = new boolean[128];
            Arrays.fill(blocked, true);
            for (SpellPanel.Spell sp : spells.inBook(book)) {
                if (sp.letter() >= 128) continue;
                if (spells.canCast(sp) || substitute(ItemGroups.get().spellSubstitutesShown(sp.name()), pack, spells) != null) {
                    blocked[sp.letter()] = false;
                }
            }
            return blocked;
        }
    }

    private static final Pattern STUDY_BAR = Pattern.compile("Study \\((\\d+)\\)");
    private static final int COLOUR_WHITE = 1;

    /** Ammo tval ("arrow", "bolt", "shot") matched by the equipped launcher, or null if none. */
    static String launcherAmmoType(Snapshot s) {
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.EQUIP, y);
            if (r.startsWith("In quiver")) break;
            boolean isBowSlot = (r.length() >= 2 && r.charAt(0) == 'b' && r.charAt(1) == ')')
                    || r.toLowerCase(Locale.ROOT).contains("shooting");
            if (!isBowSlot) continue;
            if (r.contains("(nothing)")) return null;
            String low = r.toLowerCase(Locale.ROOT);
            if (low.contains("crossbow")) return "bolt";
            if (low.contains("bow")) return "arrow";
            if (low.contains("sling")) return "shot";
            return null;
        }
        return null;
    }

    /**
     * True when the game is waiting at the main dungeon/town command prompt (not dead, not in a
     * store, not in an item/spell/character menu, and not in interactive look/target mode).
     *
     * <p>When {@code show_target} is enabled and a target is sighted, Angband places the cursor on
     * the targeted grid/monster rather than on {@code @}, so we accept any map-viewport cursor as
     * long as the character sidebar and {@code @} are visible and neither row 0 nor row 23 shows
     * a prompt or target/look help bar.
     */
    public static boolean waitsForCommand(Snapshot s) {
        if (s.isDead() || inStore(s)) return false;
        int x = s.cursorX(), y = s.cursorY();
        if (y < 1 || y > Snapshot.ROWS - 2 || x < 13 || x >= Snapshot.COLS) return false;
        if (!s.row(4).startsWith("LEVEL")) return false;
        if (s.row(Snapshot.ROWS - 1).contains("Press '?' for help.")) return false;
        if (s.charAt(x, y) != '@') {
            if (x + 2 < Snapshot.COLS && s.charAt(x + 1, y) == ')' && s.charAt(x + 2, y) == ' ') return false;
            if (isPromptRow(s.row(0).strip())) return false;
            if (!hasPlayerOnMap(s)) return false;
        }
        return true;
    }

    private static boolean isPromptRow(String r0) {
        if (r0.isEmpty()) return false;
        return r0.endsWith("ESC)") || r0.endsWith("ESC]")
                || r0.contains("which ") || r0.contains("(Inven:") || r0.contains("(Equip:")
                || r0.contains("(Quiver:") || r0.contains("(Floor:") || r0.contains("(Throwing")
                || r0.contains("Select Item:") || r0.contains("Command:") || r0.contains("Repeat:")
                || r0.contains("Direction") || r0.contains("Quantity") || r0.contains("Really");
    }

    private static boolean hasPlayerOnMap(Snapshot s) {
        for (int y = 1; y <= Snapshot.ROWS - 2; y++) {
            for (int x = 13; x < Snapshot.COLS; x++) {
                if (s.charAt(x, y) == '@') return true;
            }
        }
        return false;
    }

    private static boolean hasWhiteStudy(Snapshot s) {
        String bar = s.row(Snapshot.ROWS - 1);
        Matcher m = STUDY_BAR.matcher(bar);
        return m.find() && s.attrAt(m.start(), Snapshot.ROWS - 1) == COLOUR_WHITE && Integer.parseInt(m.group(1)) > 0;
    }

    public static Available available(Snapshot s) {
        ItemCatalog cat = ItemCatalog.get();
        Pack pack = Pack.of(s);
        int cls = s.stat(Snapshot.CLASS);
        boolean[] inv = present(pack.inventory), quiver = present(pack.quiver);
        int n = cat.size();
        SpellPanel.Spells spells = SpellPanel.spells(s);
        boolean[] usable = withSubstitutes(inv), wearable = new boolean[n], wearableQuiver = new boolean[n];
        boolean[] books = new boolean[n], anyBooks = new boolean[n];
        boolean[] unthrowable = inv.clone(), droppable = inv.clone();
        boolean castsFromAny = false;
        int[] copies = new int[n];
        for (int c = 0; c < pack.inventory.length; c++) if (pack.inventory[c] >= 0) copies[pack.inventory[c]] += pack.count[c];
        for (int id = 0; id < n; id++) {
            usable[id] &= cat.useCommand(id) != 0;
            if (!usable[id] && cat.useCommand(id) != 0) {
                for (ItemGroups.Member m : ItemGroups.get().substitutes(id)) {
                    if (m.isSpell() && spells.substitute(m.spell()) != null) {
                        usable[id] = true;
                        break;
                    }
                }
            }
            wearable[id] = inv[id] && cat.isWearable(id);
            wearableQuiver[id] = quiver[id] && cat.isWearable(id);
            anyBooks[id] = inv[id] && cat.type(id).endsWith(" book");
            boolean own = cat.isClassBook(cls, id);
            castsFromAny |= own;
            books[id] = anyBooks[id] && own;
            if (own) {
                unthrowable[id] = false;
                if (copies[id] <= 1) droppable[id] = false;
            }
        }
        if (!castsFromAny) books = anyBooks;

        String ammoType = launcherAmmoType(s);
        boolean[] matchingQuiver = new boolean[n];
        if (ammoType != null) {
            for (int id = 0; id < n; id++) {
                if (quiver[id] && ammoType.equals(cat.type(id))) matchingQuiver[id] = true;
            }
        }
        boolean[] fireable = withSubstitutes(matchingQuiver);
        boolean hasFireable = false;
        for (boolean f : fireable) {
            if (f) { hasFireable = true; break; }
        }
        boolean store = inStore(s);
        return new Available(store, pack, inv, usable, wearable, books, anyBooks, unthrowable, droppable, quiver,
                fireable, wearableQuiver, spells, waitsForCommand(s), hasFireable, !store && hasWhiteStudy(s));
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
        /** True where a slot holds any item (including ones ItemCatalog could not recognise). */
        final boolean[] invOccupied = new boolean[128];
        final boolean[] quiverOccupied = new boolean[10];
        /** Stack size by inventory letter (0 where there is no item). */
        final int[] count = new int[128];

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
                if (r.charAt(1) == ')' && c < 128 && Character.isLetter(c)) {
                    p.invOccupied[c] = true;
                    p.inventory[c] = cat.parse(r.substring(3));
                    p.count[c] = stackSize(r.substring(3));
                }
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
                if (colon > 0) {
                    p.quiverOccupied[c - '0'] = true;
                    p.quiver[c - '0'] = cat.parse(r.substring(colon + 2));
                }
            }
            return p;
        }

        /** True if the inventory letter or quiver digit holds any item (recognised or not). */
        public boolean occupied(Source src, int key) {
            if (src == Source.QUIVER) return key >= '0' && key <= '9' && quiverOccupied[key - '0'];
            return key > 0 && key < 128 && invOccupied[key];
        }

        /** "5 Potions ..." is 5; "a Potion ...", "the Phial ..." and anything else 1. */
        static int stackSize(String description) {
            String d = description.strip();
            int i = 0;
            while (i < d.length() && Character.isDigit(d.charAt(i))) i++;
            return i > 0 && i < d.length() && d.charAt(i) == ' ' ? Integer.parseInt(d.substring(0, i)) : 1;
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

        /** All letters or quiver digits matching this item kind, in pack order. */
        public List<Integer> findAll(Source src, int id) {
            List<Integer> out = new ArrayList<>();
            if (src == Source.QUIVER) {
                for (int i = 0; i < quiver.length; i++) if (quiver[i] == id) out.add('0' + i);
                return out;
            }
            for (int c = 'a'; c <= 'z'; c++) if (inventory[c] == id) out.add(c);
            for (int c = 'A'; c <= 'Z'; c++) if (inventory[c] == id) out.add(c);
            return out;
        }
    }
}
