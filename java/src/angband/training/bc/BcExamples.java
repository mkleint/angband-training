package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.TraceReader;
import angband.training.TraceReader.Record;
import angband.training.items.ItemActions;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

/**
 * Writes documentation examples: a few Borg decisions picked from traces, each shown as captured
 * (screen, colours, status values, keys) and as encoded for training (the {@link Batch} arrays
 * the model receives). Output: one Markdown file per example, an index and a coloured HTML view.
 *
 * <p>Usage: BcExamples [--out docs/examples] [--limit 2000000] traces-or-dirs...
 * <br>{@code --limit} is the number of records read per file before moving to the next one.
 */
public final class BcExamples {

    private static final String[] STAT_NAMES = {"depth", "max_depth", "lev", "max_lev", "exp", "max_exp",
        "chp", "mhp", "csp", "msp", "au", "turn", "food", "race", "class", "is_dead"};
    static final String[] FEATURE_NAMES = {"depth/50", "max_depth/50", "lev/50", "max_lev/50",
        "log1p(exp)/16", "log1p(max_exp)/16", "chp/mhp (-1..1)", "log1p(mhp)/8", "csp/msp (0..1)",
        "log1p(msp)/8", "log1p(au)/16", "food/20000 (0..2)", "is_dead", "has_@", "caster (msp>0)",
        "poisoned", "cut_severity", "stun_severity", "blind", "confused", "afraid", "paralyzed",
        "halluc", "amnesiac", "speed/20", "recall", "study_ready", "dtrap", "ac/100", "mon_hp_bar",
        "hunger_severity", "lf_known", "lf_danger", "lf_stuff",
        "delta_hp", "delta_sp", "delta_depth", "cursor_on_@",
        "los_breeders", "floor_max_breeders", "floor_poison_breeder"};
    /** Angband colour letters (z-color.h), index = attr. */
    private static final String COLOUR_LETTERS = "dwsorgbuDWPyRGBUpvtmYiTVIMzZ";
    private static final String[] COLOUR_NAMES = {"dark", "white", "slate", "orange", "red", "green", "blue",
        "umber", "light dark", "light white", "light purple", "yellow", "light red", "light green", "light blue",
        "light umber", "purple", "violet", "teal", "mud", "light yellow", "magenta", "light teal",
        "light violet", "light pink", "mustard", "blue slate", "deep light blue", "shade"};
    /** RGB of angband_color_table (z-color.c). */
    private static final int[] COLOUR_RGB = {0x000000, 0xffffff, 0x808080, 0xff8000, 0xc00000, 0x008040,
        0x0040ff, 0x804000, 0x606060, 0xc0c0c0, 0xff00ff, 0xffff00, 0xff4040, 0x00ff00, 0x00ffff, 0xc08040,
        0x900090, 0x9020ff, 0x00a0a0, 0x6c6c30, 0xffff90, 0xff00a0, 0x20ffdc, 0xb8a8ff, 0xff8080, 0xb4b400,
        0xa0c0d0, 0x00b0ff, 0x282828};

    /** An example to look for: the first record (after {@code after} matches) that passes the test. */
    private record Category(String name, String title, String why, int after, Predicate<Ctx> test) {
    }

    /** A record plus what the selector needs to know about it. */
    private record Ctx(Record r, boolean newLife, int[] at, int actionLen) {
        Snapshot s() {
            return r.snapshot();
        }

        boolean onlyDigit() {
            return r.keys().length == 1 && r.keys()[0] >= '1' && r.keys()[0] <= '9' && r.queuedDirection() == 0;
        }

        boolean monsterNear() {
            if (at == null) return false;
            for (int y = Math.max(ObservationEncoder.MAP_TOP, at[1] - 4); y <= Math.min(ObservationEncoder.MAP_BOTTOM, at[1] + 4); y++) {
                for (int x = Math.max(ObservationEncoder.MAP_LEFT, at[0] - 6); x < Math.min(Snapshot.COLS, at[0] + 7); x++) {
                    char c = s().charAt(x, y);
                    if ((x != at[0] || y != at[1]) && Character.isLetter(c)) return true;
                }
            }
            return false;
        }
    }

    private record Picked(Category cat, Path file, Record rec, boolean reset) {
    }

    private static List<Category> categories() {
        List<Category> c = new ArrayList<>();
        c.add(new Category("town-walk", "Walking in town",
                "The most common kind of decision: one movement digit on the town level.", 500,
                x -> x.s().stat(Snapshot.DEPTH) == 0 && x.at != null && x.onlyDigit() && !x.s().isDead()));
        c.add(new Category("dungeon-monster", "Dungeon level with a monster nearby",
                "A dungeon screen with a monster letter within a few squares of `@`; the Borg steps once.", 200,
                x -> x.s().stat(Snapshot.DEPTH) >= 3 && x.at != null && x.onlyDigit() && x.monsterNear()
                        && !x.s().isDead() && x.s().row(0).isBlank()));
        c.add(new Category("item-command", "Multi-key command (command + item)",
                "A command key followed by an item choice, e.g. quaff or read. The whole sequence is one action.", 20,
                x -> x.at != null && x.r.keys().length >= 2 && "qrEFzauw".indexOf(x.r.keys()[0]) >= 0
                        && x.actionLen > 0 && !x.s().isDead() && !x.s().panelRow(Snapshot.INVEN, 1).isBlank()));
        c.add(new Category("queued-direction", "Action with a queued direction",
                "The Borg queued a direction that the game reads at the direction prompt; it is appended as the last key.", 20,
                x -> x.r.queuedDirection() != 0 && x.actionLen > 0 && !x.s().isDead()));
        c.add(new Category("menu-no-player", "Store or menu screen (no `@`)",
                "No `@` in the map area: the crop is all padding and has_@ is 0.", 20,
                x -> x.at == null && !x.s().isDead() && x.actionLen > 0));
        c.add(new Category("ranged-attack", "Targeting and firing",
                "A long action: the Borg moves the targeting cursor (`*`, `p`, directions) and then fires or throws.", 0,
                x -> x.actionLen >= 10 && x.r.keys()[0] == '*' && x.at != null && !x.s().isDead()));
        c.add(new Category("cast-spell", "Casting a spell",
                "`m`, the spell book (an item token) and the spell's letter; the spells panel lists the class's "
                        + "spells with the book's inventory letter, spell letter, level, mana, fail rate and status.", 20,
                x -> x.at != null && x.actionLen > 0 && !x.s().isDead() && x.r.keys().length >= 3
                        && x.r.keys()[0] == 'm' && Character.isLetter(x.r.keys()[2])
                        && x.s().stat(Snapshot.DEPTH) > 0));
        c.add(new Category("rejected-action", "Action too long for the decoder",
                "More than 31 keys: rejected by ActionCodec, so the step is masked out of the loss.", 0,
                x -> x.actionLen < 0));
        c.add(new Category("new-character", "First decision of a new character",
                "`life` changed, so `reset` = 1 and the LSTM state is zeroed before this step.", 1,
                x -> x.newLife));
        return c;
    }

    public static void main(String[] args) throws IOException {
        Path out = Path.of("docs/examples");
        long limit = 2_000_000;
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out" -> out = Path.of(args[++i]);
                case "--limit" -> limit = Long.parseLong(args[++i]);
                default -> roots.add(Path.of(args[i]));
            }
        }
        List<Path> files = BatchLoader.findTraces(roots);
        if (files.isEmpty()) {
            System.err.println("usage: BcExamples [--out dir] [--limit records-per-file] traces-or-dirs...");
            System.exit(2);
        }

        List<Category> cats = categories();
        Map<String, Picked> picked = new LinkedHashMap<>();
        Map<String, Integer> seen = new LinkedHashMap<>();
        int[] buf = new int[ActionCodec.MAX_LEN];
        for (Path f : files) {
            if (picked.size() == cats.size()) break;
            System.out.println("scanning " + f);
            try (TraceReader r = new TraceReader(f)) {
                long lastLife = -1, n = 0;
                for (Record rec : r) {
                    if (n++ >= limit || picked.size() == cats.size()) break;
                    boolean newLife = lastLife >= 0 && rec.life() != lastLife;
                    boolean reset = lastLife < 0 || newLife;
                    lastLife = rec.life();
                    Ctx ctx = new Ctx(rec, newLife, ObservationEncoder.findPlayer(rec.snapshot()),
                            ActionCodec.encode(ItemActions.symbolize(rec.snapshot(), rec.keys()), rec.queuedDirection(), buf, 0));
                    for (Category c : cats) {
                        if (picked.containsKey(c.name) || !c.test.test(ctx)) continue;
                        int k = seen.merge(c.name, 1, Integer::sum);
                        if (k > c.after) picked.put(c.name, new Picked(c, f, rec, reset));
                    }
                }
            }
        }

        Files.createDirectories(out);
        List<String> written = new ArrayList<>();
        StringBuilder html = new StringBuilder(htmlHead());
        int no = 1;
        for (Category c : cats) {
            Picked p = picked.get(c.name);
            if (p == null) {
                System.out.println("not found: " + c.name);
                continue;
            }
            String name = String.format("%02d-%s", no++, c.name);
            Files.writeString(out.resolve(name + ".md"), markdown(p, name));
            html.append(htmlExample(p, name));
            written.add(name);
            System.out.println("wrote " + name);
        }
        html.append("</body></html>\n");
        Files.writeString(out.resolve("screens.html"), html);
        Files.writeString(out.resolve("README.md"), index(written, picked));
    }

    // ---------------------------------------------------------------- Markdown

    private static String markdown(Picked p, String name) {
        Record r = p.rec;
        Snapshot s = r.snapshot();
        Batch b = new Batch(1, 1);
        int n = BatchLoader.encodeStep(r, p.reset, b, 0);
        int C = ObservationEncoder.CROP;
        int[] at = ObservationEncoder.findPlayer(s);

        StringBuilder md = new StringBuilder();
        md.append("# ").append(p.cat.title).append("\n\n").append(p.cat.why).append("\n\n");
        md.append("Source: `").append(p.file.getParent().getFileName()).append('/').append(p.file.getFileName())
                .append("`, seq ").append(r.seq()).append(", life ").append(r.life())
                .append(". Coloured screen: [screens.html](screens.html#").append(name).append(").\n\n");

        md.append("## 1. As captured (trace record)\n\n");
        md.append("### Screen (24 × 80 characters)\n\n");
        md.append("Cursor at x=").append(s.cursorX()).append(", y=").append(s.cursorY()).append(".\n\n");
        md.append("```text\n").append(ruler()).append(screenText(s)).append("```\n\n");

        md.append("### Colours (attr per cell)\n\n");
        md.append("One letter per cell using Angband's colour letters (see the [index](README.md#colours)); "
                + "blank where the cell is a space.\n\n");
        md.append("```text\n").append(ruler());
        for (int y = 0; y < Snapshot.ROWS; y++) {
            StringBuilder row = new StringBuilder(String.format("%2d|", y));
            for (int x = 0; x < Snapshot.COLS; x++) {
                int a = s.attrAt(x, y);
                row.append(s.charAt(x, y) == ' ' ? ' ' : a < COLOUR_LETTERS.length() ? COLOUR_LETTERS.charAt(a) : '?');
            }
            md.append(row.toString().stripTrailing()).append('\n');
        }
        md.append("```\n\n");

        md.append("### Panels (sub-windows, 24 × 80 each)\n\n");
        md.append("Off-screen windows the headless frontend keeps up to date; trailing blank rows are omitted. "
                + "Their colours are in [screens.html](screens.html#").append(name).append(").\n\n");
        for (int q = 0; q < Snapshot.PANELS; q++) {
            md.append("**").append(Snapshot.PANEL_NAMES[q]).append("**\n\n```text\n");
            int rows = panelRows(s, q);
            for (int y = 0; y < rows; y++) {
                md.append(String.format("%2d|", y)).append(s.panelRow(q, y).stripTrailing()).append('\n');
            }
            if (rows == 0) md.append("(blank)\n");
            md.append("```\n\n");
        }

        md.append("### Status values (i32 stats[16])\n\n| # | name | value |\n|---:|---|---:|\n");
        for (int i = 0; i < Snapshot.NSTATS; i++) {
            md.append("| ").append(i).append(" | ").append(STAT_NAMES[i]).append(" | ").append(s.stat(i)).append(" |\n");
        }

        md.append("\n### Keys the Borg queued\n\n");
        md.append("| | keycodes | readable |\n|---|---|---|\n");
        md.append("| keys[").append(r.keys().length).append("] | `").append(codes(r.keys())).append("` | ")
                .append(code(ActionCodec.describe(r.keys()))).append(" |\n");
        md.append("| queued_direction | `").append(r.queuedDirection()).append("` | ")
                .append(r.queuedDirection() == 0 ? "(none)" : code(Keys.describe(r.queuedDirection()))).append(" |\n");
        int[] symbolic = ItemActions.symbolize(s, r.keys());
        if (symbolic != r.keys()) {
            md.append("| with item tokens | | ").append(code(ActionCodec.describe(symbolic))).append(" |\n");
        }
        md.append('\n');

        md.append("## 2. As fed into training (`Batch` / `BatchTensors`, one step)\n\n");
        md.append("Encoded with `BatchLoader.encodeStep` (the same code the trainer uses). In a batch every "
                + "array gets two leading dimensions `[B lanes, T steps]`.\n\n");

        md.append("### `reset`, `actionMask`\n\n");
        md.append("- `reset` = ").append((int) b.reset[0])
                .append(p.reset ? " (first record of the file or a new character: LSTM state is zeroed)" : " (LSTM state carries over from the previous step)")
                .append("\n- `actionMask` = ").append((int) b.actionMask[0]);
        if (b.actionMask[0] == 0) {
            md.append(s.isDead() ? " (character is dead: no loss on this step)" : " (action rejected by ActionCodec: no loss on this step)");
        }
        md.append("\n\n");

        md.append("### `actionIn` / `actionOut` (INT64 [32])\n\n");
        md.append("Action length incl. EOS: ").append(n < 0 ? "rejected (" + (r.keys().length + (r.queuedDirection() != 0 ? 1 : 0) + 1) + " > 32)" : String.valueOf(n))
                .append(". Tokens: PAD 0, BOS 1, EOS 2, UNK 3, ASCII 0x20..0x7E → 4..98, Enter 99, Esc 100, Tab 101, BS 102, arrows 103..106, "
                + "item kinds " + ActionCodec.ITEM_TOKEN_BASE + ".." + (ActionCodec.VOCAB - 1)
                + " (an inventory letter or quiver digit becomes the token of the item's kind).\n\n");
        md.append("| pos | actionIn | | actionOut | |\n|---:|---:|---|---:|---|\n");
        int shown = Math.max(1, Math.min(ActionCodec.MAX_LEN, (n < 0 ? 0 : n) + 1));
        for (int k = 0; k < shown; k++) {
            md.append("| ").append(k).append(" | ").append(b.actionIn[k]).append(" | ").append(tokenName(b.actionIn[k]))
                    .append(" | ").append(b.actionOut[k]).append(" | ").append(tokenName(b.actionOut[k])).append(" |\n");
        }
        if (shown < ActionCodec.MAX_LEN) md.append("| ").append(shown).append("..31 | 0 | PAD | 0 | PAD |\n");
        md.append('\n');

        md.append("### `stats` (FLOAT32 [" + ObservationEncoder.STATS + "])\n\n| # | feature | value |\n|---:|---|---:|\n");
        for (int i = 0; i < ObservationEncoder.STATS; i++) {
            md.append("| ").append(i).append(" | ").append(FEATURE_NAMES[i]).append(" | ")
                    .append(String.format("%.4f", b.stats[i])).append(" |\n");
        }
        md.append("\n### `race`, `class` (INT64 ids for embeddings)\n\n- `race` = ").append(b.race[0])
                .append("\n- `class` = ").append(b.cls[0]).append("\n\n");

        md.append("### `cropChars` / `cropAttrs` (INT64 [21, 21])\n\n");
        md.append(at == null ? "No `@` found in the map area, so the whole crop is padding.\n\n"
                : "Centred on `@` at x=" + at[0] + ", y=" + at[1] + " (centre cell is row 10, col 10). "
                        + "Cells outside the map area (rows 1–22, cols ≥ 13) are padding.\n\n");
        md.append("Decoded view (`░` = pad, `?` = non-ASCII):\n\n```text\n");
        for (int y = 0; y < C; y++) {
            StringBuilder row = new StringBuilder();
            for (int x = 0; x < C; x++) row.append(charGlyph(b.cropChars[y * C + x]));
            md.append(row).append('\n');
        }
        md.append("```\n\n<details><summary>cropChars ids (char − 0x20; 95 = other, 96 = pad)</summary>\n\n```text\n")
                .append(idGrid(b.cropChars, C, C)).append("```\n</details>\n\n")
                .append("<details><summary>cropAttrs ids (colour index; 30 = other, 31 = pad)</summary>\n\n```text\n")
                .append(idGrid(b.cropAttrs, C, C)).append("```\n</details>\n\n");

        md.append("### `screenChars` / `screenAttrs` (INT64 [24, 80])\n\n");
        md.append("The whole screen, same id scheme as the crop (no padding inside the screen).\n\n");
        md.append("<details><summary>screenChars ids</summary>\n\n```text\n")
                .append(idGrid(b.screenChars, Snapshot.ROWS, Snapshot.COLS)).append("```\n</details>\n\n")
                .append("<details><summary>screenAttrs ids</summary>\n\n```text\n")
                .append(idGrid(b.screenAttrs, Snapshot.ROWS, Snapshot.COLS)).append("```\n</details>\n\n");

        md.append("### `fullPanelChars` / `fullPanelAttrs` (INT64 [Uf, 24, 80]), `fullPanelIndex` (INT64 [3])\n\n");
        md.append("A batch stores each distinct full-width panel (inventory, equipment, monster list) once and "
                + "`fullPanelIndex` points to them; here `fullPanelIndex` = ")
                .append(java.util.Arrays.toString(java.util.Arrays.copyOf(b.fullPanelIndex, ObservationEncoder.FULL_PANELS)))
                .append(". The spells panel is unpacked into 48 half-width entries (`[Us, 48, 40]`, `spellPanelIndex` = ")
                .append(b.spellPanelIndex[0]).append(").\n\n");
        for (int q = 0; q < ObservationEncoder.FULL_PANELS; q++) {
            int rows = panelRows(s, q), off = b.fullPanelIndex[q] * Snapshot.CELLS;
            if (rows == 0) continue;
            byte[] pc = java.util.Arrays.copyOfRange(b.fullPanelChars, off, off + rows * Snapshot.COLS);
            byte[] pa = java.util.Arrays.copyOfRange(b.fullPanelAttrs, off, off + rows * Snapshot.COLS);
            md.append("<details><summary>fullPanelChars[").append(q).append("] ids (").append(Snapshot.PANEL_NAMES[q])
                    .append(")</summary>\n\n```text\n").append(idGrid(pc, rows, Snapshot.COLS)).append("```\n</details>\n\n")
                    .append("<details><summary>fullPanelAttrs[").append(q).append("] ids (").append(Snapshot.PANEL_NAMES[q])
                    .append(")</summary>\n\n```text\n").append(idGrid(pa, rows, Snapshot.COLS)).append("```\n</details>\n\n");
        }
        return md.toString();
    }

    private static String index(List<String> written, Map<String, Picked> picked) {
        StringBuilder md = new StringBuilder();
        md.append("# Data examples: from Angband screen to training input\n\n");
        md.append("Generated by `angband.training.bc.BcExamples` from Borg traces. Each example shows one Borg "
                + "decision twice:\n\n"
                + "1. **As captured**: the trace record written by `src/borg/borg-trace.c` "
                + "(screen characters, colours, cursor, the inventory / equipment / monster list / spells panels, "
                + "16 status values, the keys the Borg queued).\n"
                + "2. **As fed into training**: the arrays `BatchLoader` builds for that step "
                + "(`ObservationEncoder` + `ActionCodec`), which `BatchTensors` turns into DJL tensors.\n\n"
                + "[screens.html](screens.html) shows all screens in colour (open it in a browser).\n\n");
        md.append("Note: examples are taken from the raw traces; the trainer additionally drops runs of more "
                + "than 200 decisions with a frozen game turn (`FrozenTurnFilter`).\n\n");
        md.append("| example | what it shows | keys |\n|---|---|---|\n");
        for (String w : written) {
            Picked p = picked.get(w.substring(3));
            String keys = ActionCodec.describe(p.rec.keys())
                    + (p.rec.queuedDirection() != 0 ? " + dir " + Keys.describe(p.rec.queuedDirection()) : "");
            md.append("| [").append(p.cat.title).append("](").append(w).append(".md) | ")
                    .append(p.cat.why.replace("|", "\\|")).append(" | ").append(code(keys)).append(" |\n");
        }
        md.append("\n## Tensors per step\n\n"
                + "| name | type | shape | content |\n|---|---|---|---|\n"
                + "| screenChars | INT64 | [24, 80] | char ids: ASCII 0x20..0x7E → 0..94, other 95 |\n"
                + "| screenAttrs | INT64 | [24, 80] | Angband colour index 0..28, other 30 |\n"
                + "| panelChars | INT64 | [U, 24, 80] per batch | distinct panels of the batch; ids as screenChars |\n"
                + "| panelAttrs | INT64 | [U, 24, 80] per batch | colours of those panels |\n"
                + "| panelIndex | INT64 | [4] | inventory, equipment, monster list, spells of this step, as indices into panelChars |\n"
                + "| cropChars | INT64 | [21, 21] | map crop around `@`, pad 96 |\n"
                + "| cropAttrs | INT64 | [21, 21] | colours of the crop, pad 31 |\n"
                + "| stats | FLOAT32 | [15] | normalised status values |\n"
                + "| race, class | INT64 | [] | ids for embeddings (0..15) |\n"
                + "| actionIn | INT64 | [32] | BOS + action tokens (teacher forcing) |\n"
                + "| actionOut | INT64 | [32] | action tokens + EOS + PAD |\n"
                + "| actionMask | FLOAT32 | [] | 1 = train on this action |\n"
                + "| reset | FLOAT32 | [] | 1 = zero the LSTM state first |\n\n");
        md.append("## Colours\n\n| attr | letter | name |\n|---:|---|---|\n");
        for (int i = 0; i < COLOUR_NAMES.length; i++) {
            md.append("| ").append(i).append(" | ")
                    .append(i < COLOUR_LETTERS.length() ? "`" + COLOUR_LETTERS.charAt(i) + "`" : "(none)").append(" | ")
                    .append(COLOUR_NAMES[i]).append(" |\n");
        }
        md.append("\n## Regenerating\n\n```sh\nmvn -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt\n"
                + "java -cp \"target/classes:$(cat target/cp.txt)\" angband.training.bc.BcExamples --out docs/examples data\n```\n");
        return md.toString();
    }

    // ---------------------------------------------------------------- HTML

    private static String htmlHead() {
        return "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Angband screen examples</title>\n"
                + "<style>body{background:#111;color:#ccc;font-family:sans-serif}"
                + "pre{background:#000;padding:8px;font:14px/1.15 Menlo,monospace;display:inline-block}"
                + ".cur{outline:1px solid #888}.crop{background:#222}</style></head><body>\n"
                + "<h1>Angband screen examples</h1><p>Screens as captured, in Angband colours. "
                + "The shaded box is the 21×21 crop fed to the model; the outlined cell is the cursor. "
                + "Details in the Markdown files next to this one.</p>\n";
    }

    private static String htmlExample(Picked p, String name) {
        Snapshot s = p.rec.snapshot();
        int[] at = ObservationEncoder.findPlayer(s);
        int half = ObservationEncoder.CROP / 2;
        StringBuilder h = new StringBuilder();
        h.append("<h2 id=\"").append(name).append("\"><a href=\"").append(name).append(".md\">").append(name)
                .append("</a>: ").append(esc(p.cat.title)).append("</h2>\n<p>keys: <code>")
                .append(esc(ActionCodec.describe(p.rec.keys()))).append("</code>");
        if (p.rec.queuedDirection() != 0) h.append(" + direction <code>").append(esc(Keys.describe(p.rec.queuedDirection()))).append("</code>");
        h.append("</p>\n<pre>");
        for (int y = 0; y < Snapshot.ROWS; y++) {
            for (int x = 0; x < Snapshot.COLS; x++) {
                int a = s.attrAt(x, y);
                int rgb = a < COLOUR_RGB.length ? COLOUR_RGB[a] : 0xff00ff;
                boolean crop = at != null && Math.abs(x - at[0]) <= half && Math.abs(y - at[1]) <= half
                        && y >= ObservationEncoder.MAP_TOP && y <= ObservationEncoder.MAP_BOTTOM && x >= ObservationEncoder.MAP_LEFT;
                StringBuilder cls = new StringBuilder();
                if (crop) cls.append("crop ");
                if (x == s.cursorX() && y == s.cursorY()) cls.append("cur");
                h.append("<span");
                if (cls.length() > 0) h.append(" class=\"").append(cls.toString().trim()).append('"');
                h.append(String.format(" style=\"color:#%06x\">", rgb)).append(esc(String.valueOf(s.charAt(x, y)))).append("</span>");
            }
            h.append('\n');
        }
        h.append("</pre>\n");
        for (int q = 0; q < Snapshot.PANELS; q++) {
            int rows = panelRows(s, q);
            h.append("<h3>").append(Snapshot.PANEL_NAMES[q]).append("</h3>\n<pre>");
            if (rows == 0) h.append("(blank)");
            for (int y = 0; y < rows; y++) {
                for (int x = 0; x < Snapshot.COLS; x++) {
                    int a = s.panelAttrAt(q, x, y);
                    int rgb = a < COLOUR_RGB.length ? COLOUR_RGB[a] : 0xff00ff;
                    h.append(String.format("<span style=\"color:#%06x\">", rgb))
                            .append(esc(String.valueOf(s.panelCharAt(q, x, y)))).append("</span>");
                }
                h.append('\n');
            }
            h.append("</pre>\n");
        }
        return h.toString();
    }

    // ---------------------------------------------------------------- helpers

    private static String ruler() {
        StringBuilder a = new StringBuilder("   "), b = new StringBuilder("   ");
        for (int x = 0; x < Snapshot.COLS; x++) {
            a.append(x % 10 == 0 ? (char) ('0' + x / 10) : ' ');
            b.append((char) ('0' + x % 10));
        }
        return a + "\n" + b + "\n";
    }

    private static String screenText(Snapshot s) {
        StringBuilder sb = new StringBuilder();
        for (int y = 0; y < Snapshot.ROWS; y++) {
            sb.append(String.format("%2d|", y)).append(s.row(y).stripTrailing()).append('\n');
        }
        return sb.toString();
    }

    /** Number of rows up to and including the panel's last non-blank row. */
    private static int panelRows(Snapshot s, int p) {
        for (int y = Snapshot.ROWS - 1; y >= 0; y--) {
            if (!s.panelRow(p, y).isBlank()) return y + 1;
        }
        return 0;
    }

    private static String idGrid(byte[] ids, int rows, int cols) {
        StringBuilder sb = new StringBuilder();
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                if (x > 0) sb.append(' ');
                sb.append(String.format("%2d", ids[y * cols + x]));
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    private static char charGlyph(int id) {
        if (id == ObservationEncoder.CHAR_PAD) return '░';
        if (id == ObservationEncoder.CHAR_OTHER) return '?';
        return (char) (id + 0x20);
    }

    private static String codes(int[] keys) {
        StringBuilder sb = new StringBuilder();
        for (int k : keys) {
            if (sb.length() > 0) sb.append(' ');
            sb.append(k);
        }
        return sb.length() == 0 ? "(none)" : sb.toString();
    }

    private static String tokenName(int t) {
        return switch (t) {
            case ActionCodec.PAD -> "PAD";
            case ActionCodec.BOS -> "BOS";
            case ActionCodec.EOS -> "EOS";
            case ActionCodec.UNK -> "UNK";
            default -> {
                yield code(ItemActions.describe(ActionCodec.keyOf(t)));
            }
        };
    }

    /** Markdown code span that is safe inside a table cell. */
    private static String code(String s) {
        String body = s.replace("|", "\\|");
        return body.contains("`") ? "`` " + body + " ``" : "`" + body + "`";
    }

    private static String esc(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
