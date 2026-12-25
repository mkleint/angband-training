package angband.training;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * One screen + panels + player status snapshot, matching angband/src/ui-snapshot.h.
 * Panels have the size of the screen. The first three are off-screen sub-windows (inventory,
 * equipment, monster list) and blank if the game had no such window; the spells panel is drawn
 * from the game state (see {@link angband.training.spells.SpellPanel} for its layout).
 */
public final class Snapshot {
    public static final int ROWS = 24;
    public static final int COLS = 80;
    public static final int CELLS = ROWS * COLS;
    public static final int NSTATS = 16;
    /** Panel indices, see ui-snapshot.h. */
    public static final int INVEN = 0, EQUIP = 1, MONLIST = 2, SPELLS = 3, PANELS = 4;
    public static final String[] PANEL_NAMES = {"inventory", "equipment", "monster list", "spells"};
    public static final int BYTES = NSTATS * 4 + 2 * 2 + (1 + PANELS) * CELLS * 3;

    // Indices into stats(), see ui-snapshot.h
    public static final int DEPTH = 0, MAX_DEPTH = 1, LEV = 2, MAX_LEV = 3,
            EXP = 4, MAX_EXP = 5, CHP = 6, MHP = 7, CSP = 8, MSP = 9, AU = 10,
            TURN = 11, FOOD = 12, RACE = 13, CLASS = 14, IS_DEAD = 15;

    private final int[] stats;
    private final int cursorX, cursorY;
    private final char[] chars;
    private final byte[] attrs;
    /** [PANELS * CELLS] */
    private final char[] panelChars;
    private final byte[] panelAttrs;

    private Snapshot(int[] stats, int cursorX, int cursorY, char[] chars, byte[] attrs,
            char[] panelChars, byte[] panelAttrs) {
        this.stats = stats;
        this.cursorX = cursorX;
        this.cursorY = cursorY;
        this.chars = chars;
        this.attrs = attrs;
        this.panelChars = panelChars;
        this.panelAttrs = panelAttrs;
    }

    /** Reads BYTES bytes from the buffer's current position. */
    public static Snapshot read(ByteBuffer b) {
        b.order(ByteOrder.LITTLE_ENDIAN);
        int[] stats = new int[NSTATS];
        for (int i = 0; i < NSTATS; i++) stats[i] = b.getInt();
        int cx = Short.toUnsignedInt(b.getShort());
        int cy = Short.toUnsignedInt(b.getShort());
        char[] chars = new char[CELLS];
        for (int i = 0; i < CELLS; i++) chars[i] = b.getChar();
        byte[] attrs = new byte[CELLS];
        b.get(attrs);
        char[] pchars = new char[PANELS * CELLS];
        for (int i = 0; i < pchars.length; i++) pchars[i] = b.getChar();
        byte[] pattrs = new byte[PANELS * CELLS];
        b.get(pattrs);
        return new Snapshot(stats, cx, cy, chars, attrs, pchars, pattrs);
    }

    public static Snapshot read(byte[] data) {
        return read(ByteBuffer.wrap(data));
    }

    /** Writes BYTES bytes to the buffer's current position in little-endian layout matching ui-snapshot.h. */
    public void write(ByteBuffer b) {
        b.order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < NSTATS; i++) b.putInt(stats[i]);
        b.putShort((short) cursorX);
        b.putShort((short) cursorY);
        for (int i = 0; i < CELLS; i++) b.putChar(chars[i]);
        b.put(attrs);
        for (int i = 0; i < panelChars.length; i++) b.putChar(panelChars[i]);
        b.put(panelAttrs);
    }

    public int stat(int index) { return stats[index]; }
    public int[] stats() { return stats.clone(); }
    public int cursorX() { return cursorX; }
    public int cursorY() { return cursorY; }
    public char charAt(int x, int y) { return chars[y * COLS + x]; }
    public int attrAt(int x, int y) { return Byte.toUnsignedInt(attrs[y * COLS + x]); }
    public char[] chars() { return chars.clone(); }
    public byte[] attrs() { return attrs.clone(); }
    public boolean isDead() { return stats[IS_DEAD] != 0; }
    public char panelCharAt(int panel, int x, int y) { return panelChars[panel * CELLS + y * COLS + x]; }
    public int panelAttrAt(int panel, int x, int y) { return Byte.toUnsignedInt(panelAttrs[panel * CELLS + y * COLS + x]); }

    public String panelRow(int panel, int y) {
        return new String(panelChars, panel * CELLS + y * COLS, COLS);
    }

    /** True if {@code panel}'s character grid equals {@code other}'s (zero allocation). */
    public boolean samePanelChars(int panel, Snapshot other) {
        if (other == null) return false;
        if (this == other) return true;
        int off = panel * CELLS;
        return Arrays.equals(panelChars, off, off + CELLS, other.panelChars, off, off + CELLS);
    }

    /** The panel's text, trailing blank lines removed. */
    public String panelText(int panel) {
        StringBuilder sb = new StringBuilder(CELLS + ROWS);
        for (int y = 0; y < ROWS; y++) sb.append(panelRow(panel, y).stripTrailing()).append('\n');
        return sb.toString().stripTrailing() + "\n";
    }

    public String row(int y) {
        return new String(chars, y * COLS, COLS);
    }

    public boolean contains(String text) {
        for (int y = 0; y < ROWS; y++) {
            if (row(y).contains(text)) return true;
        }
        return false;
    }

    public String text() {
        StringBuilder sb = new StringBuilder(CELLS + ROWS);
        for (int y = 0; y < ROWS; y++) sb.append(row(y).stripTrailing()).append('\n');
        return sb.toString();
    }
}
