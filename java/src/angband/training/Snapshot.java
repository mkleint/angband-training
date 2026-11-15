package angband.training;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * One screen + player status snapshot, matching angband/src/ui-snapshot.h.
 */
public final class Snapshot {
    public static final int ROWS = 24;
    public static final int COLS = 80;
    public static final int CELLS = ROWS * COLS;
    public static final int NSTATS = 16;
    public static final int BYTES = NSTATS * 4 + 2 * 2 + CELLS * 3;

    // Indices into stats(), see ui-snapshot.h
    public static final int DEPTH = 0, MAX_DEPTH = 1, LEV = 2, MAX_LEV = 3,
            EXP = 4, MAX_EXP = 5, CHP = 6, MHP = 7, CSP = 8, MSP = 9, AU = 10,
            TURN = 11, FOOD = 12, RACE = 13, CLASS = 14, IS_DEAD = 15;

    private final int[] stats;
    private final int cursorX, cursorY;
    private final char[] chars;
    private final byte[] attrs;

    private Snapshot(int[] stats, int cursorX, int cursorY, char[] chars, byte[] attrs) {
        this.stats = stats;
        this.cursorX = cursorX;
        this.cursorY = cursorY;
        this.chars = chars;
        this.attrs = attrs;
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
        return new Snapshot(stats, cx, cy, chars, attrs);
    }

    public static Snapshot read(byte[] data) {
        return read(ByteBuffer.wrap(data));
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
