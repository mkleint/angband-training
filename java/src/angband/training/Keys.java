package angband.training;

/**
 * Angband keycodes (angband/src/ui-event.h) and a readable description.
 */
public final class Keys {
    public static final int ARROW_DOWN = 0x80, ARROW_LEFT = 0x81, ARROW_RIGHT = 0x82, ARROW_UP = 0x83;
    public static final int ENTER = 0x9C;
    public static final int TAB = 0x9D;
    public static final int BACKSPACE = 0x9F;
    public static final int ESCAPE = 0xE000;

    private Keys() {
    }

    public static int ctrl(char c) {
        return c & 0x1F;
    }

    public static String describe(int code) {
        if (code == ESCAPE) return "<Esc>";
        if (code == ENTER) return "<Enter>";
        if (code == TAB) return "<Tab>";
        if (code == BACKSPACE) return "<BS>";
        if (code >= ARROW_DOWN && code <= ARROW_UP) return "<Arrow" + "DLRU".charAt(code - ARROW_DOWN) + ">";
        if (code > 0 && code < 0x20) return "^" + (char) (code + 0x40);
        if (code >= 0x20 && code < 0x7F) return String.valueOf((char) code);
        return String.format("<0x%X>", code);
    }
}
