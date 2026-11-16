package angband.training.bc;

import angband.training.Keys;

/**
 * Maps the Borg's keycodes to model tokens and back. An action is the sequence of keys the
 * Borg queued for one decision, followed by its queued direction (if any) and EOS.
 */
public final class ActionCodec {
    public static final int PAD = 0, BOS = 1, EOS = 2, UNK = 3;
    private static final int ASCII_FIRST = 0x20, ASCII_LAST = 0x7E;
    private static final int ASCII_BASE = 4;
    private static final int ENTER_TOKEN = ASCII_BASE + (ASCII_LAST - ASCII_FIRST + 1); // 99
    private static final int[] SPECIAL_KEYS = {
        Keys.ENTER, Keys.ESCAPE, Keys.TAB, Keys.BACKSPACE,
        Keys.ARROW_DOWN, Keys.ARROW_LEFT, Keys.ARROW_RIGHT, Keys.ARROW_UP,
    };
    public static final int VOCAB = ENTER_TOKEN + SPECIAL_KEYS.length; // 107

    /** Maximum tokens per action including EOS; covers ~99.9% of Borg decisions. */
    public static final int MAX_LEN = 32;

    private ActionCodec() {
    }

    public static int tokenOf(int keycode) {
        if (keycode >= ASCII_FIRST && keycode <= ASCII_LAST) return ASCII_BASE + keycode - ASCII_FIRST;
        for (int i = 0; i < SPECIAL_KEYS.length; i++) {
            if (SPECIAL_KEYS[i] == keycode) return ENTER_TOKEN + i;
        }
        return UNK;
    }

    /** Keycode for a key token, or -1 for PAD/BOS/EOS/UNK. */
    public static int keyOf(int token) {
        if (token >= ASCII_BASE && token < ENTER_TOKEN) return ASCII_FIRST + token - ASCII_BASE;
        if (token >= ENTER_TOKEN && token < VOCAB) return SPECIAL_KEYS[token - ENTER_TOKEN];
        return -1;
    }

    /**
     * Writes the action's tokens followed by EOS into out[off..off+MAX_LEN), padding with PAD.
     *
     * @return number of tokens including EOS, or -1 if the action is longer than MAX_LEN or
     *         contains an unknown key (out is then all PAD)
     */
    public static int encode(int[] keys, int queuedDirection, int[] out, int off) {
        java.util.Arrays.fill(out, off, off + MAX_LEN, PAD);
        int n = keys.length + (queuedDirection != 0 ? 1 : 0) + 1;
        if (n > MAX_LEN) return -1;
        int p = off;
        for (int k : keys) {
            int t = tokenOf(k);
            if (t == UNK) {
                java.util.Arrays.fill(out, off, off + MAX_LEN, PAD);
                return -1;
            }
            out[p++] = t;
        }
        if (queuedDirection != 0) {
            int t = tokenOf(queuedDirection);
            if (t == UNK) {
                java.util.Arrays.fill(out, off, off + MAX_LEN, PAD);
                return -1;
            }
            out[p++] = t;
        }
        out[p] = EOS;
        return n;
    }

    /** Keycodes of the tokens in tokens[off..off+MAX_LEN) up to the first EOS or PAD. */
    public static int[] decode(int[] tokens, int off) {
        int n = 0;
        while (n < MAX_LEN && tokens[off + n] != EOS && tokens[off + n] != PAD) n++;
        int[] keys = new int[n];
        for (int i = 0; i < n; i++) keys[i] = keyOf(tokens[off + i]);
        return keys;
    }

    public static String describe(int[] keys) {
        StringBuilder sb = new StringBuilder();
        for (int k : keys) sb.append(k < 0 ? "<?>" : Keys.describe(k));
        return sb.toString();
    }
}
