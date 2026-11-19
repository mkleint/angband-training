package angband.training.bc;

import angband.training.Keys;
import angband.training.items.ItemActions;
import angband.training.items.ItemCatalog;

/**
 * Maps the Borg's keycodes to model tokens and back. An action is the sequence of keys the
 * Borg queued for one decision, followed by its queued direction (if any) and EOS.
 *
 * <p>Item selections are item tokens rather than letters (see {@link ItemActions}): one token
 * per item kind in {@link ItemCatalog}, after the key tokens.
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
    /** First item token; key tokens are below it. */
    public static final int ITEM_TOKEN_BASE = ENTER_TOKEN + SPECIAL_KEYS.length; // 107
    public static final int ITEMS = ItemCatalog.get().size();
    public static final int VOCAB = ITEM_TOKEN_BASE + ITEMS;

    /** Maximum tokens per action including EOS; covers ~99.9% of Borg decisions. */
    public static final int MAX_LEN = 32;

    private ActionCodec() {
    }

    /** Token for a keycode or item symbol, UNK if there is none. */
    public static int tokenOf(int keycode) {
        if (ItemActions.isItem(keycode)) {
            int id = ItemActions.itemId(keycode);
            return id < ITEMS ? ITEM_TOKEN_BASE + id : UNK;
        }
        if (keycode >= ASCII_FIRST && keycode <= ASCII_LAST) return ASCII_BASE + keycode - ASCII_FIRST;
        for (int i = 0; i < SPECIAL_KEYS.length; i++) {
            if (SPECIAL_KEYS[i] == keycode) return ENTER_TOKEN + i;
        }
        return UNK;
    }

    /** Keycode or item symbol for a token, or -1 for PAD/BOS/EOS/UNK. */
    public static int keyOf(int token) {
        if (token >= ASCII_BASE && token < ENTER_TOKEN) return ASCII_FIRST + token - ASCII_BASE;
        if (token >= ENTER_TOKEN && token < ITEM_TOKEN_BASE) return SPECIAL_KEYS[token - ENTER_TOKEN];
        if (token >= ITEM_TOKEN_BASE && token < VOCAB) return ItemActions.symbol(token - ITEM_TOKEN_BASE);
        return -1;
    }

    public static boolean isItemToken(int token) {
        return token >= ITEM_TOKEN_BASE && token < VOCAB;
    }

    /**
     * Writes the action's tokens followed by EOS into out[off..off+MAX_LEN), padding with PAD.
     * Keys may contain item symbols.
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

    /** Keycodes / item symbols of the tokens in tokens[off..off+MAX_LEN) up to the first EOS or PAD. */
    public static int[] decode(int[] tokens, int off) {
        int n = 0;
        while (n < MAX_LEN && tokens[off + n] != EOS && tokens[off + n] != PAD) n++;
        int[] keys = new int[n];
        for (int i = 0; i < n; i++) keys[i] = keyOf(tokens[off + i]);
        return keys;
    }

    public static String describe(int[] keys) {
        return ItemActions.describe(keys);
    }
}
