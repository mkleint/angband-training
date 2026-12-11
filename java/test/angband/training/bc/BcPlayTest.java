package angband.training.bc;

import angband.training.Keys;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class BcPlayTest {

    private static int[] keys(String s) {
        return s.chars().map(c -> c == '\u009c' ? Keys.ENTER : c).toArray();
    }

    @Test
    void throwLetterFindsInventorySlotAfterThrowCommand() {
        assertEquals(6, BcPlay.throwLetter(keys("*p445vd5")));
        assertEquals(1, BcPlay.throwLetter(keys("vd5")));
        assertEquals(-1, BcPlay.throwLetter(keys("v|05")));
        assertEquals(-1, BcPlay.throwLetter(keys("qa")));
        assertEquals(8, BcPlay.throwLetter(keys("{dborg\u009cvd")));
    }
}
