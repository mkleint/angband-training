package angband.training.bc;

import angband.training.Keys;
import angband.training.Snapshot;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BcPlayTest {

    private static int[] keys(String s) {
        return s.chars().map(c -> c == '\u009c' ? Keys.ENTER : c).toArray();
    }

    private static Snapshot snapWithRow0(String row0) {
        ByteBuffer b = ByteBuffer.allocate(Snapshot.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < Snapshot.NSTATS; i++) b.putInt(0);
        b.putShort((short) 20);
        b.putShort((short) 5);
        for (int i = 0; i < Snapshot.CELLS; i++) {
            b.putChar(i < row0.length() ? row0.charAt(i) : ' ');
        }
        for (int i = 0; i < Snapshot.CELLS; i++) b.put((byte) 1);
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.putChar(' ');
        for (int i = 0; i < Snapshot.PANELS * Snapshot.CELLS; i++) b.put((byte) 1);
        b.flip();
        return Snapshot.read(b);
    }

    @Test
    void throwLetterFindsInventorySlotAfterThrowCommand() {
        assertEquals(6, BcPlay.throwLetter(keys("*p445vd5")));
        assertEquals(1, BcPlay.throwLetter(keys("vd5")));
        assertEquals(-1, BcPlay.throwLetter(keys("v|05")));
        assertEquals(-1, BcPlay.throwLetter(keys("qa")));
        assertEquals(8, BcPlay.throwLetter(keys("{dborg\u009cvd")));
    }

    @Test
    void gearMgmtCommandDetectsWieldAndTakeoff() {
        assertTrue(BcPlay.isGearMgmtCommand(keys("wp")));
        assertTrue(BcPlay.isGearMgmtCommand(keys("tf")));
        assertTrue(BcPlay.isGearMgmtCommand(new int[] {Keys.ESCAPE, 'w', 'a'}));
        assertFalse(BcPlay.isGearMgmtCommand(keys("qa")));
        assertFalse(BcPlay.isGearMgmtCommand(keys("6")));
        assertFalse(BcPlay.isGearMgmtCommand(new int[0]));
    }

    @Test
    void borgHousekeepingDetectsIgnoreAndUninscribe() {
        assertTrue(BcPlay.isBorgHousekeeping(keys("k-aa")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("}syy<")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{iborg ignore\u009cdi")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{vborg ignore\u009cdv")));
        assertTrue(BcPlay.isBorgHousekeeping(keys("{aorg ignore\u009cda")));
        assertTrue(BcPlay.isBorgHousekeeping(new int[] {Keys.ESCAPE, 'k', '-', 'a', 'a'}));
        assertFalse(BcPlay.isBorgHousekeeping(keys("6")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("qa")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("da")));
        assertFalse(BcPlay.isBorgHousekeeping(keys("{a@m1\u009c")));
    }

    @Test
    void allowAutoWieldLightPreventsLowFuelEgoPingPongAndNecroLights() {
        GearCatalog gc = GearCatalog.get();
        GearItem empty = GearItem.empty(GearProps.SLOT_LIGHT);
        GearItem plainFull = gc.parse("a Wooden Torch (4025 turns) 2.2 lb");
        GearItem plainLow = gc.parse("a Wooden Torch (400 turns) 2.2 lb");
        GearItem plainEmpty = gc.parse("a Wooden Torch (0 turns) 2.2 lb");
        GearItem brightFull = gc.parse("a Wooden Torch of Brightness (5000 turns) <+1> 2.2 lb");
        GearItem brightLow = gc.parse("a Wooden Torch of Brightness (492 turns) <+1> 2.2 lb");
        GearItem everburning = gc.parse("a Lantern (Everburning) 5.0 lb");
        assertNotNull(plainFull);
        assertNotNull(plainLow);
        assertNotNull(plainEmpty);
        assertNotNull(brightFull);
        assertNotNull(brightLow);
        assertNotNull(everburning);

        int warrior = 0;
        int necro = 4;

        // Core regression: never swap fueled plain torch for low-fuel Brightness torch (kills A<->B loop)
        assertFalse(BcPlay.allowAutoWieldLight(warrior, plainFull, brightLow));
        // Upgrading fueled plain torch to fueled Brightness torch or Everburning lantern IS allowed
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainFull, brightFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainFull, everburning));
        // Replacing a low-fuel light with a full plain torch IS allowed
        assertTrue(BcPlay.allowAutoWieldLight(warrior, brightLow, plainFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, plainLow, plainFull));
        // Never swap a fueled light for a plain fuel light
        assertFalse(BcPlay.allowAutoWieldLight(warrior, brightFull, plainFull));
        assertFalse(BcPlay.allowAutoWieldLight(warrior, plainFull, plainFull));
        // Empty slot: allow fueled/no-fuel lights, reject 0-turn burnt-out torch
        assertTrue(BcPlay.allowAutoWieldLight(warrior, empty, plainFull));
        assertTrue(BcPlay.allowAutoWieldLight(warrior, empty, everburning));
        assertFalse(BcPlay.allowAutoWieldLight(warrior, empty, plainEmpty));
        // Necromancers prefer darkness: never auto-wield lights
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, plainFull));
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, brightFull));
        assertFalse(BcPlay.allowAutoWieldLight(necro, empty, everburning));
    }

    @Test
    void tunnelSpamBurstDropsFutileAndExcessiveTunneling() {
        Snapshot okSnap = snapWithRow0("");
        Snapshot futileSnap = snapWithRow0("You chip away futilely with your swap digger at the granite wall.");
        Snapshot permSnap = snapWithRow0("This seems to be permanent rock.");

        // 2 futile messages -> drop
        List<BcPlay.BurstRec> futileBurst = List.of(
                new BcPlay.BurstRec(0, futileSnap, keys("T8"), 0),
                new BcPlay.BurstRec(0, futileSnap, keys("T8"), 0),
                new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(futileBurst));

        // 2 permanent rock messages -> drop
        List<BcPlay.BurstRec> permBurst = List.of(
                new BcPlay.BurstRec(0, permSnap, keys("T4"), 0),
                new BcPlay.BurstRec(0, permSnap, keys("T4"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(permBurst));

        // 4 tunnels in a 12-step burst (>= 1/3) -> drop
        List<BcPlay.BurstRec> heavyTunnel = new ArrayList<>();
        for (int i = 0; i < 4; i++) heavyTunnel.add(new BcPlay.BurstRec(0, okSnap, keys("T2"), 0));
        for (int i = 0; i < 8; i++) heavyTunnel.add(new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertTrue(BcPlay.isTunnelSpamBurst(heavyTunnel));

        // 2 normal rubble tunnels in a 12-step burst -> keep
        List<BcPlay.BurstRec> normalBurst = new ArrayList<>();
        for (int i = 0; i < 2; i++) normalBurst.add(new BcPlay.BurstRec(0, okSnap, keys("T2"), 0));
        for (int i = 0; i < 10; i++) normalBurst.add(new BcPlay.BurstRec(0, okSnap, keys("6"), 0));
        assertFalse(BcPlay.isTunnelSpamBurst(normalBurst));
    }
}
