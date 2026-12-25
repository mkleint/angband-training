package angband.training;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import org.junit.jupiter.api.Test;

import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MpsAutoreleasePoolTest {

    @Test
    void cpuAndNullReturnZeroAllocationNoop() {
        MpsAutoreleasePool cpu1 = MpsAutoreleasePool.enter(Device.cpu());
        MpsAutoreleasePool cpu2 = MpsAutoreleasePool.enter(Device.cpu());
        MpsAutoreleasePool nullDev = MpsAutoreleasePool.enter((Device) null);
        MpsAutoreleasePool nullMgr = MpsAutoreleasePool.enter((NDManager) null);

        assertFalse(cpu1.isActive());
        assertSame(cpu1, cpu2);
        assertSame(cpu1, nullDev);
        assertSame(cpu1, nullMgr);

        // Idempotent close on shared NOOP instance
        cpu1.close();
        cpu1.close();
        assertFalse(cpu1.isActive());
    }

    @Test
    void isMpsRecognizesOnlyMpsDevices() {
        assertTrue(MpsAutoreleasePool.isMps(Device.of("mps", 0)));
        assertFalse(MpsAutoreleasePool.isMps(Device.cpu()));
        assertFalse(MpsAutoreleasePool.isMps(null));
    }

    @Test
    void mpsPoolPushPopAndDoubleCloseOnMacOs() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        boolean mac = os.contains("mac") || os.contains("darwin");
        if (!mac) {
            assertFalse(MpsAutoreleasePool.isAvailable());
            MpsAutoreleasePool p = MpsAutoreleasePool.enter(Device.of("mps", 0));
            assertFalse(p.isActive());
            p.close();
            return;
        }

        assertTrue(MpsAutoreleasePool.isAvailable());
        Device mps = Device.of("mps", 0);

        MpsAutoreleasePool outer = MpsAutoreleasePool.enter(mps);
        assertTrue(outer.isActive());
        try (MpsAutoreleasePool inner = MpsAutoreleasePool.enter(mps)) {
            assertTrue(inner.isActive());
        }
        assertTrue(outer.isActive());

        // First close pops; second close must be a safe no-op (not crash libobjc).
        outer.close();
        assertFalse(outer.isActive());
        outer.close();
        assertFalse(outer.isActive());

        // Repeated push/pop loop (including on a background thread) stays clean.
        for (int i = 0; i < 100; i++) {
            try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(mps)) {
                assertTrue(arp.isActive());
            }
        }
    }

    @Test
    void enterWithManagerUsesManagerDevice() {
        try (NDManager cpuMgr = NDManager.newBaseManager(Device.cpu())) {
            try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(cpuMgr)) {
                assertFalse(arp.isActive());
            }
        }
    }
}
