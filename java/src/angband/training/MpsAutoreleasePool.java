package angband.training;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import com.sun.jna.Native;
import com.sun.jna.Pointer;

import java.util.Locale;

/**
 * Objective-C {@code @autoreleasepool} scope for Java threads calling PyTorch/libtorch on Apple
 * Silicon MPS.
 *
 * <p>Java threads do not automatically push/pop an Objective-C autorelease pool, so autoreleased
 * Metal/CoreFoundation objects created inside libtorch MPS kernels (command buffers, compute
 * contexts, temporary NSArrays/NSDictionaries) remain pinned for the lifetime of the thread unless
 * drained. Wrapping per-step / per-batch {@link NDManager} sub-manager scopes as:
 * <pre>{@code
 * try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
 *      NDManager sub = root.newSubManager()) {
 *     ...
 * }
 * }</pre>
 * guarantees {@code sub.close()} runs first (destroying native tensors) and
 * {@code objc_autoreleasePoolPop} drains any autoreleased Metal objects immediately afterward.
 *
 * <p>On CPU devices or non-macOS platforms, {@link #enter} returns a shared zero-allocation no-op
 * instance. {@link #close()} is idempotent.
 */
public final class MpsAutoreleasePool implements AutoCloseable {

    private static final MpsAutoreleasePool NOOP = new MpsAutoreleasePool(null, false);
    private static final boolean AVAILABLE = initAvailable();

    private Pointer pool;
    private boolean active;

    private MpsAutoreleasePool(Pointer pool, boolean active) {
        this.pool = pool;
        this.active = active;
    }

    /**
     * Pushes an Objective-C autorelease pool when running on macOS and {@code dev} is an MPS
     * device; otherwise returns a shared zero-allocation no-op handle.
     */
    public static MpsAutoreleasePool enter(Device dev) {
        if (!AVAILABLE || !isMps(dev)) return NOOP;
        return new MpsAutoreleasePool(Objc.objc_autoreleasePoolPush(), true);
    }

    /** Convenience overload reading the device from {@code manager}. */
    public static MpsAutoreleasePool enter(NDManager manager) {
        return enter(manager != null ? manager.getDevice() : null);
    }

    /** True when the Objective-C runtime bridge is available (macOS). */
    public static boolean isAvailable() {
        return AVAILABLE;
    }

    /** True if {@code dev} is an Apple MPS device. */
    public static boolean isMps(Device dev) {
        return dev != null && "mps".equalsIgnoreCase(dev.getDeviceType());
    }

    /** True if this handle currently holds an active pushed autorelease pool. */
    public boolean isActive() {
        return active;
    }

    @Override
    public void close() {
        if (!active) return;
        active = false;
        Pointer p = pool;
        pool = null;
        Objc.objc_autoreleasePoolPop(p);
    }

    private static boolean initAvailable() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (!os.contains("mac") && !os.contains("darwin")) return false;
        try {
            Pointer p = Objc.objc_autoreleasePoolPush();
            Objc.objc_autoreleasePoolPop(p);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    /** Direct JNA mapping to libobjc's autorelease pool push/pop functions. */
    private static final class Objc {
        static {
            Native.register("objc");
        }

        static native Pointer objc_autoreleasePoolPush();

        static native void objc_autoreleasePoolPop(Pointer pool);
    }
}
