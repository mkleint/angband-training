package angband.training;

import com.sun.jna.Native;

import java.io.IOException;
import java.util.Locale;

/**
 * Queries native process memory usage without missing Apple Silicon unified-memory GPU allocations.
 *
 * <p>On macOS, {@code ps -o rss=} omits {@code owned unmapped (graphics)} pages (Metal/MPS
 * {@code MTLHeap} allocations), so a PyTorch MPS process can show {@code 2 GB} RSS while actually
 * holding {@code 40+ GB} of physical memory. {@code proc_pid_rusage(..., RUSAGE_INFO_V4, ...)}
 * reads the kernel's exact {@code ri_phys_footprint} (matching Activity Monitor and
 * {@code footprint(1)}) and {@code ri_resident_size} directly in-process with zero subprocess
 * overhead.
 */
public final class ProcessMemory {

    /** {@code RUSAGE_INFO_V4} from {@code <sys/resource.h>}. */
    private static final int RUSAGE_INFO_V4 = 4;
    /** {@code sizeof(struct rusage_info_v4) == 296} bytes (37 uint64 slots); pad to 40 for safety. */
    private static final int RUSAGE_INFO_V4_LONGS = 40;
    /** {@code offsetof(struct rusage_info_v4, ri_resident_size) == 64} bytes (slot 8). */
    private static final int IDX_RESIDENT_SIZE = 8;
    /** {@code offsetof(struct rusage_info_v4, ri_phys_footprint) == 72} bytes (slot 9). */
    private static final int IDX_PHYS_FOOTPRINT = 9;

    private static final double BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0;
    private static final int SELF_PID = (int) ProcessHandle.current().pid();
    private static final boolean MAC_RUSAGE_AVAILABLE = initMacRusage();

    private ProcessMemory() {
    }

    /** True when macOS {@code proc_pid_rusage(RUSAGE_INFO_V4)} is available. */
    public static boolean isMacRusageAvailable() {
        return MAC_RUSAGE_AVAILABLE;
    }

    /**
     * Physical memory footprint of this process in bytes (includes Metal/MPS GPU heaps on macOS),
     * or falls back to resident set size on non-macOS platforms; {@code -1} if unavailable.
     */
    public static long physFootprintBytes() {
        if (MAC_RUSAGE_AVAILABLE) {
            long[] buf = new long[RUSAGE_INFO_V4_LONGS];
            if (LibSystem.proc_pid_rusage(SELF_PID, RUSAGE_INFO_V4, buf) == 0 && buf[IDX_PHYS_FOOTPRINT] > 0) {
                return buf[IDX_PHYS_FOOTPRINT];
            }
        }
        return residentBytes();
    }

    /** Resident set size (RSS) of this process in bytes, or {@code -1} if unavailable. */
    public static long residentBytes() {
        if (MAC_RUSAGE_AVAILABLE) {
            long[] buf = new long[RUSAGE_INFO_V4_LONGS];
            if (LibSystem.proc_pid_rusage(SELF_PID, RUSAGE_INFO_V4, buf) == 0 && buf[IDX_RESIDENT_SIZE] > 0) {
                return buf[IDX_RESIDENT_SIZE];
            }
        }
        return psRssBytes();
    }

    /** Physical memory footprint in GiB, or {@code -1} if unavailable. */
    public static double physFootprintGb() {
        long b = physFootprintBytes();
        return b < 0 ? -1.0 : b / BYTES_PER_GIB;
    }

    /** Resident set size (RSS) in GiB, or {@code -1} if unavailable. */
    public static double rssGb() {
        long b = residentBytes();
        return b < 0 ? -1.0 : b / BYTES_PER_GIB;
    }

    private static long psRssBytes() {
        try {
            Process ps = new ProcessBuilder("ps", "-o", "rss=", "-p", String.valueOf(SELF_PID))
                    .redirectErrorStream(true).start();
            String line = new String(ps.getInputStream().readAllBytes()).trim();
            ps.waitFor();
            return Long.parseLong(line) * 1024L;
        } catch (IOException | NumberFormatException e) {
            return -1L;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return -1L;
        }
    }

    private static boolean initMacRusage() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (!os.contains("mac") && !os.contains("darwin")) return false;
        try {
            long[] buf = new long[RUSAGE_INFO_V4_LONGS];
            return LibSystem.proc_pid_rusage(SELF_PID, RUSAGE_INFO_V4, buf) == 0
                    && buf[IDX_PHYS_FOOTPRINT] > 0;
        } catch (Throwable t) {
            return false;
        }
    }

    private static final class LibSystem {
        static {
            Native.register("System");
        }

        static native int proc_pid_rusage(int pid, int flavor, long[] buffer);
    }
}
