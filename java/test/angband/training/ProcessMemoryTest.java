package angband.training;

import org.junit.jupiter.api.Test;

import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertTrue;

class ProcessMemoryTest {

    @Test
    void reportsPositiveFootprintAndRss() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        boolean mac = os.contains("mac") || os.contains("darwin");
        if (mac) {
            assertTrue(ProcessMemory.isMacRusageAvailable(),
                    "proc_pid_rusage(RUSAGE_INFO_V4) must work on macOS");
        }
        long fp = ProcessMemory.physFootprintBytes();
        long rss = ProcessMemory.residentBytes();
        assertTrue(fp > 0, "physFootprintBytes should be positive: " + fp);
        assertTrue(rss > 0, "residentBytes should be positive: " + rss);
        assertTrue(ProcessMemory.physFootprintGb() > 0.0);
        assertTrue(ProcessMemory.rssGb() > 0.0);
    }
}
