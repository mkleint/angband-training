package angband.training;

import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

/**
 * Drives one game through the headless front end (angband -mheadless).
 * Every call to step() sends keys and returns the next screen the game shows
 * while waiting for input.  Each instance uses its own temporary user/save
 * directories, so many can run in parallel.
 */
public final class AngbandEnv implements AutoCloseable {

    private final Path angbandDir;
    private final String name;
    private final boolean fixedCharacter;
    private final boolean autoMore;
    private final boolean borgOptions;

    private Process process;
    private DataInputStream in;
    private BufferedWriter out;
    private Path workDir;
    private Snapshot last;

    /**
     * @param angbandDir     the Angband checkout containing the built "angband" binary and lib/
     * @param name           savefile name, unique per parallel instance
     * @param fixedCharacter true for Human Warrior, false for a random character
     * @param autoMore       dismiss "-more-" prompts automatically
     */
    public AngbandEnv(Path angbandDir, String name, boolean fixedCharacter, boolean autoMore) {
        this(angbandDir, name, fixedCharacter, autoMore, false);
    }

    /**
     * @param borgOptions set the game options the Borg uses (automatic pickup, no hitpoint
     *                    warning, ...), so screens and commands behave as in Borg traces
     */
    public AngbandEnv(Path angbandDir, String name, boolean fixedCharacter, boolean autoMore, boolean borgOptions) {
        this.angbandDir = angbandDir.toAbsolutePath();
        this.name = name;
        this.fixedCharacter = fixedCharacter;
        this.autoMore = autoMore;
        this.borgOptions = borgOptions;
    }

    /** Starts a new game with a new character and returns the first screen. */
    public Snapshot reset() throws IOException {
        return reset(null);
    }

    /**
     * Starts a new game with an optional deterministic RNG seed (lower 32 bits passed to
     * {@code angband -mheadless -- -seed N}; {@code null} uses Angband's default random seed).
     */
    public Snapshot reset(Long seed) throws IOException {
        stop();
        workDir = Files.createTempDirectory("angband-" + name + "-");
        for (String d : new String[] {"user", "save", "panic", "scores", "archive"}) {
            Files.createDirectories(workDir.resolve(d));
        }
        Path stockBorgTxt = angbandDir.resolve("src/borg/borg.txt");
        if (Files.isRegularFile(stockBorgTxt)) {
            String cfg = Files.readString(stockBorgTxt, StandardCharsets.UTF_8)
                    + "\nborg_cheat_death = FALSE\nborg_dump_level = 99\nborg_verbose = FALSE\nborg_delay_factor = 0\n";
            Files.writeString(workDir.resolve("user/borg.txt"), cfg, StandardCharsets.UTF_8);
        }
        ProcessBuilder pb = new ProcessBuilder(
                angbandDir.resolve("angband").toString(), "-mheadless", "-n", "-u" + name,
                "-duser=" + workDir.resolve("user"), "-dsave=" + workDir.resolve("save"),
                "-dpanic=" + workDir.resolve("panic"), "-dscores=" + workDir.resolve("scores"),
                "-darchive=" + workDir.resolve("archive"), "--");
        if (fixedCharacter) pb.command().add("-fixed");
        if (borgOptions) pb.command().add("-borgopts");
        if (seed != null) {
            pb.command().add("-seed");
            pb.command().add(Long.toUnsignedString(seed & 0xFFFFFFFFL));
        }
        pb.directory(angbandDir.toFile());
        pb.redirectError(workDir.resolve("stderr.log").toFile());
        process = pb.start();
        in = new DataInputStream(new BufferedInputStream(process.getInputStream(), 1 << 16));
        out = new BufferedWriter(new OutputStreamWriter(process.getOutputStream(), StandardCharsets.US_ASCII));
        last = readFrame();
        return dismissMore();
    }

    /** Sends keycodes (see Keys) and returns the screen once the game waits for input again. */
    public Snapshot step(int... keys) throws IOException {
        StringBuilder sb = new StringBuilder("key");
        for (int k : keys) sb.append(' ').append(k);
        send(sb.toString());
        return dismissMore();
    }

    /** Sends printable text, e.g. a command and its arguments. */
    public Snapshot type(String text) throws IOException {
        send("text " + text);
        return dismissMore();
    }

    /** Main terminal's map panel origin ({@code Term->offset_x, Term->offset_y}) in cave coordinates. */
    public record PanelOffset(boolean valid, int offsetX, int offsetY) {
        public static final PanelOffset INVALID = new PanelOffset(false, -1, -1);

        /** Packs into the 16-bit BTRC v3 reserved slot ({@code 0} when invalid or out of range). */
        public int toPackedShort() {
            return valid ? TraceReader.packPanelOffset(offsetX, offsetY) : 0;
        }

        /** Unpacks a 16-bit BTRC v3 reserved slot produced by {@link TraceReader#packPanelOffset}. */
        public static PanelOffset fromPackedShort(int packed) {
            return TraceReader.hasPanelOffset(packed)
                    ? new PanelOffset(true, TraceReader.panelOffsetX(packed), TraceReader.panelOffsetY(packed))
                    : INVALID;
        }
    }

    /**
     * Queries the main terminal's current map panel offset without advancing game time,
     * perturbing Angband's RNG, or mutating terminal/player state.
     */
    public PanelOffset queryPanel() throws IOException {
        out.write("panel\n");
        out.flush();
        byte[] buf = new byte[10];
        try {
            in.readFully(buf);
        } catch (EOFException e) {
            throw new IOException(exitDetail("angband exited during panel query"), e);
        }
        if (buf[0] != 'P' || buf[1] != 'A' || buf[2] != 'N' || buf[3] != 'L') {
            throw new IOException(exitDetail("bad panel frame from angband"));
        }
        ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
        boolean valid = Short.toUnsignedInt(bb.getShort(4)) != 0;
        int ox = Short.toUnsignedInt(bb.getShort(6));
        int oy = Short.toUnsignedInt(bb.getShort(8));
        return valid ? new PanelOffset(true, ox, oy) : PanelOffset.INVALID;
    }

    /** Result of an on-demand Borg oracle query on the current waiting frame. */
    public record OracleResult(OracleStatus status, int[] keys, int queuedDirection) {
        public boolean isOk() {
            return status == OracleStatus.OK && keys.length > 0;
        }
    }

    public enum OracleStatus {
        OK,     /* Normal decision from borg_think() */
        PROMPT, /* Mid-prompt screen; returned safe recovery key (e.g. ESCAPE) */
        SKIP    /* Dead, resting/repeating, init failed, or no keys produced */
    }

    /**
     * Queries the built-in Borg oracle for its recommended key sequence on the current frame
     * without advancing game time, perturbing Angband's RNG, or mutating the screen.
     */
    public OracleResult queryOracle() throws IOException {
        return queryOracle(false);
    }

    /**
     * Queries the built-in Borg oracle on the current frame. When {@code resetBurst} is true
     * (first step of a DAgger expert takeover burst after student-driven steps), sends
     * {@code oracle_reset} so the Borg clears stale anti-bounce, leaving/fleeing, shop goals,
     * and expired monster/object tracking before thinking.
     */
    public OracleResult queryOracle(boolean resetBurst) throws IOException {
        out.write(resetBurst ? "oracle_reset\n" : "oracle\n");
        out.flush();
        byte[] head = new byte[12];
        try {
            in.readFully(head);
        } catch (EOFException e) {
            throw new IOException(exitDetail("angband exited during oracle query"), e);
        }
        if (head[0] != 'O' || head[1] != 'R' || head[2] != 'C' || head[3] != 'L') {
            throw new IOException(exitDetail("bad oracle frame from angband"));
        }
        ByteBuffer hb = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN);
        int statusCode = Short.toUnsignedInt(hb.getShort(4));
        int nkeys = Short.toUnsignedInt(hb.getShort(6));
        int qdir = hb.getInt(8);
        int[] keys = new int[nkeys];
        if (nkeys > 0) {
            byte[] kbuf = new byte[nkeys * 4];
            in.readFully(kbuf);
            ByteBuffer kb = ByteBuffer.wrap(kbuf).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < nkeys; i++) {
                keys[i] = kb.getInt(i * 4);
            }
        }
        OracleStatus status = switch (statusCode) {
            case 0 -> OracleStatus.OK;
            case 1 -> OracleStatus.PROMPT;
            default -> OracleStatus.SKIP;
        };
        return new OracleResult(status, keys, qdir);
    }

    public Snapshot last() {
        return last;
    }

    private Snapshot dismissMore() throws IOException {
        for (int i = 0; autoMore && i < 100 && !last.isDead() && last.row(0).contains("-more-"); i++) {
            send("key 32");
        }
        return last;
    }

    private void send(String line) throws IOException {
        out.write(line);
        out.write('\n');
        out.flush();
        last = readFrame();
    }

    private Snapshot readFrame() throws IOException {
        byte[] head = new byte[8];
        byte[] body = new byte[Snapshot.BYTES];
        try {
            in.readFully(head);
            in.readFully(body);
        } catch (EOFException e) {
            throw new IOException(exitDetail("angband exited"), e);
        }
        if (head[0] != 'A' || head[1] != 'F' || head[2] != 'R' || head[3] != 'M') {
            throw new IOException(exitDetail("bad frame from angband"));
        }
        return Snapshot.read(body);
    }

    /** Captures exit code and stderr.log inline before stop() deletes workDir. */
    private String exitDetail(String prefix) {
        StringBuilder sb = new StringBuilder(prefix);
        if (process != null) {
            try {
                if (process.waitFor(200, TimeUnit.MILLISECONDS)) {
                    sb.append(" (exit=").append(process.exitValue()).append(')');
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (workDir != null) {
            Path log = workDir.resolve("stderr.log");
            try {
                if (Files.isRegularFile(log)) {
                    String err = Files.readString(log, StandardCharsets.UTF_8).strip();
                    if (!err.isEmpty()) {
                        if (err.length() > 400) err = err.substring(err.length() - 400);
                        sb.append("; stderr: ").append(err.replaceAll("\\s+", " "));
                    }
                }
            } catch (IOException ignored) {
                // best effort
            }
        }
        return sb.toString();
    }

    private void stop() {
        if (process != null) {
            try {
                out.write("quit\n");
                out.flush();
            } catch (IOException ignored) {
                // already gone
            }
            try {
                if (!process.waitFor(2, TimeUnit.SECONDS)) process.destroyForcibly().waitFor();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                process.destroyForcibly();
            }
            process = null;
        }
        if (workDir != null) {
            try (Stream<Path> s = Files.walk(workDir)) {
                s.sorted(Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
            } catch (IOException ignored) {
                // best effort
            }
            workDir = null;
        }
    }

    @Override
    public void close() {
        stop();
    }
}
