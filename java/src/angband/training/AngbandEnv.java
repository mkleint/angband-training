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

    /** Read-only ground-truth player/world telemetry from {@code main-headless.c} ("TLMT" frame). */
    public record Telemetry(
            int uniquesKilled,
            int maxUniqueDepth,
            int uniqueDepthSum,
            short[] resLevel,
            int protFlags,
            int speed,
            int numBlows,
            int ac,
            int curLight,
            int knownRunes,
            int lfDanger,
            int lfStuff) {

        public static final int ELEM_ACID = 0;
        public static final int ELEM_ELEC = 1;
        public static final int ELEM_FIRE = 2;
        public static final int ELEM_COLD = 3;
        public static final int ELEM_POIS = 4;
        public static final int ELEM_LIGHT = 5;
        public static final int ELEM_DARK = 6;
        public static final int ELEM_SOUND = 7;
        public static final int ELEM_SHARD = 8;
        public static final int ELEM_NEXUS = 9;
        public static final int ELEM_NETHER = 10;
        public static final int ELEM_CHAOS = 11;
        public static final int ELEM_DISEN = 12;
        public static final int NUM_ELEMS = 13;

        public static final int FLAG_FREE_ACT = 1 << 0;
        public static final int FLAG_SEE_INVIS = 1 << 1;
        public static final int FLAG_PROT_CONF = 1 << 2;
        public static final int FLAG_PROT_BLIND = 1 << 3;
        public static final int FLAG_PROT_FEAR = 1 << 4;
        public static final int FLAG_PROT_STUN = 1 << 5;
        public static final int FLAG_HOLD_LIFE = 1 << 6;
        public static final int FLAG_TELEPATHY = 1 << 7;
        public static final int FLAG_SLOW_DIGEST = 1 << 8;
        public static final int FLAG_REGEN = 1 << 9;
        public static final int FLAG_NO_FUEL = 1 << 10;
        public static final int FLAG_SUST_STR = 1 << 11;
        public static final int FLAG_SUST_INT = 1 << 12;
        public static final int FLAG_SUST_WIS = 1 << 13;
        public static final int FLAG_SUST_DEX = 1 << 14;
        public static final int FLAG_SUST_CON = 1 << 15;
        public static final int FLAG_FEATHER = 1 << 16;
        public static final int FLAG_TRAP_IMMUNE = 1 << 17;
        public static final int FLAG_HEAVY_WIELD = 1 << 18;
        public static final int FLAG_CUMBER_ARMOR = 1 << 19;

        public static final Telemetry EMPTY = new Telemetry(
                0, 0, 0, new short[NUM_ELEMS], 0, 0, 100, 0, 0, 0, -1, -1);

        public boolean hasFlag(int bit) {
            return (protFlags & bit) != 0;
        }

        public boolean hasResist(int elem) {
            return elem >= 0 && elem < resLevel.length && resLevel[elem] > 0;
        }

        public boolean hasBasic4() {
            return hasResist(ELEM_ACID) && hasResist(ELEM_ELEC)
                    && hasResist(ELEM_FIRE) && hasResist(ELEM_COLD);
        }
    }

    /**
     * Queries read-only ground-truth telemetry (uniques killed, combined {@code player->state}
     * resists/flags/speed/blows/AC/light, known runes, level feelings) on the current waiting frame
     * without advancing game time, perturbing RNG, or mutating the screen.
     */
    public Telemetry queryTelemetry() throws IOException {
        out.write("telemetry\n");
        out.flush();
        byte[] buf = new byte[54];
        try {
            in.readFully(buf);
        } catch (EOFException e) {
            throw new IOException(exitDetail("angband exited during telemetry query"), e);
        }
        if (buf[0] != 'T' || buf[1] != 'L' || buf[2] != 'M' || buf[3] != 'T') {
            throw new IOException(exitDetail("bad telemetry frame from angband"));
        }
        ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
        int uniquesKilled = Short.toUnsignedInt(bb.getShort(4));
        int maxUniqueDepth = Short.toUnsignedInt(bb.getShort(6));
        int uniqueDepthSum = bb.getInt(8);
        short[] res = new short[Telemetry.NUM_ELEMS];
        for (int i = 0; i < Telemetry.NUM_ELEMS; i++) {
            res[i] = bb.getShort(12 + i * 2);
        }
        int protFlags = bb.getInt(38);
        int speed = bb.getShort(42);
        int numBlows = bb.getShort(44);
        int ac = bb.getShort(46);
        int curLight = bb.getShort(48);
        int knownRunes = Short.toUnsignedInt(bb.getShort(50));
        int lfDanger = bb.get(52);
        int lfStuff = bb.get(53);
        return new Telemetry(uniquesKilled, maxUniqueDepth, uniqueDepthSum, res, protFlags,
                speed, numBlows, ac, curLight, knownRunes, lfDanger, lfStuff);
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
