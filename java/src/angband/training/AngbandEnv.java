package angband.training;

import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStreamWriter;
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
            throw new IOException("angband exited; see " + workDir.resolve("stderr.log"), e);
        }
        if (head[0] != 'A' || head[1] != 'F' || head[2] != 'R' || head[3] != 'M') {
            throw new IOException("bad frame from angband; see " + workDir.resolve("stderr.log"));
        }
        return Snapshot.read(body);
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
