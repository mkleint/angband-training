package angband.training;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Smoke test and throughput benchmark for AngbandEnv: random walkers that
 * take stairs down when standing on them and restart after death.
 *
 * Usage: RandomAgent [-p parallel] [-s steps-per-env] [-v] [angband-dir]
 */
public final class RandomAgent {

    private static final int[] MOVES = {'1', '2', '3', '4', '6', '7', '8', '9'};

    public static void main(String[] args) throws Exception {
        int parallel = 1;
        int steps = 2000;
        boolean verbose = false;
        Path dir = Path.of(System.getProperty("angband.dir", "../angband"));
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "-p" -> parallel = Integer.parseInt(args[++i]);
                case "-s" -> steps = Integer.parseInt(args[++i]);
                case "-v" -> verbose = true;
                default -> dir = Path.of(args[i]);
            }
        }

        AtomicLong totalSteps = new AtomicLong();
        AtomicLong deaths = new AtomicLong();
        AtomicLong maxDepth = new AtomicLong();
        List<Thread> threads = new ArrayList<>();
        long start = System.nanoTime();
        final int stepsPerEnv = steps;
        final boolean v = verbose;
        final Path angbandDir = dir;

        for (int p = 0; p < parallel; p++) {
            final int id = p;
            Thread t = new Thread(() -> {
                Random rnd = new Random(id);
                try (AngbandEnv env = new AngbandEnv(angbandDir, "rnd" + id, false, true)) {
                    Snapshot s = env.reset();
                    for (int i = 0; i < stepsPerEnv; i++) {
                        if (s.isDead()) {
                            deaths.incrementAndGet();
                            s = env.reset();
                        }
                        int key;
                        if (!s.contains("LEVEL") && !s.contains("Level")) {
                            key = Keys.ESCAPE;              // some menu or prompt: back out
                        } else if (s.contains("Down staircase") && rnd.nextInt(4) == 0) {
                            key = '>';
                        } else {
                            key = MOVES[rnd.nextInt(MOVES.length)];
                        }
                        s = env.step(key);
                        totalSteps.incrementAndGet();
                        maxDepth.accumulateAndGet(s.stat(Snapshot.DEPTH), Math::max);
                    }
                    if (v) System.out.println(s.text());
                } catch (Exception e) {
                    System.err.println("env " + id + ": " + e);
                }
            });
            threads.add(t);
            t.start();
        }
        for (Thread t : threads) t.join();

        double secs = (System.nanoTime() - start) / 1e9;
        System.out.printf("%d envs, %,d steps in %.1fs = %,.0f steps/s; deaths %d; max depth %d%n",
                parallel, totalSteps.get(), secs, totalSteps.get() / secs, deaths.get(), maxDepth.get());
    }
}
