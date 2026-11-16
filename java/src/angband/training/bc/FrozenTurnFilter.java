package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader.Record;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;

/**
 * Drops runs of consecutive decisions in which game time does not advance for longer than
 * {@code maxRun} decisions. Short runs are normal (menus, stores, prompts); long ones are the
 * Borg stuck at a prompt until the headless watchdog kills it.
 */
final class FrozenTurnFilter implements Iterator<Record> {
    private final Iterator<Record> src;
    private final int maxRun;
    private final ArrayDeque<Record> out = new ArrayDeque<>();
    private final List<Record> run = new ArrayList<>();
    private final Stats stats;
    private long runLife = -1;
    private int runTurn;
    private boolean discarding;

    /** Shared counters (single-threaded use). runLengths[k] counts runs of length in [2^k, 2^(k+1)). */
    static final class Stats {
        long kept, dropped, droppedRuns;
        final long[] runLengths = new long[32];
    }

    FrozenTurnFilter(Iterator<Record> src, int maxRun, Stats stats) {
        this.src = src;
        this.maxRun = maxRun;
        this.stats = stats;
    }

    @Override
    public boolean hasNext() {
        while (out.isEmpty()) {
            if (!src.hasNext()) {
                endRun();
                return !out.isEmpty();
            }
            Record r = src.next();
            int turn = r.snapshot().stat(Snapshot.TURN);
            if (r.life() == runLife && turn == runTurn) {
                if (discarding) {
                    stats.dropped++;
                    continue;
                }
                run.add(r);
                if (run.size() > maxRun) {
                    stats.dropped += run.size();
                    stats.droppedRuns++;
                    run.clear();
                    discarding = true;
                }
            } else {
                endRun();
                run.add(r);
                runLife = r.life();
                runTurn = turn;
            }
        }
        return true;
    }

    private void endRun() {
        if (!discarding && !run.isEmpty()) {
            stats.runLengths[31 - Integer.numberOfLeadingZeros(run.size())]++;
            stats.kept += run.size();
            out.addAll(run);
        }
        run.clear();
        discarding = false;
    }

    @Override
    public Record next() {
        if (!hasNext()) throw new NoSuchElementException();
        return out.poll();
    }
}
