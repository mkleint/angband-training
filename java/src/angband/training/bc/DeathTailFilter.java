package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader.Record;

import java.util.ArrayDeque;
import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Buffers the last {@code tailLen} decisions of the current character life and drops them when that
 * life ends in death.
 *
 * <p>In Borg traces ({@code borg-trace.c}), {@code borg_think()} is never called while
 * {@code player->is_dead} is true: on death the Borg respawns into a new character and increments
 * {@code life}. Therefore, any mid-file transition {@code r.life() != bufLife} marks the end of a
 * character life by death (unless it reached {@value #WIN_DEPTH}, Morgoth's level), and its
 * buffered tail is dropped. Explicit {@code isDead()} records are also handled if present. Lives
 * cut off by file EOF (collector stop/watchdog while still alive) are flushed normally.
 */
final class DeathTailFilter implements Iterator<Record> {
    private static final int WIN_DEPTH = 100;

    private final Iterator<Record> src;
    private final int tailLen;
    private final ArrayDeque<Record> buf;
    private final ArrayDeque<Record> out = new ArrayDeque<>();
    private final Stats stats;
    private long bufLife = -1;
    private int bufMaxDepth;
    private boolean lifeDead;

    static final class Stats {
        long droppedRecords, deathsSeen;
    }

    DeathTailFilter(Iterator<Record> src, int tailLen, Stats stats) {
        this.src = src;
        this.tailLen = tailLen;
        this.buf = new ArrayDeque<>(tailLen + 2);
        this.stats = stats;
    }

    @Override
    public boolean hasNext() {
        while (out.isEmpty()) {
            if (!src.hasNext()) {
                flushBuf();
                return !out.isEmpty();
            }
            Record r = src.next();
            if (r.life() != bufLife) {
                if (bufLife >= 0) {
                    if (!lifeDead && bufMaxDepth < WIN_DEPTH) {
                        stats.deathsSeen++;
                        stats.droppedRecords += buf.size();
                        buf.clear();
                    } else {
                        flushBuf();
                    }
                }
                bufLife = r.life();
                bufMaxDepth = 0;
                lifeDead = false;
            }
            int d = Math.max(r.snapshot().stat(Snapshot.DEPTH), r.snapshot().stat(Snapshot.MAX_DEPTH));
            if (d > bufMaxDepth) bufMaxDepth = d;
            if (r.snapshot().isDead()) {
                if (!lifeDead) {
                    lifeDead = true;
                    stats.deathsSeen++;
                    stats.droppedRecords += buf.size();
                    buf.clear();
                }
                stats.droppedRecords++;
                continue;
            }
            if (lifeDead) {
                stats.droppedRecords++;
                continue;
            }
            buf.addLast(r);
            if (buf.size() > tailLen) {
                out.addLast(buf.pollFirst());
            }
        }
        return true;
    }

    private void flushBuf() {
        while (!buf.isEmpty()) out.addLast(buf.pollFirst());
    }

    @Override
    public Record next() {
        if (!hasNext()) throw new NoSuchElementException();
        return out.pollFirst();
    }
}
