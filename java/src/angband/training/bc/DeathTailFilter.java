package angband.training.bc;

import angband.training.TraceReader.Record;

import java.util.ArrayDeque;
import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Buffers the last {@code tailLen} decisions of the current character life and drops them if that
 * life ends in death ({@code isDead() == true}), along with any dead records. Lives that end at
 * file EOF without dying are flushed normally.
 */
final class DeathTailFilter implements Iterator<Record> {
    private final Iterator<Record> src;
    private final int tailLen;
    private final ArrayDeque<Record> buf;
    private final ArrayDeque<Record> out = new ArrayDeque<>();
    private final Stats stats;
    private long bufLife = -1;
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
                flushBuf();
                bufLife = r.life();
                lifeDead = false;
            }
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
