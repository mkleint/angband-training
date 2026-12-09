package angband.training.bc;

import angband.training.TraceReader.Record;

import java.util.Arrays;
import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Drops pathological time-advancing Borg loops that {@link FrozenTurnFilter} does not catch
 * (because {@code turn} advances on every rest or tunnel attempt):
 * <ul>
 *   <li>Long rest-spam loops (e.g. 10,000-step dungeon {@code R&<Enter>} + buff loops or
 *       extended town {@code R100<Enter>} loops): if rests exceed {@value #LOOP_HIGH} of the
 *       last {@value #WINDOW} records of a life, drops records until rests fall to
 *       {@value #LOOP_LOW} or below.</li>
 *   <li>Long tunnel-spam bursts: same rolling-window gate for {@code T*} commands.</li>
 *   <li>Consecutive identical non-movement actions (e.g. repeated {@code R*}, {@code T*},
 *       {@code zt6}): capped at {@value #MAX_SAME_NON_MOVE} repetitions per streak.</li>
 * </ul>
 */
final class BorgLoopFilter implements Iterator<Record> {
    static final int WINDOW = 64;
    static final int LOOP_HIGH = 40; // >= 62.5% of last 64 records
    static final int LOOP_LOW = 8;   // <= 12.5% to exit drop mode
    static final int MAX_SAME_NON_MOVE = 12;

    static final class Stats {
        long kept, droppedRest, droppedTunnel, droppedRepeat;
        long restLoops, tunnelLoops;
    }

    private final Iterator<Record> src;
    private final Stats stats;
    private final boolean[] restWin = new boolean[WINDOW];
    private final boolean[] tunnelWin = new boolean[WINDOW];
    private int winPos, winCount, restCount, tunnelCount;
    private boolean inRestLoop, inTunnelLoop;
    private long lastLife = -1;
    private int[] lastKeys;
    private int lastQd;
    private int sameNonMoveRun;
    private Record next;

    BorgLoopFilter(Iterator<Record> src, Stats stats) {
        this.src = src;
        this.stats = stats;
    }

    private void resetLife(long life) {
        lastLife = life;
        Arrays.fill(restWin, false);
        Arrays.fill(tunnelWin, false);
        winPos = 0;
        winCount = 0;
        restCount = 0;
        tunnelCount = 0;
        inRestLoop = false;
        inTunnelLoop = false;
        lastKeys = null;
        lastQd = 0;
        sameNonMoveRun = 0;
    }

    @Override
    public boolean hasNext() {
        while (next == null) {
            if (!src.hasNext()) return false;
            Record r = src.next();
            if (r.life() != lastLife) resetLife(r.life());

            int[] keys = r.keys();
            int qd = r.queuedDirection();
            boolean isRest = keys.length > 0 && keys[0] == 'R';
            boolean isTunnel = keys.length > 0 && keys[0] == 'T';

            if (winCount == WINDOW) {
                if (restWin[winPos]) restCount--;
                if (tunnelWin[winPos]) tunnelCount--;
            } else {
                winCount++;
            }
            restWin[winPos] = isRest;
            tunnelWin[winPos] = isTunnel;
            if (isRest) restCount++;
            if (isTunnel) tunnelCount++;
            winPos = (winPos + 1) % WINDOW;

            if (!inRestLoop && restCount >= LOOP_HIGH) {
                inRestLoop = true;
                stats.restLoops++;
            } else if (inRestLoop && restCount <= LOOP_LOW) {
                inRestLoop = false;
            }

            if (!inTunnelLoop && tunnelCount >= LOOP_HIGH) {
                inTunnelLoop = true;
                stats.tunnelLoops++;
            } else if (inTunnelLoop && tunnelCount <= LOOP_LOW) {
                inTunnelLoop = false;
            }

            if (inRestLoop) {
                stats.droppedRest++;
                continue;
            }
            if (inTunnelLoop) {
                stats.droppedTunnel++;
                continue;
            }

            if (BatchLoader.isBasicMove(keys, qd)) {
                lastKeys = null;
                sameNonMoveRun = 0;
            } else if (lastKeys != null && qd == lastQd && Arrays.equals(keys, lastKeys)) {
                sameNonMoveRun++;
                if (sameNonMoveRun > MAX_SAME_NON_MOVE) {
                    stats.droppedRepeat++;
                    continue;
                }
            } else {
                lastKeys = keys;
                lastQd = qd;
                sameNonMoveRun = 1;
            }

            stats.kept++;
            next = r;
        }
        return true;
    }

    @Override
    public Record next() {
        if (!hasNext()) throw new NoSuchElementException();
        Record r = next;
        next = null;
        return r;
    }
}
