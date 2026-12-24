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
 *   <li>Pathological inscribe-drop loops (e.g. {@code {vborg ignore<Enter>dv} + step cycles):
 *       rolling-window gate for {@code {} commands ({@value #INSCRIBE_HIGH}..{@value #INSCRIBE_LOW}).</li>
 *   <li>Consecutive identical non-movement actions (e.g. repeated {@code R*}, {@code T*},
 *       {@code zt6}): capped at {@value #MAX_SAME_NON_MOVE} repetitions per streak
 *       (basic movement {@code 1..9/./,} and melee attacks {@code +1..+9} are exempt).</li>
 * </ul>
 */
final class BorgLoopFilter implements Iterator<Record> {
    static final int WINDOW = 64;
    static final int LOOP_HIGH = 40;     // >= 62.5% of last 64 records (rest loops)
    static final int LOOP_LOW = 8;       // <= 12.5% to exit rest drop mode
    static final int TUNNEL_HIGH = 16;   // >= 25.0% of last 64 records (catches granite/permanent-rock tunnel spam)
    static final int TUNNEL_LOW = 3;     // <= 4.7% to exit tunnel drop mode
    static final int INSCRIBE_HIGH = 14; // >= 21.9% of last 64 records (catches 2-3 step {..d + move cycles)
    static final int INSCRIBE_LOW = 2;   // <= 3.1% to exit drop mode
    static final int MAX_SAME_NON_MOVE = 12;
    static final int MAX_SAME_TUNNEL = 5;

    static final class Stats {
        long kept, droppedRest, droppedTunnel, droppedInscribe, droppedRepeat;
        long restLoops, tunnelLoops, inscribeLoops;
    }

    private final Iterator<Record> src;
    private final Stats stats;
    private final boolean[] restWin = new boolean[WINDOW];
    private final boolean[] tunnelWin = new boolean[WINDOW];
    private final boolean[] inscribeWin = new boolean[WINDOW];
    private int winPos, winCount, restCount, tunnelCount, inscribeCount;
    private boolean inRestLoop, inTunnelLoop, inInscribeLoop;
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
        Arrays.fill(inscribeWin, false);
        winPos = 0;
        winCount = 0;
        restCount = 0;
        tunnelCount = 0;
        inscribeCount = 0;
        inRestLoop = false;
        inTunnelLoop = false;
        inInscribeLoop = false;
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
            if (keys.length == 0 && qd == 0) {
                // Context-only LSTM warm-up frame: pass through untouched without tripping loop/repeat gates.
                lastKeys = null;
                sameNonMoveRun = 0;
                stats.kept++;
                next = r;
                break;
            }
            boolean isRest = keys.length > 0 && keys[0] == 'R';
            boolean isTunnel = keys.length > 0 && keys[0] == 'T';
            boolean isInscribe = keys.length > 0 && keys[0] == '{';

            if (winCount == WINDOW) {
                if (restWin[winPos]) restCount--;
                if (tunnelWin[winPos]) tunnelCount--;
                if (inscribeWin[winPos]) inscribeCount--;
            } else {
                winCount++;
            }
            restWin[winPos] = isRest;
            tunnelWin[winPos] = isTunnel;
            inscribeWin[winPos] = isInscribe;
            if (isRest) restCount++;
            if (isTunnel) tunnelCount++;
            if (isInscribe) inscribeCount++;
            winPos = (winPos + 1) % WINDOW;

            if (!inRestLoop && restCount >= LOOP_HIGH) {
                inRestLoop = true;
                stats.restLoops++;
            } else if (inRestLoop && restCount <= LOOP_LOW) {
                inRestLoop = false;
            }

            if (!inTunnelLoop && tunnelCount >= TUNNEL_HIGH) {
                inTunnelLoop = true;
                stats.tunnelLoops++;
            } else if (inTunnelLoop && tunnelCount <= TUNNEL_LOW) {
                inTunnelLoop = false;
            }

            if (!inInscribeLoop && inscribeCount >= INSCRIBE_HIGH) {
                inInscribeLoop = true;
                stats.inscribeLoops++;
            } else if (inInscribeLoop && inscribeCount <= INSCRIBE_LOW) {
                inInscribeLoop = false;
            }

            if (inRestLoop) {
                stats.droppedRest++;
                continue;
            }
            if (inTunnelLoop) {
                stats.droppedTunnel++;
                continue;
            }
            if (inInscribeLoop) {
                stats.droppedInscribe++;
                continue;
            }

            if (BatchLoader.isBasicMove(keys, qd) || isMeleeAttack(keys, qd)) {
                lastKeys = null;
                sameNonMoveRun = 0;
            } else if (lastKeys != null && qd == lastQd && Arrays.equals(keys, lastKeys)) {
                sameNonMoveRun++;
                int cap = isTunnel ? MAX_SAME_TUNNEL : MAX_SAME_NON_MOVE;
                if (sameNonMoveRun > cap) {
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

    /** True for Borg melee-attack commands ({@code '+' + '1'..'9'}) with no queued direction. */
    static boolean isMeleeAttack(int[] keys, int queuedDirection) {
        return queuedDirection == 0 && keys.length == 2 && keys[0] == '+'
                && keys[1] >= '1' && keys[1] <= '9';
    }

    @Override
    public Record next() {
        if (!hasNext()) throw new NoSuchElementException();
        Record r = next;
        next = null;
        return r;
    }
}
