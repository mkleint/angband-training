package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader.Record;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BorgLoopFilterTest {

    private static final Snapshot BLANK = Snapshot.read(new byte[Snapshot.BYTES]);

    private static Record rec(long seq, int[] keys, int qd) {
        return new Record(seq, 0, BLANK, keys, qd);
    }

    private static List<Record> drain(List<Record> input, BorgLoopFilter.Stats stats) {
        BorgLoopFilter f = new BorgLoopFilter(input.iterator(), stats);
        List<Record> out = new ArrayList<>();
        while (f.hasNext()) out.add(f.next());
        return out;
    }

    @Test
    void meleeAttackPredicateMatchesPlusDigitsOnly() {
        for (char d = '1'; d <= '9'; d++) {
            assertTrue(BorgLoopFilter.isMeleeAttack(new int[] {'+', d}, 0));
        }
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'+', '0'}, 0));
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'+', 'a'}, 0));
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'+', '4'}, '4'));
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'+'}, '4'));
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'+', '4', '4'}, 0));
        assertFalse(BorgLoopFilter.isMeleeAttack(new int[] {'4'}, 0));
    }

    @Test
    void longMeleeAttackStreakIsNotDropped() {
        int turns = BorgLoopFilter.MAX_SAME_NON_MOVE + 25;
        List<Record> input = new ArrayList<>(turns);
        for (int i = 0; i < turns; i++) {
            input.add(rec(i, new int[] {'+', '6'}, 0));
        }

        BorgLoopFilter.Stats stats = new BorgLoopFilter.Stats();
        List<Record> out = drain(input, stats);

        assertEquals(turns, out.size());
        assertEquals(turns, stats.kept);
        assertEquals(0, stats.droppedRepeat);
    }

    @Test
    void repeatedNonMoveAndTunnelActionsRemainCapped() {
        int n = BorgLoopFilter.MAX_SAME_NON_MOVE + 5;
        List<Record> nonMoves = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            nonMoves.add(rec(i, new int[] {'z', 't', '6'}, 0));
        }
        BorgLoopFilter.Stats nmStats = new BorgLoopFilter.Stats();
        List<Record> nmOut = drain(nonMoves, nmStats);
        assertEquals(BorgLoopFilter.MAX_SAME_NON_MOVE, nmOut.size());
        assertEquals(5, nmStats.droppedRepeat);

        int tn = BorgLoopFilter.MAX_SAME_TUNNEL + 4;
        List<Record> tunnels = new ArrayList<>(tn);
        for (int i = 0; i < tn; i++) {
            tunnels.add(rec(i, new int[] {'T', '4'}, 0));
        }
        BorgLoopFilter.Stats tStats = new BorgLoopFilter.Stats();
        List<Record> tOut = drain(tunnels, tStats);
        assertEquals(BorgLoopFilter.MAX_SAME_TUNNEL, tOut.size());
        assertEquals(4, tStats.droppedRepeat);
    }
}
