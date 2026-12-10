package angband.training.bc;

import angband.training.Snapshot;
import angband.training.TraceReader.Record;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class DeathTailFilterTest {

    private static Record rec(long seq, long life, int depth, boolean dead) {
        byte[] raw = new byte[Snapshot.BYTES];
        ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(Snapshot.DEPTH * 4, depth);
        b.putInt(Snapshot.MAX_DEPTH * 4, depth);
        b.putInt(Snapshot.IS_DEAD * 4, dead ? 1 : 0);
        return new Record(seq, life, Snapshot.read(raw), new int[] {'6'}, 0);
    }

    private static List<Record> drain(List<Record> input, int tailLen, DeathTailFilter.Stats stats) {
        DeathTailFilter f = new DeathTailFilter(input.iterator(), tailLen, stats);
        List<Record> out = new ArrayList<>();
        while (f.hasNext()) out.add(f.next());
        return out;
    }

    @Test
    void midFileLifeTransitionDropsTailAndFlushesFinalEofLife() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 120; i++) input.add(rec(i, 0, 3, false));
        for (int i = 0; i < 80; i++) input.add(rec(120 + i, 1, 2, false));

        DeathTailFilter.Stats stats = new DeathTailFilter.Stats();
        List<Record> out = drain(input, 50, stats);

        assertEquals(70 + 80, out.size());
        assertEquals(1, stats.deathsSeen);
        assertEquals(50, stats.droppedRecords);
        assertEquals(69, out.get(69).seq());
        assertEquals(120, out.get(70).seq());
    }

    @Test
    void shortFatalLifeDropsAllRecords() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 30; i++) input.add(rec(i, 0, 1, false));
        for (int i = 0; i < 60; i++) input.add(rec(30 + i, 1, 2, false));

        DeathTailFilter.Stats stats = new DeathTailFilter.Stats();
        List<Record> out = drain(input, 50, stats);

        assertEquals(60, out.size());
        assertEquals(1, stats.deathsSeen);
        assertEquals(30, stats.droppedRecords);
        assertEquals(30, out.get(0).seq());
    }

    @Test
    void morgothDepthWinIsNotDroppedOnTransition() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 90; i++) input.add(rec(i, 0, i == 80 ? 100 : 99, false));
        for (int i = 0; i < 20; i++) input.add(rec(90 + i, 1, 1, false));

        DeathTailFilter.Stats stats = new DeathTailFilter.Stats();
        List<Record> out = drain(input, 50, stats);

        assertEquals(110, out.size());
        assertEquals(0, stats.deathsSeen);
        assertEquals(0, stats.droppedRecords);
    }

    @Test
    void explicitIsDeadRecordsDoNotDoubleCountDeathOnNextLife() {
        List<Record> input = new ArrayList<>();
        for (int i = 0; i < 100; i++) input.add(rec(i, 0, 5, false));
        input.add(rec(100, 0, 5, true));
        input.add(rec(101, 0, 5, true));
        for (int i = 0; i < 40; i++) input.add(rec(102 + i, 1, 1, false));

        DeathTailFilter.Stats stats = new DeathTailFilter.Stats();
        List<Record> out = drain(input, 50, stats);

        assertEquals(50 + 40, out.size());
        assertEquals(1, stats.deathsSeen);
        assertEquals(52, stats.droppedRecords);
    }
}
