package angband.training.nav;

/** Immutable 2D coordinate on {@link FloorMemory}'s grid. */
public record GridPos(int x, int y) {

    public int chebyshevDistance(GridPos other) {
        return Math.max(Math.abs(x - other.x), Math.abs(y - other.y));
    }

    public int manhattanDistance(GridPos other) {
        return Math.abs(x - other.x) + Math.abs(y - other.y);
    }
}
