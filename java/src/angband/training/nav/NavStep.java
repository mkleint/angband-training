package angband.training.nav;

/**
 * First-step result returned by {@link FloorMemory} navigation queries.
 *
 * <p>Angband's {@code -borgopts} sets {@code easy_open = false}, so stepping into a closed door
 * ({@code +}) requires {@link ActionKind#OPEN_DOOR} ({@code 'o'} + numpad direction) rather than
 * a bare {@link ActionKind#MOVE} key.
 */
public record NavStep(ActionKind kind, int dir, int distance, GridPos target) {

    public enum ActionKind {
        NONE,
        MOVE,
        OPEN_DOOR,
        ASCEND,
        DESCEND,
        SEARCH
    }

    public static final NavStep NONE = new NavStep(ActionKind.NONE, 0, -1, null);

    public boolean isFound() {
        return kind != ActionKind.NONE;
    }

    /** Converts this step into the exact Angband keypress sequence to execute it. */
    public int[] toKeys() {
        return switch (kind) {
            case MOVE -> new int[] {'0' + dir};
            case OPEN_DOOR -> new int[] {'o', '0' + dir};
            case ASCEND -> new int[] {'<'};
            case DESCEND -> new int[] {'>'};
            case SEARCH -> new int[] {'s'};
            case NONE -> new int[0];
        };
    }
}
