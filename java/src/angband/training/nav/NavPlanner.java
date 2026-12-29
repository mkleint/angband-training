package angband.training.nav;

/**
 * Strategy interface for choosing high-level navigation macro-skills on safe frames.
 *
 * <p>Phase 2 implements this with transparent rules ({@link RuleNavPlanner}); Phase 3 plugs a
 * learned {@code SkillPolicy} straight into the exact same interface and {@link NavExecutor}.
 */
@FunctionalInterface
public interface NavPlanner {

    /**
     * Selects the desired {@link NavSkill} for the current safe frame.
     * Implementations should only return skills allowed by {@code ctx.legalMask()} (or
     * {@link NavSkill#TACTICAL} to delegate the frame to {@code BcPolicyV2}).
     */
    NavSkill choose(NavContext ctx);
}
