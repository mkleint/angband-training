package angband.training.nav;

import java.util.Locale;

/**
 * Runtime navigation mode for {@link NavExecutor} inside {@code BcPlay}.
 */
public enum NavMode {
    OFF("off"),
    UNSTICK("unstick"),
    RULE_HYBRID("rule-hybrid"),
    LEARNED("learned");

    private final String cliName;

    NavMode(String cliName) {
        this.cliName = cliName;
    }

    public String cliName() {
        return cliName;
    }

    public static NavMode parse(String value) {
        if (value == null) {
            throw new IllegalArgumentException("null --nav-mode (expected off, unstick, rule-hybrid, or learned)");
        }
        return switch (value.trim().toLowerCase(Locale.ROOT)) {
            case "off" -> OFF;
            case "unstick" -> UNSTICK;
            case "rule-hybrid" -> RULE_HYBRID;
            case "learned" -> LEARNED;
            default -> throw new IllegalArgumentException(
                    "unknown --nav-mode '" + value + "' (expected off, unstick, rule-hybrid, or learned)");
        };
    }
}
