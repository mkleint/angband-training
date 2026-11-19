package angband.training.items;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Groups of items that can stand in for each other (item-groups.txt), e.g. a Scroll of
 * Teleportation and a Staff of Teleportation, or any kind of arrow. Members are listed from
 * weakest to strongest; the substitutes for an item are the other members ordered by distance
 * in that list, the stronger one first on a tie.
 */
public final class ItemGroups {

    private static final ItemGroups DEFAULT = load(ItemCatalog.get());

    private final Map<Integer, List<Integer>> alternatives = new HashMap<>();
    private final List<String> groupNames = new ArrayList<>();

    private ItemGroups(ItemCatalog catalog, List<String> lines) {
        Map<Integer, Set<Integer>> alts = new HashMap<>();
        for (String raw : lines) {
            String line = raw.strip();
            if (line.isEmpty() || line.startsWith("#")) continue;
            int colon = line.indexOf(": ");
            if (colon < 0) throw new IllegalArgumentException("item-groups.txt: expected '<group>: <items>': " + line);
            groupNames.add(line.substring(0, colon));
            List<Integer> members = new ArrayList<>();
            for (String k : line.substring(colon + 2).split(",")) {
                int id = catalog.id(k.strip());
                if (id == ItemCatalog.NONE) throw new IllegalArgumentException("item-groups.txt: unknown item '" + k.strip() + "'");
                members.add(id);
            }
            for (int i = 0; i < members.size(); i++) {
                List<Integer> order = new ArrayList<>();
                for (int dist = 1; dist < members.size(); dist++) {
                    if (i + dist < members.size()) order.add(members.get(i + dist));
                    if (i - dist >= 0) order.add(members.get(i - dist));
                }
                alts.computeIfAbsent(members.get(i), x -> new LinkedHashSet<>()).addAll(order);
            }
        }
        alts.forEach((id, s) -> alternatives.put(id, List.copyOf(s)));
    }

    public static ItemGroups get() {
        return DEFAULT;
    }

    private static ItemGroups load(ItemCatalog catalog) {
        try (InputStream in = ItemGroups.class.getResourceAsStream("item-groups.txt")) {
            if (in == null) throw new IllegalStateException("item-groups.txt not on the classpath");
            List<String> lines = new ArrayList<>();
            try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                for (String l; (l = r.readLine()) != null; ) lines.add(l);
            }
            return new ItemGroups(catalog, lines);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Substitutes for an item, best first; empty if it is in no group. */
    public List<Integer> alternatives(int id) {
        return alternatives.getOrDefault(id, Collections.emptyList());
    }

    public List<String> groupNames() {
        return Collections.unmodifiableList(groupNames);
    }
}
