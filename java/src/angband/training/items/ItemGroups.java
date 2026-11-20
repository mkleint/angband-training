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
 * Groups of items and spells that can stand in for each other (item-groups.txt), e.g. a Scroll
 * of Teleportation, a Staff of Teleportation and the Teleport Self spell, or any kind of arrow.
 * Members are listed from weakest to strongest; the substitutes for a member are the other
 * members ordered by distance in that list, the stronger one first on a tie.
 */
public final class ItemGroups {

    public static final String SPELL_PREFIX = "spell:";

    /** A group member: an item kind ({@code spell} null) or a spell (by its full name). */
    public record Member(int item, String spell) {
        public boolean isSpell() {
            return spell != null;
        }

        public String name() {
            return isSpell() ? "spell " + spell : ItemCatalog.get().name(item);
        }
    }

    private static final ItemGroups DEFAULT = load(ItemCatalog.get());

    private final Map<Member, List<Member>> substitutes = new HashMap<>();
    private final Map<Integer, List<Integer>> itemAlternatives = new HashMap<>();
    private final List<String> groupNames = new ArrayList<>();

    private ItemGroups(ItemCatalog catalog, List<String> lines) {
        Map<Member, Set<Member>> alts = new HashMap<>();
        for (String raw : lines) {
            String line = raw.strip();
            if (line.isEmpty() || line.startsWith("#")) continue;
            int colon = line.indexOf(": ");
            if (colon < 0) throw new IllegalArgumentException("item-groups.txt: expected '<group>: <members>': " + line);
            String group = line.substring(0, colon);
            groupNames.add(group);
            List<Member> members = new ArrayList<>();
            for (String k : line.substring(colon + 2).split(",")) {
                members.add(member(catalog, k.strip()));
            }
            checkAim(catalog, group, members);
            for (int i = 0; i < members.size(); i++) {
                List<Member> order = new ArrayList<>();
                for (int dist = 1; dist < members.size(); dist++) {
                    if (i + dist < members.size()) order.add(members.get(i + dist));
                    if (i - dist >= 0) order.add(members.get(i - dist));
                }
                alts.computeIfAbsent(members.get(i), x -> new LinkedHashSet<>()).addAll(order);
            }
        }
        alts.forEach((m, s) -> {
            List<Member> list = List.copyOf(s);
            substitutes.put(m, list);
            if (!m.isSpell()) {
                itemAlternatives.put(m.item(), list.stream().filter(x -> !x.isSpell()).map(Member::item).toList());
            }
        });
    }

    private static Member member(ItemCatalog catalog, String key) {
        if (key.startsWith(SPELL_PREFIX)) {
            String name = key.substring(SPELL_PREFIX.length());
            if (!catalog.isSpell(name)) throw new IllegalArgumentException("item-groups.txt: unknown spell '" + name + "'");
            return new Member(ItemCatalog.NONE, name);
        }
        int id = catalog.id(key);
        if (id == ItemCatalog.NONE) throw new IllegalArgumentException("item-groups.txt: unknown item '" + key + "'");
        return new Member(id, null);
    }

    /**
     * The keys after a substitute's item or spell are kept, so a group must not mix members that
     * ask for a direction with ones that don't. Wands are aimed; potions, scrolls, staffs and food
     * are not; rods can be either and aren't checked. Spells must agree with the rest.
     */
    private static void checkAim(ItemCatalog catalog, String group, List<Member> members) {
        Boolean aimed = null;
        for (Member m : members) {
            Boolean a = null;
            if (m.isSpell()) {
                String s = catalog.spellAim(m.spell());
                if ("?".equals(s)) throw new IllegalArgumentException("item-groups.txt: spell '" + m.spell() + "' is aimed in some classes only");
                a = "aimed".equals(s);
            } else {
                String type = catalog.type(m.item());
                if (type.equals("wand")) a = true;
                else if (Set.of("potion", "scroll", "staff", "food", "mushroom").contains(type)) a = false;
            }
            if (a == null) continue;
            if (aimed != null && !aimed.equals(a)) {
                throw new IllegalArgumentException("item-groups.txt: group '" + group + "' mixes aimed and not aimed members ("
                        + m.name() + ")");
            }
            aimed = a;
        }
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

    /** Item substitutes for an item, best first; empty if it is in no group. */
    public List<Integer> alternatives(int id) {
        return itemAlternatives.getOrDefault(id, Collections.emptyList());
    }

    /** Item and spell substitutes for an item, best first. */
    public List<Member> substitutes(int id) {
        return substitutes.getOrDefault(new Member(id, null), Collections.emptyList());
    }

    /** Item and spell substitutes for a spell (full name), best first. */
    public List<Member> spellSubstitutes(String spell) {
        return substitutes.getOrDefault(new Member(ItemCatalog.NONE, spell), Collections.emptyList());
    }

    /** As {@link #spellSubstitutes}, for a name as the spells panel shows it (cut to its width). */
    public List<Member> spellSubstitutesShown(String panelName) {
        for (Map.Entry<Member, List<Member>> e : substitutes.entrySet()) {
            if (e.getKey().isSpell() && angband.training.spells.SpellPanel.sameName(panelName, e.getKey().spell())) {
                return e.getValue();
            }
        }
        return Collections.emptyList();
    }

    public List<String> groupNames() {
        return Collections.unmodifiableList(groupNames);
    }
}
