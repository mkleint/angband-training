package angband.training.nav;

import angband.training.store.StoreScreen;

/**
 * Shared discrete high-level skill vocabulary used by both Phase 2 rule-based navigation
 * ({@link RuleNavPlanner}) and Phase 3 hindsight-trained {@code SkillPolicy}.
 */
public enum NavSkill {
    TACTICAL("tactical", -1),
    EXPLORE("explore", -1),
    GOTO_DOWN_STAIRS("goto-down-stairs", -1),
    GOTO_UP_STAIRS("goto-up-stairs", -1),
    STAGE_AT_UP_STAIRS("stage-at-up-stairs", -1),
    FETCH_LOOT("fetch-loot", -1),
    SAFE_REST("safe-rest", -1),
    SEARCH_DEAD_END("search-dead-end", -1),
    TOWN_SHOP_0("town-shop-0", StoreScreen.STORE_GENERAL),
    TOWN_SHOP_1("town-shop-1", StoreScreen.STORE_ARMOR),
    TOWN_SHOP_2("town-shop-2", StoreScreen.STORE_WEAPON),
    TOWN_SHOP_3("town-shop-3", StoreScreen.STORE_BOOK),
    TOWN_SHOP_4("town-shop-4", StoreScreen.STORE_ALCHEMY),
    TOWN_SHOP_5("town-shop-5", StoreScreen.STORE_MAGIC),
    TOWN_SHOP_6("town-shop-6", StoreScreen.STORE_BLACK);

    public static final int NUM_SKILLS = values().length;

    private static final NavSkill[] TOWN_SHOPS = {
            TOWN_SHOP_0, TOWN_SHOP_1, TOWN_SHOP_2, TOWN_SHOP_3,
            TOWN_SHOP_4, TOWN_SHOP_5, TOWN_SHOP_6
    };

    private final String cliName;
    private final int storeType;

    NavSkill(String cliName, int storeType) {
        this.cliName = cliName;
        this.storeType = storeType;
    }

    public String cliName() {
        return cliName;
    }

    /** Returns {@link StoreScreen} store type ({@code 0..6}) for {@code TOWN_SHOP_*}, or {@code -1} otherwise. */
    public int townStoreType() {
        return storeType;
    }

    public boolean isTownShop() {
        return storeType >= 0;
    }

    public boolean isNavigation() {
        return this != TACTICAL;
    }

    /** Returns {@code TOWN_SHOP_0..TOWN_SHOP_6} matching {@link StoreScreen} store type {@code 0..6}. */
    public static NavSkill townShop(int storeType) {
        if (storeType < 0 || storeType >= TOWN_SHOPS.length) {
            throw new IllegalArgumentException("Invalid storeType: " + storeType);
        }
        return TOWN_SHOPS[storeType];
    }
}
