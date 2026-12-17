// the LRU of the MoE cache when a restored cache gets the experts of the released one back, without a backend

// the LRU is internal to this file
#include "../src/llama-moe-cache.cpp"

#include <random>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static constexpr int32_t n_expert = 16;
static constexpr int32_t n_used   = 4;
static constexpr int32_t n_zero   = 2;

using key_lists = std::vector<std::vector<int32_t>>;

struct test_cache {
    std::vector<int32_t> ils;
    std::vector<std::vector<int32_t>> maps;
    moe_cache_lru lru;

    test_cache(int32_t n_layer, std::vector<int32_t> layers, int32_t n_slots) : ils(std::move(layers)), maps(n_layer, std::vector<int32_t>(n_expert, n_slots)) {
        lru.init(n_layer, n_expert, n_slots);
        for (int32_t il : ils) {
            lru.slot_map[il] = maps[il].data();
        }
    }

    // the cached experts of each class list, the least recently used first
    key_lists lists() const {
        key_lists res(moe_cache_lru::n_class);
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
                if (lru.key_of[s] >= 0) {
                    res[c].push_back(lru.key_of[s]);
                }
            }
        }
        return res;
    }

    std::vector<int32_t> keys() const {
        std::vector<int32_t> res;
        for (int32_t key : lru.key_of) {
            if (key >= 0) {
                res.push_back(key);
            }
        }
        std::sort(res.begin(), res.end());
        return res;
    }

    void check() const {
        int32_t n_listed = 0;
        int32_t n_filled = 0;
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            int32_t last = -1;
            bool    used = false;
            for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
                CHECK(++n_listed <= lru.n_slots);
                CHECK(lru.prev[s] == last);
                CHECK(lru.list_of[s] == c);
                const int32_t key = lru.key_of[s];
                if (key < 0) {
                    // victim() only looks for an empty slot at the head of list 0
                    CHECK(c == 0 && !used && s > last);
                } else {
                    used = true;
                    n_filled++;
                    CHECK(lru.class_of(key) == c);
                    CHECK(lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] == s);
                    CHECK(lru.last_use[key] >= 0 && lru.last_use[key] < lru.clock[lru.key_layer(key)]);
                }
                last = s;
            }
            CHECK(lru.tail[c] == last);
        }
        CHECK(n_listed == lru.n_slots);
        CHECK(n_filled == lru.n_filled);

        int32_t n_mapped = 0;
        for (int32_t il : ils) {
            n_mapped += (int32_t) std::count_if(maps[il].begin(), maps[il].end(), [&](int32_t s) { return s < lru.n_slots; });
        }
        CHECK(n_mapped == n_filled);
    }

    // an empty cache gets the slots in the order of the keys
    void check_refilled(int32_t n) const {
        check();
        CHECK(n == lru.n_filled);
        for (int32_t s = 0; s < lru.n_slots; ++s) {
            CHECK((lru.key_of[s] >= 0) == (s < n));
            CHECK(s == 0 || s >= n || lru.key_of[s - 1] < lru.key_of[s]);
        }
    }

    struct result {
        size_t n_hit;
        std::vector<int32_t> filled;
        std::vector<int32_t> cpu;

        bool operator==(const result & o) const { return n_hit == o.n_hit && filled == o.filled && cpu == o.cpu; }
    };

    result plan(int32_t il, const std::vector<int32_t> & ids, bool share) {
        std::vector<moe_cache_lru::fill> fills;
        std::vector<moe_cache_lru::fill> cpu;
        result res;
        share = share && lru.n_filled == lru.n_slots;
        CHECK(lru.plan(il, ids.data(), ids.size(), ids.size()/n_used, n_used, n_zero, [&](size_t n) { return share ? n/2 : 0; }, fills, cpu, res.n_hit));
        for (const auto & f : fills) {
            res.filled.push_back(f.expert);
        }
        for (const auto & f : cpu) {
            res.cpu.push_back(f.expert);
        }
        return res;
    }
};

// skewed selections, so that the experts spread over the classes
static std::vector<int32_t> random_ids(std::mt19937 & rng, int32_t il, int32_t n_tokens) {
    std::vector<int32_t> res;
    for (int32_t it = 0; it < n_tokens; ++it) {
        std::vector<int32_t> token;
        while ((int32_t) token.size() < n_used) {
            const double  u = rng()/4294967296.0;
            const int32_t e = ((int32_t) (u*u*u*n_expert) + 5*il) % n_expert;
            if (std::find(token.begin(), token.end(), e) == token.end()) {
                token.push_back(e);
            }
        }
        res.insert(res.end(), token.begin(), token.end());
    }
    return res;
}

// the caches have disjoint layers, the last layer of the model sees fewer tokens
static void run(const std::vector<test_cache *> & caches, std::mt19937 & rng, int n_steps, bool share) {
    const int32_t n_layer = (int32_t) caches[0]->maps.size();
    for (int i = 0; i < n_steps; ++i) {
        const int32_t n_tokens = 1 + (int32_t) (rng() % 3);
        for (int32_t il = 0; il < n_layer; ++il) {
            const std::vector<int32_t> ids = random_ids(rng, il, il == n_layer - 1 ? 1 : n_tokens);
            for (test_cache * c : caches) {
                if (std::find(c->ils.begin(), c->ils.end(), il) != c->ils.end()) {
                    c->plan(il, ids, share);
                    c->check();
                }
            }
        }
    }
}

// both caches make the same decisions from now on
static void check_same(test_cache & a, test_cache & b, std::mt19937 & rng, bool share) {
    CHECK(a.lists() == b.lists());
    for (int i = 0; i < 200; ++i) {
        for (int32_t il : a.ils) {
            const std::vector<int32_t> ids = random_ids(rng, il, 1 + (int32_t) (rng() % 3));
            CHECK(a.plan(il, ids, share) == b.plan(il, ids, share));
            b.check();
            CHECK(a.lists() == b.lists());
        }
    }
    CHECK(a.lru.crf == b.lru.crf && a.lru.last_use == b.lru.last_use && a.lru.clock == b.lru.clock);
}

// the n experts that victim() keeps the longest
static std::vector<int32_t> keep_best(const test_cache & src, int32_t n) {
    moe_cache_lru lru = src.lru;
    std::vector<int32_t> res = src.keys();
    while ((int32_t) res.size() > n) {
        const int32_t s = lru.victim(-1);
        CHECK(lru.key_of[s] >= 0);
        res.erase(std::find(res.begin(), res.end(), lru.key_of[s]));
        // unlink the slot
        (lru.prev[s] >= 0 ? lru.next[lru.prev[s]] : lru.head[lru.list_of[s]]) = lru.next[s];
        (lru.next[s] >= 0 ? lru.prev[lru.next[s]] : lru.tail[lru.list_of[s]]) = lru.prev[s];
    }
    return res;
}

// the keys of list that are in keep
static std::vector<int32_t> filter(const std::vector<int32_t> & list, const std::vector<int32_t> & keep) {
    std::vector<int32_t> res;
    std::copy_if(list.begin(), list.end(), std::back_inserter(res), [&](int32_t key) { return std::find(keep.begin(), keep.end(), key) != keep.end(); });
    return res;
}

static void test_same_size(std::mt19937 & rng, bool share, int n_steps) {
    const std::vector<int32_t> ils = { 0, 1, 3, 4 }; // layer 2 is not in the group
    test_cache src(5, ils, 40);
    run({ &src }, rng, n_steps, share);

    llama_moe_cache_snapshot snap;
    src.lru.save(snap, src.ils);
    test_cache dst(5, ils, 40);
    dst.check_refilled(dst.lru.refill(snap, dst.ils));
    CHECK(dst.keys() == src.keys());
    check_same(src, dst, rng, share);
}

static void test_fewer_slots(std::mt19937 & rng, int32_t n_slots) {
    const std::vector<int32_t> ils = { 0, 1, 2, 3 };
    test_cache src(4, ils, 40);
    run({ &src }, rng, 100, false);

    llama_moe_cache_snapshot snap;
    src.lru.save(snap, src.ils);
    test_cache dst(4, ils, n_slots);
    dst.check_refilled(dst.lru.refill(snap, dst.ils));
    CHECK(dst.lru.n_filled == n_slots);
    CHECK(dst.keys() == keep_best(src, n_slots));
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        CHECK(dst.lists()[c] == filter(src.lists()[c], dst.keys()));
    }
    CHECK(dst.lru.crf == src.lru.crf && dst.lru.last_use == src.lru.last_use && dst.lru.clock == src.lru.clock);
    run({ &dst }, rng, 100, true);
}

static void test_more_slots(std::mt19937 & rng) {
    const std::vector<int32_t> ils = { 0, 1, 2, 3 };
    test_cache src(4, ils, 24);
    run({ &src }, rng, 100, false);

    llama_moe_cache_snapshot snap;
    src.lru.save(snap, src.ils);
    test_cache dst(4, ils, 40);
    dst.check_refilled(dst.lru.refill(snap, dst.ils));
    CHECK(dst.lists() == src.lists());

    // the misses take the empty slots first
    while (dst.lru.n_filled < dst.lru.n_slots) {
        const std::vector<int32_t> before = dst.keys();
        const int32_t il       = (int32_t) (rng() % 4);
        const int32_t n_filled = dst.lru.n_filled;
        const int32_t n_miss   = (int32_t) dst.plan(il, random_ids(rng, il, 1), false).filled.size();
        dst.check();
        CHECK(dst.lru.n_filled == std::min(n_filled + n_miss, dst.lru.n_slots));
        if (n_filled + n_miss <= dst.lru.n_slots) {
            const std::vector<int32_t> after = dst.keys();
            CHECK(std::includes(after.begin(), after.end(), before.begin(), before.end()));
        }
    }
    run({ &dst }, rng, 100, true);
}

// the layers can be in other groups than at the release (see llama_moe_cache::borrow)
static void test_other_groups(std::mt19937 & rng) {
    const int32_t n_layer = 5;
    test_cache a(n_layer, { 0, 1, 2 }, 24);
    test_cache b(n_layer, { 3, 4 }, 16);
    run({ &a, &b }, rng, 100, false);

    llama_moe_cache_snapshot snap;
    a.lru.save(snap, a.ils);
    b.lru.save(snap, b.ils);

    // two groups to one: the order within each of them stays
    test_cache one(n_layer, { 0, 1, 2, 3, 4 }, 40);
    one.check_refilled(one.lru.refill(snap, one.ils));
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        const std::vector<int32_t> list = one.lists()[c];
        CHECK(filter(list, a.keys()) == a.lists()[c]);
        CHECK(filter(list, b.keys()) == b.lists()[c]);
        CHECK(list.size() == a.lists()[c].size() + b.lists()[c].size());
    }

    // only the statistics: the slots stay empty
    test_cache stats(n_layer, { 3, 4 }, 16);
    stats.lru.load_stats(snap, stats.ils);
    stats.check_refilled(0);
    for (int32_t key = 0; key < n_layer*n_expert; ++key) {
        const bool own = key >= 3*n_expert;
        CHECK(stats.lru.crf[key]      == (own ? b.lru.crf[key]      : 0.0f));
        CHECK(stats.lru.last_use[key] == (own ? b.lru.last_use[key] : -1));
    }
    run({ &stats }, rng, 100, false);

    // one group to two
    llama_moe_cache_snapshot snap_one;
    one.lru.save(snap_one, one.ils);
    test_cache a2(n_layer, a.ils, 24);
    test_cache b2(n_layer, b.ils, 16);
    a2.check_refilled(a2.lru.refill(snap_one, a2.ils));
    b2.check_refilled(b2.lru.refill(snap_one, b2.ils));
    check_same(a, a2, rng, false);
    check_same(b, b2, rng, false);
}

static void test_empty(std::mt19937 & rng) {
    const std::vector<int32_t> ils = { 0, 1 };

    // no snapshot, e.g. the context started without its cache
    test_cache a(2, ils, 16);
    a.check_refilled(a.lru.refill({}, a.ils));
    run({ &a }, rng, 50, false);

    // a cache that was not used
    llama_moe_cache_snapshot snap;
    test_cache b(2, ils, 16);
    b.lru.save(snap, b.ils);
    test_cache c(2, ils, 16);
    c.check_refilled(c.lru.refill(snap, c.ils));
    check_same(b, c, rng, false);
}

int main() {
    std::mt19937 rng(1234);
    for (int i = 0; i < 20; ++i) {
        test_same_size(rng, false, 100);
        test_same_size(rng, true, 100);
        test_same_size(rng, false, 1); // some slots are still empty
        for (int32_t n_slots : { 39, 25, 13 }) {
            test_fewer_slots(rng, n_slots);
        }
        test_more_slots(rng);
        test_other_groups(rng);
        test_empty(rng);
    }
    printf("OK\n");
    return 0;
}
