// the LRU of the MoE cache when a restored cache gets the experts of the released one back, without a backend

// the LRU is internal to this file
#include "../src/llama-moe-cache.cpp"

#include <cstddef>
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

static void test_more_slots(std::mt19937 & rng, int n_steps) {
    const std::vector<int32_t> ils = { 0, 1, 2, 3 };
    test_cache src(4, ils, 24);
    run({ &src }, rng, n_steps, false);

    llama_moe_cache_snapshot snap;
    src.lru.save(snap, src.ils);
    test_cache dst(4, ils, 40);
    dst.check_refilled(dst.lru.refill(snap, dst.ils));

    // the cached experts stay, and the most used of the others are added
    const std::vector<int32_t> old  = src.keys();
    const std::vector<int32_t> keys = dst.keys();
    CHECK(std::includes(keys.begin(), keys.end(), old.begin(), old.end()));
    const moe_cache_lru & lru = src.lru;
    int32_t n_used_experts = 0;
    float   min_added      = INFINITY;
    float   max_left       = 0.0f;
    for (int32_t key = 0; key < 4*n_expert; ++key) {
        if (lru.last_use[key] < 0) {
            CHECK(!std::binary_search(keys.begin(), keys.end(), key));
            continue;
        }
        n_used_experts++;
        const float crf = lru.crf[key]*moe_cache_lru::decay(lru.clock[lru.key_layer(key)] - lru.last_use[key]);
        if (!std::binary_search(keys.begin(), keys.end(), key)) {
            max_left = std::max(max_left, crf);
        } else if (!std::binary_search(old.begin(), old.end(), key)) {
            min_added = std::min(min_added, crf);
        }
    }
    CHECK(min_added >= max_left);
    CHECK(dst.lru.n_filled == std::min(n_used_experts, 40));
    for (const auto & list : dst.lists()) {
        for (size_t i = 1; i < list.size(); ++i) {
            CHECK(snap.age({ lru.key_layer(list[i - 1]), lru.key_expert(list[i - 1]) }) >= snap.age({ lru.key_layer(list[i]), lru.key_expert(list[i]) }));
        }
    }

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

static std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static void write_bytes(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char *) bytes.data(), (std::streamsize) bytes.size());
}

static bool same(const llama_moe_cache_snapshot & a, const llama_moe_cache_snapshot & b) {
    if (a.layers.size() != b.layers.size() || a.lists.size() != b.lists.size()) {
        return false;
    }
    for (const auto & [il, l] : a.layers) {
        const auto it = b.layers.find(il);
        if (it == b.layers.end() || it->second.clock != l.clock || it->second.crf != l.crf || it->second.last_use != l.last_use) {
            return false;
        }
    }
    for (size_t c = 0; c < a.lists.size(); ++c) {
        if (a.lists[c].size() != b.lists[c].size()) {
            return false;
        }
        for (size_t i = 0; i < a.lists[c].size(); ++i) {
            if (a.lists[c][i].il != b.lists[c][i].il || a.lists[c][i].e != b.lists[c][i].e) {
                return false;
            }
        }
    }
    return true;
}

// a cache of the next start gets the experts of a snapshot file, a file that is not of this cache is refused
static void test_file(std::mt19937 & rng) {
    const int32_t n_layer = 5;
    const std::vector<int32_t> ils = { 0, 1, 3, 4 };
    const llama_moe_cache_file_model model = { n_layer, n_expert, 123456789, 987654321 };
    const std::string path = "test-moe-cache-warm.bin";

    test_cache src(n_layer, ils, 40);
    run({ &src }, rng, 100, false);
    llama_moe_cache_snapshot snap;
    src.lru.save(snap, src.ils);

    std::string err;
    llama_moe_cache_snapshot read;
    std::remove(path.c_str());
    CHECK(!llama_moe_cache_snapshot_read(path, model, read, err) && !err.empty());

    CHECK(llama_moe_cache_snapshot_write(path, model, snap));
    CHECK(read_bytes(path + ".tmp").empty());
    CHECK(llama_moe_cache_snapshot_read(path, model, read, err) && err.empty());
    CHECK(same(snap, read));

    test_cache dst(n_layer, ils, 40);
    dst.check_refilled(dst.lru.refill(read, dst.ils));
    CHECK(dst.keys() == src.keys());
    check_same(src, dst, rng, false);

    // a second write replaces the file
    src.lru.save(snap = {}, src.ils);
    CHECK(llama_moe_cache_snapshot_write(path, model, snap));
    CHECK(llama_moe_cache_snapshot_read(path, model, read, err) && same(snap, read));

    for (llama_moe_cache_file_model other : { llama_moe_cache_file_model{ n_layer + 1, n_expert, model.n_elements, model.size },
            llama_moe_cache_file_model{ n_layer, n_expert*2, model.n_elements, model.size },
            llama_moe_cache_file_model{ n_layer, n_expert, model.n_elements + 1, model.size },
            llama_moe_cache_file_model{ n_layer, n_expert, model.n_elements, model.size + 1 } }) {
        CHECK(!llama_moe_cache_snapshot_read(path, other, read, err) && err == "the file is of another model");
        CHECK(read.layers.empty() && read.lists.empty());
    }

    // layers with another number of experts are not written
    llama_moe_cache_snapshot bad = snap;
    bad.layers.begin()->second.crf.pop_back();
    CHECK(!llama_moe_cache_snapshot_write(path + ".bad", model, bad));
    CHECK(read_bytes(path + ".bad").empty());

    const std::vector<uint8_t> good = read_bytes(path);
    const std::string path_bad = path + ".bad";
    auto refused = [&](const std::vector<uint8_t> & bytes) {
        write_bytes(path_bad, bytes);
        llama_moe_cache_snapshot res;
        std::string why;
        const bool ok = llama_moe_cache_snapshot_read(path_bad, model, res, why);
        CHECK(ok || (!why.empty() && res.layers.empty() && res.lists.empty()));
        return !ok;
    };
    CHECK(!refused(good));

    // every shorter file, and a longer one
    for (size_t n = 0; n < good.size(); n += 1 + rng() % 7) {
        CHECK(refused(std::vector<uint8_t>(good.begin(), good.begin() + n)));
    }
    std::vector<uint8_t> longer = good;
    longer.push_back(0);
    CHECK(refused(longer));

    auto patched = [&](size_t offset, const void * value, size_t size) {
        std::vector<uint8_t> bytes = good;
        memcpy(bytes.data() + offset, value, size);
        return bytes;
    };
    const size_t off_layers = sizeof(moe_cache_file_header);
    const size_t off_crf    = off_layers + sizeof(int32_t) + sizeof(int64_t);
    const size_t off_use    = off_crf + n_expert*sizeof(float);
    const size_t layer_size = sizeof(int32_t) + sizeof(int64_t) + n_expert*(sizeof(float) + sizeof(int64_t));
    const size_t off_lists  = off_layers + snap.layers.size()*layer_size;

    const uint32_t magic = 0;
    CHECK(refused(patched(0, &magic, sizeof(magic))));
    const uint32_t version = 2;
    CHECK(refused(patched(sizeof(uint32_t), &version, sizeof(version))));
    const uint32_t many = 1000;
    CHECK(refused(patched(offsetof(moe_cache_file_header, n_layers), &many, sizeof(many))));
    CHECK(refused(patched(offsetof(moe_cache_file_header, n_lists), &many, sizeof(many))));

    // a layer that the model does not have, and the same layer twice
    const int32_t il_bad = n_layer;
    CHECK(refused(patched(off_layers, &il_bad, sizeof(il_bad))));
    const int32_t il_first = snap.layers.begin()->first;
    CHECK(refused(patched(off_layers + layer_size, &il_first, sizeof(il_first))));

    const int64_t clock_bad = -1;
    CHECK(refused(patched(off_layers + sizeof(int32_t), &clock_bad, sizeof(clock_bad))));

    // the first expert in the lists, in the first layer of the file or not
    size_t off_expert = off_lists;
    llama_moe_cache_snapshot::expert first = { -1, -1 };
    for (const auto & list : snap.lists) {
        off_expert += sizeof(uint32_t);
        if (!list.empty()) {
            first = list[0];
            break;
        }
    }
    CHECK(first.il >= 0);
    const size_t i_layer = std::distance(snap.layers.begin(), snap.layers.find(first.il));
    for (float crf : { std::nanf(""), INFINITY, -1.0f, 0.5f }) {
        CHECK(refused(patched(off_crf + i_layer*layer_size + first.e*sizeof(float), &crf, sizeof(crf))));
    }
    const int64_t use_late = snap.layers.at(first.il).clock + 1;
    CHECK(refused(patched(off_use + i_layer*layer_size + first.e*sizeof(int64_t), &use_late, sizeof(use_late))));
    // a cached expert was used
    const int64_t use_never = -1;
    CHECK(refused(patched(off_use + i_layer*layer_size + first.e*sizeof(int64_t), &use_never, sizeof(use_never))));

    for (llama_moe_cache_snapshot::expert x : { llama_moe_cache_snapshot::expert{ 2, first.e }, llama_moe_cache_snapshot::expert{ n_layer, first.e },
            llama_moe_cache_snapshot::expert{ first.il, n_expert }, llama_moe_cache_snapshot::expert{ first.il, -1 } }) {
        CHECK(refused(patched(off_expert, &x, sizeof(x))));
    }
    // the same expert twice
    size_t n_listed = 0;
    for (const auto & list : snap.lists) {
        n_listed += list.size();
    }
    CHECK(n_listed >= 2);
    const size_t off_last = good.size() - sizeof(first);
    CHECK(refused(patched(off_last, &first, sizeof(first))));

    std::remove(path.c_str());
    std::remove(path_bad.c_str());
}

int main() {
    std::mt19937 rng(1234);
    test_file(rng);
    for (int i = 0; i < 20; ++i) {
        test_same_size(rng, false, 100);
        test_same_size(rng, true, 100);
        test_same_size(rng, false, 1); // some slots are still empty
        for (int32_t n_slots : { 39, 25, 13 }) {
            test_fewer_slots(rng, n_slots);
        }
        test_more_slots(rng, 100);
        test_more_slots(rng, 2); // mostly fewer used experts than slots
        test_other_groups(rng);
        test_empty(rng);
    }
    printf("OK\n");
    return 0;
}
