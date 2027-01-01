// tests the drafts of common_ngram_suffix against a brute-force search, at every position of random token streams

#include "ngram-map.h"
#include "ngram-suffix.h"
#include "speculative.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using tokens = std::vector<llama_token>;

// T = hist + [id_last], n = |T|. for each k, longest first: the largest e <= n-2 such that T[n-k..n) occurred ending at e,
// then draft[i] = T[e + 1 + i % (n - 1 - e)]; else the largest such e in shared, then the tokens after e up to a separator
static int32_t draft_ref(int32_t n_min_match, const tokens & hist, llama_token id_last, int32_t n_draft, tokens & out, const tokens & shared = {}) {
    std::vector<int32_t> ks;
    for (const int32_t k : { 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2 }) {
        if (k > n_min_match) {
            ks.push_back(k);
        }
    }
    ks.push_back(n_min_match);

    tokens t = hist;
    t.push_back(id_last);
    const int32_t n = (int32_t) t.size();

    out.clear();
    for (const int32_t k : ks) {
        auto ends_at = [&](const tokens & src, int32_t e) {
            for (int32_t i = 0; i < k; ++i) {
                if (src[e - i] != t[n - 1 - i]) {
                    return false;
                }
            }
            return true;
        };
        for (int32_t e = n - 2; e >= k - 1; --e) {
            if (!ends_at(t, e)) {
                continue;
            }
            const int32_t period = n - 1 - e;
            for (int32_t i = 0; i < n_draft; ++i) {
                out.push_back(t[e + 1 + i % period]);
            }
            return k;
        }
        if (n < k) {
            continue;
        }
        for (int32_t e = (int32_t) shared.size() - 1; e >= k - 1; --e) {
            if (!ends_at(shared, e)) {
                continue;
            }
            for (int32_t i = e + 1; i < (int32_t) shared.size() && shared[i] != LLAMA_TOKEN_NULL && (int32_t) out.size() < n_draft; ++i) {
                out.push_back(shared[i]);
            }
            if (!out.empty()) {
                return k;
            }
            break; // only the most recent occurrence is indexed
        }
    }

    return 0;
}

static void test_random(uint32_t seed, int32_t n_min_match, int32_t n_draft) {
    // random tokens, copies of earlier spans and short loops
    std::mt19937 rng(seed);
    tokens all;
    while (all.size() < 3000) {
        const int32_t mode = rng() % 4;
        if (mode == 0 || all.size() < 64) {
            const int32_t len = 1 + rng() % 40;
            for (int32_t i = 0; i < len; ++i) {
                all.push_back(rng() % 50);
            }
        } else if (mode == 1 || mode == 2) {
            const int32_t len = 8 + rng() % 120;
            const int32_t src = rng() % (all.size() - 1);
            for (int32_t i = 0; i < len && src + i < (int32_t) all.size(); ++i) {
                all.push_back(all[src + i]);
            }
        } else {
            const int32_t period = 1 + rng() % 9;
            const int32_t len    = 10 + rng() % 60;
            const size_t  base   = all.size();
            for (int32_t i = 0; i < period; ++i) {
                all.push_back(rng() % 50);
            }
            for (int32_t i = period; i < len; ++i) {
                all.push_back(all[base + i % period]);
            }
        }
    }

    // one token at a time as in generation, and in chunks
    common_ngram_suffix idx_inc(n_min_match);
    common_ngram_suffix idx_chunk(n_min_match);

    tokens hist;
    tokens out;
    tokens out_chunk;
    tokens out_ref;
    int32_t n_hits = 0;
    for (size_t p = 1; p < all.size(); ++p) {
        hist.assign(all.begin(), all.begin() + p - 1);
        idx_inc.sync(hist, false);
        if (p % 37 == 0) {
            idx_chunk.sync(hist);
        }

        const int32_t k = idx_inc.draft(all[p - 1], n_draft, out);
        assert(k == draft_ref(n_min_match, hist, all[p - 1], n_draft, out_ref));
        assert(out == out_ref);
        n_hits += k > 0;

        if (p % 37 == 0) {
            assert(idx_chunk.draft(all[p - 1], n_draft, out_chunk) == k);
            assert(out_chunk == out);
        }
    }
    assert(n_hits > 0);

    // a history edited in the middle is indexed again
    tokens edited = hist;
    edited[edited.size()/2] = 49 - edited[edited.size()/2];
    idx_inc.sync(edited);
    assert(idx_inc.tokens() == edited);
    assert(idx_inc.draft(all.back(), n_draft, out) == draft_ref(n_min_match, edited, all.back(), n_draft, out_ref));
    assert(out == out_ref);

    // a shorter history (context shift) is indexed again, also with the check of the end only
    const tokens shifted(edited.begin() + 100, edited.end());
    idx_inc.sync(shifted, false);
    assert(idx_inc.tokens() == shifted);

    // another conversation, the first one with every 97th token changed: drafts also copy from the first one, shared
    common_ngram_suffix shared(n_min_match);
    tokens shared_ref;
    for (const llama_token t : all) {
        shared.push_back(t);
        shared_ref.push_back(t);
    }
    shared.push_back(LLAMA_TOKEN_NULL);
    shared_ref.push_back(LLAMA_TOKEN_NULL);

    tokens other = all;
    for (size_t i = 0; i < other.size(); i += 97) {
        other[i] = 49 - other[i];
    }

    common_ngram_suffix idx_other(n_min_match);
    int32_t n_from_shared = 0;
    for (size_t p = 1; p < other.size(); ++p) {
        hist.assign(other.begin(), other.begin() + p - 1);
        idx_other.sync(hist, false);

        const int32_t k = idx_other.draft(other[p - 1], n_draft, out, &shared);
        assert(k == draft_ref(n_min_match, hist, other[p - 1], n_draft, out_ref, shared_ref));
        assert(out == out_ref);
        n_from_shared += k > 0 && idx_other.draft(other[p - 1], n_draft, out_chunk) == 0;
    }
    assert(n_from_shared > 0);

    printf("  seed %u, min match %d, n_draft %d: %d drafts, %d from the shared history\n", seed, n_min_match, n_draft, n_hits, n_from_shared);
}

// ngram-map-k drafts only once a key was seen min_hits times
static void test_map_k_min_hits() {
    common_ngram_map map(4, 8, true, 3);

    tokens hist;
    common_ngram_map_begin(map, hist);

    tokens out;
    for (int32_t i = 0; i < 6 * 40; ++i) {
        if (i > 0 && i % 40 == 0) { // the same key once per period, first seen at 40
            out.clear();
            common_ngram_map_draft(map, hist, 100, out);
            assert(out.size() == (i / 40 >= 4 ? 8 : 0));
        }
        hist.push_back(100 + i % 40);
    }
}

// ngram-map-k4v drafts the value seen most often after the key, not the latest one
static void test_map_k4v_most_frequent() {
    common_ngram_map map(4, 4, false, 1);

    tokens hist;
    llama_token filler = 1000;
    auto add = [&](const tokens & value) {
        hist.insert(hist.end(), { 1, 2, 3, 4 });
        hist.insert(hist.end(), value.begin(), value.end());
        for (int32_t i = 0; i < 5; ++i) {
            hist.push_back(filler++);
        }
    };
    hist.push_back(filler++);
    for (int32_t i = 0; i < 5; ++i) {
        add({ 100, 101, 102, 103 });
    }
    add({ 200, 201, 202, 203 });
    hist.insert(hist.end(), { 1, 2, 3 });
    common_ngram_map_begin(map, hist);

    tokens out;
    common_ngram_map_draft(map, hist, 4, out);
    assert((out == tokens{ 100, 101, 102, 103 }));
}

// ngram-simple drafts only when the key is in the history min_hits times
static void test_simple_min_hits() {
    for (const int32_t min_hits : { 1, 2, 3 }) {
        common_params_speculative params;
        params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        params.ngram_simple.size_n   = 4;
        params.ngram_simple.size_m   = 8;
        params.ngram_simple.min_hits = min_hits;
        common_speculative_ptr spec(common_speculative_init(params, 1));

        tokens hist = { 1 }; // a match at position 0 is not used
        common_speculative_begin(spec.get(), 0, hist);

        for (int32_t i = 0; i < 6 * 40; ++i) {
            if (i % 40 == 3) { // the key 100 .. 103 was seen once per earlier period
                tokens out;
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp.drafting = true;
                dp.pos0     = hist.size();
                dp.id_last  = 103;
                dp.prompt   = &hist;
                dp.result   = &out;
                common_speculative_draft(spec.get());

                assert(out.size() == (i / 40 >= min_hits ? 8 : 0));
                for (size_t j = 0; j < out.size(); ++j) {
                    assert(out[j] == 104 + (int32_t) j);
                }
            }
            hist.push_back(100 + i % 40);
        }
    }
}

// the tokens kept by a context shift can be drafted from right after each shift
static void test_map_shift(common_speculative_type type) {
    const int32_t n_ctx  = 512;
    const int32_t period = 90; // not a divisor of the discarded length

    common_params_speculative params;
    params.types = { type };
    common_speculative_ptr spec(common_speculative_init(params, 1));

    tokens hist;
    common_speculative_begin(spec.get(), 0, hist);

    int32_t n_shifts = 0;
    bool    shifted  = false;
    for (int32_t pos = 0; n_shifts < 5 || shifted; ++pos) {
        if ((int32_t) hist.size() == n_ctx) {
            const int32_t n_discard = (n_ctx - 1)/2;
            hist.erase(hist.begin() + 1, hist.begin() + 1 + n_discard);
            common_speculative_shift(spec.get(), 0, -n_discard);
            common_speculative_begin(spec.get(), 0, hist);
            n_shifts++;
            shifted = true;
        }

        tokens out;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = hist.size();
        dp.id_last  = 100 + pos % period;
        dp.prompt   = &hist;
        dp.result   = &out;
        common_speculative_draft(spec.get());

        for (size_t i = 0; i < out.size(); ++i) {
            assert(out[i] == 100 + (pos + 1 + (int32_t) i) % period);
        }
        if (shifted) {
            assert(!out.empty());
            shifted = false;
        }
        if (!out.empty()) {
            common_speculative_accept(spec.get(), 0, out.size());
        }

        hist.push_back(100 + pos % period);
    }
}

// a new prompt in place of the previous one: from token n_same on, drafts do not use what was there before
// is_repeated: the previous prompt ends with a copy of the common start
static void test_map_new_prompt(bool key_only, int32_t n_same, int32_t n_prev, int32_t n_next, bool is_repeated = false) {
    common_ngram_map map(4, 8, key_only, 1);

    std::mt19937 rng(5);
    auto add_random = [&](tokens & dst, int32_t n) {
        while ((int32_t) dst.size() < n) {
            dst.push_back(rng() % 30000);
        }
    };
    // quotes of 10 tokens each, copied from the prompt; returns how many are drafted right
    auto quote = [&](tokens hist) {
        const tokens src = hist;
        int32_t n_ok = 0;
        for (int32_t o = 20; o + 40 < (int32_t) src.size(); o += 40) {
            hist.insert(hist.end(), src.begin() + o, src.begin() + o + 10);
            tokens out;
            common_ngram_map_draft(map, hist, src[o + 10], out);
            if (!out.empty()) {
                common_ngram_map_accept(map, out.size());
            }
            n_ok += out.size() == 8 && std::equal(out.begin(), out.end(), src.begin() + o + 11);
            hist.push_back(src[o + 10]);
        }
        return n_ok;
    };

    tokens prev;
    add_random(prev, n_prev);
    const tokens same(prev.begin(), prev.begin() + n_same);
    if (is_repeated) {
        prev.insert(prev.end(), same.begin(), same.end());
        add_random(prev, prev.size() + 100);
    }
    common_ngram_map_begin(map, prev);
    assert(quote(prev) == ((int32_t) prev.size() - 21)/40);

    tokens next = same;
    add_random(next, n_next);
    common_ngram_map_begin(map, next);
    assert(quote(next) == (n_next - 21)/40);
}

// the context shifts of a conversation do not push the earlier conversations out of the shared history
static void test_suffix_shift_shared() {
    const int32_t n_ctx = 512;

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX };
    params.ngram_suffix.n_shared = 4*n_ctx;
    common_speculative_ptr spec(common_speculative_init(params, 1));

    std::mt19937 rng(4);
    tokens first;
    for (int32_t i = 0; i < 200; ++i) {
        first.push_back(rng() % 30000);
    }
    common_speculative_begin(spec.get(), 0, first);

    tokens hist = { 1 };
    common_speculative_begin(spec.get(), 0, hist);

    auto draft = [&](const tokens & prompt, llama_token id_last) {
        tokens out;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = prompt.size();
        dp.id_last  = id_last;
        dp.prompt   = &prompt;
        dp.result   = &out;
        common_speculative_draft(spec.get());
        return out;
    };

    for (int32_t n_shifts = 0; n_shifts < 20; ++n_shifts) {
        while ((int32_t) hist.size() < n_ctx) {
            hist.push_back(rng() % 30000);
        }
        draft(hist, 0);

        const int32_t n_discard = (n_ctx - 1)/2;
        hist.erase(hist.begin() + 1, hist.begin() + 1 + n_discard);
        common_speculative_shift(spec.get(), 0, -n_discard);
        common_speculative_begin(spec.get(), 0, hist);
    }

    // quote the first conversation
    hist.insert(hist.end(), first.begin() + 50, first.begin() + 90);
    const tokens out = draft(hist, first[90]);
    assert(!out.empty());
    assert(std::equal(out.begin(), out.end(), first.begin() + 91));
}

int main() {
    test_map_k_min_hits();
    test_map_k4v_most_frequent();
    test_simple_min_hits();

    test_map_shift(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
    test_map_shift(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);

    for (const bool key_only : { true, false }) {
        test_map_new_prompt(key_only,   0, 1000, 2000);
        test_map_new_prompt(key_only,   0, 1000,  500);
        test_map_new_prompt(key_only, 600, 1000, 2000);
        test_map_new_prompt(key_only, 600, 1000,  800);
        test_map_new_prompt(key_only, 600, 1000, 2000, true);
        test_map_new_prompt(key_only, 600, 1000,  800, true);
    }

    test_suffix_shift_shared();

    test_random(1, 16, 32); // default
    test_random(2,  4,  7); // short matches: many hits and loops
    test_random(3, 20, 16); // min match between two of the fixed lengths

    printf("OK\n");

    return 0;
}
