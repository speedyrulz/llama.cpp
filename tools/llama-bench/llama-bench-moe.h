#pragma once

// helpers of the MoE cache options of llama-bench

#include "../../src/llama-ext.h" // staging API: llama_moe_cache_stats

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// the MoE cache of one test
struct llama_bench_moe {
    int   mib       = 0; // 0: no cache
    float cpu_share = 0.0f;
};

// comma separated shares, each in 0..1
static inline std::vector<float> llama_bench_parse_shares(const std::string & s) {
    std::vector<float> res;
    for (size_t begin = 0; ; ) {
        const size_t end = s.find(',', begin);
        const std::string item = s.substr(begin, end == std::string::npos ? end : end - begin);

        size_t n = 0;
        const float share = std::stof(item, &n);
        if (n != item.size() || !(share >= 0.0f && share <= 1.0f)) {
            throw std::invalid_argument("invalid share: " + item);
        }
        res.push_back(share);

        if (end == std::string::npos) {
            return res;
        }
        begin = end + 1;
    }
}

// the file name without its path, safe to print in all output formats
static inline std::string llama_bench_token_source_name(const std::string & path) {
    if (path.empty()) {
        return "random";
    }
    std::string res = path.substr(path.find_last_of("/\\") + 1);
    for (char & c : res) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        if (!ok) {
            c = '_';
        }
    }
    return res;
}

// tokens by position, so that all tests see the same tokens at the same position
struct llama_bench_token_source {
    std::vector<llama_token> file; // empty: random tokens with a fixed seed
    int32_t n_vocab = 0;

    llama_token get(size_t pos) const {
        if (!file.empty()) {
            return file.at(pos);
        }
        // splitmix64
        uint64_t x = (uint64_t) pos * 0x9e3779b97f4a7c15ull + 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return (llama_token) ((x ^ (x >> 31)) % (uint64_t) n_vocab);
    }
};

// reads the tokens of a run in order
struct llama_bench_tokens {
    const llama_bench_token_source * src = nullptr; // nullptr: std::rand()
    size_t begin = 0;
    size_t size  = SIZE_MAX; // the positions wrap around after this many
    size_t n     = 0;

    llama_token next(int32_t n_vocab) {
        if (src == nullptr) {
            return std::rand() % n_vocab;
        }
        return src->get(begin + (n++ % size));
    }
};

// positions of the tokens of a test: the depth, the MoE cache warmup, then each repetition
struct llama_bench_token_layout {
    size_t n_depth  = 0;
    size_t n_warmup = 0;
    size_t n_rep    = 0; // prompt and generated tokens of one repetition

    size_t depth()  const { return 0; }
    size_t warmup() const { return n_depth; }
    size_t rep(int i) const { return n_depth + n_warmup + i*n_rep; }
    size_t total(int reps) const { return rep(reps); }
};

// the lookups of the timed repetitions
struct llama_bench_moe_stats {
    uint64_t hits         = 0;
    uint64_t misses       = 0;
    uint64_t upload_bytes = 0;

    void add(const llama_moe_cache_stats & before, const llama_moe_cache_stats & after) {
        hits         += (after.hits + after.hits_large) - (before.hits + before.hits_large);
        misses       += (after.misses + after.misses_large) - (before.misses + before.misses_large);
        upload_bytes += (after.upload_bytes + after.upload_bytes_large) - (before.upload_bytes + before.upload_bytes_large);
    }

    // in percent, -1 if there were no lookups
    double hit_rate() const {
        return hits + misses > 0 ? 100.0*hits/(hits + misses) : -1.0;
    }

    // mean of one repetition
    double upload_mib(int reps) const {
        return reps > 0 ? upload_bytes/1024.0/1024.0/reps : 0.0;
    }
};
