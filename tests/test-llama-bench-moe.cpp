// the helpers of the MoE cache options of llama-bench

#include "../tools/llama-bench/llama-bench-moe.h"

#include <cstdio>
#include <set>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static bool parse_fails(const std::string & s) {
    try {
        llama_bench_parse_shares(s);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static void test_parse_shares() {
    CHECK((llama_bench_parse_shares("0,0.5,1") == std::vector<float>{ 0.0f, 0.5f, 1.0f }));
    for (const char * s : { "", ",", "0.5,", "-0.1", "1.5", "nan", "0.5x", "a" }) {
        CHECK(parse_fails(s));
    }
}

static void test_token_source_name() {
    CHECK(llama_bench_token_source_name("") == "random");
    CHECK(llama_bench_token_source_name("/a/b/text-1_2.txt") == "text-1_2.txt");
    CHECK(llama_bench_token_source_name("C:\\a\\it's \"x\",|\n.txt") == "it_s__x____.txt");
}

static void test_random_tokens() {
    llama_bench_token_source src;
    src.n_vocab = 1000;
    std::set<llama_token> seen;
    for (size_t i = 0; i < 20000; ++i) {
        const llama_token t = src.get(i);
        CHECK(t >= 0 && t < src.n_vocab);
        CHECK(t == src.get(i)); // by position, without state
        seen.insert(t);
    }
    CHECK(seen.size() == 1000);
}

static void test_reader() {
    llama_bench_token_source src;
    for (llama_token t = 0; t < 10; ++t) {
        src.file.push_back(100 + t);
    }

    llama_bench_tokens tokens;
    tokens.src   = &src;
    tokens.begin = 7;
    CHECK(tokens.next(0) == 107);
    CHECK(tokens.next(0) == 108);

    // a window wraps around
    llama_bench_tokens window;
    window.src   = &src;
    window.begin = 2;
    window.size  = 3;
    for (llama_token t : { 102, 103, 104, 102 }) {
        CHECK(window.next(0) == t);
    }

    // without a source, the random numbers of the C library
    std::srand(1);
    const llama_token expected = std::rand() % 1000;
    std::srand(1);
    llama_bench_tokens random;
    CHECK(random.next(1000) == expected);
}

static void test_layout() {
    const llama_bench_token_layout layout = { 8, 16, 5 };
    CHECK(layout.depth() == 0);
    CHECK(layout.warmup() == 8);
    CHECK(layout.rep(0) == 24);
    CHECK(layout.rep(1) == 29); // the repetitions do not overlap
    CHECK(layout.total(3) == 39);
}

static void test_stats() {
    llama_bench_moe_stats stats;
    CHECK(stats.hit_rate() == -1.0);
    CHECK(stats.upload_mib(0) == 0.0);

    llama_moe_cache_stats before = {};
    llama_moe_cache_stats after  = {};
    before.hits = 10;
    before.misses = 10;
    before.upload_bytes = 1024*1024;
    after.hits = 13;
    after.misses = 10;
    after.hits_large = 3;
    after.misses_large = 2;
    after.upload_bytes = 1024*1024;
    after.upload_bytes_large = 4*1024*1024;
    after.copy_hits = 1000; // not a lookup
    stats.add(before, after);
    CHECK(stats.hits == 6 && stats.misses == 2);
    CHECK(stats.hit_rate() == 75.0);
    CHECK(stats.upload_mib(2) == 2.0);
}

int main() {
    test_parse_shares();
    test_token_source_name();
    test_random_tokens();
    test_reader();
    test_layout();
    test_stats();
    printf("OK\n");
    return 0;
}
