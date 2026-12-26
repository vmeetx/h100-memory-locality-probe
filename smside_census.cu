// Standalone wrapper around census_run() in smside_census.h: reports which sides a default-stream launch occupied.
// Build: nvcc -O3 -arch=sm_90 -std=c++17 smside_census.cu -o smside_census
// Run:   ./smside_census <sm_side.tsv> [n_blocks]
#include "smside_census.h"

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <sm_side.tsv> [n_blocks]\n", argv[0]); return 1; }
    const std::string sm_side_path = argv[1];
    int n_blocks = argc >= 3 ? std::atoi(argv[2]) : 2048;

    const auto sm_side = census_load_sm_side(sm_side_path);
    printf("loaded sm_side.tsv: %zu SMs\n", sm_side.size());

    cudaFree(0);   // establish context before timing/launching
    const CensusResult r = census_run(n_blocks, sm_side, /*stream=*/nullptr, /*do_sync=*/true);

    printf("census: n_blocks=%d  side0=%d  side1=%d  unknown_sm=%d  both_sides_occupied=%s\n",
           n_blocks, r.n_side0, r.n_side1, r.n_unknown, r.both_sides_occupied ? "YES" : "no");
    std::map<unsigned, int> hit_count;
    for (unsigned s : r.smids) if (s != 0xFFFFFFFFu) hit_count[s]++;
    printf("distinct SMs hit: %zu\n", hit_count.size());
    return 0;
}
