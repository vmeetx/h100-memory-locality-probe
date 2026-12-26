// Launches a grid, records one %smid per block and reports which sides (from sm_side.tsv) the launch occupied.
// Header-only, so census_run() can also be called on the stream of a green context.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// One %smid store per block. blockDim.x can be 1; only thread 0 writes.
__global__ void k_smid_census(unsigned* out, int n_blocks) {
    if (threadIdx.x != 0) return;
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    if (blockIdx.x < (unsigned)n_blocks) out[blockIdx.x] = s;
}

struct SmSideEntry { int side; double purity; };

// Loads sm_side.tsv (as written by analyze_xor.py's write_sm_side_tsv): header "sm\tside\tpurity",
// then one row per SM.
inline std::map<int, SmSideEntry> census_load_sm_side(const std::string& path) {
    std::map<int, SmSideEntry> m;
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "census: cannot open %s\n", path.c_str()); exit(1); }
    std::string line;
    std::getline(f, line);   // header
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string sm_s, side_s, purity_s;
        std::getline(ss, sm_s, '\t');
        std::getline(ss, side_s, '\t');
        std::getline(ss, purity_s, '\t');
        m[std::atoi(sm_s.c_str())] = {std::atoi(side_s.c_str()), std::atof(purity_s.c_str())};
    }
    return m;
}

struct CensusResult {
    std::vector<unsigned> smids;           // raw %smid per block (unset blocks left at UINT_MAX)
    int n_side0 = 0, n_side1 = 0, n_unknown = 0;
    bool both_sides_occupied = false;
};

// Launches n_blocks blocks on `stream`, reads back the SM of each and classifies it with sm_side.
// With do_sync = false the caller has to synchronize the stream.
inline CensusResult census_run(int n_blocks, const std::map<int, SmSideEntry>& sm_side,
                                cudaStream_t stream = nullptr, bool do_sync = true) {
    unsigned* d_out = nullptr;
    cudaMalloc(&d_out, n_blocks * sizeof(unsigned));
    cudaMemsetAsync(d_out, 0xFF, n_blocks * sizeof(unsigned), stream);
    k_smid_census<<<n_blocks, 32, 0, stream>>>(d_out, n_blocks);
    if (do_sync) cudaStreamSynchronize(stream);
    CensusResult r;
    r.smids.resize(n_blocks);
    cudaMemcpyAsync(r.smids.data(), d_out, n_blocks * sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
    if (do_sync) cudaStreamSynchronize(stream);
    cudaFree(d_out);
    for (unsigned s : r.smids) {
        if (s == 0xFFFFFFFFu) continue;
        auto it = sm_side.find((int)s);
        if (it == sm_side.end()) { ++r.n_unknown; continue; }
        if (it->second.side == 0) ++r.n_side0; else ++r.n_side1;
    }
    r.both_sides_occupied = r.n_side0 > 0 && r.n_side1 > 0;
    return r;
}
