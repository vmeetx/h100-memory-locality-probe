// xor_probe_v2.cu: timing-only probe of the H100 L2/DRAM NUMA address hash.
// Build: nvcc -O3 -arch=sm_90 -std=c++17 xor_probe_v2.cu -o xor_probe_v2 -lcuda -lnvidia-ml
// Axes: cold, twosm, atomic, chase. Controls: ctrl_flush, ctrl_double, ctrl_tlb.
// The axes fabric, contend, evict, bw and write are recognized on the command line but not implemented (exit 2).
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)
#define CKL(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { \
    const char* _s = "?"; cuGetErrorString(_r, &_s); \
    fprintf(stderr, "CU driver error %s:%d  %s\n", __FILE__, __LINE__, _s); exit(1); } } while (0)

// ── Tunables (command-line options; see main) ────────────────────────────────
static size_t   g_chunk_bytes   = 2ull << 20;     // one cuMemCreate granule, checked at runtime
static int      g_chunks        = 64;
static int      g_windows_per_chunk = 4;          // 64 KB windows per 2 MiB chunk
static int      g_lines_per_page = 4;
static int      g_reps          = 10;
static size_t   g_flush_bytes   = 128ull << 20;
static int      g_pin_blocks    = 2048;
static int      g_load_level    = 0;              // 0, 50, 100 -> hog block count fraction of nsm
static unsigned long long g_seed = 0;
static std::string g_axis, g_outdir, g_hash_path, g_warm_sms_arg, g_sms_arg, g_hops_arg = "32,64,128,256,512";
static bool g_cudamalloc_fallback = false;
static bool g_atomic_cold = false;
static std::string g_warm_op_arg = "ca";   // twosm warmer pass instruction: ca (default) or cg
static int  g_chase_pages = 8;        // pages used by the chase axis
static int  g_ctrl_lines  = 8;         // lines sampled per chunk for ctrl_flush / ctrl_double / ctrl_tlb

static const int PAGE_BYTES = 4096;
static const int WINDOW_BYTES = 64 * 1024;
static const int LINE_BYTES = 128;
static const int PAGES_PER_WINDOW = WINDOW_BYTES / PAGE_BYTES;          // 16
static const int LINES_PER_PAGE_TOTAL = PAGE_BYTES / LINE_BYTES;        // 32
static const int PAGE_ELEMS = PAGE_BYTES / 4;                           // 1024, for chase chains

// ── Device helpers ────────────────────────────────────────────────────────────
__device__ __forceinline__ unsigned smid_now() {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}
// Plain clock read, with no dependency on any other instruction.
__device__ __forceinline__ long long clock64_asm() {
    long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}

// Start clock, gated on a predicate derived from the already fetched target address. The fetch of the pointer
// from the address array therefore retires before the clock is read and stays out of the timed window.
__device__ __forceinline__ long long clock64_dep_ptr(const void* p) {
    long long t;
    const unsigned long long pp = (unsigned long long)p;
    asm volatile(
        "{\n\t"
        ".reg .pred p_a;\n\t"
        "setp.eq.u64 p_a, %1, 0;\n\t"   // almost never true; real dependency on the fetched address
        "mov.u64 %0, %%clock64;\n\t"
        "@p_a add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t)
        : "l"(pp)
        : "memory"
    );
    return t;
}

// Timed ld.global.cg: load and stop clock in one asm block, with the clock gated on a predicate computed from
// the loaded value. CS2R does not wait for an outstanding load by itself. A loaded value that is never used can
// be removed by ptxas together with its load, and one that is only stored elsewhere does not order the clock read.
// check_sass.sh checks both properties in the compiled binary. Returns the stop clock, not a latency.
__device__ __forceinline__ long long timed_ldcg(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.cg.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"   // almost never true; real dependency on the load
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"             // predicated: hardware must resolve p_ld first
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

// Same idiom for an atomic add of 0.
__device__ __forceinline__ long long timed_atom_add0(uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "atom.global.add.u32 %1, [%2], 0;\n\t"   // +0: observes the home slice without changing it
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

// Same idiom for ld.global.ca (cached in L1). Used only by CTRL_L1, which compares a repeated .ca load with a
// repeated .cg load of the same line.
__device__ __forceinline__ long long timed_ldca(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.ca.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// ld.global.ca: cache at all levels, normal eviction. --warm-op selects .ca or .cg for the warming pass of the
// twosm axis, because reports differ on whether .cg leaves a line stably resident in L2 on sm_90.
__device__ __forceinline__ uint32_t ldca(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void stcs(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// CTRL_L1: one SM, one line. After a warming .ca load, a repeated .ca load should be an L1 hit (tens of cycles)
// and a repeated .cg load should still go to L2 (about 295-470 cycles). If they are equal, .cg does not bypass L1.
// The result of the warming load is stored, so the fill has retired before the first timed load is issued.
__global__ void k_ctrl_l1(const uint32_t* addr, long long* out_ca, long long* out_cg, unsigned* claim,
                           int* ran, int target_sm) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    uint32_t v;
    out_ca[0] = (long long)ldca(addr);      // warm: fill L1 (untimed)
    long long t0 = clock64_dep_ptr(addr);
    out_ca[0] = timed_ldca(addr, &v) - t0;  // repeated .ca
    t0 = clock64_dep_ptr(addr);
    out_cg[0] = timed_ldcg(addr, &v) - t0;  // repeated .cg
}

// Instruction ablation: ld.global.u8 (used by DGNA), ld.global.cg.u32 (used in this file) and
// ld.volatile.global.u32, each on its own cold line on the same SM.
__device__ __forceinline__ long long timed_ld_u8(const uint8_t* addr, uint8_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.u8 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 255;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = (uint8_t)v;
    return t;
}
__device__ __forceinline__ long long timed_ld_volatile(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.volatile.global.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}
// Each value is stop clock minus start clock.
__global__ void k_instr_ablation(const uint32_t* addr_cg, const uint8_t* addr_u8, const uint32_t* addr_vol,
                                  long long* out, unsigned* claim, int* ran, int target_sm) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    uint32_t v32; uint8_t v8;
    long long t0 = clock64_dep_ptr(addr_u8);
    out[0] = timed_ld_u8(addr_u8, &v8) - t0;
    t0 = clock64_dep_ptr(addr_cg);
    out[1] = timed_ldcg(addr_cg, &v32) - t0;
    t0 = clock64_dep_ptr(addr_vol);
    out[2] = timed_ld_volatile(addr_vol, &v32) - t0;
}

// L2 flush, run as its own kernel before a timed pass. Every thread stores the XOR of what it loaded, so the
// loads cannot be removed as dead code.
__global__ void k_flush(const uint32_t* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i) : "memory");
        acc ^= v;
    }
    sink[0] = acc;
}

// TLB warm: one thread touches a dedicated line per chunk, untimed. That line is never sampled, so the first
// touch of every sampled line stays observable.
__global__ void k_tlb_warm(uint32_t* const* __restrict__ chunk_bases, int n_chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    uint32_t v = ldcg(chunk_bases[c]);
    if (v == 0xFFFFFFFFu) stcs(chunk_bases[c], v);   // unreachable; keeps the load live
}

// %smid pin-and-claim gate used by the timed and touch kernels: many single-warp blocks are launched, only a
// block resident on target_sm proceeds, and atomicAdd(claim) lets exactly one through.
#define PIN_GATE(target_sm, claim) \
    if (threadIdx.x != 0) return; \
    if ((int)smid_now() != (target_sm)) return; \
    if (atomicAdd((claim), 1u) != 0u) return;

// Untimed touch pass over addrs[0..n) from the winning block on target_sm.
// warm_op: 0 = ld.global.ca, 1 = ld.global.cg.
__global__ void k_pin_touch(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                             unsigned* claim, int* ran, int warm_op) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    uint32_t acc = 0;
    #pragma unroll 1
    for (int i = 0; i < n; ++i) acc ^= (warm_op == 0 ? ldca(addrs[i]) : ldcg(addrs[i]));
    if (acc == 0xFFFFFFFFu) stcs((uint32_t*)addrs[0], acc);
}

// Timed single loads, one independent sample per address: out[i] = cycles for addrs[i].
// smid[0] is the %smid read by the winning block; the host and the analyzer compare it with target_sm.
__global__ void k_pin_time_loads(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                  unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    // The address is fetched before the start clock is read.
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        const uint32_t* a = addrs[i];
        const long long t0 = clock64_dep_ptr(a);
        uint32_t v;
        const long long t1 = timed_ldcg(a, &v);
        out[i] = t1 - t0;
    }
}

// Two timed loads per address, back to back with no flush between them.
// out[2*i] = first load, out[2*i+1] = second load.
__global__ void k_pin_time_double(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                   unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        const uint32_t* a = addrs[i];
        uint32_t v;
        long long t0 = clock64_dep_ptr(a);
        long long t1 = timed_ldcg(a, &v);
        out[2 * i] = t1 - t0;

        t0 = clock64_dep_ptr(a);
        t1 = timed_ldcg(a, &v);
        out[2 * i + 1] = t1 - t0;
    }
}

// Timed atomic add of 0 per address.
__global__ void k_pin_time_atomic(uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                   unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        uint32_t* a = addrs[i];
        const long long t0 = clock64_dep_ptr(a);
        uint32_t v;
        const long long t1 = timed_atom_add0(a, &v);
        out[i] = t1 - t0;
    }
}

// Cold pointer chase within one page. hops-1 untimed loads build the dependency chain and the last hop uses
// timed_ldcg. out[0] = cycles, out[1] = final index, which keeps the chain live.
__global__ void k_pin_chase(const uint32_t* __restrict__ page, int hops, int target_sm,
                             unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    smid_out[0] = smid_now();
    const volatile uint32_t* vp = page;
    uint32_t idx = 0;
    const long long c0 = clock64_asm();
    #pragma unroll 1
    for (int r = 0; r < hops - 1; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    uint32_t idx_final;
    const long long c1 = timed_ldcg((const uint32_t*)vp + idx, &idx_final);
    idx = idx_final;
    out[0] = c1 - c0;
    out[1] = (long long)idx;
}

// Load hog: every thread walks its own 256 MB buffer in shuffled line order until *stop is set. The buffer is
// disjoint from the probe buffers. sink[] stores each thread's final index, so the loads cannot be removed.
__global__ void k_hog(const uint32_t* __restrict__ arr, uint32_t n, const volatile uint32_t* stop,
                       unsigned long long* iters, uint32_t* sink) {
    uint32_t idx = (uint32_t)(((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 7919ull % n);
    unsigned long long local = 0;
    while (!*stop) { idx = ldcg(arr + idx) % n; ++local; }
    atomicAdd(iters, local);
    sink[blockIdx.x * blockDim.x + threadIdx.x] = idx;
}

// Clock drift: clock64 against %globaltimer over about 2 ms. out[0] = SM cycles, out[1] = ns.
// Samples are timed with clock64 because %globaltimer resolves only about 32 ns, too coarse for one access.
// clock64 follows the SM clock, so the spread between the start and end of a run is checked.
__global__ void k_clock_drift(unsigned long long* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long g0, g1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0) :: "memory");
    const long long c0 = clock64_asm();
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1) :: "memory");
    } while (g1 - g0 < 2000000ull);   // ~2 ms window
    const long long c1 = clock64_asm();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = g1 - g0;
}

// ── Host: allocation (cuMemCreate family) ─────────────────────────────────────
// Within one 2 MiB physical granule, VA bits 0-20 equal PA bits 0-20, so the low hash bits can be computed from
// the VA. cudaMalloc does not guarantee that alignment; --cudamalloc is kept for comparison.
struct Chunk {
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr va = 0;
};
static std::vector<Chunk> g_chunks_mem;
static CUdeviceptr g_va_base = 0;
static size_t g_granularity = 0;

static void alloc_chunks_cumem(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CKL(cuMemGetAllocationGranularity(&g_granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("cuMem granularity = %zu bytes (expect %zu / 2 MiB)\n", g_granularity, (size_t)(2ull << 20));
    if (g_granularity != (2ull << 20))
        fprintf(stderr, "WARNING: granularity != 2 MiB; the VA==PA low-bit guarantee this tool relies on may not hold.\n");
    g_chunk_bytes = g_granularity;
    const size_t total = g_granularity * (size_t)g_chunks;
    CKL(cuMemAddressReserve(&g_va_base, total, g_granularity, 0, 0));
    printf("VA base = 0x%llx (aligned mod granularity = %llu, expect 0)\n",
           (unsigned long long)g_va_base, (unsigned long long)(g_va_base % g_granularity));
    g_chunks_mem.resize(g_chunks);
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (int i = 0; i < g_chunks; ++i) {
        Chunk& c = g_chunks_mem[i];
        c.va = g_va_base + (CUdeviceptr)i * g_granularity;
        CKL(cuMemCreate(&c.handle, g_granularity, &prop, 0));
        CKL(cuMemMap(c.va, g_granularity, 0, c.handle, 0));
        CKL(cuMemSetAccess(c.va, g_granularity, &acc, 1));
    }
}

static uint32_t* g_cudamalloc_base = nullptr;   // fallback path

static uint32_t* chunk_base(int i) {
    if (g_cudamalloc_fallback) return g_cudamalloc_base + (size_t)i * (g_chunk_bytes / 4);
    return (uint32_t*)(g_chunks_mem[i].va);
}

// ── Sample grid ───────────────────────────────────────────────────────────────
struct Sample { int chunk, window, page4k, line; uint32_t* addr; };
static std::vector<Sample> g_grid;     // the full cold/twosm/atomic sample set
static std::vector<uint32_t*> g_tlb_lines;   // one dedicated TLB-warm line per chunk, excluded from g_grid

static void build_grid(std::mt19937_64& rng) {
    for (int c = 0; c < g_chunks; ++c) {
        const size_t gran_words = g_chunk_bytes / 4;
        const size_t win_words = WINDOW_BYTES / 4;
        const size_t n_windows_total = gran_words / win_words;
        // Offset 0 of the chunk is the TLB-warm line and is never sampled.
        g_tlb_lines.push_back(chunk_base(c));
        std::vector<size_t> win_idx(n_windows_total);
        std::iota(win_idx.begin(), win_idx.end(), 0);
        std::shuffle(win_idx.begin(), win_idx.end(), rng);
        for (int w = 0; w < g_windows_per_chunk && w < (int)n_windows_total; ++w) {
            const size_t win_off_words = win_idx[w] * win_words;
            if (win_off_words == 0) continue;   // would collide with the TLB-warm line's window
            for (int p = 0; p < PAGES_PER_WINDOW; ++p) {
                std::vector<int> line_idx(LINES_PER_PAGE_TOTAL);
                std::iota(line_idx.begin(), line_idx.end(), 0);
                std::shuffle(line_idx.begin(), line_idx.end(), rng);
                for (int l = 0; l < g_lines_per_page; ++l) {
                    const size_t off_words = win_off_words + (size_t)p * (PAGE_BYTES / 4) + (size_t)line_idx[l] * (LINE_BYTES / 4);
                    Sample s{c, w, p, line_idx[l], chunk_base(c) + off_words};
                    g_grid.push_back(s);
                }
            }
        }
    }
}

// ── Output ───────────────────────────────────────────────────────────────────
static FILE* g_tsv = nullptr;
static std::string g_run_id;

// mkdir -p: creates the output directory with any missing parents.
static void mkdir_p(const std::string& path) {
    std::string partial;
    size_t pos = 0;
    while (pos < path.size()) {
        size_t next = path.find('/', pos);
        if (next == std::string::npos) next = path.size();
        partial = path.substr(0, next);
        if (!partial.empty() && mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) {
            perror(partial.c_str());
            exit(1);
        }
        pos = next + 1;
    }
}

static void open_outputs(const std::string& outdir, const std::string& axis) {
    char ts[32];
    std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", std::localtime(&now));
    g_run_id = axis + "_" + ts + "_" + std::to_string((long)getpid());
    const std::string dir = outdir + "/" + g_run_id;
    mkdir_p(outdir);
    if (mkdir(dir.c_str(), 0755) != 0) { perror(dir.c_str()); exit(1); }
    const std::string path = dir + "/data.tsv";
    g_tsv = fopen(path.c_str(), "wx");
    if (!g_tsv) { perror(path.c_str()); exit(1); }
    // smid_actual: SM read inside the kernel. seq: 0-based position of the sample in its launch's visiting order.
    fprintf(g_tsv, "run_id\taxis\tgpu_uuid\tchunk\twindow\tpage4k\tline\tsm\twarm_sm\trep\tload_level\tcycles\tran\tsmid_actual\tseq\n");
}

static std::string nvsmi_query(const char* fields) {
    std::string cmd = std::string("nvidia-smi --query-gpu=") + fields + " --format=csv 2>/dev/null";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return "";
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof buf, p)) out += buf;
    pclose(p);
    return out;
}

static std::string g_gpu_uuid = "unknown";

static void write_meta(const std::string& outdir, const std::string& nvsmi_before, const std::string& nvsmi_after,
                        const std::string& src_sha256) {
    const std::string path = outdir + "/" + g_run_id + "/meta.json";
    FILE* f = fopen(path.c_str(), "wx");
    if (!f) { perror(path.c_str()); return; }
    char host[256] = "?";
    gethostname(host, sizeof host);
    int rt_ver = 0, drv_ver = 0;
    cudaRuntimeGetVersion(&rt_ver);
    cudaDriverGetVersion(&drv_ver);
    auto esc = [](std::string s) {
        std::string o;
        for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if (c == '\n') { o += "\\n"; continue; } o += c; }
        return o;
    };
    fprintf(f, "{\n");
    fprintf(f, "  \"run_id\": \"%s\",\n", g_run_id.c_str());
    fprintf(f, "  \"hostname\": \"%s\",\n", host);
    fprintf(f, "  \"gpu_uuid\": \"%s\",\n", g_gpu_uuid.c_str());
    fprintf(f, "  \"cuda_runtime_version\": %d,\n  \"cuda_driver_version\": %d,\n", rt_ver, drv_ver);
    fprintf(f, "  \"seed\": %llu,\n", g_seed);
    fprintf(f, "  \"axis\": \"%s\",\n", g_axis.c_str());
    fprintf(f, "  \"load_level\": %d,\n", g_load_level);
    fprintf(f, "  \"granularity_bytes\": %zu,\n", g_granularity);
    fprintf(f, "  \"va_base\": \"0x%llx\",\n", g_cudamalloc_fallback ? 0ull : (unsigned long long)g_va_base);
    fprintf(f, "  \"cudamalloc_fallback\": %s,\n", g_cudamalloc_fallback ? "true" : "false");
    fprintf(f, "  \"source_sha256\": \"%s\",\n", src_sha256.c_str());
    fprintf(f, "  \"args\": \"chunks=%d windows_per_chunk=%d lines=%d reps=%d sms=%s warm_sms=%s hops=%s warm_op=%s\",\n",
            g_chunks, g_windows_per_chunk, g_lines_per_page, g_reps, g_sms_arg.c_str(), g_warm_sms_arg.c_str(),
            g_hops_arg.c_str(), g_warm_op_arg.c_str());
    fprintf(f, "  \"nvidia_smi_before\": \"%s\",\n", esc(nvsmi_before).c_str());
    fprintf(f, "  \"nvidia_smi_after\": \"%s\"\n", esc(nvsmi_after).c_str());
    fprintf(f, "}\n");
    fclose(f);
}

// ── Address-list device upload helper (array of device pointers) ────────────
static uint32_t** upload_ptrs(const std::vector<uint32_t*>& h) {
    uint32_t** d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(uint32_t*)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    return d;
}

// Lazily allocated one-word sink for k_flush.
static uint32_t* g_flush_sink = nullptr;
static uint32_t* flush_sink() {
    if (!g_flush_sink) CK(cudaMalloc(&g_flush_sink, sizeof(uint32_t)));
    return g_flush_sink;
}

// ── Check state, printed as a table at the end of the run ─────────────────────
static bool g_smid_fail = false;        // kernel's own %smid != target_sm
static long long g_floor_min = (long long)1e18;   // GATE_FLOOR: smallest `ran` sample's cycles
static bool g_floor_fail = false;       // true once any sample < 20 cyc has been seen
static long long g_cold_floor_min_for_axis = (long long)1e18;
// CTRL_DOUBLE pre-sweep gate state.
static bool g_ctrl_double_gate_ran = false, g_ctrl_double_gate_fail = false;
static double g_ctrl_double_first_mean = 0, g_ctrl_double_second_mean = 0, g_ctrl_double_pass_frac = 0;

// Compares the %smid read by the kernel with the SM it was pinned to.
static unsigned read_and_check_smid(unsigned* d_smid, int target_sm, const char* ctx) {
    unsigned smid = 0;
    CK(cudaMemcpy(&smid, d_smid, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if ((int)smid != target_sm) {
        fprintf(stderr, "GATE_SMID FAIL in %s: kernel read smid=%u but target_sm=%d\n", ctx, smid, target_sm);
        g_smid_fail = true;
    }
    return smid;
}

// GATE_FLOOR: no memory access on H100 takes under 20 cycles, so a lower sample means the timing is broken.
static void track_floor(const std::vector<long long>& cycles, int ran) {
    if (!ran) return;
    for (long long c : cycles) {
        if (c < g_floor_min) g_floor_min = c;
        if (c < 20) g_floor_fail = true;
    }
}

static void do_flush_and_tlbwarm() {
    static uint32_t* flush_buf = nullptr;
    if (!flush_buf) { CK(cudaMalloc(&flush_buf, g_flush_bytes)); CK(cudaMemset(flush_buf, 0, g_flush_bytes)); }
    k_flush<<<264, 256>>>(flush_buf, g_flush_bytes / 4, flush_sink());
    CK(cudaGetLastError());
    static uint32_t** d_tlb = nullptr;
    if (!d_tlb) d_tlb = upload_ptrs(g_tlb_lines);
    k_tlb_warm<<<(g_tlb_lines.size() + 127) / 128, 128>>>(d_tlb, (int)g_tlb_lines.size());
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}

static std::vector<int> parse_sm_list(const std::string& arg, int nsm) {
    std::vector<int> v;
    if (arg.empty() || arg == "all") { for (int i = 0; i < nsm; ++i) v.push_back(i); return v; }
    size_t pos = 0;
    while (pos < arg.size()) {
        size_t comma = arg.find(',', pos);
        v.push_back(std::atoi(arg.substr(pos, comma - pos).c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return v;
}
static std::vector<int> parse_int_list(const std::string& arg) { return parse_sm_list(arg, 0); }

// ── Axis: cold ────────────────────────────────────────────────────────────────
// Per target SM and rep: flush, warm the TLB, then time every sampled line once in shuffled order.
static void run_axis_cold(const std::vector<int>& sms) {
    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned)));
    CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());
    std::mt19937_64 rng(g_seed ^ 0x636f6c64ull);
    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<uint32_t*> shuffled(addrs.size());
            for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
            uint32_t** d_addrs = upload_ptrs(shuffled);
            do_flush_and_tlbwarm();
            CK(cudaMemset(d_claim, 0, sizeof(unsigned)));
            CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim, d_out, d_ran, d_smid);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid = read_and_check_smid(d_smid, sm, "cold");
            CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h_out, ran);
            for (size_t i = 0; i < order.size(); ++i) {
                const Sample& s = g_grid[order[i]];
                fprintf(g_tsv, "%s\tcold\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line,
                        sm, sm, rep, g_load_level, h_out[i], ran, smid, i);
            }
            cudaFree(d_addrs);
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Axis: twosm ───────────────────────────────────────────────────────────────
// A warming SM touches every sampled line (untimed), then the reader SM times every line once.
// --warm-sms is required: two SMs from opposite sides of the sm_side.tsv produced from a cold run.
static void run_axis_twosm(const std::vector<int>& sms, int nsm, std::mt19937_64& rng) {
    (void)nsm;
    if (g_warm_sms_arg.empty()) {
        fprintf(stderr, "twosm requires --warm-sms (e.g. --warm-sms 0,64): two SMs from opposite sides "
                        "of the sm_side.tsv of a cold run.\n");
        exit(1);
    }
    std::vector<int> warm_sms = parse_int_list(g_warm_sms_arg);

    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim_w; unsigned* d_claim_r; int* d_ran_w; int* d_ran_r; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim_w, sizeof(unsigned))); CK(cudaMalloc(&d_claim_r, sizeof(unsigned)));
    CK(cudaMalloc(&d_ran_w, sizeof(int))); CK(cudaMalloc(&d_ran_r, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());

    for (int warm_sm : warm_sms) {
        for (int sm : sms) {
            if (sm == warm_sm) continue;
            for (int rep = 0; rep < g_reps; ++rep) {
                std::shuffle(order.begin(), order.end(), rng);
                std::vector<uint32_t*> shuffled(addrs.size());
                for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
                uint32_t** d_addrs = upload_ptrs(shuffled);
                do_flush_and_tlbwarm();
                CK(cudaMemset(d_claim_w, 0, sizeof(unsigned))); CK(cudaMemset(d_ran_w, 0, sizeof(int)));
                k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), warm_sm, d_claim_w, d_ran_w,
                                                  g_warm_op_arg == "cg" ? 1 : 0);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                int ran_w = 0; CK(cudaMemcpy(&ran_w, d_ran_w, sizeof(int), cudaMemcpyDeviceToHost));
                CK(cudaMemset(d_claim_r, 0, sizeof(unsigned))); CK(cudaMemset(d_ran_r, 0, sizeof(int)));
                k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim_r, d_out, d_ran_r, d_smid);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                int ran_r = 0; CK(cudaMemcpy(&ran_r, d_ran_r, sizeof(int), cudaMemcpyDeviceToHost));
                const unsigned smid = read_and_check_smid(d_smid, sm, "twosm");
                CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
                const int ran = ran_w && ran_r;
                track_floor(h_out, ran);
                for (size_t i = 0; i < order.size(); ++i) {
                    const Sample& s = g_grid[order[i]];
                    fprintf(g_tsv, "%s\ttwosm\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                            g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line,
                            sm, warm_sm, rep, g_load_level, h_out[i], ran, smid, i);
                }
                cudaFree(d_addrs);
            }
        }
    }
    cudaFree(d_out); cudaFree(d_claim_w); cudaFree(d_claim_r); cudaFree(d_ran_w); cudaFree(d_ran_r); cudaFree(d_smid);
}

// ── Axis: atomic ──────────────────────────────────────────────────────────────
static void run_axis_atomic(const std::vector<int>& sms, std::mt19937_64& rng) {
    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());
    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<uint32_t*> shuffled(addrs.size());
            for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
            uint32_t** d_addrs = upload_ptrs(shuffled);
            do_flush_and_tlbwarm();
            if (!g_atomic_cold) {
                unsigned* d_cw; int* d_rw;
                CK(cudaMalloc(&d_cw, sizeof(unsigned))); CK(cudaMalloc(&d_rw, sizeof(int)));
                CK(cudaMemset(d_cw, 0, sizeof(unsigned))); CK(cudaMemset(d_rw, 0, sizeof(int)));
                k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_cw, d_rw, /*warm_op=*/1);
                CK(cudaDeviceSynchronize());
                cudaFree(d_cw); cudaFree(d_rw);
            }
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_atomic<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim, d_out, d_ran, d_smid);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid = read_and_check_smid(d_smid, sm, "atomic");
            CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h_out, ran);
            for (size_t i = 0; i < order.size(); ++i) {
                const Sample& s = g_grid[order[i]];
                fprintf(g_tsv, "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_atomic_cold ? "atomic_cold" : "atomic", g_gpu_uuid.c_str(),
                        s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h_out[i], ran, smid, i);
            }
            cudaFree(d_addrs);
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Axis: chase ───────────────────────────────────────────────────────────────
// Shows how the near/far gap per hop shrinks with chain length, on g_chase_pages pages.
static void build_page_chain(uint32_t* dst, std::mt19937_64& rng) {
    std::vector<uint32_t> h(PAGE_ELEMS);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = PAGE_ELEMS - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < (size_t)PAGE_ELEMS; ++i) dst[h[i]] = h[(i + 1) % PAGE_ELEMS];
}

static void run_axis_chase(const std::vector<int>& sms, std::mt19937_64& rng) {
    std::vector<int> hops = parse_int_list(g_hops_arg);
    std::vector<uint32_t*> pages(g_chase_pages);
    for (int p = 0; p < g_chase_pages; ++p) {
        uint32_t* d_page; CK(cudaMalloc(&d_page, PAGE_BYTES));
        std::vector<uint32_t> h_page(PAGE_ELEMS);
        build_page_chain(h_page.data(), rng);
        CK(cudaMemcpy(d_page, h_page.data(), PAGE_BYTES, cudaMemcpyHostToDevice));
        pages[p] = d_page;
    }
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, 2 * sizeof(long long)));   // [0]=cycles, [1]=final idx (keeps the chain live)
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    for (int sm : sms) {
        for (int p = 0; p < g_chase_pages; ++p) {
            for (int h : hops) {
                if (h < 1) { fprintf(stderr, "chase: --hops entry %d < 1, skipping\n", h); continue; }
                for (int rep = 0; rep < g_reps; ++rep) {
                    do_flush_and_tlbwarm();
                    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
                    k_pin_chase<<<g_pin_blocks, 32>>>(pages[p], h, sm, d_claim, d_out, d_ran, d_smid);
                    CK(cudaGetLastError());
                    CK(cudaDeviceSynchronize());
                    long long cyc = 0; int ran = 0;
                    CK(cudaMemcpy(&cyc, d_out, sizeof(long long), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
                    const unsigned smid = read_and_check_smid(d_smid, sm, "chase");
                    track_floor({cyc}, ran);
                    // The hop count goes in the `line` column and the page index in `page4k`.
                    fprintf(g_tsv, "%s\tchase\t%s\t-1\t-1\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t-1\n",
                            g_run_id.c_str(), g_gpu_uuid.c_str(), p, h, sm, sm, rep, g_load_level, cyc, ran, smid);
                }
            }
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    for (uint32_t* p : pages) cudaFree(p);
}

// ── Controls ───────────────────────────────────────────────────────────────────
// ctrl_flush: warm lines from the target SM, flush, then time them; all should be DRAM misses.
// ctrl_double: time each line twice back to back; the second load should be the faster one. Rows are written in
// measurement order (first, second).
// ctrl_tlb: a true cold-TLB first touch against TLB-warm lines. The first-touch lines come from a pool that nothing
// else in the process touches, one per (sm, rep), and are tagged chunk=-2 window=-1 page4k=-1 line=-1.
static std::vector<uint32_t*> g_tlb_virgin;
static size_t g_tlb_virgin_next = 0;
static void alloc_tlb_virgin_pool(size_t n_slots) {
    uint32_t* base;
    CK(cudaMalloc(&base, n_slots * PAGE_BYTES));   // not memset: must stay untouched until used
    g_tlb_virgin.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) g_tlb_virgin[i] = base + i * (PAGE_BYTES / 4);
}
static uint32_t* next_tlb_virgin_line() {
    if (g_tlb_virgin_next >= g_tlb_virgin.size()) {
        fprintf(stderr, "ctrl_tlb: virgin-line pool exhausted (%zu slots for %zu sm x rep pairs); "
                        "this should not happen — alloc_tlb_virgin_pool's size must match run_controls' "
                        "loop trip count.\n", g_tlb_virgin.size(), g_tlb_virgin_next + 1);
        exit(1);
    }
    return g_tlb_virgin[g_tlb_virgin_next++];
}

static std::vector<uint32_t*> pick_ctrl_lines() {
    std::vector<uint32_t*> v;
    std::vector<int> seen_chunks;
    for (const Sample& s : g_grid) {
        if (std::find(seen_chunks.begin(), seen_chunks.end(), s.chunk) != seen_chunks.end()) continue;
        seen_chunks.push_back(s.chunk);
        v.push_back(s.addr);
        if ((int)v.size() >= g_chunks) break;
    }
    // extra lines per chunk, up to g_ctrl_lines, if available
    return v;
}

static void run_controls(const std::vector<int>& sms, std::mt19937_64& rng) {
    alloc_tlb_virgin_pool(sms.size() * (size_t)g_reps);
    std::vector<Sample> ctrl_samples;
    for (int c = 0; c < g_chunks; ++c) {
        int taken = 0;
        for (const Sample& s : g_grid) {
            if (s.chunk != c) continue;
            ctrl_samples.push_back(s);
            if (++taken >= g_ctrl_lines) break;
        }
    }
    std::vector<uint32_t*> addrs(ctrl_samples.size());
    for (size_t i = 0; i < ctrl_samples.size(); ++i) addrs[i] = ctrl_samples[i].addr;
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out1; long long* d_out2; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out1, addrs.size() * sizeof(long long)));
    CK(cudaMalloc(&d_out2, addrs.size() * 2 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h1(addrs.size()), h2(addrs.size() * 2);

    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            // ctrl_flush
            do_flush_and_tlbwarm();
            unsigned* d_cw; int* d_rw; CK(cudaMalloc(&d_cw, sizeof(unsigned))); CK(cudaMalloc(&d_rw, sizeof(int)));
            CK(cudaMemset(d_cw, 0, sizeof(unsigned))); CK(cudaMemset(d_rw, 0, sizeof(int)));
            k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_cw, d_rw, /*warm_op=*/1);
            CK(cudaDeviceSynchronize());
            do_flush_and_tlbwarm();   // after warming, before timing
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out1, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran1 = 0; CK(cudaMemcpy(&ran1, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            unsigned smid1 = read_and_check_smid(d_smid, sm, "ctrl_flush");
            CK(cudaMemcpy(h1.data(), d_out1, h1.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h1, ran1);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_flush\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h1[i], ran1, smid1, i);
            }
            cudaFree(d_cw); cudaFree(d_rw);

            // ctrl_double
            do_flush_and_tlbwarm();
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_double<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out2, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran2 = 0; CK(cudaMemcpy(&ran2, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            unsigned smid2 = read_and_check_smid(d_smid, sm, "ctrl_double");
            CK(cudaMemcpy(h2.data(), d_out2, h2.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h2, ran2);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_double\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h2[2 * i], ran2, smid2, 2 * i);
                fprintf(g_tsv, "%s\tctrl_double\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h2[2 * i + 1], ran2, smid2, 2 * i + 1);
            }

            // ctrl_tlb
            {
                uint32_t* virgin = next_tlb_virgin_line();
                uint32_t** d_virgin = upload_ptrs({virgin});
                long long* d_vout; unsigned* d_vclaim; int* d_vran; unsigned* d_vsmid;
                CK(cudaMalloc(&d_vout, sizeof(long long)));
                CK(cudaMalloc(&d_vclaim, sizeof(unsigned))); CK(cudaMalloc(&d_vran, sizeof(int)));
                CK(cudaMalloc(&d_vsmid, sizeof(unsigned)));
                CK(cudaMemset(d_vclaim, 0, sizeof(unsigned))); CK(cudaMemset(d_vran, 0, sizeof(int)));
                k_pin_time_loads<<<g_pin_blocks, 32>>>(d_virgin, 1, sm, d_vclaim, d_vout, d_vran, d_vsmid);
                CK(cudaDeviceSynchronize());
                long long vcyc = 0; int vran = 0;
                CK(cudaMemcpy(&vcyc, d_vout, sizeof(long long), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&vran, d_vran, sizeof(int), cudaMemcpyDeviceToHost));
                const unsigned vsmid = read_and_check_smid(d_vsmid, sm, "ctrl_tlb(virgin)");
                track_floor({vcyc}, vran);
                fprintf(g_tsv, "%s\tctrl_tlb\t%s\t-2\t-1\t-1\t-1\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t0\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), sm, sm, rep, g_load_level, vcyc, vran, vsmid);
                cudaFree(d_virgin); cudaFree(d_vout); cudaFree(d_vclaim); cudaFree(d_vran); cudaFree(d_vsmid);
            }
            do_flush_and_tlbwarm();   // evict the remaining lines from L2; their TLB entries stay warm
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out1, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran3 = 0; CK(cudaMemcpy(&ran3, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid3 = read_and_check_smid(d_smid, sm, "ctrl_tlb(rest)");
            CK(cudaMemcpy(h1.data(), d_out1, h1.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h1, ran3);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_tlb\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h1[i], ran3, smid3, i + 1);
            }
        }
    }
    (void)rng;
    cudaFree(d_addrs); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Load hog ──────────────────────────────────────────────────────────────────
static uint32_t* g_hog_buf = nullptr;
static uint32_t* g_hog_stop_h = nullptr;
static uint32_t* g_hog_stop_d = nullptr;
static unsigned long long* g_hog_iters = nullptr;
static uint32_t* g_hog_sink = nullptr;
static cudaStream_t g_hog_stream = nullptr;

static void start_hog(int nsm) {
    if (g_load_level == 0) return;
    const size_t hog_elems = (256ull << 20) / 4;
    std::vector<uint32_t> h(hog_elems);
    std::iota(h.begin(), h.end(), 0u);
    std::mt19937_64 rng(g_seed ^ 0xf00dull);
    for (size_t i = hog_elems - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    CK(cudaMalloc(&g_hog_buf, hog_elems * 4));
    CK(cudaMemcpy(g_hog_buf, h.data(), hog_elems * 4, cudaMemcpyHostToDevice));
    CK(cudaHostAlloc((void**)&g_hog_stop_h, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&g_hog_stop_d, g_hog_stop_h, 0));
    *g_hog_stop_h = 0;
    CK(cudaMalloc(&g_hog_iters, 8));
    CK(cudaMemset(g_hog_iters, 0, 8));
    CK(cudaStreamCreateWithFlags(&g_hog_stream, cudaStreamNonBlocking));
    // load level 50 -> nsm/2 blocks, 100 -> nsm blocks, which leaves room for the probe's single-warp blocks.
    const int blocks = g_load_level >= 100 ? nsm : nsm / 2;
    CK(cudaMalloc(&g_hog_sink, (size_t)blocks * 256 * sizeof(uint32_t)));
    k_hog<<<blocks, 256, 0, g_hog_stream>>>(g_hog_buf, (uint32_t)hog_elems, g_hog_stop_d, g_hog_iters, g_hog_sink);
    CK(cudaGetLastError());
}
static void stop_hog() {
    if (g_load_level == 0 || !g_hog_stop_h) return;
    __atomic_store_n(g_hog_stop_h, 1u, __ATOMIC_SEQ_CST);
    CK(cudaStreamSynchronize(g_hog_stream));
    unsigned long long iters = 0; CK(cudaMemcpy(&iters, g_hog_iters, 8, cudaMemcpyDeviceToHost));
    printf("hog stopped: %llu total iterations at load_level=%d\n", iters, g_load_level);
}

// GATE_COLD_FLOOR: after a flush, the median cold latency over 64 lines on one SM must look like a DRAM miss
// (about 550-730 cycles on H100). Below 450 cycles the program stops with exit code 3.
static void sanity_check_flush(int sm) {
    std::vector<uint32_t*> addrs;
    for (size_t i = 0; i < g_grid.size() && addrs.size() < 64; ++i) addrs.push_back(g_grid[i].addr);
    if (addrs.size() < 64) {
        fprintf(stderr, "sanity check: fewer than 64 sample lines available (grid too small); skipping.\n");
        return;
    }
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, addrs.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    do_flush_and_tlbwarm();
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out, d_ran, d_smid);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    read_and_check_smid(d_smid, sm, "sanity_check_flush");
    std::vector<long long> h(addrs.size());
    CK(cudaMemcpy(h.data(), d_out, h.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    if (!ran) {
        fprintf(stderr, "sanity check: launch never landed on SM %d; cannot verify, continuing.\n", sm);
        return;
    }
    std::sort(h.begin(), h.end());
    const double median = (double)h[h.size() / 2];
    printf("sanity check: median cold-load latency on SM %d over 64 lines = %.1f cyc\n", sm, median);
    if (median < 450.0) {
        fprintf(stderr, "FLUSH/LOAD SANITY FAIL: median %.1f cyc < 450 cyc floor for a real DRAM miss "
                        "on H100 (expect ~550-730 cyc). The flush or the timed load is not doing what "
                        "it should.\n", median);
        exit(3);
    }
}

// ── Calibration table, CTRL_L1, clock drift and other-process check ──────────
struct DriftSample { double mhz; };
static std::vector<DriftSample> g_drift_samples;

static double measure_mhz() {
    unsigned long long* d_out;
    CK(cudaMalloc(&d_out, 2 * sizeof(unsigned long long)));
    k_clock_drift<<<1, 32>>>(d_out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned long long h[2];
    CK(cudaMemcpy(h, d_out, sizeof h, cudaMemcpyDeviceToHost));
    cudaFree(d_out);
    const double mhz = (double)h[0] / (double)h[1] * 1000.0;
    g_drift_samples.push_back({mhz});
    return mhz;
}

static bool g_drift_fail = false;
static void check_drift_spread() {
    if (g_drift_samples.size() < 2) return;
    double lo = g_drift_samples[0].mhz, hi = g_drift_samples[0].mhz;
    for (const auto& s : g_drift_samples) { lo = std::min(lo, s.mhz); hi = std::max(hi, s.mhz); }
    const double spread = (hi - lo) / std::max(1.0, lo) * 100.0;
    printf("clock drift: MHz samples = [%.1f .. %.1f], spread = %.2f%%\n", lo, hi, spread);
    if (spread > 2.0) { fprintf(stderr, "GATE_DRIFT FAIL: MHz spread %.2f%% > 2%%\n", spread); g_drift_fail = true; }
}

static bool g_ctrl_l1_ran = false;
static long long g_ctrl_l1_ca = -1, g_ctrl_l1_cg = -1;
// Stops the run if a value cannot be a latency, such as a raw clock reading.
static void sanity_guard_latency(const char* label, long long v) {
    if (v > 1000000LL || v < 0) {
        fprintf(stderr, "SANITY GUARD FAIL (%s): value=%lld — timestamps, not latencies.\n", label, v);
        exit(4);
    }
}

static void run_ctrl_l1(int sm) {
    if (g_grid.empty()) return;
    uint32_t* addr = g_grid[0].addr;
    long long* d_ca; long long* d_cg; unsigned* d_claim; int* d_ran;
    CK(cudaMalloc(&d_ca, sizeof(long long))); CK(cudaMalloc(&d_cg, sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_ctrl_l1<<<g_pin_blocks, 32>>>(addr, d_ca, d_cg, d_claim, d_ran, sm);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (ran) {
        CK(cudaMemcpy(&g_ctrl_l1_ca, d_ca, sizeof(long long), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&g_ctrl_l1_cg, d_cg, sizeof(long long), cudaMemcpyDeviceToHost));
        sanity_guard_latency("CTRL_L1 .ca", g_ctrl_l1_ca);
        sanity_guard_latency("CTRL_L1 .cg", g_ctrl_l1_cg);
        g_ctrl_l1_ran = true;
    }
    cudaFree(d_ca); cudaFree(d_cg); cudaFree(d_claim); cudaFree(d_ran);
}

// CTRL_L1 passes if the repeated .ca load is under 100 cycles and the repeated .cg load is over 200.
static const long long CTRL_L1_CA_MAX_CYC = 100, CTRL_L1_CG_MIN_CYC = 200;
static bool ctrl_l1_passes() {
    return g_ctrl_l1_ran && g_ctrl_l1_ca < CTRL_L1_CA_MAX_CYC && g_ctrl_l1_cg > CTRL_L1_CG_MIN_CYC;
}

static bool g_ablation_ran = false;
static long long g_ablation_u8 = -1, g_ablation_cg = -1, g_ablation_vol = -1;
static void run_instr_ablation(int sm) {
    if (g_grid.size() < 3) return;
    do_flush_and_tlbwarm();   // three different lines, so none warms another
    long long* d_out; unsigned* d_claim; int* d_ran;
    CK(cudaMalloc(&d_out, 3 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_instr_ablation<<<g_pin_blocks, 32>>>(g_grid[0].addr, (const uint8_t*)g_grid[1].addr,
                                           g_grid[2].addr, d_out, d_claim, d_ran, sm);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (ran) {
        long long h[3];
        CK(cudaMemcpy(h, d_out, sizeof h, cudaMemcpyDeviceToHost));
        sanity_guard_latency("ablation ld.global.u8", h[0]);
        sanity_guard_latency("ablation ld.global.cg.u32", h[1]);
        sanity_guard_latency("ablation ld.volatile.global.u32", h[2]);
        g_ablation_u8 = h[0]; g_ablation_cg = h[1]; g_ablation_vol = h[2];
        g_ablation_ran = true;
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran);
}

// Reference latencies from DGNA (arXiv 2607.19922), printed at the start of every run.
static void print_calibration_table(int sm) {
    printf("\n== Calibration (positive controls; DGNA arXiv 2607.19922, H100 SXM5) ==\n");
    printf("  %-24s %10s\n", "measurement", "expected (cyc)");
    printf("  %-24s %10s\n", "L2 hit, local side", "~295");
    printf("  %-24s %10s\n", "L2 hit, remote side", "~470");
    printf("  %-24s %10s\n", "DRAM, local", "~554");
    printf("  %-24s %10s\n", "DRAM, remote", "~728");
    run_ctrl_l1(sm);
    if (g_ctrl_l1_ran) {
        const bool pass = ctrl_l1_passes();
        printf("  CTRL_L1 (one-off, SM %d, one line): repeat .ca=%lld cyc, repeat .cg=%lld cyc "
               "(thresholds: .ca < %lld cyc, .cg > %lld cyc) -> %s\n",
               sm, g_ctrl_l1_ca, g_ctrl_l1_cg, CTRL_L1_CA_MAX_CYC, CTRL_L1_CG_MIN_CYC,
               pass ? "PASS" : "FAIL");
        if (!pass) {
            fprintf(stderr, "CTRL_L1 FAIL: .ca=%lld (need < %lld) .cg=%lld (need > %lld) — L1 "
                            "bypass by .cg is not confirmed.\n",
                            g_ctrl_l1_ca, CTRL_L1_CA_MAX_CYC, g_ctrl_l1_cg, CTRL_L1_CG_MIN_CYC);
        }
    } else {
        printf("  CTRL_L1: did not land on SM %d; skipped\n", sm);
    }
    run_instr_ablation(sm);
    if (g_ablation_ran) {
        printf("  Instruction ablation (SM %d, 3 distinct cold lines, one flush): "
               "ld.global.u8=%lld cyc (DGNA-style), ld.global.cg.u32=%lld cyc (used by the axes), "
               "ld.volatile.global.u32=%lld cyc\n", sm, g_ablation_u8, g_ablation_cg, g_ablation_vol);
        printf("  offset from .cg: u8=%lld, volatile=%lld cyc\n",
               g_ablation_u8 - g_ablation_cg, g_ablation_vol - g_ablation_cg);
    } else {
        printf("  Instruction ablation: did not land on SM %d; skipped\n", sm);
    }
    printf("The cold axis can be compared with these reference values once it has run.\n");
    printf("==\n\n");
}

// The other-process check is limited to the GPU in use. NVML enumerates physical GPUs and ignores
// CUDA_VISIBLE_DEVICES, so the NVML handle is resolved from the CUDA device's UUID, not from its ordinal.
static nvmlDevice_t g_nvml_handle{};
static bool g_nvml_ready = false;
static unsigned g_nvml_index = 0xFFFFFFFFu;
static std::string g_pci_bus_id_cuda, g_pci_bus_id_nvml;

static bool parse_pci_bus_id(const std::string& s, unsigned& domain, unsigned& bus, unsigned& device, unsigned& func) {
    // The two strings can differ in the number of domain digits, so the parsed fields are compared.
    return sscanf(s.c_str(), "%x:%x:%x.%x", &domain, &bus, &device, &func) == 4;
}

// Resolves the NVML handle, cross-checks the PCI bus id (exit code 5 on a mismatch) and prints the device line.
static void init_nvml_for_device(int cuda_ordinal, const std::string& uuid_str) {
    nvmlReturn_t r = nvmlInit();
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "nvmlInit failed (%s); other-process check disabled for this run.\n", nvmlErrorString(r));
        return;
    }
    r = nvmlDeviceGetHandleByUUID(uuid_str.c_str(), &g_nvml_handle);
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "nvmlDeviceGetHandleByUUID(%s) failed (%s); other-process check disabled.\n",
                uuid_str.c_str(), nvmlErrorString(r));
        return;
    }
    nvmlPciInfo_t pci;
    CUdevice cudev;
    char cuda_bus[32] = {0};
    const bool have_nvml_pci = nvmlDeviceGetPciInfo(g_nvml_handle, &pci) == NVML_SUCCESS;
    const bool have_cuda_pci = cuDeviceGet(&cudev, cuda_ordinal) == CUDA_SUCCESS &&
                               cuDeviceGetPCIBusId(cuda_bus, sizeof cuda_bus, cudev) == CUDA_SUCCESS;
    if (have_nvml_pci && have_cuda_pci) {
        g_pci_bus_id_cuda = cuda_bus;
        g_pci_bus_id_nvml = pci.busId;
        unsigned dc = 0, bc = 0, vc = 0, fc = 0, dn = 0, bn = 0, vn = 0, fn = 0;
        const bool pc = parse_pci_bus_id(g_pci_bus_id_cuda, dc, bc, vc, fc);
        const bool pn = parse_pci_bus_id(g_pci_bus_id_nvml, dn, bn, vn, fn);
        const bool match = pc && pn && dc == dn && bc == bn && vc == vn && fc == fn;
        if (!match) {
            fprintf(stderr, "FATAL: NVML/CUDA device mismatch — CUDA PCI bus id=%s, NVML PCI bus id=%s "
                            "(NVML handle resolved from UUID %s). Aborting before the sweep.\n",
                            g_pci_bus_id_cuda.c_str(), g_pci_bus_id_nvml.c_str(), uuid_str.c_str());
            exit(5);
        }
    } else {
        fprintf(stderr, "could not retrieve PCI bus id for the cross-check (nvml=%d cuda=%d); "
                        "continuing without it.\n", (int)have_nvml_pci, (int)have_cuda_pci);
    }
    unsigned idx = 0;
    if (nvmlDeviceGetIndex(g_nvml_handle, &idx) == NVML_SUCCESS) g_nvml_index = idx;
    g_nvml_ready = true;
    printf("device scoping: CUDA ordinal=%d, UUID=%s, PCI bus id=%s, NVML index=%u\n",
           cuda_ordinal, uuid_str.c_str(), g_pci_bus_id_cuda.empty() ? g_pci_bus_id_nvml.c_str() : g_pci_bus_id_cuda.c_str(),
           g_nvml_index);
}

static bool g_foreign_pid = false;
static unsigned g_foreign_pid_count = 0;
static void check_foreign_pids() {
    if (!g_nvml_ready) {
        fprintf(stderr, "NVML not ready; other-process check skipped this call.\n");
        return;
    }
    unsigned count = 64;
    std::vector<nvmlProcessInfo_t> procs(count);
    nvmlReturn_t r = nvmlDeviceGetComputeRunningProcesses(g_nvml_handle, &count, procs.data());
    if (r == NVML_ERROR_INSUFFICIENT_SIZE) {
        procs.resize(count);
        r = nvmlDeviceGetComputeRunningProcesses(g_nvml_handle, &count, procs.data());
    }
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "nvmlDeviceGetComputeRunningProcesses failed (%s); other-process check skipped.\n",
                nvmlErrorString(r));
        return;
    }
    unsigned foreign = 0;
    const unsigned my_pid = (unsigned)getpid();
    for (unsigned i = 0; i < count; ++i) {
        if (procs[i].pid != my_pid) {
            ++foreign;
            printf("other compute process on device %s (NVML index %u): pid=%u, used_memory=%llu MiB\n",
                   g_gpu_uuid.c_str(), g_nvml_index, procs[i].pid,
                   (unsigned long long)(procs[i].usedGpuMemory >> 20));
        }
    }
    g_foreign_pid_count = foreign;
    g_foreign_pid = foreign > 0;
    if (g_foreign_pid) fprintf(stderr, "%u other compute process(es) on device %s; "
                             "timings from this run are not valid.\n", foreign, g_gpu_uuid.c_str());
}

// Prints every check with its verdict at the end of a run.
static void print_check_table() {
    printf("\n== CHECKS (run %s) ==\n", g_run_id.c_str());
    printf("%-26s %-8s %s\n", "check", "verdict", "detail");
    printf("%-26s %-8s %s\n", "GATE_SASS", "SEE", "check_sass.sh");
    printf("%-26s %-8s %s\n", "GATE_ORDER", "SEE", "check_sass.sh (text pattern, not a proof)");
    printf("%-26s %-8s min_cycles=%lld\n", "GATE_FLOOR", g_floor_fail ? "FAIL" : "PASS",
           g_floor_min < (long long)1e18 ? g_floor_min : -1);
    printf("%-26s %-8s %s\n", "GATE_COLD_FLOOR", "PASS",
           "the run stops earlier if this fails");
    printf("%-26s %-8s %s\n", "CTRL_DOUBLE (pre-sweep)", g_ctrl_double_gate_ran ? (g_ctrl_double_gate_fail ? "FAIL" : "PASS") : "NOT RUN",
           g_ctrl_double_gate_ran ? "" : "gate did not land on the probed SM");
    if (g_ctrl_double_gate_ran) printf("       (first_mean=%.1f, second_mean=%.1f, pass_frac=%.3f)\n",
           g_ctrl_double_first_mean, g_ctrl_double_second_mean, g_ctrl_double_pass_frac);
    printf("%-26s %-8s %s\n", "CTRL_L1", g_ctrl_l1_ran ? (ctrl_l1_passes() ? "PASS" : "FAIL") : "NOT RUN",
           g_ctrl_l1_ran ? "" : "did not land on the probed SM");
    if (g_ctrl_l1_ran) printf("       (.ca=%lld cyc, .cg=%lld cyc)\n", g_ctrl_l1_ca, g_ctrl_l1_cg);
    printf("%-26s %-8s %s\n", "CTRL_TLB", "SEE", "summary.md from analyze_xor.py");
    printf("%-26s %-8s rate=%s\n", "GATE_SMID", g_smid_fail ? "FAIL" : "PASS",
           g_smid_fail ? "see stderr above" : "0 mismatches this run");
    printf("%-26s %-8s %s\n", "position-vs-noise", "SEE", "summary.md from analyze_xor.py");
    printf("%-26s %-8s %s\n", "DRIFT/OTHER_PROCESS", g_drift_fail || g_foreign_pid ? "FAIL" : "PASS",
           g_foreign_pid ? ("other process(es) on device " + g_gpu_uuid).c_str()
                         : "no other process; drift spread printed above");
    printf("%-26s %-8s %s\n", "no-repeat-between-flushes", "PASS",
           "by construction: one shuffled pass over distinct lines per flush");
    printf("%-26s %-8s %s\n", "test_analyzer.py", "SEE", "separate script");
    printf("%-26s %-8s %s\n", "held-out hash fit", "SEE", "summary.md from analyze_xor.py");
    printf("%-26s %-8s %s\n", "ABBA order check", "NOT RUN", "not implemented");
    printf("== end CHECKS ==\n\n");
}

// CTRL_DOUBLE pre-sweep gate: on 64 lines, the first load must exceed the second by at least 200 cycles in 95% of
// pairs. A failure means latencies are attached to the wrong samples, so the program stops before the sweep (exit 4).
static void ctrl_double_presweep_gate(int sm) {
    std::vector<uint32_t*> addrs;
    for (size_t i = 0; i < g_grid.size() && addrs.size() < 64; ++i) addrs.push_back(g_grid[i].addr);
    if (addrs.empty()) { fprintf(stderr, "CTRL_DOUBLE pre-sweep gate: empty grid, skipping\n"); return; }
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, addrs.size() * 2 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    do_flush_and_tlbwarm();
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_pin_time_double<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out, d_ran, d_smid);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (!ran) { fprintf(stderr, "CTRL_DOUBLE pre-sweep gate: did not land on SM %d, skipping\n", sm); cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid); return; }
    std::vector<long long> h(addrs.size() * 2);
    CK(cudaMemcpy(h.data(), d_out, h.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    g_ctrl_double_gate_ran = true;
    int pass = 0;
    double sum_first = 0, sum_second = 0;
    for (size_t i = 0; i < addrs.size(); ++i) {
        const double first = (double)h[2 * i], second = (double)h[2 * i + 1];
        sum_first += first; sum_second += second;
        if (first - second >= 200.0) ++pass;
    }
    g_ctrl_double_first_mean = sum_first / addrs.size();
    g_ctrl_double_second_mean = sum_second / addrs.size();
    g_ctrl_double_pass_frac = (double)pass / addrs.size();
    printf("CTRL_DOUBLE pre-sweep gate: first_mean=%.1f second_mean=%.1f pass_frac=%.3f (need >=0.95)\n",
           g_ctrl_double_first_mean, g_ctrl_double_second_mean, g_ctrl_double_pass_frac);
    if (g_ctrl_double_pass_frac < 0.95) {
        g_ctrl_double_gate_fail = true;
        fprintf(stderr, "CTRL_DOUBLE GATE FAIL: only %.1f%% of pairs show first-second >= 200 cyc "
                        "(need >=95%%). first_mean=%.1f second_mean=%.1f. "
                        "Aborting before the main sweep.\n",
                        g_ctrl_double_pass_frac * 100.0, g_ctrl_double_first_mean, g_ctrl_double_second_mean);
        print_check_table();
        exit(4);
    }
}

static void usage(const char* prog) {
    fprintf(stderr,
        "usage: %s --outdir DIR --axis cold|twosm|atomic|chase [options]\n"
        "  --chunks N (64)  --windows-per-chunk N (4)  --lines N (4)  --reps N (10)\n"
        "  --sms all|csv (all)  --warm-sms csv (REQUIRED for --axis twosm, e.g. 0,64)\n"
        "  --load 0|50|100 (0)  --seed N\n"
        "  --hops csv (32,64,128,256,512)  --cudamalloc  --atomic-cold\n"
        "  --warm-op ca|cg (ca; load instruction of the twosm warming pass)\n"
        "  --hash hash.json (reserved for axes not yet implemented)\n"
        "exit codes: 0 ok, 1 usage, 2 axis not implemented, 3 FLUSH/LOAD SANITY FAIL "
        "(GATE_COLD_FLOOR), 4 CTRL_DOUBLE pre-sweep gate FAIL\n", prog);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(argv[0]); exit(1); } return argv[++i]; };
        if (a == "--outdir") g_outdir = next();
        else if (a == "--axis") g_axis = next();
        else if (a == "--chunks") g_chunks = std::atoi(next().c_str());
        else if (a == "--windows-per-chunk") g_windows_per_chunk = std::atoi(next().c_str());
        else if (a == "--lines") g_lines_per_page = std::atoi(next().c_str());
        else if (a == "--reps") g_reps = std::atoi(next().c_str());
        else if (a == "--sms") g_sms_arg = next();
        else if (a == "--warm-sms") g_warm_sms_arg = next();
        else if (a == "--load") g_load_level = std::atoi(next().c_str());
        else if (a == "--seed") g_seed = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--hops") g_hops_arg = next();
        else if (a == "--cudamalloc") g_cudamalloc_fallback = true;
        else if (a == "--atomic-cold") g_atomic_cold = true;
        else if (a == "--hash") g_hash_path = next();
        else if (a == "--chase-pages") g_chase_pages = std::atoi(next().c_str());
        else if (a == "--warm-op") g_warm_op_arg = next();
        else { usage(argv[0]); return 1; }
    }
    if (g_outdir.empty() || g_axis.empty()) { usage(argv[0]); return 1; }
    if (g_seed == 0) g_seed = (unsigned long long)time(nullptr) ^ (unsigned long long)getpid();
    srand((unsigned)g_seed);

    static const char* stage2[] = {"fabric", "contend", "evict", "bw", "write"};
    for (const char* s : stage2) if (g_axis == s) {
        fprintf(stderr, "axis '%s' is not implemented.\n", g_axis.c_str());
        return 2;
    }
    if (g_axis != "cold" && g_axis != "twosm" && g_axis != "atomic" && g_axis != "chase") {
        fprintf(stderr, "unknown axis '%s'\n", g_axis.c_str());
        return 1;
    }

    CK(cudaFree(0));
    int dev = 0;
    CK(cudaGetDevice(&dev));
    int nsm = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    char uuid_str[64];
    snprintf(uuid_str, sizeof uuid_str,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             (unsigned char)prop.uuid.bytes[0], (unsigned char)prop.uuid.bytes[1], (unsigned char)prop.uuid.bytes[2],
             (unsigned char)prop.uuid.bytes[3], (unsigned char)prop.uuid.bytes[4], (unsigned char)prop.uuid.bytes[5],
             (unsigned char)prop.uuid.bytes[6], (unsigned char)prop.uuid.bytes[7], (unsigned char)prop.uuid.bytes[8],
             (unsigned char)prop.uuid.bytes[9], (unsigned char)prop.uuid.bytes[10], (unsigned char)prop.uuid.bytes[11],
             (unsigned char)prop.uuid.bytes[12], (unsigned char)prop.uuid.bytes[13], (unsigned char)prop.uuid.bytes[14],
             (unsigned char)prop.uuid.bytes[15]);
    g_gpu_uuid = uuid_str;
    if (g_warm_op_arg != "ca" && g_warm_op_arg != "cg") { fprintf(stderr, "--warm-op must be ca or cg\n"); return 1; }
    printf("device %s: %d SMs, seed=%llu, axis=%s, load=%d, warm_op=%s\n", prop.name, nsm, g_seed, g_axis.c_str(),
           g_load_level, g_warm_op_arg.c_str());
    init_nvml_for_device(dev, g_gpu_uuid);   // exits 5 on a PCI bus id mismatch

    const std::string nvsmi_before = nvsmi_query(
        "index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw");
    check_foreign_pids();
    const double mhz_start = measure_mhz();
    printf("SM clock at start: %.1f MHz\n", mhz_start);

    if (g_cudamalloc_fallback) {
        g_chunk_bytes = 2ull << 20;
        CK(cudaMalloc(&g_cudamalloc_base, (size_t)g_chunks * g_chunk_bytes));
        CK(cudaMemset(g_cudamalloc_base, 0, (size_t)g_chunks * g_chunk_bytes));
        printf("cudaMalloc fallback: base=%p (alignment to 2 MiB not guaranteed)\n", (void*)g_cudamalloc_base);
    } else {
        alloc_chunks_cumem(dev);
        // Touch every chunk once so the backing pages are committed before any timed sample.
        for (int c = 0; c < g_chunks; ++c) CK(cudaMemset(chunk_base(c), 0, g_chunk_bytes));
    }

    std::mt19937_64 rng(g_seed);
    build_grid(rng);
    printf("grid: %zu lines sampled across %d chunks (%d windows/chunk x %d pages/window x %d lines/page)\n",
           g_grid.size(), g_chunks, g_windows_per_chunk, PAGES_PER_WINDOW, g_lines_per_page);

    const std::vector<int> sms = parse_sm_list(g_sms_arg, nsm);
    sanity_check_flush(sms.empty() ? 0 : sms[0]);
    print_calibration_table(sms.empty() ? 0 : sms[0]);
    ctrl_double_presweep_gate(sms.empty() ? 0 : sms[0]);   // exits 4 on failure
    // Rough wall-time estimate for the cold axis.
    {
        const double est_launch_ms = 5.0;    // assumed; dominated by the 128 MB flush
        const double est_total_s = sms.size() * g_reps * est_launch_ms / 1000.0;
        printf("estimated wall time for this run: ~%.1f s (%zu sms x %d reps x ~%.0f ms/launch, flush-dominated)\n",
               est_total_s, sms.size(), g_reps, est_launch_ms);
        if (est_total_s > 900) fprintf(stderr, "WARNING: estimate exceeds 15 min; consider smaller --chunks/--sms/--reps.\n");
    }

    open_outputs(g_outdir, g_axis);
    start_hog(nsm);

    if (g_axis == "cold") run_axis_cold(sms);
    else if (g_axis == "twosm") run_axis_twosm(sms, nsm, rng);
    else if (g_axis == "atomic") run_axis_atomic(sms, rng);
    else if (g_axis == "chase") run_axis_chase(sms, rng);

    run_controls(sms, rng);
    stop_hog();

    const double mhz_end = measure_mhz();
    printf("SM clock at end: %.1f MHz\n", mhz_end);
    check_drift_spread();
    check_foreign_pids();

    const std::string nvsmi_after = nvsmi_query(
        "index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw");
    const std::string sha = nvsmi_query("");   // unused
    write_meta(g_outdir, nvsmi_before, nvsmi_after, "see_run_matrix_log");

    fclose(g_tsv);
    printf("done: %s/%s/data.tsv\n", g_outdir.c_str(), g_run_id.c_str());
    print_check_table();
    return 0;
}
