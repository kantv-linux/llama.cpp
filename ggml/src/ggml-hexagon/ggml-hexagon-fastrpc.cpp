#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <inttypes.h>
#include <math.h>
#include <time.h>

#ifndef M_LOG2E
#    define M_LOG2E 1.44269504088896340736
#endif

#include <string>
#include <string_view>
#include <deque>
#include <vector>
#include <thread>
#include <mutex>
#include <map>
#include <set>
#include <tuple>
#include <queue>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <memory>
#include <regex>
#include <random>
#include <functional>
#include <unordered_map>
#include <condition_variable>
#include <unordered_set>
#include <utility>
#include <future>
#include <algorithm>
#include <cctype>

#ifdef __WIN32
    #    define WIN32_LEAN_AND_MEAN
    #    ifndef NOMINMAX
    #       define NOMINMAX
    #    endif
    #    include <windows.h>
    #    include <sal.h>
#else
    #include <unistd.h>
    #include <sys/sysinfo.h>
#endif

#if defined(__ANDROID__)
    #include "android/log.h"
#endif

#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"

#if !defined (_WIN32)
#pragma weak remote_system_request
#pragma weak remote_session_control
#pragma weak remote_handle_control
#pragma weak remote_handle64_control
#pragma weak fastrpc_mmap
#pragma weak fastrpc_munmap
#endif

#include <AEEStdErr.h>
#include <rpcmem.h>
#include <remote.h>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-common.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "htp-repack.h"
#include "htp/htp-ops.h"
#include "htp/dsp-ctx.h"
#include "htp/matmul-ops.h"
#include "htp/hex-common.h"
#include "htp/hex-fastdiv.h"
#include "htp/flash-attn-ops.h"
#include "htp/unary-ops.h"
#include "htp/glu-ops.h"
#include "htp/get-rows-ops.h"
#include "htp/set-rows-ops.h"
#include "htp/rope-ops.h"
#include "htp/binary-ops.h"
#include "htp/softmax-ops.h"
#include "htp/ssm-conv.h"
#include "htp/pool-ops.h"
#include "htp/cpy-ops.h"
#include "htp/concat-ops.h"
#include "htp/argsort-ops.h"
#include "htp/im2col-ops.h"
#include "htp/fill-ops.h"
#include "htp/pad-ops.h"
#include "htp/solve-tri-ops.h"
#include "htp/gated-delta-net-ops.h"
#include "ggml_htp.h"
#include "htp-drv.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-opnode.h"

// =================================================================================================
//  section-1: forward declarations and special global vars
// =================================================================================================
// htp-common.h declares these extern; Qualcomm's dspqueue-based ggml-hexagon defines them in ggml-hexagon.cpp.
// The kparams solvers (htp-kparams.cpp) and the shared inline helpers in htp-common.h read them,
// so ALL of them must be defined here to avoid link failure.
// This important change was introduced on 2026-10-25 due to a major upstream refactoring by Qualcomm's team.
// In other words, the following global variables were not present in the FastRPC/mempool-based ggml-hexagon prior to 2026-10-25.
// Example: https://github.com/kantv-linux/ggml-hexagon/blob/58c6e35b511b65186491bc8b1ea78c96a2c305c6/ggml/src/ggml-hexagon/ggml-hexagon-fastrpc.cpp
// Begin global vars
int    opt_arch       = 0;    // autodetect
size_t opt_ndev       = 1;
size_t opt_nhvx       = 0;    // use all
int    opt_nhmx       = 1;    // when set, enable HMX; when 0, use HVX only
size_t opt_vmem       = HTP_OP_MAX_VMEM_DEFAULT;
int    opt_etm        = 0;
int    opt_verbose    = 0;
int    opt_profile    = 0;    // profiling mode (0-disabled, 1-basic, 2-pmu)
bool   opt_hostbuf    = false;
bool   opt_dma64      = false;
int    opt_power_mode = HTP_POWER_MODE_BURST;
size_t opt_mbuf_dyn    = 512ul * 1024 * 1024;
size_t opt_mbuf_static = 1ul * 1024 * 1024 * 1024;
size_t opt_mbuf_total  = 0;
int    opt_mm_select   = 3;   // 3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU (default), 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
int    opt_mm_fwht     = 1;   // 0 = off, 1 = auto (default, Q6_K/Q8_0/F8_E4M3), 2 = always enable online block-32 FWHT in W8A8 HMX matmul
int    opt_fa_select   = 2;   // 2 = HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
int    opt_li_select   = 2;   // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_fa_split    = 1;   // 1 = head-split + team-split (default), 0 = off
int    opt_gdn_select  = 1;   // 1 = HVX (default; HMX GDN known-broken), 2 = HMX -> HVX, 0 = CPU
int    opt_ssm_select  = 2;   // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ar_select   = 2;   // 2 = fused ALLREDUCE+ADD, 1 = unfused, 0 = fallback
int    opt_ar_scatter  = 1;   // 1 = reduce-scatter the fused ALLREDUCE+ADD
int    opt_opbatch     = 2048;
int    opt_opqueue     = 8;
int    opt_optrace     = 0;
int    opt_oppoll      = 0;
int    opt_opfusion    = 1;
int    opt_oplower     = 0;   // lower internal F32 ops to F16 (0: off, 1: on). Default off: enabling it garbles output after the 2026-12 upstream kernel updates (see cfg); costs ~31% pp1024 on gemma4-e2b.
// fastrpc keeps activations in a host-MAPPED mempool, so is_host() is true even
// for pure internal activations the CPU never reads. Candidate roots are gated
// on "not INPUT/OUTPUT/PARAM + DSP-produced" instead (see htp_lower_is_root_candidate).
int    opt_lower_hostbuf = 1;
int    opt_rt_repack   = 1;   // runtime repacking: 0 = disabled, 1 = quantized only, 2 = always
// End global vars

// Forward declarations
static bool                  ggmlhexagon_is_op_on_device(ggml_backend_dev_t dev, const ggml_tensor * op);

// =================================================================================================
//  section-2: data structures & global vars
// =================================================================================================
enum qcom_htp_arch {
    NONE = 0,
    V73 = 73,
    V75 = 75,
    V79 = 79,
    V81 = 81,
    V85 = 85,
};

enum qcom_chipset_soc_model {
    UNKNOWN_SM = 0,
    SM8550 = 43,  // v73, SD 8 Gen 2
    SM8650 = 57,  // v75, SD 8 Gen 3
    SM8750 = 69,  // v79, SD 8 Elite(aka 8 Gen 4)
    SM8850 = 73,  // v81, SD 8 Elite Gen 5(aka 8 Gen 5)
};

struct qcom_socinfo {
    uint32_t soc_model;
    size_t htp_arch;
    size_t vtcm_size_in_mb;
    char soc_desc[GGML_MAX_NAME];
};

// mempool region tracking. Two users:
// - backend buffers: allocated from the bump tail or reused best-fit;
//   free_buffer marks the region !in_use and coalesces neighbors.
// - batch temporaries (mirrors, batch descriptors): pushed per
//   graph_compute_batch call, erased on cleanup when the bump pointer
//   is rolled back.
struct ion_pool_region {
    size_t offset;      // byte offset from mempool base
    size_t size;        // allocation size in bytes
    bool   in_use;      // true if currently allocated
};

struct ggml_hexagon_device_config {
    int         physical_idx = 0;
    int         virtual_idx  = 0;
    int         domain_id    = 0;
    std::string domain_name;
    std::string name;
};

struct ggml_hexagon_session {
    int device;
    char name[GGML_MAX_NAME];
    char desc[GGML_MAX_NAME];
    char lib[GGML_MAX_NAME];

    struct ggml_backend * backend;
    struct qcom_socinfo   socinfo;

    int n_threads;

    // Solver-facing fields read by htp-kparams.cpp / htp-fusion.cpp through the
    // htp_session_* accessors (opaque in htp-common.h). Keep n_hmx and vtcm_size
    // in sync with has_hmx / socinfo at probe time.
    uint32_t n_hmx              = 0;
    uint32_t n_hvx              = 0;        // HVX worker cap, see ggmlhexagon_calc_n_hvx
    uint32_t hw_n_hvx           = 0;        // HVX unit count from DSPRPC_GET_DSP_INFO (0 = unknown)
    uint64_t vtcm_size          = 0;
    uint32_t mdev_count         = 1;        // fastrpc is single-device
    int dsp_thread_counts       = 0;        // actual worker threads in effect on NPU (max_hw_threads - 2)
    int dsp_thread_counts_max   = 0;        // safe upper bound reported by NPU at init

    //HTP resource management
    int physical_idx;                       // physical CDSP index (from device config)
    int virtual_idx;                        // virtual session index within physical CDSP
    int domain_id;
    int session_id;
    remote_handle64 ggmlop_handle;
    size_t rpc_mempool_capacity;
    size_t rpc_mempool_len;
    size_t rpc_mempool_usage;
    int    rpc_mempool_handle;
    void * rpc_mempool;
    void * rpc_mempool_dsp_base;                // NPU-side VA from fastrpc_mmap
    bool   dsp_need_weight_inval_reset;         // set by free_buffer on model unload, sent to NPU via 0xFFFC before next batch
    std::vector<ion_pool_region> ion_regions;   // region tracking for mempool free-space management

    // FastRPC call statistics
    uint64_t rpc_batch_call_count;              // total ggml_htp_execute_batch calls
    int64_t  cumulative_graph_us;               // cumulative graph inference duration
    int64_t  last_graph_end_us;                 // wall clock of last graph end (to measure gap)

    // Session-global set of tensor data pointers that were ever a dst of any op
    // in any cgraph. Used in Phase 2 to identify read-only weights.
    std::unordered_set<const void *> ever_dst_ptrs;

    // Per-graph node statistics
    uint32_t max_nodes_per_graph;               // max node count in a single graph
    uint32_t min_nodes_per_graph;               // min node count in a single graph
    uint32_t total_nodes_processed;             // cumulative node count across all graphs

    // Per-call execution time range
    int64_t  min_graph_us;                      // shortest single graph execution
    int64_t  max_graph_us;                      // longest single graph execution
    uint32_t max_graph_n_nodes;                 // cgraph node count when max_graph_us recorded
    uint32_t max_graph_n_ops;                   // NPU op count (post-fusion) when max_graph_us recorded
    uint32_t min_n_ops_per_call;                // min hex_ops.size() across all graph_compute calls
    uint32_t max_n_ops_per_call;                // max hex_ops.size() across all graph_compute calls
    int64_t  min_p9_us;                         // shortest single FastRPC call
    int64_t  max_p9_us;                         // longest single FastRPC call
    uint32_t max_layer_idx_seen;                // largest layer suffix in tensor names (ffn_gate-N etc), n_layer = max + 1

    // Per-call AP-side overhead (graph_dur - p9). Tracks how much time each
    // graph_compute_batch call spends outside of pure NPU execution
    int64_t  min_rpc_overhead_us;
    int64_t  max_rpc_overhead_us;
    int64_t  sum_rpc_overhead_us;

    // AP-side per-phase cumulative time
    int64_t  cum_p1_us;                         // Phase 1: collect unique tensor objects
    int64_t  cum_p2_us;                         // Phase 2: build op descriptors
    int64_t  cum_p3_us;                         // Phase 3: op fusion
    int64_t  cum_p4_us;                         // Phase 4: compute layout sizes
    int64_t  cum_p5_us;                         // Phase 5: tensor mirroring
    int64_t  cum_p6_us;                         // Phase 6: track repacked weight mempool offsets
    int64_t  cum_p7_us;                         // Phase 7: allocate batch descriptor in mempool
    int64_t  cum_p8_us;                         // Phase 8: descriptor construction

    // Phase 2 sub-breakdown (where the cache-hit rebuild cost actually goes)
    int64_t  cum_p2_repack_us;                  // fallback weight-repack scan
    int64_t  cum_p2_loop_us;                    // tensor_src register loop (whole)
    int64_t  cum_p2_lower_us;                   // htp_lower_opnode view derivation (part of loop)
    int64_t  cum_p2_collapse_us;                // htp_tensor_collapse_rows copies (part of loop)

    // Phase 9: FastRPC doorbell call (cumulative) + 2-way breakdown
    int64_t  cum_p9_us;                         // cumulative FastRPC time
    // p9 2-way breakdown: split the AP-side setup and NPU exec so we can
    // tell marshalling cost apart from NPU-side work
    int64_t  cum_p9_rpc_setup_us;               // AP setup before ggml_htp_execute_batch (ioctl / marshalling)
    int64_t  cum_p9_dsp_exec_us;                // pure NPU execution time inside the sync call

    int64_t  cum_p10_us;                        // Phase 10: mempool->heap copy-back
    int64_t  cum_unaccounted_us;                // wall-clock not covered by p1..p10 (gaps, scheduler, etc.)

    // FastRPC transport overhead calibration (measured via 0xFFFB warmup invokes at init)
    // The 0xFFFB warmup mode does no NPU work, so measured time is an upper bound of
    // pure FastRPC transport overhead (invoke round-trip: AP -> NPU -> AP)
    int64_t  rpc_overhead_min_us;               // shortest warmup invoke
    int64_t  rpc_overhead_max_us;               // longest warmup invoke
    int64_t  rpc_overhead_sum_us;               // sum of all warmup invokes (for avg)
    uint32_t rpc_overhead_count;                // number of warmup invokes measured

    // Cumulative MUL_MAT counters (PP optimization diagnostics)
    // Tracked in ctx so we can read rates after a sweep run without
    // changing existing per-call LOG_DEBUG output paths
    uint64_t n_mul_mat_total_cum = 0;           // total MUL_MAT ops in supported_nodes
    uint64_t n_hmx_used_cum      = 0;           // MUL_MAT dispatched to HMX kernels
    uint64_t n_fused_qkv_cum     = 0;           // 3x MUL_MAT -> HTP_OP_MUL_MAT_NX (QKV) fusions
    uint64_t n_fused_ffn_cum     = 0;           // 2x MUL_MAT -> HTP_OP_MUL_MAT_NX (FFN) fusions
    uint64_t n_fused_mm_add_cum  = 0;           // MUL_MAT + ADD -> HTP_OP_MUL_MAT_ADD fusions

    // HMX eligibility diagnostic counters (why MUL_MATs fall back to HVX)
    uint64_t n_hmx_basic_pass          = 0;     // passed basic HMX eligibility
    uint64_t n_hmx_basic_fail_ne01     = 0;     // raw ne[1] % 32 != 0 and is_matmul_id
    uint64_t n_hmx_basic_fail_ne00     = 0;     // ne00 %% 32 != 0
    uint64_t n_hmx_basic_fail_wtype    = 0;     // weight type not HMX-compatible
    uint64_t n_hmx_basic_fail_batched  = 0;     // batched non-F16
    uint64_t n_hmx_basic_fail_permuted = 0;     // nb[0] > nb[1] (permuted)
    uint64_t n_hmx_basic_fail_small_n  = 0;     // ne11 <= HTP_MM_HMX_MIN_NROWS
    uint64_t n_hmx_vtcm_pass           = 0;     // HMX VTCM precompute succeeded
    uint64_t n_hmx_vtcm_fail           = 0;     // HMX VTCM precompute failed

    // Buffer type owned by this context (each device has its own buft)
    struct ggml_backend_buffer_type buffer_type;
    // Repack buffer type(is_host=false), same mempool as buffer_type
    struct ggml_backend_buffer_type repack_buffer_type;
    char buft_name[GGML_MAX_NAME];              // "hexagon-ion-buffer-<name>", unique per device
    char repack_buft_name[GGML_MAX_NAME];       // "hexagon-ion-buffer-<name>-REPACK"

    // Per-device hardware caps (probed at init, used by supports_op)
    bool has_vtcm;                              // domain has VTCM pages available
    bool has_hvx;                               // domain has HVX support
    bool has_hmx;                               // domain has HMX support
    bool has_async_fastrpc;                     // domain supports async FastRPC
    bool has_extended_map;                      // domain supports extended (>=4 GiB) VA mapping

    // Cached htp_mm_kernel_params per (weight_data, ne11). For TG, the
    // precompute math produces identical results for every token, so we
    // cache the params struct to skip the multi-hundred-microsecond
    // thread/chunk search on subsequent calls.
    std::unordered_map<uintptr_t, struct htp_mm_kernel_params> mm_params_cache;

    // cgraph cache: Phase 1 (tensor dedup) + Phase 2 (hex_ops build) +
    // Phase 3 (op fusion) result keyed by content-based cgraph hash.
    // The scheduler rebuilds split->graph every call, so the cgraph pointer
    // is NOT hashed. The underlying node ops/shapes/src/data ptrs are stable
    // for graph-reuse, which is what the hash covers.
    // A FNV-1a hash over {op, ne[4], nb[4], non-null src[0..GGML_MAX_SRC-1] ptr,
    // data ptr, op_params} per node gives a 64-bit key that is effectively
    // collision-free.
    struct cgraph_cache_entry {
        uint64_t content_hash = 0;
        uint64_t insert_seq   = 0;   // FIFO stamp used by bounded-cache eviction
        int n_nodes = 0;
        int n_tensors = 0;
        int n_ops = 0;
        // Derived registration state, owned together: tensor_src's dummy slots
        // point into collapsed_pool, so the two must share one lifetime. A hit
        // reuses both instead of re-running the register loop.
        std::vector<ggml_tensor *> tensor_src;
        std::deque<ggml_tensor>    collapsed_pool;
        std::vector<ggml_tensor *> supported_nodes;
        std::vector<hex_op_desc>   hex_ops;
        std::vector<uint8_t>       is_weight;   // per-tensor boolean
    };
    std::unordered_map<uint64_t, cgraph_cache_entry> cgraph_cache;
    uint64_t cgraph_cache_hits   = 0;
    uint64_t cgraph_cache_misses = 0;
    uint64_t cgraph_cache_seq    = 0;           // monotonically increasing insert stamp

    static constexpr size_t CGRAPH_CACHE_MAX = 1024;  // bound distinct cached graphs

    // Phase 6: track mempool offsets for repacked quantized weights
    std::unordered_map<const void *, uint32_t> tiled_pool_offsets;
    std::unordered_set<const void *> warned_non_repack;

    // Persistent mirror cache for weight tensors: data_ptr -> {mirror_offset, mirror_size, dirty}
    // Weight tensors are read-only and don't change between calls, so their mirror
    // allocations can be reused across graph_compute calls. This eliminates redundant
    // memcpy for large weight matrices during TG (token generation) steps.
    struct weight_mirror_cache_entry {
        uint32_t mirror_offset;
        uint32_t mirror_size;
        bool     dirty;  // set by set_tensor; next graph_compute re-copies into same region
    };
    std::unordered_map<const void *, weight_mirror_cache_entry> weight_mirror_cache;

    // QKV fusion: one-shot warning state moved from function-static to ctx member
    bool warned_qkv_name;

    uint64_t set_tensor_call_count;

    // Fence slot layout constants for cross-device allreduce.
    // Reserved for future DSP-side allreduce: when enabled, each CDSP
    // will execute an allreduce kernel synchronized via shared-memory
    // fence slots at these offsets within each device's mempool.
    // Currently unused because the AP-side allreduce path is used instead.
    // Fence implementation will re-use the single mempool design in the FastRPC-based ggml-hexagon
    static constexpr size_t FENCE_SLOT_SIZE  = 128;
    static constexpr size_t FENCE_SLOTS_MAX  = GGML_HEXAGON_MAX_DEVICES;

    ggml_hexagon_session(int dev_id, ggml_backend_dev_t dev);
    ~ggml_hexagon_session();
};

// HVX worker cap for kparams: mirrors ggml-hexagon.cpp (#31857) as
// min(n_threads, hw_n_hvx, HTP_OP_MAX_NHVX) with the opt_nhvx override.
// fastrpc's n_threads is the DSP worker count (already clamped to
// max_hw_threads-2 in ggml_htp_setclocks), so unlike dspqueue there is no
// extra main-thread slot to reserve here.
static uint32_t ggmlhexagon_calc_n_hvx(const ggml_hexagon_session * ctx) {
    // DSPRPC_GET_DSP_INFO documents HVX_SUPPORT_128B as the HVX unit count,
    // but some devices report 1 as a support flag. Only trust a plausible count.
    const uint32_t n_threads = (uint32_t) (ctx->n_threads > 0 ? ctx->n_threads : 1);
    const uint32_t hw_n_hvx  = (ctx->hw_n_hvx >= 2 && ctx->hw_n_hvx <= HTP_OP_MAX_NHVX)
                             ? ctx->hw_n_hvx : (uint32_t) HTP_OP_MAX_NHVX;
    uint32_t max_n_hvx = (std::min)({n_threads, hw_n_hvx, (uint32_t) HTP_OP_MAX_NHVX});
    if (opt_nhvx > 0) {
        max_n_hvx = (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx);
    }
    return max_n_hvx > 0 ? max_n_hvx : 1;
}

// htp_session_* accessors: shared solvers never deref the session directly.
const char * htp_session_name(const struct ggml_hexagon_session * sess) {
    (void) sess;
    return "fastrpc";
}
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return htp_vtcm_usable_size(sess->vtcm_size); }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev_count; }

// Ops whose solvers collapse dims into htp_opnode dummies. The shipped tensor
// views must come from that same dummy pool so they match the collapsed kparams
// (see get_or_add_dummy_idx in the batch packer).
static inline bool ggmlhexagon_uses_opnode_views(const ggml_tensor * node) {
    const enum htp_op_code op = htp_op_remap(node);
    return htp_op_is_unary(op) || htp_op_is_glu(op) ||
           op == HTP_OP_UPSCALE ||
           op == HTP_OP_DSV4_HC_PRE || op == HTP_OP_DSV4_HC_POST ||
           op == HTP_OP_LIGHTNING_INDEXER;
}

// Solve base kparams via the shared upstream solver (htp-kparams.cpp). This is
// the single source of truth for the AP<->DSP kparams contract; fastrpc must not
// maintain a parallel implementation (PR-30843 showed how fast those drift).
// Returns the resolved HTP opcode, or HTP_OP_INVALID if the op is unsupported.
static inline enum htp_op_code ggmlhexagon_solve_kparams(
    const ggml_hexagon_session * sess,
    const ggml_tensor * node,
    void * kparams
) {
    const enum htp_op_code opcode = htp_op_remap(node);
    if (opcode == HTP_OP_INVALID) {
        return HTP_OP_INVALID;
    }
    // Binary ops (htp_kparams_solve_binary) solve against the tensors they are
    // handed, while Phase 8 ships the lowered (F16) descriptor for tagged
    // activations. Solving on the raw F32 view therefore yields elem_size=4
    // against an F16 descriptor and execute_op_binary walks off the end of the
    // row. Lower the views first so the solve matches the descriptor - the same
    // workaround the matmul precompute already uses. Identity when untagged.
    if (htp_tensor_is_stored_f16(node)) {
        ggml_tensor src_l[GGML_MAX_SRC];
        ggml_tensor n = htp_tensor_lower_f16(node);
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node->src[i] && htp_tensor_is_stored_f16(node->src[i])) {
                src_l[i] = htp_tensor_lower_f16(node->src[i]);
                n.src[i] = &src_l[i];
            }
        }
        return htp_kparams_solve(sess, &n, kparams) ? opcode : HTP_OP_INVALID;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node->src[i] && htp_tensor_is_stored_f16(node->src[i])) {
            ggml_tensor src_l[GGML_MAX_SRC];
            ggml_tensor n = *node;
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                if (node->src[j] && htp_tensor_is_stored_f16(node->src[j])) {
                    src_l[j] = htp_tensor_lower_f16(node->src[j]);
                    n.src[j] = &src_l[j];
                }
            }
            return htp_kparams_solve(sess, &n, kparams) ? opcode : HTP_OP_INVALID;
        }
    }
    return htp_kparams_solve(sess, node, kparams) ? opcode : HTP_OP_INVALID;
}

struct ggml_backend_hexagon_reg_context {
    std::vector<ggml_backend_dev_t> devices;
    ~ggml_backend_hexagon_reg_context();
};

struct hexagon_appcfg_t {
    int dump_debug_info;        // enable/disable dump debug info for troubleshooting issues on AP side
    int thread_counts;          // thread_counts on HTP side
    int dump_diag_info;         // enable/disable dump diag info for troubleshooting issues on HTP side
    int ndev;                   // number of Hexagon devices (PDs), from GGML_HEXAGON_NDEV env
    int rpc_mmap_mode;          // 0=FASTRPC_MAP_FD_DELAYED (default), 1=FASTRPC_MAP_FD (eager pinning)
    int enable_opfusion;        // fusion control bitmask (like Qualcomm's opt_opfusion).
                                //   0 = all fusions disabled
                                //   1 = all fusions enabled (backward compatible)
                                //   bitmask (values >= 2): selective enable
                                //     bit 0 (0x1): RMS_NORM + MUL
                                //     bit 1 (0x2): QKV/FFN NX (3x/2x MUL_MAT batched)
                                //     bit 2 (0x4): MUL_MAT + ADD (bias fusion)
    int fa_select;              // flash attention: 2=HMX->HVX->CPU, 1=HVX->CPU, 0=CPU (default 2)
    int mm_select;              // matmul: 3=W8A8 HMX->FP16 HMX->HVX->CPU, 2=FP16 HMX->HVX, 1=HVX->CPU, 0=CPU (default 3)
    int mm_fwht;                // online block-32 FWHT in W8A8 HMX matmul: 0=off, 1=auto (default), 2=always
    int li_select;              // lightning indexer: 2=HMX->HVX, 1=HVX, 0=CPU (default 2)
    int gdn_select;             // gated delta net: 1=HVX (default), 2=HMX->HVX (known-broken), 0=CPU
    int ssm_select;             // ssm scan: 2=HMX->HVX (default), 1=HVX, 0=CPU (unsupported)
    int dsp_cache_mode;         // NPU-side entry.c cache optimization bitmask, pushed to NPU at init via
                                //   execute_batch(0xFFFC) special mode. All four bits
                                //   are wired into ggml_htp_execute_batch()
                                //   bit 0 (0x1): first-touch weight bitmap
                                //   bit 1 (0x2): skip dcinva for prior dst
                                //   bit 2 (0x4): bulk dst flush at batch end
                                //   bit 3 (0x8): selective bulk flush - skip batch-end flush for
                                //     dsts still consumed by a later op in the same batch (pure
                                //     intermediates). Requires bit 2. Mirrored dsts (flags&0x1)
                                //     and final outputs always flush.
                                //   bit 5 (0x20): skip activation dcinva entirely (kernel DMA
                                //     src/dst_bypass makes op-to-op reads DRAM-coherent)
    int dsp_cache_trace_bit0;   // NPU-side bit 0 (first-touch weight) trace enable
                                //   0=off (production)
                                //   1=emit one [NPU-CACHE-TRACE-BIT0] log line per bit 0 decision
                                //   (SKIP or INVAL) with op/src/ptr/len. Pushed to NPU at init via
                                //   bit 16 of the same execute_batch(0xFFFC) payload as dsp_cache_mode.
                                //   Used for diagnosing the bit 0 stale-L2-read bug.
    int dsp_cache_trace_bit1;   // NPU-side bit 1 (skip dcinva for prior dst) trace enable
                                //   0=off (production)
                                //   1=emit one [NPU-CACHE-TRACE-BIT1] log line per bit 1 decision
                                //   (SKIP if prior_dst_contains_src, INVAL otherwise) with
                                //   op/src/ptr/len. Pushed to NPU at init via bit 17 of the same
                                //   execute_batch(0xFFFC) payload. Pair with dsp_cache_trace_bit0
                                //   to localize the stale-L2-read culprit.
    int power_mode;             // HTP DCVS/HMX power mode (HTP_POWER_MODE_* from htp-ops.h).
                                //   Config [cdsp] power_mode, overridden by GGML_HEXAGON_POWER_MODE.
                                //   Pushed to NPU at init via execute_batch(0xFFFC) bits 8..11
                                //   with bit 12 set (see dsp-ctx.h).
    size_t vtcm_size;           // VTCM budget override in bytes (0 = use the SoC table size).
                                //   Config [cdsp] vtcm_size, overridden by GGML_HEXAGON_VTCM_SIZE;
                                //   K/M/G suffixes or bare MB, same as the dspqueue variant.
                                //   Caps the kparams VTCM budget; clamped to the known VTCM
                                //   size because the DSP-side acquire (entry.c ggml_htp_open)
                                //   is unchanged.
    int enable_graph_optimize;  // enable/disable cgraph reorder pass
    int enable_graph_cache;     // enable/disable graph cache (1=enable, 0=disable, default=1)
    float mirror_threshold;     // ION mempool utilization (usage/len) above which QKV/FFN NX
                                //   fusion is skipped to avoid the mirror-window stale-read
                                //   regime. Config [cdsp] mirror_threshold. Default 0.9;
                                //   lower (e.g. 0.7) on pool-constrained devices to fall back
                                //   to independent MUL_MATs earlier.

    const char * cfgfilename;
    char version[GGMLHEXAGON_TMPBUF_LEN];
    std::string enabled_ops;    // comma-separated list of ops to offload (empty = all supported ops)
    std::string disabled_ops;   // comma-separated blacklist: ops named here fall back to CPU (empty/none = no blacklist)
};

// designated initializers are a C++20 extension; suppress to keep readability in C++17 builds
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wc++20-designator"
#endif
static struct hexagon_appcfg_t g_hexagon_appcfg = {
        .dump_debug_info        = 0,
        .thread_counts          = 6,
        .dump_diag_info         = 0,
        .ndev                   = 1,
        .rpc_mmap_mode          = 0,
        .enable_opfusion        = 1,
        .fa_select              = 2,
        .mm_select              = 3,
        .mm_fwht                = 1,
        .li_select              = 2,
        .gdn_select             = 1,
        .ssm_select             = 2,
        .dsp_cache_mode         = 5,
        .dsp_cache_trace_bit0   = 0,
        .dsp_cache_trace_bit1   = 0,
        .power_mode             = HTP_POWER_MODE_BURST,
        .vtcm_size              = 0,
        .enable_graph_optimize  = 1,
        .enable_graph_cache     = 1,
        .mirror_threshold       = 0.9f,
        .cfgfilename            = "ggml-hexagon.cfg",
        .version                = {GGML_HEXAGON_VERSION},
        .enabled_ops            = "all",
        .disabled_ops           = "none",
};

static const std::pair<const char *, int> g_htp_power_mode_names[] = {
    { "low_power_saver",            HTP_POWER_MODE_LOW_POWER_SAVER },
    { "power_saver",                HTP_POWER_MODE_POWER_SAVER },
    { "high_power_saver",           HTP_POWER_MODE_HIGH_POWER_SAVER },
    { "low_balanced",               HTP_POWER_MODE_LOW_BALANCED },
    { "balanced",                   HTP_POWER_MODE_BALANCED },
    { "high_performance",           HTP_POWER_MODE_HIGH_PERFORMANCE },
    { "sustained_high_performance", HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE },
    { "burst",                      HTP_POWER_MODE_BURST },
};

static int ggmlhexagon_power_mode_from_str(const char * s) {
    for (auto & e : g_htp_power_mode_names) {
        if (strcasecmp(s, e.first) == 0) {
            return e.second;
        }
    }
    return -1;
}

static const char * ggmlhexagon_power_mode_to_str(int mode) {
    for (auto & e : g_htp_power_mode_names) {
        if (e.second == mode) {
            return e.first;
        }
    }
    return "unknown";
}

// Parse a size with optional K/M/G suffix; a bare number is MB so the
// GGML_HEXAGON_VTCM_SIZE env keeps the same semantics as the dspqueue variant
// (mirrors parse_size in ggml-hexagon.cpp).
static size_t ggmlhexagon_parse_size(const char * str, size_t default_unit = 1024 * 1024) {
    if (!str || str[0] == '\0') {
        return 0;
    }
    char * end = NULL;
    double val = strtod(str, &end);
    if (val < 0) {
        return 0;
    }
    if (end && *end) {
        while (*end == ' ') end++;
        if (*end == 'k' || *end == 'K') {
            return (size_t) (val * 1024);
        } else if (*end == 'm' || *end == 'M') {
            return (size_t) (val * 1024 * 1024);
        } else if (*end == 'g' || *end == 'G') {
            return (size_t) (val * 1024 * 1024 * 1024);
        }
    }
    return (size_t) (val * default_unit);
}

// Op fusion bitmask flags (mirrors Qualcomm's ggml_hexagon_fusion_flags).
enum opfusion_flag_t {
    OPFUSE_RMS_NORM_MUL = (1 << 0),  // 0x1: RMS_NORM + MUL
    OPFUSE_QKV_FFN_NX   = (1 << 1),  // 0x2: QKV/FFN NX (3x/2x MUL_MAT batched)
    OPFUSE_MUL_MAT_ADD  = (1 << 2),  // 0x4: MUL_MAT + ADD (bias fusion)
};

// Selective fusion enable check (mirrors Qualcomm's ggml_hexagon_is_fusion_enabled).
//   0 = all off, 1 = all on (backward compat), bitmask = selective
static inline bool is_opfusion_enabled(int flag) {
    int v = g_hexagon_appcfg.enable_opfusion;
    if (v <= 0) return false;
    if (v == 1) return true;
    return (v & flag) != 0;
}

//TODO: add descriptors for more supported Snapdragon devices
static struct qcom_socinfo g_hexagon_soc_info_table[] = {
        /* Qualcomm Snapdragon 8 Gen 2 */
        {
                .soc_model         = SM8550,
                .htp_arch          = V73,
                .vtcm_size_in_mb   = 8,
                .soc_desc          = "Qualcomm Snapdragon 8 Gen 2"},

        /* Qualcomm Snapdragon 8 Gen 3 */
        {
                .soc_model         = SM8650,
                .htp_arch          = V75,
                .vtcm_size_in_mb   = 8,
                .soc_desc          = "Qualcomm Snapdragon 8 Gen 3 "},

        /* Qualcomm Snapdragon 8 Gen 4 */
        {
                .soc_model         = SM8750,
                .htp_arch          = V79,
                .vtcm_size_in_mb   = 8,
                .soc_desc          = "Qualcomm Snapdragon 8 Elite"},

        /* Qualcomm Snapdragon 8 Gen 5 */
        {
                .soc_model         = SM8850,
                .htp_arch          = V81,
                .vtcm_size_in_mb   = 8,
                .soc_desc          = "Qualcomm Snapdragon 8 Elite Gen5"},

        /* Hexagon v85 (SoC model TBD when a shipping device reports it) */
        {
                .soc_model         = UNKNOWN_SM,
                .htp_arch          = V85,
                .vtcm_size_in_mb   = 8,
                .soc_desc          = "Qualcomm Hexagon V85"},
};
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Owning pointer to the reg context. The framework's ~ggml_backend_registry()
// does not delete reg->context (see FIXME in ggml-backend-reg.cpp), so we rely
// on an atexit handler to release NPU sessions. atexit runs before static
// dtors, so function-local std::mutex objects (e.g. the log mutex) are still
// alive when ~ggml_hexagon_session calls ggmlhexagon_deinit_cdsp.
static ggml_backend_hexagon_reg_context * g_reg_ctx = nullptr;

//For multi-NPU support
static ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_DEVICES];

// =================================================================================================
//  section-3: troubleshooting and profiler
// =================================================================================================
static void ggmlhexagon_get_timestring(char * p_currenttime) {
    if (nullptr == p_currenttime)
        return;

    auto time_to_string = [](const std::chrono::system_clock::time_point & tp)->std::string {
        auto as_time_t = std::chrono::system_clock::to_time_t(tp);
        struct tm tm;

        localtime_r(&as_time_t, &tm);

        std::chrono::milliseconds ms = std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch());
        char buf[GGMLHEXAGON_TMPBUF_LEN];
        memset(buf, 0, GGMLHEXAGON_TMPBUF_LEN);
        snprintf(buf, sizeof(buf), "%04d-%02d-%02d,%02d:%02d:%02d",
                 tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
        GGML_UNUSED(ms);
        return buf;
    };

    std::chrono::system_clock::time_point tp = std::chrono::system_clock::now();
    snprintf(p_currenttime, GGMLHEXAGON_TMPBUF_LEN, "%s", time_to_string(tp).c_str());
}

void ggmlhexagon_log_internal(int level, const char * file, const char * func, int line, const char * format, ...) {
    static std::mutex ggmlhexagon_log_internal_mutex;
    static char s_ggmlhexagon_log_internal_buf[GGMLHEXAGON_LOGBUF_LEN];

    GGML_UNUSED(file);
    GGML_UNUSED(level);

    if (0 == g_hexagon_appcfg.dump_debug_info) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(ggmlhexagon_log_internal_mutex);
        va_list args;
        va_start(args, format);
        int len_prefix = snprintf(s_ggmlhexagon_log_internal_buf, GGMLHEXAGON_LOGBUF_LEN, "[%s, %d]: ", func, line);
        if (len_prefix < 0 || (size_t)len_prefix >= GGMLHEXAGON_LOGBUF_LEN) {
            va_end(args);
            return;
        }
        int len = vsnprintf(s_ggmlhexagon_log_internal_buf + len_prefix, GGMLHEXAGON_LOGBUF_LEN - len_prefix, format, args);
        if (len >= 0 && len < (GGMLHEXAGON_LOGBUF_LEN - len_prefix)) {
#if (defined __ANDROID__) || (defined ANDROID)
            __android_log_print(ANDROID_LOG_INFO, "ggml-hexagon", "%s\n", s_ggmlhexagon_log_internal_buf);
            if (GGML_LOG_LEVEL_INFO == level || GGML_LOG_LEVEL_CONT == level) {
                printf("%s\n", s_ggmlhexagon_log_internal_buf);
            }
#else
            //for Snapdragon based WoA(Windows on ARM) device or Linux
            printf("%s\n", s_ggmlhexagon_log_internal_buf);
#endif
        }
        va_end(args);
    }
}

// Always-emit log channel. Bypasses dump_debug_info. The level parameter decides
// whether the message is also printed to stdout on Android:
//   - GGML_LOG_LEVEL_NONE  (ALWAYS)    -> adb logcat only
//   - GGML_LOG_LEVEL_ERROR             -> adb logcat + terminal
//   - GGML_LOG_LEVEL_CONT  (VERBOSE)   -> adb logcat + terminal
void ggmlhexagon_log_always_internal(int level, const char * file, const char * func, int line, const char * format, ...) {
    static std::mutex s_log_mutex;
    static char s_log_buf[GGMLHEXAGON_LOGBUF_LEN];

    GGML_UNUSED(file);
    GGML_UNUSED(level);

    {
        std::lock_guard<std::mutex> lock(s_log_mutex);
        va_list args;
        va_start(args, format);
        int len_prefix = snprintf(s_log_buf, GGMLHEXAGON_LOGBUF_LEN, "[%s, %d]: ", func, line);
        if (len_prefix < 0 || (size_t)len_prefix >= GGMLHEXAGON_LOGBUF_LEN) {
            va_end(args);
            return;
        }
        int len = vsnprintf(s_log_buf + len_prefix, GGMLHEXAGON_LOGBUF_LEN - len_prefix, format, args);
        if (len >= 0 && len < (GGMLHEXAGON_LOGBUF_LEN - len_prefix)) {
#if (defined __ANDROID__) || (defined ANDROID)
            __android_log_print(ANDROID_LOG_INFO, "ggml-hexagon", "%s\n", s_log_buf);
            if (GGML_LOG_LEVEL_ERROR == level || GGML_LOG_LEVEL_CONT == level) {
                printf("%s\n", s_log_buf);
            }
#else
            //for Snapdragon based WoA(Windows on ARM) device or Linux
            printf("%s\n", s_log_buf);
#endif
        }
        va_end(args);
    }
}

// Invoke one no-op warmup call and record FastRPC transport overhead timing.
// The 0xFFFB warmup mode does no NPU work, so measured time is an upper bound
// of pure FastRPC transport overhead. Used at init only, no per-graph overhead.
static int hexagon_warmup_invoke_timed(ggml_hexagon_session * ctx) {
    int64_t t0 = ggml_time_us();
    // Use the existing no-op warmup mode (0xFFFB) instead of the legacy
    // batch_size==0 probe mode so no marker bytes are written to the pool.
    int err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0xFFFB);
    int64_t dt = ggml_time_us() - t0;
    ctx->rpc_overhead_sum_us += dt;
    ctx->rpc_overhead_count++;
    if (ctx->rpc_overhead_min_us == 0 || dt < ctx->rpc_overhead_min_us) ctx->rpc_overhead_min_us = dt;
    if (dt > ctx->rpc_overhead_max_us)                                  ctx->rpc_overhead_max_us = dt;
    return err;
}

// Logging convention in this function:
//   VERBOSE -> terminal + adb logcat (key summary for immediate visibility)
//   ALWAYS  -> adb logcat only (detailed diagnostics for post-analysis)
static void ggmlhexagon_print_running_timestamp(ggml_hexagon_session * ctx) {
    char timestamp[GGMLHEXAGON_TMPBUF_LEN];
    memset(timestamp, 0, GGMLHEXAGON_TMPBUF_LEN);

    GGMLHEXAGON_LOG_VERBOSE("ggml_hexagon_version:             %s", g_hexagon_appcfg.version);
    ggmlhexagon_get_timestring(timestamp);
    GGMLHEXAGON_LOG_VERBOSE("rpc_mmap_mode:                    %d", g_hexagon_appcfg.rpc_mmap_mode);
    GGMLHEXAGON_LOG_VERBOSE("dsp_cache_mode:                   %d", g_hexagon_appcfg.dsp_cache_mode);
    GGMLHEXAGON_LOG_VERBOSE("dsp_power_mode:                   %s", ggmlhexagon_power_mode_to_str(g_hexagon_appcfg.power_mode));
    GGMLHEXAGON_LOG_ALWAYS("dsp_cache_trace_bit0:              %d", g_hexagon_appcfg.dsp_cache_trace_bit0);
    GGMLHEXAGON_LOG_ALWAYS("dsp_cache_trace_bit1:              %d", g_hexagon_appcfg.dsp_cache_trace_bit1);
    GGMLHEXAGON_LOG_VERBOSE("dump diag info(NPU):              %d", g_hexagon_appcfg.dump_diag_info);
    GGMLHEXAGON_LOG_VERBOSE("dump diag info(AP):               %d", g_hexagon_appcfg.dump_debug_info);
    GGMLHEXAGON_LOG_VERBOSE("enable graph_optimize:            %d", g_hexagon_appcfg.enable_graph_optimize);
    GGMLHEXAGON_LOG_VERBOSE("enable graph_cache:               %d", g_hexagon_appcfg.enable_graph_cache);
    GGMLHEXAGON_LOG_VERBOSE("initial thread_counts on NPU:     %d (runtime -t takes effect at first graph compute)", g_hexagon_appcfg.thread_counts);
    // 0 = all off, 1 = all on (backward compat), >= 2 = bitmask selective
    if (g_hexagon_appcfg.enable_opfusion <= 0) {
        GGMLHEXAGON_LOG_VERBOSE("enable op_fusion:                 %d (all fusions disabled)", g_hexagon_appcfg.enable_opfusion);
    } else if (g_hexagon_appcfg.enable_opfusion == 1) {
        GGMLHEXAGON_LOG_VERBOSE("enable op_fusion:                 %d (all fusions enabled, default)", g_hexagon_appcfg.enable_opfusion);
    } else {
        GGMLHEXAGON_LOG_VERBOSE("enable op_fusion:                 %d (bitmask: 0x1=RMS_NORM_MUL 0x2=QKV_FFN_NX 0x4=MUL_MAT_ADD)", g_hexagon_appcfg.enable_opfusion);
    }
    GGMLHEXAGON_LOG_VERBOSE("enabled_ops:                      %s", g_hexagon_appcfg.enabled_ops.c_str());
    GGMLHEXAGON_LOG_VERBOSE("disabled_ops:                     %s", g_hexagon_appcfg.disabled_ops.c_str());
    GGMLHEXAGON_LOG_VERBOSE("mm_select:                        %d", g_hexagon_appcfg.mm_select);
    GGMLHEXAGON_LOG_VERBOSE("running timestamp:%s", timestamp);
}

static inline bool is_all_token(std::string_view s) {
    if (s.size() != 3)
        return false;

    return s == "all" || s == "ALL";
}

// True when the comma-separated op list contains op_name as a whole word
// (case-insensitive). The "all" keyword matches every op.
static bool op_list_contains(const std::string & list, const char * op_name) {
    size_t pos = 0;
    while (pos < list.size()) {
        size_t end = list.find(',', pos);
        if (end == std::string::npos) end = list.size();
        std::string token = list.substr(pos, end - pos);
        // trim whitespace
        size_t start = token.find_first_not_of(" \t");
        size_t last = token.find_last_not_of(" \t");
        if (start != std::string::npos && last != std::string::npos) {
            token = token.substr(start, last - start + 1);
        }
        if (is_all_token(token)) {
            return true;
        }
        // case-insensitive compare
        if (token.size() == strlen(op_name)) {
            bool match = true;
            for (size_t i = 0; i < token.size(); ++i) {
                if (tolower((unsigned char)token[i]) != tolower((unsigned char)op_name[i])) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        pos = end + 1;
    }
    return false;
}

// Check if an op may be offloaded to the NPU.
//   - disabled_ops is a BLACKLIST: any op named there is never offloaded
//     ("none" disables nothing; no ggml op is named NONE so it never matches).
//   - enabled_ops is a WHITELIST (legacy): empty or "all" allows everything.
// The blacklist wins: a disabled op is rejected regardless of enabled_ops.
static bool ggmlhexagon_op_is_enabled(enum ggml_op op) {
    const char * op_name = ggml_op_name(op);

    if (!g_hexagon_appcfg.disabled_ops.empty() &&
        !is_all_token(g_hexagon_appcfg.disabled_ops) &&
        op_list_contains(g_hexagon_appcfg.disabled_ops, op_name)) {
        return false;
    }

    if (g_hexagon_appcfg.enabled_ops.empty() ||
        is_all_token(g_hexagon_appcfg.enabled_ops)) {
        return true;
    }

    return op_list_contains(g_hexagon_appcfg.enabled_ops, op_name);
}

static void ggmlhexagon_set_runtime_path(const std::string & path) {
#if defined(__ANDROID__)
    // Android: LD_LIBRARY_PATH uses ':' as separator
    std::string lib_runtime_path = path + ":/vendor/dsp/cdsp:/vendor/lib64:/vendor/dsp/dsp:/vendor/dsp/images";
    if (0 == setenv("LD_LIBRARY_PATH", lib_runtime_path.c_str(), 1)) {
        GGMLHEXAGON_LOG_DEBUG("setenv LD_LIBRARY_PATH %s successfully", lib_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv LD_LIBRARY_PATH %s failure", lib_runtime_path.c_str());
    }

    // ADSP_LIBRARY_PATH uses ';' as separator on all platforms
    std::string adsp_runtime_path = path + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/dsp;/vendor/dsp/images;/dsp";
    if (0 == setenv("ADSP_LIBRARY_PATH", adsp_runtime_path.c_str(), 1)) {
        GGMLHEXAGON_LOG_DEBUG("setenv ADSP_LIBRARY_PATH %s successfully", adsp_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv ADSP_LIBRARY_PATH %s failure", adsp_runtime_path.c_str());
    }
#elif defined(__linux__)
    // Linux: LD_LIBRARY_PATH uses ':' as separator
    std::string lib_runtime_path = path + ":/usr/local/lib:/usr/lib";
    if (0 == setenv("LD_LIBRARY_PATH", lib_runtime_path.c_str(), 1)) {
        GGMLHEXAGON_LOG_DEBUG("setenv LD_LIBRARY_PATH %s successfully", lib_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv LD_LIBRARY_PATH %s failure", lib_runtime_path.c_str());
    }

    std::string adsp_runtime_path = path + ";/usr/local/lib;/usr/lib";
    if (0 == setenv("ADSP_LIBRARY_PATH", adsp_runtime_path.c_str(), 1)) {
        GGMLHEXAGON_LOG_DEBUG("setenv ADSP_LIBRARY_PATH %s successfully", adsp_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv ADSP_LIBRARY_PATH %s failure", adsp_runtime_path.c_str());
    }
#elif defined(_WIN32)
    // WoA: PATH uses ';' as separator
    std::string lib_runtime_path = path + ";C:\\Windows\\System32;C:\\Windows\\SysWOW64";
    if (0 == _putenv_s("PATH", lib_runtime_path.c_str())) {
        GGMLHEXAGON_LOG_DEBUG("setenv PATH %s successfully", lib_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv PATH %s failure", lib_runtime_path.c_str());
    }

    std::string adsp_runtime_path = path + ";C:\\Windows\\System32";
    if (0 == _putenv_s("ADSP_LIBRARY_PATH", adsp_runtime_path.c_str())) {
        GGMLHEXAGON_LOG_DEBUG("setenv ADSP_LIBRARY_PATH %s successfully", adsp_runtime_path.c_str());
    } else {
        GGMLHEXAGON_LOG_ERROR("setenv ADSP_LIBRARY_PATH %s failure", adsp_runtime_path.c_str());
    }
#endif
}

// =================================================================================================
//  section-4: configuration class and helper functions
// =================================================================================================
//a simple class to load running configurations in ggml-hexagon.cfg
class hexagon_appcfg {
public:
    hexagon_appcfg() {}

    void dump(std::function<void(const std::string &, const std::string &, const std::string &)> worker) {
        if (!_load_success) {
            GGMLHEXAGON_LOG_WARN("hexagon cfg file %s not loaded", _cfg_filename.c_str());
            return;
        }
        auto iter = _hexagon_appcfg.begin();
        while (iter != _hexagon_appcfg.end()) {
            auto kv_iter = iter->second.begin();
            while (kv_iter != iter->second.end()) {
                worker(iter->first, kv_iter->first, kv_iter->second);
                ++kv_iter;
            }
            ++iter;
        }
    }

    bool load(const std::string & file_name) {
        if (file_name == "") {
            return false;
        }
        _cfg_filename = file_name;
        std::ifstream in;
        std::string line;
        in.open(file_name.c_str());
        if (!in.is_open()) {
            GGMLHEXAGON_LOG_WARN("can't open file %s", file_name.c_str());
            return false;
        }
        std::string cur_section;
        while (getline(in, line)) {
            std::string section, key, value;
            if (!parse_line(line, section, key, value, cur_section)) {
                continue;
            }
            set_section_keyvalue(section, key, value);
        }
        _load_success = true;
        return true;
    }

    void get_stringvalue(const std::string & section, const std::string & key, std::string & value, std::string default_value) {
        value = default_value;
        if (_hexagon_appcfg.find(section) == _hexagon_appcfg.end()) {
            return;
        }
        if (_hexagon_appcfg[section].find(key) == _hexagon_appcfg[section].end()) {
            return;
        }
        value = _hexagon_appcfg[section][key];
    }

    void get_intvalue(const std::string & section, const std::string & key, int & value, int default_value) {
        value = default_value;
        if (_hexagon_appcfg.find(section) == _hexagon_appcfg.end()) {
            return;
        }
        if (_hexagon_appcfg[section].find(key) == _hexagon_appcfg[section].end()) {
            return;
        }
        value = atol(_hexagon_appcfg[section][key].c_str());
    }

    void get_floatvalue(const std::string & section, const std::string & key, float & value, float default_value) {
        value = default_value;
        if (_hexagon_appcfg.find(section) == _hexagon_appcfg.end()) {
            return;
        }
        if (_hexagon_appcfg[section].find(key) == _hexagon_appcfg[section].end()) {
            return;
        }
        value = (float)atof(_hexagon_appcfg[section][key].c_str());
    }

private:
    void ltrim(std::string & str) {
        if (str.empty()) return;
        size_t len  = 0;
        const char * temp = str.c_str();
        while (*temp && isblank(*temp)) {
            ++len;
            ++temp;
        }
        if (len > 0) str.erase(0, len);
    }

    void rtrim(std::string & str) {
        if (str.empty()) return;
        size_t len = str.length();
        size_t pos = len;
        while (pos > 0) {
            if (!isblank(str[pos - 1])) {
                break;
            }
            --pos;
        }
        if (pos != len) str.erase(pos);
    }

    void trim(std::string & str) {
        ltrim(str);
        rtrim(str);
    }

    void set_section_keyvalue(std::string & section, std::string & key, std::string & value) {
        if (_hexagon_appcfg.find(section) == _hexagon_appcfg.end()) {
            std::unordered_map<std::string, std::string> kv_map;
            _hexagon_appcfg[section] = kv_map;
        }
        if (key != "" && value != "") _hexagon_appcfg[section][key] = value;
    }

    bool parse_line(std::string & line, std::string & section, std::string & key, std::string & value, std::string & cur_section) {
        std::string nodes[2] = {"#", ";"};
        for (int i = 0; i < 2; ++i) {
            std::string::size_type pos = line.find(nodes[i]);
            if (pos != std::string::npos) line.erase(pos);
        }
        trim(line);
        if (line == "") return false;
        if (line[0] == '[' && line[line.size() - 1] == ']') {
            section = line.substr(1, line.size() - 2);
            trim(section);
            cur_section = section;
            return false;
        }
        if (cur_section == "") return false;
        bool is_key = true;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '=') {
                is_key = false;
                continue;
            }
            if (is_key) {
                key += line[i];
            } else {
                value += line[i];
            }
        }
        section = cur_section;
        trim(key);
        trim(value);

        //"1.00" -> 1.00
        if (!value.empty() && value.front() == '"' && value.back() == '"') {
            value.erase(0, 1); // erase the first character "
            value.erase(value.size() - 1); // erase the last character "
        }

        return true;
    }

private:
    hexagon_appcfg(const hexagon_appcfg & ) = delete;
    hexagon_appcfg(const hexagon_appcfg && ) = delete;
    hexagon_appcfg & operator= (const hexagon_appcfg & ) = delete;

private:
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> _hexagon_appcfg;
    bool _load_success = false;
    std::string _cfg_filename;
};

static void ggmlhexagon_load_cfg() {
    //this function can be called in various scenarios
    static bool initialized = false;
    if (initialized) {
        GGMLHEXAGON_LOG_DEBUG("hexagon appcfg file already loaded\n");
        return;
    }
    char time_string[GGMLHEXAGON_TMPBUF_LEN];
    memset(time_string, 0, GGMLHEXAGON_TMPBUF_LEN);
    ggmlhexagon_get_timestring(time_string);
    GGMLHEXAGON_LOG_DEBUG("program running start time:%s", time_string);
#if defined(__ANDROID__)
    std::filesystem::path cfg_dir("/data/local/tmp");
#else
    std::filesystem::path cfg_dir = std::filesystem::current_path();
#endif
    std::string cfg_filename = (cfg_dir / std::string(g_hexagon_appcfg.cfgfilename)).string();
    GGMLHEXAGON_LOG_ALWAYS("cfg_filename:%s", cfg_filename.c_str());
    ggmlhexagon_set_runtime_path(cfg_dir.string());

    hexagon_appcfg hexagoncfg_instance;
    bool cfg_loaded = hexagoncfg_instance.load(cfg_filename);
    if (!cfg_loaded) {
        GGMLHEXAGON_LOG_ALWAYS("cfg file %s not found or unreadable, using built-in defaults", cfg_filename.c_str());
    }
    hexagoncfg_instance.dump([](const std::string & section, const std::string & key, const std::string value) {
        std::ostringstream  tmposs;
        tmposs << "section[" << std::setw(10) << std::left << section << "],[" << std::setw(25) << std::left << key << "] = [" << value << "]";
        GGMLHEXAGON_LOG_INFO("%s", tmposs.str().c_str());
    });
    std::string version; //version of ggml-hexagon
    hexagoncfg_instance.get_stringvalue("general", "version", version, GGML_HEXAGON_VERSION);
    hexagoncfg_instance.get_intvalue("general", "dump_debug_info", g_hexagon_appcfg.dump_debug_info, 0);

    hexagoncfg_instance.get_intvalue("cdsp", "thread_counts", g_hexagon_appcfg.thread_counts, 6);
    hexagoncfg_instance.get_intvalue("cdsp", "dump_diag_info", g_hexagon_appcfg.dump_diag_info, 0);
    hexagoncfg_instance.get_intvalue("cdsp", "ndev", g_hexagon_appcfg.ndev, 1);
    hexagoncfg_instance.get_intvalue("cdsp", "rpc_mmap_mode", g_hexagon_appcfg.rpc_mmap_mode, 0);
    hexagoncfg_instance.get_intvalue("cdsp", "enable_opfusion", g_hexagon_appcfg.enable_opfusion, 1);
    hexagoncfg_instance.get_intvalue("cdsp", "fa_select", g_hexagon_appcfg.fa_select, 2);
    hexagoncfg_instance.get_intvalue("cdsp", "mm_select", g_hexagon_appcfg.mm_select, 3);
    hexagoncfg_instance.get_intvalue("cdsp", "mm_fwht", g_hexagon_appcfg.mm_fwht, 1);
    hexagoncfg_instance.get_intvalue("cdsp", "li_select", g_hexagon_appcfg.li_select, 2);
    hexagoncfg_instance.get_intvalue("cdsp", "gdn_select", g_hexagon_appcfg.gdn_select, 1);
    hexagoncfg_instance.get_intvalue("cdsp", "ssm_select", g_hexagon_appcfg.ssm_select, 2);
    hexagoncfg_instance.get_intvalue("cdsp", "dsp_cache_mode", g_hexagon_appcfg.dsp_cache_mode, 5);
    hexagoncfg_instance.get_intvalue("cdsp", "dsp_cache_trace_bit0", g_hexagon_appcfg.dsp_cache_trace_bit0, 0);
    hexagoncfg_instance.get_intvalue("cdsp", "dsp_cache_trace_bit1", g_hexagon_appcfg.dsp_cache_trace_bit1, 0);
    hexagoncfg_instance.get_intvalue("cdsp", "enable_graph_optimize", g_hexagon_appcfg.enable_graph_optimize, 1);
    hexagoncfg_instance.get_intvalue("cdsp", "enable_graph_cache", g_hexagon_appcfg.enable_graph_cache, 1);
    // F16 activation lowering: off by default as a correctness workaround -
    // enabling it garbles output after the 2026-12 upstream kernel updates.
    // When the regression is fixed, restore the old default (1): measured
    // +31% pp1024 and +0.7% tg128 on gemma4-e2b (TG is immune: 1 row in decode).
    hexagoncfg_instance.get_intvalue("cdsp", "oplower", opt_oplower, 0);
    hexagoncfg_instance.get_floatvalue("cdsp", "mirror_threshold", g_hexagon_appcfg.mirror_threshold, 0.9f);
    hexagoncfg_instance.get_stringvalue("cdsp", "enabled_ops", g_hexagon_appcfg.enabled_ops, "");
    hexagoncfg_instance.get_stringvalue("cdsp", "disabled_ops", g_hexagon_appcfg.disabled_ops, "none");
    std::string power_mode_str; // HTP DCVS/HMX power profile name, see g_htp_power_mode_names
    hexagoncfg_instance.get_stringvalue("cdsp", "power_mode", power_mode_str, "burst");
    if (!power_mode_str.empty()) {
        int m = ggmlhexagon_power_mode_from_str(power_mode_str.c_str());
        if (m < 0) {
            GGMLHEXAGON_LOG_WARN("unknown power_mode '%s', falling back to 'burst'", power_mode_str.c_str());
        } else {
            g_hexagon_appcfg.power_mode = m;
        }
    }

    std::string vtcm_size_str; // VTCM budget override, see hexagon_appcfg_t::vtcm_size
    hexagoncfg_instance.get_stringvalue("cdsp", "vtcm_size", vtcm_size_str, "");
    g_hexagon_appcfg.vtcm_size = ggmlhexagon_parse_size(vtcm_size_str.c_str());
    {
        const char * str_vtcm_size = getenv("GGML_HEXAGON_VTCM_SIZE");
        if (str_vtcm_size && str_vtcm_size[0]) {
            g_hexagon_appcfg.vtcm_size = ggmlhexagon_parse_size(str_vtcm_size);
        }
    }

    snprintf(g_hexagon_appcfg.version, GGMLHEXAGON_TMPBUF_LEN, "%s", version.c_str());

    // Keep the htp-common.h opt_* globals (read by the shared kparams solvers in
    // htp-kparams.cpp) in sync with the fastrpc app config. fa_select/mm_select
    // have cfg keys; the rest keep the defaults set at the top of this file
    // unless a cfg key is added later.
    opt_fa_select = g_hexagon_appcfg.fa_select;
    opt_mm_select = g_hexagon_appcfg.mm_select;

    {
        const char * str_mm_fwht = getenv("GGML_HEXAGON_MM_FWHT");
        if (str_mm_fwht && str_mm_fwht[0]) {
            g_hexagon_appcfg.mm_fwht = atoi(str_mm_fwht);
        }
        if (g_hexagon_appcfg.mm_fwht < 0 || g_hexagon_appcfg.mm_fwht > 2) {
            GGMLHEXAGON_LOG_WARN("invalid mm_fwht %d, reset to 1", g_hexagon_appcfg.mm_fwht);
            g_hexagon_appcfg.mm_fwht = 1;
        }
    }
    opt_mm_fwht = g_hexagon_appcfg.mm_fwht;

    {
        const char * str_gdn_select = getenv("GGML_HEXAGON_GDN_SELECT");
        if (str_gdn_select && str_gdn_select[0]) {
            g_hexagon_appcfg.gdn_select = atoi(str_gdn_select);
        }
        if (g_hexagon_appcfg.gdn_select < 0 || g_hexagon_appcfg.gdn_select > 2) {
            GGMLHEXAGON_LOG_WARN("invalid gdn_select %d, reset to 1", g_hexagon_appcfg.gdn_select);
            g_hexagon_appcfg.gdn_select = 1;
        }
    }
    opt_gdn_select = g_hexagon_appcfg.gdn_select;

    {
        const char * str_li_select = getenv("GGML_HEXAGON_LI_SELECT");
        if (str_li_select && str_li_select[0]) {
            g_hexagon_appcfg.li_select = atoi(str_li_select);
        }
        if (g_hexagon_appcfg.li_select < 0 || g_hexagon_appcfg.li_select > 2) {
            GGMLHEXAGON_LOG_WARN("invalid li_select %d, reset to 2", g_hexagon_appcfg.li_select);
            g_hexagon_appcfg.li_select = 2;
        }
    }
    opt_li_select = g_hexagon_appcfg.li_select;

    {
        const char * str_ssm_select = getenv("GGML_HEXAGON_SSM_SELECT");
        if (str_ssm_select && str_ssm_select[0]) {
            g_hexagon_appcfg.ssm_select = atoi(str_ssm_select);
        }
        if (g_hexagon_appcfg.ssm_select < 0 || g_hexagon_appcfg.ssm_select > 2) {
            GGMLHEXAGON_LOG_WARN("invalid ssm_select %d, reset to 2", g_hexagon_appcfg.ssm_select);
            g_hexagon_appcfg.ssm_select = 2;
        }
    }
    opt_ssm_select = g_hexagon_appcfg.ssm_select;

    {
        const char * str_rt_repack = getenv("GGML_HEXAGON_RT_REPACK");
        if (str_rt_repack && str_rt_repack[0]) {
            opt_rt_repack = atoi(str_rt_repack);
        }
        if (opt_rt_repack < 0 || opt_rt_repack > 2) {
            GGMLHEXAGON_LOG_WARN("invalid rt_repack %d, reset to 1", opt_rt_repack);
            opt_rt_repack = 1;
        }
    }

    if (cfg_loaded) {
        GGMLHEXAGON_LOG_ALWAYS("load backend's runtime settings from %s", cfg_filename.c_str());
    } else {
        GGMLHEXAGON_LOG_ALWAYS("no backend runtime cfg file, using built-in defaults");
    }
    GGMLHEXAGON_LOG_ALWAYS("ggml_hexagon_version=%s", g_hexagon_appcfg.version);

    // Parse device configuration from GGML_HEXAGON_DEVICES env var.
    // Supports two formats:
    //   "3"              - 3 virtual sessions on physical device 0
    //   "HTP0:0,HTP1:0"  - explicit physical:virtual mapping
    // Falls back to legacy GGML_HEXAGON_NDEV for simple numeric values.
    const char * str_devices = getenv("GGML_HEXAGON_DEVICES");
    const char * str_ndev    = getenv("GGML_HEXAGON_NDEV");
    if (!str_devices && str_ndev && str_ndev[0] != '\0') {
        GGMLHEXAGON_LOG_WARN("DEPRECATED: GGML_HEXAGON_NDEV is deprecated, use GGML_HEXAGON_DEVICES instead\n");
        str_devices = str_ndev;
    }

    if (str_devices && str_devices[0] != '\0') {
        bool is_single_number = true;
        for (int i = 0; str_devices[i] != '\0'; i++) {
            if (!std::isdigit((unsigned char)str_devices[i])) {
                is_single_number = false;
                break;
            }
        }
        if (is_single_number) {
            int n = atoi(str_devices);
            if (n < 1) n = 1;
            if (n > GGML_HEXAGON_MAX_DEVICES) n = GGML_HEXAGON_MAX_DEVICES;
            g_hexagon_appcfg.ndev = n;
            for (int i = 0; i < n; i++) {
                opt_device_configs[i].physical_idx = 0;
                opt_device_configs[i].virtual_idx  = i;
                opt_device_configs[i].name         = "HTP" + std::to_string(i);
            }
        } else {
            std::string s_devices(str_devices);
            std::stringstream ss(s_devices);
            std::string item;
            int ndev = 0;
            while (std::getline(ss, item, ',')) {
                size_t start = item.find_first_not_of(" \t\r\n");
                size_t end   = item.find_last_not_of(" \t\r\n");
                if (start == std::string::npos) {
                    continue;
                }
                item = item.substr(start, end - start + 1);

                if (item.rfind("HTP", 0) == 0) {
                    std::string rest = item.substr(3);
                    size_t colon_pos = rest.find(':');
                    int phys = 0;
                    int virt = 0;
                    try {
                        if (colon_pos == std::string::npos) {
                            phys = std::stoi(rest);
                            virt = 0;
                        } else {
                            phys = std::stoi(rest.substr(0, colon_pos));
                            virt = std::stoi(rest.substr(colon_pos + 1));
                        }
                    } catch (...) {
                        GGMLHEXAGON_LOG_WARN("ggml-hex: failed to parse device index in '%s'\n", item.c_str());
                        continue;
                    }

                    if (ndev < GGML_HEXAGON_MAX_DEVICES) {
                        opt_device_configs[ndev].physical_idx = phys;
                        opt_device_configs[ndev].virtual_idx  = virt;
                        opt_device_configs[ndev].name         = colon_pos == std::string::npos
                            ? "HTP" + std::to_string(phys)
                            : "HTP" + std::to_string(phys) + ":" + std::to_string(virt);
                        ndev++;
                    } else {
                        GGMLHEXAGON_LOG_WARN("ggml-hex: max devices limit reached (%d), ignoring device %s\n",
                                             GGML_HEXAGON_MAX_DEVICES, item.c_str());
                    }
                } else {
                    GGMLHEXAGON_LOG_WARN("ggml-hex: invalid device name format '%s', must start with HTP\n",
                                         item.c_str());
                }
            }
            g_hexagon_appcfg.ndev = (ndev > 0) ? ndev : 1;
        }
    } else {
        g_hexagon_appcfg.ndev = 1;
        opt_device_configs[0].physical_idx = 0;
        opt_device_configs[0].virtual_idx  = 0;
        opt_device_configs[0].name         = "HTP0";
    }

    if (g_hexagon_appcfg.ndev < 1 || g_hexagon_appcfg.ndev > GGML_HEXAGON_MAX_DEVICES) {
        GGMLHEXAGON_LOG_WARN("invalid ndev=%d, must be 1..%d, using default 1",
                             g_hexagon_appcfg.ndev, GGML_HEXAGON_MAX_DEVICES);
        g_hexagon_appcfg.ndev = 1;
    }
    GGMLHEXAGON_LOG_ALWAYS("ndev=%d (devices: %s)", g_hexagon_appcfg.ndev,
                           [&]() -> std::string {
                               std::string s;
                               for (int i = 0; i < g_hexagon_appcfg.ndev; i++) {
                                   if (i > 0) s += ", ";
                                   s += opt_device_configs[i].name;
                               }
                               return s;
                           }().c_str());

    // GGML_HEXAGON_POWER_MODE overrides [cdsp] power_mode (names in g_htp_power_mode_names).
    const char * str_power_mode = getenv("GGML_HEXAGON_POWER_MODE");
    if (str_power_mode && str_power_mode[0] != '\0') {
        int m = ggmlhexagon_power_mode_from_str(str_power_mode);
        if (m < 0) {
            GGMLHEXAGON_LOG_WARN("unknown GGML_HEXAGON_POWER_MODE '%s', falling back to 'burst'", str_power_mode);
        } else {
            g_hexagon_appcfg.power_mode = m;
        }
    }
    initialized = true;
}

static void ggmlhexagon_check_valid_appcfg() {
    if (g_hexagon_appcfg.thread_counts < 1 || g_hexagon_appcfg.thread_counts > 6) {
        GGMLHEXAGON_LOG_WARN("invalid thread_counts %d, reset to 6", g_hexagon_appcfg.thread_counts);
        g_hexagon_appcfg.thread_counts = 6;
    }

    if (g_hexagon_appcfg.dump_diag_info < 0 || g_hexagon_appcfg.dump_diag_info > 1) {
        GGMLHEXAGON_LOG_WARN("invalid dump_diag_info %d, reset to 0", g_hexagon_appcfg.dump_diag_info);
        g_hexagon_appcfg.dump_diag_info = 0;
    }

    if (g_hexagon_appcfg.dsp_cache_mode < 0 || g_hexagon_appcfg.dsp_cache_mode > 63) {
        GGMLHEXAGON_LOG_WARN("invalid dsp_cache_mode %d, reset to 5", g_hexagon_appcfg.dsp_cache_mode);
        g_hexagon_appcfg.dsp_cache_mode = 5;
    }

    if (g_hexagon_appcfg.power_mode < 0 || g_hexagon_appcfg.power_mode >= HTP_POWER_MODE_COUNT) {
        GGMLHEXAGON_LOG_WARN("invalid power_mode %d, reset to burst", g_hexagon_appcfg.power_mode);
        g_hexagon_appcfg.power_mode = HTP_POWER_MODE_BURST;
    }

    if (g_hexagon_appcfg.rpc_mmap_mode < 0 || g_hexagon_appcfg.rpc_mmap_mode > 1) {
        GGMLHEXAGON_LOG_WARN("invalid rpc_mmap_mode %d, reset to 0", g_hexagon_appcfg.rpc_mmap_mode);
        g_hexagon_appcfg.rpc_mmap_mode = 0;
    }

    if (g_hexagon_appcfg.fa_select < 0 || g_hexagon_appcfg.fa_select > 2) {
        GGMLHEXAGON_LOG_WARN("invalid fa_select %d, reset to 2", g_hexagon_appcfg.fa_select);
        g_hexagon_appcfg.fa_select = 2;
    }
    if (g_hexagon_appcfg.mm_select < 0 || g_hexagon_appcfg.mm_select > 3) {
        GGMLHEXAGON_LOG_WARN("invalid mm_select %d, reset to 3", g_hexagon_appcfg.mm_select);
        g_hexagon_appcfg.mm_select = 3;
    }

    if (g_hexagon_appcfg.mirror_threshold < 0.0f || g_hexagon_appcfg.mirror_threshold > 1.0f) {
        GGMLHEXAGON_LOG_WARN("invalid mirror_threshold %.3f, reset to 0.9", (double)g_hexagon_appcfg.mirror_threshold);
        g_hexagon_appcfg.mirror_threshold = 0.9f;
    }
}

// =================================================================================================
//  section-5: general helper functions
// =================================================================================================
static bool ggmlhexagon_is_metadata_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static const char * ggmlhexagon_get_socmodel_desc(uint32_t soc_model) {
    switch (soc_model) {
        case SM8550:
            return "SM8550";
        case SM8650:
            return "SM8650";
        case SM8750:
            return "SM8750";
        case SM8850:
            return "SM8850";
        default:
            return "unknown";
    }
}

//0x73 -> 73, 0x75 -> 75, 0x79 -> 79, 0x81 -> 81, 0x85 -> 85
static size_t ggmlhexagon_htparch_hex_to_decimal(size_t htp_arch) {
    //naive algorithm
    int a = htp_arch / 16;
    int b = htp_arch % 16;
    return a * 10 + b;
}

//Currently only support V73,V75,V79,V81,V85, align with QCOM reference
static const char * ggmlhexagon_get_htparch_desc(size_t htp_arch) {
    switch (htp_arch) {
        case V73:
            return "QCOM_HTP_V73";
        case V75:
            return "QCOM_HTP_V75";
        case V79:
            return "QCOM_HTP_V79";
        case V81:
            return "QCOM_HTP_V81";
        case V85:
            return "QCOM_HTP_V85";
        default:
            return "unknown";
    }
}

static struct qcom_socinfo * ggmlhexagon_get_socinfo_from_socmodel(uint32_t soc_model) {
    size_t items = sizeof(g_hexagon_soc_info_table) / sizeof(g_hexagon_soc_info_table[0]);
    for (size_t idx = 0; idx < items; idx++) {
        if (soc_model == g_hexagon_soc_info_table[idx].soc_model) {
            return &g_hexagon_soc_info_table[idx];
        }
    }
    return nullptr;
}

static struct qcom_socinfo * ggmlhexagon_get_socinfo_from_htparch(size_t htp_arch) {
    size_t items = sizeof(g_hexagon_soc_info_table) / sizeof(g_hexagon_soc_info_table[0]);
    for (size_t idx = 0; idx < items; idx++) {
        if (htp_arch == g_hexagon_soc_info_table[idx].htp_arch) {
            return &g_hexagon_soc_info_table[idx];
        }
    }
    return nullptr;
}

static size_t ggmlhexagon_get_system_total_memory_in_bytes() {
#if defined(__ANDROID__) || defined(__linux__)
    struct sysinfo info = {};
    if (0 == sysinfo(&info)) {
        return (info.totalram + info.totalswap) * info.mem_unit;
    }
    long pages     = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages < 0 || page_size < 0) return 0;
    return (size_t)pages * (size_t)page_size;
#elif defined(_WIN32)
    //TODO
    return 0;
#else
    return 0;
#endif
}

static size_t ggmlhexagon_get_system_free_memory_in_bytes() {
#if defined(__ANDROID__) || defined(__linux__)
    struct sysinfo info = {};
    if (0 == sysinfo(&info)) {
        return (info.freeram + info.freeswap) * info.mem_unit;
    }
    long avail_pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size   = sysconf(_SC_PAGE_SIZE);
    if (avail_pages < 0 || page_size < 0) return 0;
    return (size_t)avail_pages * (size_t)page_size;
#elif defined(_WIN32)
    //TODO
    return 0;
#else
    return 0;
#endif
}

static bool ggmlhexagon_same_types(const ggml_hexagon_session * ctx, const ggml_tensor * op_tensor) {
    GGML_UNUSED(ctx);
    ggml_tensor * src0 = op_tensor->src[0];
    ggml_tensor * src1 = op_tensor->src[1];
    if (!src0) return false;
    if (nullptr != src1) {
        if (src0->type != op_tensor->type || src1->type != op_tensor->type) {
            return false;
        }
    } else {
        if (src0->type != op_tensor->type) {
            return false;
        }
    }

    if (src0->type != GGML_TYPE_F32)
        return false;

    return true;
}

static inline bool ggml_hexagon_is_repack_type(enum ggml_type type) {
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
           type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL ||
           type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4 ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_Q4_K ||
           type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K ||
           type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_F8_E4M3;
}

// Some weight types are stored in a different format than their logical ggml
// type; the NPU kernels only see the storage type.
static inline enum ggml_type ggml_hexagon_weight_dsp_type(enum ggml_type type) {
    // BF16 is stored as F16 bytes (htp_repack_tensor_tiled's bf16->f16 pass), so
    // the NPU sees F16. Every other type keeps its native tiled format now that
    // we share htp-repack.cpp (no lossy K->Q4_0 conversions).
    if (type == GGML_TYPE_BF16) return GGML_TYPE_F16;
    return type;
}

static inline bool ggml_hexagon_is_hmx_weight_type(enum ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || ggml_hexagon_is_repack_type(type);
}

// Returns true if this buffer was allocated from the repack buffer type.
// Repack buffers hold quantized weight data in tiled (HMX) layout and
// require set_tensor/get_tensor to repack/unrepack across the boundary.
static bool ggml_backend_buffer_is_hexagon_repack(const struct ggml_backend_buffer * b) {
    auto * ctx = (ggml_hexagon_session *)b->buft->context;
    return opt_rt_repack != 0 && b->buft == &ctx->repack_buffer_type;
}

// True when this tensor is stored in tile layout: dspqueue's full
// ggml_hexagon_tensor_can_tile predicate (op emptiness, buffer usage/host
// checks, shape) plus mempool residency (heap/CPU-fallback copies stay raw).
// Must mirror ggml_hexagon_graph_repack's selection so both variants tile the
// SAME tensor set: a half-predicate re-tiles gather tables the CLEAN variant
// leaves raw and corrupts views over them.
static bool ggml_hexagon_weight_tiles_in_pool(const ggml_hexagon_session * ctx, const struct ggml_tensor * t) {
    if (!t || !t->data || !ggml_hexagon_tensor_can_tile(t)) {
        return false;
    }
    const char * dp   = (const char *) t->data;
    const char * base = (const char *) ctx->rpc_mempool;
    return dp >= base && dp < base + (ptrdiff_t) ctx->rpc_mempool_len;
}

// Dump accumulated performance statistics collected during graph_compute_batch
// Logging convention in this function (inverted from the usual level names):
//   VERBOSE -> terminal + adb logcat (key summary for immediate visibility)
//   ALWAYS  -> adb logcat only (detailed diagnostics for post-analysis)
static void ggmlhexagon_dump_perf_stats(const ggml_hexagon_session * ctx) {
    if (nullptr == ctx) {
        return;
    }
    size_t total_mem = ggmlhexagon_get_system_total_memory_in_bytes();
    GGMLHEXAGON_LOG_VERBOSE("device info: %s, dsp arch version v%zu, system mem size %zu MiB",
                             ctx->socinfo.soc_desc, ctx->socinfo.htp_arch, total_mem / SIZE_IN_MB);
    GGMLHEXAGON_LOG_VERBOSE("device=%d name=%s arch=%s vtcm=%zuMB hvx=%d hmx=%d async_fastrpc=%d extended_map=%d",
                             ctx->device, ctx->name,
                             ggmlhexagon_get_htparch_desc(ctx->socinfo.htp_arch),
                             ctx->socinfo.vtcm_size_in_mb,
                             (int)ctx->has_hvx, (int)ctx->has_hmx,
                             (int)ctx->has_async_fastrpc, (int)ctx->has_extended_map);
    GGMLHEXAGON_LOG_VERBOSE("model: n_layer=%u (parsed from tensor name suffixes)",
                             ctx->max_layer_idx_seen + 1);
    GGMLHEXAGON_LOG_VERBOSE("rpc stats: batch_calls=%llu cum_p9=%lld us cum_graph=%lld us avg_p9=%lld us avg_graph=%lld us",
                             (unsigned long long)ctx->rpc_batch_call_count,
                             (long long)ctx->cum_p9_us, (long long)ctx->cumulative_graph_us,
                             ctx->rpc_batch_call_count ? (long long)(ctx->cum_p9_us / (int64_t)ctx->rpc_batch_call_count) : 0,
                             ctx->rpc_batch_call_count ? (long long)(ctx->cumulative_graph_us / (int64_t)ctx->rpc_batch_call_count) : 0);
    GGMLHEXAGON_LOG_VERBOSE("graph nodes: min=%u max=%u total=%u",
                             ctx->min_nodes_per_graph, ctx->max_nodes_per_graph, ctx->total_nodes_processed);
    GGMLHEXAGON_LOG_VERBOSE("graph ops (post-fusion): min=%u max=%u",
                             ctx->min_n_ops_per_call, ctx->max_n_ops_per_call);
    GGMLHEXAGON_LOG_VERBOSE("per-call range: graph=[%lld, %lld] us p9=[%lld, %lld] us",
                             (long long)ctx->min_graph_us, (long long)ctx->max_graph_us,
                             (long long)ctx->min_p9_us, (long long)ctx->max_p9_us);
    GGMLHEXAGON_LOG_VERBOSE("per-call overhead: n=%llu min=%lld max=%lld avg=%lld us",
                             (unsigned long long)ctx->rpc_batch_call_count,
                             (long long)ctx->min_rpc_overhead_us,
                             (long long)ctx->max_rpc_overhead_us,
                             ctx->rpc_batch_call_count ? (long long)(ctx->sum_rpc_overhead_us / (int64_t)ctx->rpc_batch_call_count) : 0);
    GGMLHEXAGON_LOG_VERBOSE("max graph detail: dur=%lld us n_nodes=%u n_ops=%u",
                             (long long)ctx->max_graph_us, ctx->max_graph_n_nodes, ctx->max_graph_n_ops);
    GGMLHEXAGON_LOG_VERBOSE("AP phase cumulative: p1=%lld p2=%lld p3=%lld p4=%lld p5=%lld p6=%lld p7=%lld p8=%lld p9=%lld p10=%lld unaccounted=%lld us",
                             (long long)ctx->cum_p1_us, (long long)ctx->cum_p2_us,
                             (long long)ctx->cum_p3_us, (long long)ctx->cum_p4_us,
                             (long long)ctx->cum_p5_us, (long long)ctx->cum_p6_us,
                             (long long)ctx->cum_p7_us,
                             (long long)ctx->cum_p8_us, (long long)ctx->cum_p9_us,
                             (long long)ctx->cum_p10_us,
                             (long long)ctx->cum_unaccounted_us);
    GGMLHEXAGON_LOG_VERBOSE("p2 sub cumulative: repack=%lld loop=%lld (lower=%lld collapse=%lld -> other=%lld) us",
                             (long long)ctx->cum_p2_repack_us,
                             (long long)ctx->cum_p2_loop_us,
                             (long long)ctx->cum_p2_lower_us,
                             (long long)ctx->cum_p2_collapse_us,
                             (long long)(ctx->cum_p2_loop_us - ctx->cum_p2_lower_us - ctx->cum_p2_collapse_us));
    // Fine-grained: 2-way p9 split + per-call distribution
    GGMLHEXAGON_LOG_VERBOSE("p9 2-way cumulative: rpc_setup=%lld dsp_exec=%lld us (sum=%lld)",
                             (long long)ctx->cum_p9_rpc_setup_us,
                             (long long)ctx->cum_p9_dsp_exec_us,
                             (long long)(ctx->cum_p9_rpc_setup_us + ctx->cum_p9_dsp_exec_us));
    GGMLHEXAGON_LOG_VERBOSE("rpc overhead (warmup): n=%u min=%lld max=%lld avg=%lld us (upper bound, pure FastRPC/mempool transport overhead)",
                             ctx->rpc_overhead_count,
                             (long long)ctx->rpc_overhead_min_us, (long long)ctx->rpc_overhead_max_us,
                             ctx->rpc_overhead_count ? (long long)(ctx->rpc_overhead_sum_us / (int64_t)ctx->rpc_overhead_count) : 0);
    const uint64_t total_cache_lookups = ctx->cgraph_cache_hits + ctx->cgraph_cache_misses;
    GGMLHEXAGON_LOG_VERBOSE("cgraph cache: hits=%llu misses=%llu (hit_rate=%.1f%%)",
                             (unsigned long long)ctx->cgraph_cache_hits,
                             (unsigned long long)ctx->cgraph_cache_misses,
                             total_cache_lookups ? (100.0 * ctx->cgraph_cache_hits / total_cache_lookups) : 0.0);

    // MUL_MAT optimization diagnostics (PP). Cumulative across the run.
    // - n_mul_mat_total: every MUL_MAT in supported_nodes (cache miss only)
    // - n_hmx_used:      MUL_MAT dispatched to HMX (kparams.n_hmx == 1)
    // - n_fused_qkv:     3x MUL_MAT (Q,K,V) merged into HTP_OP_MUL_MAT_NX
    // - n_fused_ffn:     2x MUL_MAT (gate,up) merged into HTP_OP_MUL_MAT_NX
    // - n_fused_mm_add:  MUL_MAT + ADD merged into HTP_OP_MUL_MAT_ADD
    {
        const double total = (double) ctx->n_mul_mat_total_cum;
        const double hmx_pct  = total > 0 ? 100.0 * ctx->n_hmx_used_cum      / total : 0.0;
        const double qkv_pct  = total > 0 ? 100.0 * (3 * ctx->n_fused_qkv_cum) / total : 0.0;
        const double ffn_pct  = total > 0 ? 100.0 * (2 * ctx->n_fused_ffn_cum) / total : 0.0;
        const double add_pct  = total > 0 ? 100.0 * ctx->n_fused_mm_add_cum   / total : 0.0;
        GGMLHEXAGON_LOG_VERBOSE("mul_mat coverage: total=%llu hmx=%llu (%.1f%%) qkv_fused=%llu (saves %.1f%%) "
                               "ffn_fused=%llu (saves %.1f%%) mm_add_fused=%llu (saves %.1f%%)",
                               (unsigned long long)ctx->n_mul_mat_total_cum,
                               (unsigned long long)ctx->n_hmx_used_cum, hmx_pct,
                               (unsigned long long)ctx->n_fused_qkv_cum, qkv_pct,
                               (unsigned long long)ctx->n_fused_ffn_cum, ffn_pct,
                               (unsigned long long)ctx->n_fused_mm_add_cum, add_pct);
    }

    // HMX eligibility diagnostic: why MUL_MATs fall back to HVX
    {
        uint64_t basic_total = ctx->n_hmx_basic_pass
                             + ctx->n_hmx_basic_fail_ne01
                             + ctx->n_hmx_basic_fail_ne00
                             + ctx->n_hmx_basic_fail_wtype
                             + ctx->n_hmx_basic_fail_batched
                             + ctx->n_hmx_basic_fail_permuted
                             + ctx->n_hmx_basic_fail_small_n;
        if (basic_total > 0) {
            GGMLHEXAGON_LOG_VERBOSE("hmx eligibility: total=%llu pass=%llu (%.1f%%)",
                                     (unsigned long long)basic_total,
                                     (unsigned long long)ctx->n_hmx_basic_pass,
                                     basic_total > 0 ? 100.0 * ctx->n_hmx_basic_pass / basic_total : 0.0);
            GGMLHEXAGON_LOG_VERBOSE("hmx basic fail: ne01_align=%llu ne00_align=%llu wtype=%llu batched=%llu permuted=%llu small_n=%llu",
                                     (unsigned long long)ctx->n_hmx_basic_fail_ne01,
                                     (unsigned long long)ctx->n_hmx_basic_fail_ne00,
                                     (unsigned long long)ctx->n_hmx_basic_fail_wtype,
                                     (unsigned long long)ctx->n_hmx_basic_fail_batched,
                                     (unsigned long long)ctx->n_hmx_basic_fail_permuted,
                                     (unsigned long long)ctx->n_hmx_basic_fail_small_n);
            GGMLHEXAGON_LOG_VERBOSE("hmx vtcm: pass=%llu fail=%llu (%.1f%% of basic-pass)",
                                     (unsigned long long)ctx->n_hmx_vtcm_pass,
                                     (unsigned long long)ctx->n_hmx_vtcm_fail,
                                     ctx->n_hmx_basic_pass > 0
                                        ? 100.0 * ctx->n_hmx_vtcm_fail / ctx->n_hmx_basic_pass
                                        : 0.0);
        }
    }
}

// =================================================================================================
//  section-6: HTP helper functions
// =================================================================================================
static const char * ggmlhexagon_get_dsp_name(int domain_id) {
    if (domain_id == 3)  return "CDSP0";
    if (domain_id == 4)  return "CDSP1";
    if (domain_id == 18) return "CDSP2";
    if (domain_id == 19) return "CDSP3";
    static char buf[32];
    snprintf(buf, sizeof(buf), "CDSP(domain=%d)", domain_id);
    return buf;
}

// Enumerate NPU (aka CDSP) domains via FASTRPC_GET_DOMAINS if supported,
// and populate domain_id and domain_name for all configured devices.
static void ggmlhexagon_discover_devices() {
    std::unordered_map<int, fastrpc_domain> cdsp_map;
    bool discovery_supported = false;

    system_req_payload domain_info = {};
    domain_info.id              = FASTRPC_GET_DOMAINS;
    domain_info.sys.domains     = nullptr;
    domain_info.sys.max_domains = 0;
    domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

    int err = remote_system_request(&domain_info);
    if (err == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
        std::vector<fastrpc_domain> domains(domain_info.sys.num_domains);
        domain_info.sys.domains     = domains.data();
        domain_info.sys.max_domains = (int) domains.size();

        err = remote_system_request(&domain_info);
        if (err == AEE_SUCCESS) {
            discovery_supported = true;
            const int n_domains = std::min(domain_info.sys.num_domains, (int) domains.size());
            for (int i = 0; i < n_domains; i++) {
                GGMLHEXAGON_LOG_ALWAYS("FASTRPC_GET_DOMAINS[%d]: type %d id %d name '%s' status %d instance-id %d\n",
                                      i, (int) domains[i].type, domains[i].id, domains[i].name, domains[i].status, domains[i].instance_id);
                if (domains[i].type != FASTRPC_NSP) {
                    GGMLHEXAGON_LOG_ALWAYS("  skipping non-CDSP domain (type=%d)\n", (int) domains[i].type);
                    continue;
                }
                if (!domains[i].status) {
                    GGMLHEXAGON_LOG_ALWAYS("  skipping CDSP domain id=%d (status=down)\n", domains[i].id);
                    continue;
                }
                cdsp_map[domains[i].instance_id] = domains[i];
                GGMLHEXAGON_LOG_ALWAYS("using CDSP domain: instance-id %d id %d name '%s'\n",
                                      domains[i].instance_id, domains[i].id, domains[i].name);
            }
        } else {
            GGMLHEXAGON_LOG_WARN("FASTRPC_GET_DOMAINS fetch failed (0x%x), using static CDSP domains\n", (unsigned) err);
        }
    } else if (err != AEE_SUCCESS) {
        GGMLHEXAGON_LOG_ALWAYS("FASTRPC_GET_DOMAINS query failed (0x%x), using static CDSP domains\n", (unsigned) err);
    }

    // Populate domain IDs and names for all configured devices
    int ndev = g_hexagon_appcfg.ndev;
    for (int i = 0; i < ndev; i++) {
        auto & cfg = opt_device_configs[i];
        if (discovery_supported) {
            auto it = cdsp_map.find(cfg.physical_idx);
            if (it != cdsp_map.end()) {
                cfg.domain_id   = it->second.id;
                cfg.domain_name = it->second.name;
            } else {
                GGMLHEXAGON_LOG_ERROR("physical CDSP core %d not found on device (%zu CDSP core(s) available)\n",
                                      cfg.physical_idx, cdsp_map.size());
                cfg.domain_id   = -1;
                cfg.domain_name = "";
            }
        } else {
            switch (cfg.physical_idx) {
                case 0:
                    cfg.domain_id   = 3;
                    cfg.domain_name = CDSP_DOMAIN_NAME;
                    break;
                case 1:
                    cfg.domain_id   = 4;
                    cfg.domain_name = "cdsp1";
                    break;
                default:
                    GGMLHEXAGON_LOG_ERROR("physical CDSP core %d not supported without dynamic discovery\n",
                                          cfg.physical_idx);
                    cfg.domain_id   = -1;
                    cfg.domain_name = "";
                    break;
            }
        }
    }
}

static int ggmlhexagon_get_vtcm_info(int domain, uint32_t attr, uint32_t * capability) {
    int hexagon_error = AEE_SUCCESS;
    *capability = 0;

    if (attr != VTCM_PAGE && attr != VTCM_COUNT) {
        hexagon_error = AEE_EBADPARM;
        GGMLHEXAGON_LOG_ALWAYS("unsupported attr, only VTCM_PAGE and VTCM_COUNT supported");
        goto bail;
    }

    if (remote_handle_control) {
        if (domain == CDSP_DOMAIN_ID) {
            struct remote_dsp_capability dsp_capability_vtcm_dsp;
            dsp_capability_vtcm_dsp.domain       = (uint32_t)domain;
            dsp_capability_vtcm_dsp.attribute_ID = attr;
            dsp_capability_vtcm_dsp.capability   = (uint32_t)0;
            hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_vtcm_dsp, sizeof(struct remote_dsp_capability));
            if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
                GGMLHEXAGON_LOG_DEBUG("FastRPC Capability API is not supported on this device");
                GGMLHEXAGON_LOG_DEBUG("running the use case without checking the capability");
                hexagon_error = AEE_SUCCESS;
                goto bail;
            } else if (hexagon_error == AEE_SUCCESS) {
                *capability = dsp_capability_vtcm_dsp.capability;
            } else {
                GGMLHEXAGON_LOG_DEBUG("get_vtcm_info failed with error 0x%x", hexagon_error);
                goto bail;
            }
        } else {
            hexagon_error = AEE_EUNSUPPORTED;
            GGMLHEXAGON_LOG_DEBUG("unsupported domain %d", domain);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_DEBUG("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return hexagon_error;
}

static bool ggmlhexagon_is_unsignedpd_supported(int domain_id) {
    int hexagon_error = AEE_SUCCESS;
    if (remote_handle_control) {
        struct remote_dsp_capability dsp_capability_domain = {static_cast<uint32_t>(domain_id), UNSIGNED_PD_SUPPORT, 0};
        hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_domain, sizeof(struct remote_dsp_capability));
        if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
            GGMLHEXAGON_LOG_WARN("FastRPC Capability API is not supported on this device. Falling back to signed pd");
            return false;
        }

        if (hexagon_error) {
            GGMLHEXAGON_LOG_WARN("error 0x%x: FastRPC Capability API failed. falling back to signed pd", hexagon_error);
            return false;
        }

        if (dsp_capability_domain.capability == 1) {
            return true;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_WARN("remote_dsp_capability interface is not supported on this device.falling back to signed pd");
        return false;
    }

    return false;
}

static bool ggmlhexagon_is_async_fastrpc_supported(int domain) {
    int hexagon_error = AEE_SUCCESS;
    if (remote_handle_control) {
        if (domain == CDSP_DOMAIN_ID) {
            struct remote_dsp_capability dsp_capability_async_support;
            dsp_capability_async_support.domain       = (uint32_t)domain;
            dsp_capability_async_support.attribute_ID = ASYNC_FASTRPC_SUPPORT;
            dsp_capability_async_support.capability   = (uint32_t)0;
            hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_async_support, sizeof(struct remote_dsp_capability));
            if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
                GGMLHEXAGON_LOG_WARN("FastRPC Capability API is not supported on this device");
                hexagon_error = AEE_SUCCESS;
                goto bail;
            } else if (dsp_capability_async_support.capability == 1) {
                return true;
            }

            if (hexagon_error != AEE_SUCCESS){
                GGMLHEXAGON_LOG_WARN("failed with error 0x%x", hexagon_error);
                goto bail;
            }
        } else {
            hexagon_error = AEE_EUNSUPPORTED;
            GGMLHEXAGON_LOG_WARN("async FastRPC is not supported on domain %d", domain);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_WARN("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return false;
}

// Probe whether the NPU domain supports mapping buffers into the extended
// (>=4 GiB) virtual address range. If 1, fastrpc_mmap can use
// FASTRPC_MAP_FD_EXTENDED / FASTRPC_MAP_FD_DELAYED_EXTENDED to place buffers
// beyond the 32-bit user VA ceiling, unlocking scatter-gather and sliding
// window schemes that would otherwise hit the 4 GiB VA hard cap.
static bool ggmlhexagon_is_extended_map_supported(int domain) {
    int hexagon_error = AEE_SUCCESS;
    if (remote_handle_control) {
        if (domain == CDSP_DOMAIN_ID) {
            struct remote_dsp_capability dsp_capability_extended_map;
            dsp_capability_extended_map.domain       = (uint32_t)domain;
            dsp_capability_extended_map.attribute_ID = EXTENDED_MAP_SUPPORT;
            dsp_capability_extended_map.capability   = (uint32_t)0;
            hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_extended_map, sizeof(struct remote_dsp_capability));
            if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
                GGMLHEXAGON_LOG_WARN("FastRPC Capability API is not supported on this device");
                hexagon_error = AEE_SUCCESS;
                goto bail;
            } else if (dsp_capability_extended_map.capability == 1) {
                return true;
            }

            if (hexagon_error != AEE_SUCCESS){
                GGMLHEXAGON_LOG_WARN("failed with error 0x%x", hexagon_error);
                goto bail;
            }
        } else {
            hexagon_error = AEE_EUNSUPPORTED;
            GGMLHEXAGON_LOG_WARN("extended VA mapping is not supported on domain %d", domain);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_WARN("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return false;
}

static void ggmlhexagon_set_rpc_latency(remote_handle64 handle, int qos, int latency) {
    int hexagon_error = AEE_SUCCESS;
    (void)latency;

    if (remote_handle_control) {
        // Align with QCOM reference: only enable QoS mode, let NPU decide latency.
        struct remote_rpc_control_latency data;
        memset(&data, 0, sizeof(data));
        data.enable = qos;
        hexagon_error = remote_handle64_control(handle, DSPRPC_CONTROL_LATENCY, (void*)&data, sizeof(data));
        if (hexagon_error != AEE_SUCCESS) {
            GGMLHEXAGON_LOG_WARN("failed with error 0x%x", hexagon_error);
            goto bail;
        } else {
            GGMLHEXAGON_LOG_ALWAYS("set rpc qos %d (NPU default latency)", qos);
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_WARN("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return;
}

static int ggmlhexagon_get_hmx_support_info(int domain, uint32_t attr, uint32_t * capability) {
    int hexagon_error = AEE_SUCCESS;
    *capability = 0;

    if (attr != HMX_SUPPORT_SPATIAL && attr != HMX_SUPPORT_DEPTH) {
        hexagon_error = AEE_EBADPARM;
        GGMLHEXAGON_LOG_WARN("unsupported attr, only HMX_SUPPORT_SPATIAL and HMX_SUPPORT_DEPTH supported");
        goto bail;
    }

    if (remote_handle_control) {
        if (domain == CDSP_DOMAIN_ID) {
            struct remote_dsp_capability dsp_capability_hmx_dsp;
            dsp_capability_hmx_dsp.domain       = (uint32_t)domain;
            dsp_capability_hmx_dsp.attribute_ID = attr;
            dsp_capability_hmx_dsp.capability   = (uint32_t)0;
            hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_hmx_dsp, sizeof(struct remote_dsp_capability));
            if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
                GGMLHEXAGON_LOG_DEBUG("FastRPC Capability API is not supported on this device");
                hexagon_error = AEE_SUCCESS;
                goto bail;
            }
            else if (hexagon_error == AEE_SUCCESS) {
                *capability = dsp_capability_hmx_dsp.capability;
            } else {
                GGMLHEXAGON_LOG_DEBUG("get_hmx_support_info failed with Error 0x%x", hexagon_error);
                goto bail;
            }
        } else {
            hexagon_error = AEE_EUNSUPPORTED;
            GGMLHEXAGON_LOG_DEBUG("HMX support is not there for domain %d", domain);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_DEBUG("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return hexagon_error;
}

static int ggmlhexagon_get_htp_arch_ver(int domain, uint32_t * capability) {
    int hexagon_error = AEE_SUCCESS;
    *capability = 0;
    if(remote_handle_control) {
        struct remote_dsp_capability dsp_capability_arch_ver;
        dsp_capability_arch_ver.domain       = (uint32_t)domain;
        dsp_capability_arch_ver.attribute_ID = ARCH_VER;
        dsp_capability_arch_ver.capability   = (uint32_t)0;
        hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_arch_ver, sizeof(struct remote_dsp_capability));
        if ((hexagon_error & 0xFF) == (AEE_EUNSUPPORTEDAPI & 0xFF)) {
            GGMLHEXAGON_LOG_DEBUG("FastRPC Capability API is not supported on this device");
            hexagon_error = AEE_SUCCESS;
            goto bail;
        } else if (hexagon_error == AEE_SUCCESS) {
            *capability = dsp_capability_arch_ver.capability & 0xFF;
        } else {
            GGMLHEXAGON_LOG_DEBUG("get_hex_arch_ver failed with error 0x%x", hexagon_error);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_DEBUG("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return hexagon_error;
}

static int ggmlhexagon_get_hvx_support_info(int domain, uint32_t attr, uint32_t * capability) {
    int hexagon_error = AEE_SUCCESS;
    *capability = 0;
    if (attr == HVX_SUPPORT_64B) {
        hexagon_error = AEE_EBADPARM;
        GGMLHEXAGON_LOG_DEBUG("latest targets have 128 byte HVX register, use HVX_SUPPORT_128B instead of HVX_SUPPORT_64B");
        goto bail;
    }

    if (attr != HVX_SUPPORT_128B) {
        hexagon_error = AEE_EBADPARM;
        GGMLHEXAGON_LOG_DEBUG("unsupported attr. only HVX_SUPPORT_128B supported");
        goto bail;
    }

    if (remote_handle_control) {
        if (domain == CDSP_DOMAIN_ID) {
            struct remote_dsp_capability dsp_capability_hvx_dsp;
            dsp_capability_hvx_dsp.domain       = (uint32_t)domain;
            dsp_capability_hvx_dsp.attribute_ID = attr;
            dsp_capability_hvx_dsp.capability   = (uint32_t)0;
            hexagon_error = remote_handle_control(DSPRPC_GET_DSP_INFO, &dsp_capability_hvx_dsp, sizeof(struct remote_dsp_capability));
            if ((hexagon_error & 0xFF)==(AEE_EUNSUPPORTEDAPI & 0xFF)) {
                GGMLHEXAGON_LOG_DEBUG("FastRPC Capability API is not supported on this device");
                hexagon_error = AEE_SUCCESS;
                goto bail;
            } else if (hexagon_error == AEE_SUCCESS) {
                *capability = dsp_capability_hvx_dsp.capability;
            } else {
                GGMLHEXAGON_LOG_DEBUG("failed with error 0x%x", hexagon_error);
                goto bail;
            }
        } else {
            hexagon_error = AEE_EUNSUPPORTED;
            GGMLHEXAGON_LOG_DEBUG("HVX support is not available on domain %d", domain);
            goto bail;
        }
    } else {
        hexagon_error = AEE_EUNSUPPORTEDAPI;
        GGMLHEXAGON_LOG_DEBUG("remote_dsp_capability interface is not supported on this device");
    }

bail:
    return hexagon_error;
}

static int ggmlhexagon_probe_dspinfo(ggml_hexagon_session * ctx) {
    if (ctx == nullptr) {
        return 0;
    }

    int htp_arch         = 0;
    uint32_t dsp_version = 0;
    ggmlhexagon_get_htp_arch_ver(ctx->domain_id, &dsp_version);
    if (dsp_version == 0x68 || dsp_version == 0x69 || dsp_version == 0x73
        || dsp_version == 0x75 || dsp_version == 0x79 || dsp_version == 0x81
        || dsp_version == 0x85) {
        //0x68 -> 68, 0x69 -> 69, 0x73 -> 73, 0x75 -> 75, 0x79 -> 79, 0x81 -> 81
        htp_arch = ggmlhexagon_htparch_hex_to_decimal(dsp_version);
        struct qcom_socinfo * socinfo = ggmlhexagon_get_socinfo_from_htparch(htp_arch);
        GGML_ASSERT(nullptr != socinfo);
        ctx->socinfo = *socinfo;
        size_t total_mem = ggmlhexagon_get_system_total_memory_in_bytes();
        GGMLHEXAGON_LOG_ALWAYS("device info: %s, %s, dsp arch version 0x%x, system mem size %zu MiB",
                                socinfo->soc_desc, ggmlhexagon_get_htparch_desc(htp_arch), dsp_version, total_mem / SIZE_IN_MB);
    } else {
        GGMLHEXAGON_LOG_ERROR("device info: unknown dsp_version:0x%x", dsp_version);
        GGML_ABORT("unsupported HTP architecture");
    }

    uint32_t vtcm_count = 0;
    uint32_t vtcm_page  = 0;
    ggmlhexagon_get_vtcm_info(ctx->domain_id, VTCM_COUNT, &vtcm_count);
    ggmlhexagon_get_vtcm_info(ctx->domain_id, VTCM_PAGE, &vtcm_page);
    ctx->has_vtcm = (vtcm_count > 0 && vtcm_page > 0);

    uint32_t hmx_depth   = 0;
    uint32_t hmx_spatial = 0;
    //FIXME: better approach to get correct/accurate info
    ggmlhexagon_get_hmx_support_info(ctx->domain_id, HMX_SUPPORT_DEPTH, &hmx_depth);
    ggmlhexagon_get_hmx_support_info(ctx->domain_id, HMX_SUPPORT_SPATIAL, &hmx_spatial);

    uint32_t hvx_support_128b = 0;
    ggmlhexagon_get_hvx_support_info(ctx->domain_id, HVX_SUPPORT_128B, &hvx_support_128b);
    ctx->has_hvx = (hvx_support_128b > 0);
    ctx->hw_n_hvx = hvx_support_128b;
    ctx->has_hmx = (hmx_depth > 0 || hmx_spatial > 0);
    // Fallback: DSPRPC_GET_DSP_INFO may not report HMX on some devices
    // HMX is present on V73+ (Snapdragon 8 Gen 2 and later); the NPU skel is built with -mhmx.
    if (!ctx->has_hmx && htp_arch >= V73) {
        ctx->has_hmx = true;
    }
    GGMLHEXAGON_LOG_DEBUG("dsp arch version %d, vtcm_count %d, vtcm_page %d", htp_arch, vtcm_count, vtcm_page);
    //FIXME: hmx_depth/hmx_spatial report 0 via DSPRPC_GET_DSP_INFO on some devices
    ctx->has_async_fastrpc  = ggmlhexagon_is_async_fastrpc_supported(ctx->domain_id);
    ctx->has_extended_map   = ggmlhexagon_is_extended_map_supported(ctx->domain_id);
    ctx->n_hmx              = ctx->has_hmx ? 1u : 0u;
    const size_t hw_vtcm_size = (size_t) ctx->socinfo.vtcm_size_in_mb << 20; // table size is in MiB
    ctx->vtcm_size          = hw_vtcm_size;
    if (g_hexagon_appcfg.vtcm_size > 0) {
        if (g_hexagon_appcfg.vtcm_size > hw_vtcm_size) {
            GGMLHEXAGON_LOG_WARN("ggml-hex: VTCM override %zu exceeds known size %zu, clamped",
                                 g_hexagon_appcfg.vtcm_size, hw_vtcm_size);
        } else {
            ctx->vtcm_size = g_hexagon_appcfg.vtcm_size;
        }
        GGMLHEXAGON_LOG_ALWAYS("ggml-hex: VTCM budget %zu bytes (override)", ctx->vtcm_size);
    }
    GGMLHEXAGON_LOG_ALWAYS("device %d caps: has_vtcm=%d,has_hvx=%d,has_hmx=%d,hvx_support_128b %d,"
                            "unsigned pd supported %d, async fastrpc supported %d, extended va map supported %d",
                                ctx->device, (int)ctx->has_vtcm, (int)ctx->has_hvx, (int)ctx->has_hmx, hvx_support_128b,
                                ggmlhexagon_is_unsignedpd_supported(ctx->domain_id),
                                (int)ctx->has_async_fastrpc,
                                (int)ctx->has_extended_map);
    return htp_arch;
}

static int ggmlhexagon_init_rpcmempool(ggml_hexagon_session * ctx) {
    if (nullptr == ctx) {
        GGMLHEXAGON_LOG_ERROR("sanity check failure");
        return 1;
    }

    int htp_arch = 0;
    htp_arch = ggmlhexagon_probe_dspinfo(ctx);
    if (0 == htp_arch) {
        GGMLHEXAGON_LOG_ERROR("failed to get valid htp arch");
        return 2;
    }

    size_t targets_79plus[] = { 4032, 3968, 3840, 3072, 2048 };
    size_t targets_legacy[] = { 3830, 3072, 2048 };
    size_t * targets        = (htp_arch > 75) ? targets_79plus : targets_legacy;
    size_t   n_targets      = (htp_arch > 75) ? sizeof(targets_79plus) / sizeof(targets_79plus[0])
                                       : sizeof(targets_legacy) / sizeof(targets_legacy[0]);
    for (size_t i = 0; i < n_targets; i++) {
        size_t pool_size = targets[i] - 8;
        uint8_t * buf = static_cast<uint8_t *>(rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, pool_size * SIZE_IN_MB));
        if (buf) {
            ctx->rpc_mempool          = buf;
            ctx->rpc_mempool_capacity = targets[i] * SIZE_IN_MB;
            ctx->rpc_mempool_len      = pool_size * SIZE_IN_MB;
            GGMLHEXAGON_LOG_ALWAYS("rpc mempool: %zu MiB allocated (target %zu MiB, device %d)",
                                    pool_size, targets[i], ctx->device);
            goto mempool_acquired;
        }
        GGMLHEXAGON_LOG_DEBUG("init rpc mempool: alloc %zu MiB failed, trying next smaller target", pool_size);
    }
    GGMLHEXAGON_LOG_ERROR("init rpc mempool: all allocation attempts failure");
    return 3;

mempool_acquired:
    ctx->rpc_mempool_handle = rpcmem_to_fd(ctx->rpc_mempool);
    if (ctx->rpc_mempool_handle < 0) {
        GGMLHEXAGON_LOG_ERROR("rpcmem_to_fd failed for %p", ctx->rpc_mempool);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool = nullptr;
        return 4;
    }
    GGMLHEXAGON_LOG_INFO("rpc mempool handle %d",       ctx->rpc_mempool_handle);
    GGMLHEXAGON_LOG_INFO("rpc mempool addr %p",         ctx->rpc_mempool);
    GGMLHEXAGON_LOG_INFO("rpc mempool size %zu (%zu MB)", ctx->rpc_mempool_len, ctx->rpc_mempool_len / SIZE_IN_MB);
    // Register mempool with FastRPC kernel driver.
    // rpc_mmap_mode = 0: FASTRPC_MAP_FD_DELAYED (default), defers NPU-side mapping until HAP_mmap2().
    // rpc_mmap_mode = 1: FASTRPC_MAP_FD (eager), creates immediate kernel-level mapping and pins pages.
    enum fastrpc_map_flags mmap_flags = (g_hexagon_appcfg.rpc_mmap_mode == 1)
                                        ? FASTRPC_MAP_FD
                                        : FASTRPC_MAP_FD_DELAYED;
    const char * mmap_mode_str = (g_hexagon_appcfg.rpc_mmap_mode == 1) ? "EAGER" : "DELAYED";
    int mmap_err = fastrpc_mmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool, 0, ctx->rpc_mempool_len, mmap_flags);
    if (mmap_err != 0) {
        // spurious mmap failures happen under IOVA pressure; retry once in eager mode
        GGMLHEXAGON_LOG_WARN("fastrpc_mmap(%s) returned %d (fd=%d), retrying in 100ms...",
                              mmap_mode_str, mmap_err, ctx->rpc_mempool_handle);
        mmap_flags   = FASTRPC_MAP_FD;
        mmap_mode_str = "EAGER";
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        mmap_err = fastrpc_mmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool, 0, ctx->rpc_mempool_len, mmap_flags);
    }
    if (mmap_err != 0) {
        GGMLHEXAGON_LOG_ERROR("fastrpc_mmap(%s) returned %d (fd=%d), aborting backend init",
                               mmap_mode_str, mmap_err, ctx->rpc_mempool_handle);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool = nullptr;
        return 5;
    }
    GGMLHEXAGON_LOG_INFO("fastrpc_mmap(%s) OK: fd=%d, size=%zu MB",
                          mmap_mode_str, ctx->rpc_mempool_handle, ctx->rpc_mempool_len / SIZE_IN_MB);

    // Register mempool on NPU side via pure-scalar IDL call.
    // This avoids FastRPC's fdlist_fd_from_buf() scan that triggers
    // implicit fd_mmap_create when dsptensor.data pointers are passed.
    // The NPU will call HAP_mmap2(fd) to get a user-space-accessible VA.
    uint32_t ion_fd  = (uint32_t)ctx->rpc_mempool_handle;
    uint32_t size_lo = (uint32_t)(ctx->rpc_mempool_len & 0xFFFFFFFF);
    uint32_t size_hi = (uint32_t)((ctx->rpc_mempool_len >> 32) & 0xFFFFFFFF);

    int64_t t0_reg = ggml_time_us();
    int reg_err = ggml_htp_register_rpcmem(ctx->ggmlop_handle, ion_fd, size_lo, size_hi);
    int64_t dt_reg = ggml_time_us() - t0_reg;
    if (reg_err != AEE_SUCCESS) {
        GGMLHEXAGON_LOG_ERROR("dsp_register_rpcmem failed: 0x%x, aborting backend init", reg_err);
        fastrpc_munmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool, ctx->rpc_mempool_len);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool = nullptr;
        return 6;
    }
    GGMLHEXAGON_LOG_ALWAYS("registered mempool base via scalar call: fd=%d, size=%zu MB, time=%lld us",
                            ctx->rpc_mempool_handle, ctx->rpc_mempool_len / SIZE_IN_MB, (long long)dt_reg);
    GGMLHEXAGON_LOG_ALWAYS("mempool layout: total=%zuMB", ctx->rpc_mempool_len / SIZE_IN_MB);
    // Prime the RPC overhead profiler with a few no-op warmup calls to get
    // a meaningful min/max/avg distribution without polluting the pool.
    for (int i = 0; i < 6; i++) {
        (void)hexagon_warmup_invoke_timed(ctx);
    }
    return 0;
}

static void ggmlhexagon_deinit_rpcmempool(ggml_hexagon_session * ctx) {
    if (ctx->rpc_mempool) {
        GGMLHEXAGON_LOG_DEBUG("free rpc mempool %p", ctx->rpc_mempool);
        fastrpc_munmap(ctx->domain_id, ctx->rpc_mempool_handle, ctx->rpc_mempool, ctx->rpc_mempool_len);
        rpcmem_free(ctx->rpc_mempool);
        ctx->rpc_mempool            = nullptr;
        ctx->rpc_mempool_len        = 0;
        ctx->rpc_mempool_capacity   = 0;
    }
}

static void ggmlhexagon_deinit_cdsp(ggml_hexagon_session * ctx) {
    GGMLHEXAGON_LOG_ALWAYS("enter %s", __FUNCTION__);
    int hexagon_error  = AEE_SUCCESS;
    if (ctx->ggmlop_handle != 0) {
        hexagon_error = ggml_htp_close(ctx->ggmlop_handle);
        if (AEE_SUCCESS != hexagon_error) {
            GGMLHEXAGON_LOG_ERROR("error 0x%x: failed to close ggmlop dsp handle", hexagon_error);
        }
        ctx->ggmlop_handle = 0;
    }
    ggmlhexagon_deinit_rpcmempool(ctx);
    //Probe before domain_id is invalidated so AP-side domain queries still work
    if (ctx->domain_id >= 0) {
        ggmlhexagon_probe_dspinfo(ctx);
    }
    ggmlhexagon_dump_perf_stats(ctx);
    ctx->domain_id             = -1;
    GGMLHEXAGON_LOG_ALWAYS("leave %s", __FUNCTION__);
}

static int ggmlhexagon_init_dsp(ggml_hexagon_session * ctx) {
    GGMLHEXAGON_LOG_ALWAYS("enter %s", __FUNCTION__);
    int htp_arch                = 0;
    int hexagon_error           = AEE_SUCCESS;
    int domain_id               = CDSP_DOMAIN_ID;
    bool got_uri                = false;
    bool is_unsignedpd_enabled  = false;
    char final_uri[512];
    char htp_uri[256];

    if (nullptr == ctx)
        return 1;
    if (0 != ctx->ggmlop_handle) {
        GGMLHEXAGON_LOG_ALWAYS("already init HTP with backend %d(%s)", ctx->device, ctx->name);
        return 0;
    }
    if (!remote_session_control) {
        GGMLHEXAGON_LOG_ERROR("remote_session_control not available");
        hexagon_error = AEE_EUNSUPPORTED;
        goto bail;
    }

    // Resolve physical/virtual device indices and the Hexagon domain ID.
    {
        ggml_hexagon_device_config & cfg = opt_device_configs[ctx->device];
        ctx->physical_idx = cfg.physical_idx;
        ctx->virtual_idx  = cfg.virtual_idx;
        domain_id         = cfg.domain_id;
    }

    if (domain_id < 0) {
        GGMLHEXAGON_LOG_ERROR("init HTP with backend %d(%s) phys=%d virt=%d: invalid domain_id %d",
                              ctx->device, ctx->name, ctx->physical_idx, ctx->virtual_idx, domain_id);
        hexagon_error = AEE_EBADPARM;
        goto bail;
    }

    GGMLHEXAGON_LOG_ALWAYS("init HTP with backend %d(%s) phys=%d virt=%d domain=%d",
                           ctx->device, ctx->name, ctx->physical_idx, ctx->virtual_idx, domain_id);

    ctx->ggmlop_handle = 0;

    // Enable Unsigned PD for all domains before session reservation.
    {
        struct remote_rpc_control_unsigned_module u;
        u.domain = -1;
        u.enable = 1;
        int err  = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            GGMLHEXAGON_LOG_ERROR("failed to enable unsigned PD: error 0x%x\n", err);
            hexagon_error = err;
            goto bail;
        }
    }

    // Reserve new FastRPC session for virtual sessions (virt_idx > 0).
    ctx->session_id = 0;
    if (ctx->virtual_idx > 0) {
        struct remote_rpc_reserve_new_session n;
        std::string dom_name = opt_device_configs[ctx->device].domain_name;
        n.domain_name_len  = dom_name.size();
        n.domain_name      = const_cast<char *>(dom_name.c_str());
        char sess_name[32];
        snprintf(sess_name, sizeof(sess_name), "HTP%d:%d", ctx->physical_idx, ctx->virtual_idx);
        n.session_name     = sess_name;
        n.session_name_len = strlen(sess_name);

        int err = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, (void *) &n, sizeof(n));
        if (err != AEE_SUCCESS) {
            GGMLHEXAGON_LOG_ALWAYS("FASTRPC_RESERVE_NEW_SESSION failed for device %d (phys=%d virt=%d): error 0x%x",
                                 ctx->device, ctx->physical_idx, ctx->virtual_idx, err);
            hexagon_error = err;
            goto bail;
        }
        ctx->session_id = n.session_id;
        domain_id       = n.effective_domain_id;
        GGMLHEXAGON_LOG_VERBOSE("reserved new session: device=%d phys=%d virt=%d session_id=%d effective_domain_id=%d",
                             ctx->device, ctx->physical_idx, ctx->virtual_idx, ctx->session_id, domain_id);
    } else {
        // Resolve effective domain ID for primary sessions.
        const std::string & dom_name = opt_device_configs[ctx->device].domain_name;
        struct remote_rpc_effective_domain_id eff = {};
        eff.domain_name     = const_cast<char *>(dom_name.c_str());
        eff.domain_name_len = dom_name.size();
        eff.session_id      = 0;

        int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *) &eff, sizeof(eff));
        if (err == AEE_SUCCESS) {
            domain_id = eff.effective_domain_id;
        } else {
            GGMLHEXAGON_LOG_ALWAYS("FASTRPC_GET_EFFECTIVE_DOMAIN_ID returned 0x%x, using domain_id %d\n", err, domain_id);
        }
    }

    ctx->domain_id = domain_id;
    GGMLHEXAGON_LOG_ALWAYS("using Hexagon domain %d(%s)", domain_id, ggmlhexagon_get_dsp_name(domain_id));

    is_unsignedpd_enabled = ggmlhexagon_is_unsignedpd_supported(domain_id);
    GGMLHEXAGON_LOG_ALWAYS("unsignedpd_enabled %d", is_unsignedpd_enabled);
    if (!is_unsignedpd_enabled) {
        GGMLHEXAGON_LOG_ERROR("unsigned PD not allowed on domain %d, using signed offload", domain_id);
        goto bail;
    }

    // Probe arch and build the versioned dsp skel URI
    htp_arch = ggmlhexagon_probe_dspinfo(ctx);
    GGML_ASSERT(0 != htp_arch);

    // Build the skel URI for ggml_htp_open (PR-31781: prefix selects where
    // libhtp is loaded from; module name is unchanged). Scoped so the earlier
    // gotos do not jump over the lambda initialization.
    {
    const std::string lib_dir = htp_lib_dir();
    auto open_session = [&](const char * prefix) -> int {
        snprintf(htp_uri, sizeof(htp_uri),
                 "%slibggml-htp-v%u.so?ggml_htp_skel_handle_invoke&_modver=1.0&_idlver=" GGML_HTP_IDL_VERSION,
                 prefix, htp_arch);
        got_uri = false;
        // session_id > 0: use FASTRPC_GET_URI to obtain the session-specific URI.
        // session_id == 0 (or FASTRPC_GET_URI failure): concatenate htp_uri + domain params.
        if (ctx->session_id > 0) {
            struct remote_rpc_get_uri u = {};
            std::string dom_name = opt_device_configs[ctx->device].domain_name;
            u.session_id      = ctx->session_id;
            u.domain_name     = const_cast<char *>(dom_name.c_str());
            u.domain_name_len = dom_name.size();
            u.module_uri      = const_cast<char *>(htp_uri);
            u.module_uri_len  = strlen(htp_uri);
            u.uri             = final_uri;
            u.uri_len         = sizeof(final_uri);
            int err = remote_session_control(FASTRPC_GET_URI, (void *) &u, sizeof(u));
            if (err == AEE_SUCCESS) {
                got_uri = true;
                GGMLHEXAGON_LOG_ALWAYS("session URI for session_id=%d: %s", ctx->session_id, final_uri);
            } else {
                GGMLHEXAGON_LOG_ALWAYS("FASTRPC_GET_URI failed for session_id=%d: error 0x%x", ctx->session_id, err);
            }
        }
        if (!got_uri) {
            const std::string & dom_name = opt_device_configs[ctx->device].domain_name;
            snprintf(final_uri, sizeof(final_uri), "%s&_dom=%s&_session=%u",
                     htp_uri, dom_name.c_str(), ctx->session_id);
        }

        GGMLHEXAGON_LOG_ALWAYS("ggmlop domain uri: %s", final_uri);
        return ggml_htp_open(final_uri, &ctx->ggmlop_handle);
    };

        // 1. Try opening session with absolute path in URI
        if (!lib_dir.empty()) {
            std::string abs_prefix = "file:///" + lib_dir;
            if (abs_prefix.back() != '/' && abs_prefix.back() != '\\') {
                abs_prefix += "/";
            }
            GGMLHEXAGON_LOG_ALWAYS("trying absolute path URI prefix: %s", abs_prefix.c_str());
            hexagon_error = open_session(abs_prefix.c_str());
            if (AEE_SUCCESS != hexagon_error) {
                GGMLHEXAGON_LOG_ALWAYS("failed to open with absolute path: error 0x%x", hexagon_error);
            }
        }

        // 2. Fallback to DSP search path via FASTRPC_MANAGE_DSP_LIBRARY_PATH
        if (AEE_SUCCESS != hexagon_error && !lib_dir.empty()) {
            int sp_err = htpdrv_set_dsp_search_path(domain_id, lib_dir, ctx->name);
            if (AEE_SUCCESS == sp_err) {
                hexagon_error = open_session("file:///");
                if (AEE_SUCCESS != hexagon_error) {
                    GGMLHEXAGON_LOG_ALWAYS("failed to open with DSP search path: error 0x%x", hexagon_error);
                }
            }
        }

        // 3. Fallback to process environment variables
        if (AEE_SUCCESS != hexagon_error && !lib_dir.empty()) {
            GGMLHEXAGON_LOG_ALWAYS("falling back to process env for DSP search path");
            htpdrv_set_dsp_env_path(lib_dir, ctx->name);
            hexagon_error = open_session("file:///");
        }

        // Bare name attempt if lib_dir is empty and nothing was tried yet
        if (AEE_SUCCESS != hexagon_error && lib_dir.empty()) {
            hexagon_error = open_session("file:///");
        }
    }
    if (AEE_SUCCESS == hexagon_error) {
        GGMLHEXAGON_LOG_ALWAYS("succeed to open domain %d(%s)", domain_id, ggmlhexagon_get_dsp_name(domain_id));
        hexagon_error = ggml_htp_setclocks(ctx->ggmlop_handle, g_hexagon_appcfg.dump_diag_info, g_hexagon_appcfg.thread_counts, &ctx->dsp_thread_counts);
        if (AEE_SUCCESS != hexagon_error) {
            GGMLHEXAGON_LOG_ERROR("ggml_htp_setclocks failed: 0x%x", hexagon_error);
            goto bail;
        }
        // Mirror NPU-side clamp into the global cfg so subsequent log sites
        // (including the dtor, where ctx may be unavailable) reflect the
        // real thread count in effect rather than the user's requested hint.
        // Guard: on RPC failure dsp_thread_counts stays 0; keep cfg value.
        if (ctx->dsp_thread_counts > 0) {
            g_hexagon_appcfg.thread_counts = ctx->dsp_thread_counts;
            ctx->n_threads = ctx->dsp_thread_counts;
            ctx->dsp_thread_counts_max = ctx->dsp_thread_counts;
        }
        ctx->n_hvx = ggmlhexagon_calc_n_hvx(ctx);
        GGMLHEXAGON_LOG_ALWAYS("n_threads=%d n_hvx=%u (hw_n_hvx=%u)", ctx->n_threads, ctx->n_hvx, ctx->hw_n_hvx);
        ggmlhexagon_set_rpc_latency(ctx->ggmlop_handle, RPC_PM_QOS, 100);
        if (0 != ggmlhexagon_init_rpcmempool(ctx)) {
            GGMLHEXAGON_LOG_ERROR("failed to init rpc mempool");
            goto bail;
        }
        // Push NPU-side cache optimization bitmask via execute_batch(0xFFFC)
        // special mode (no IDL change). batch_offset = packed payload, batch_size = mode tag.
        // Payload bit layout (low bits are dsp_cache_mode):
        //   bits  0..3 : dsp_cache_mode (first-touch weight / prior-dst skip / bulk dst flush / selective bulk flush)
        //   bit   5    : skip activation dcinva (kernel DMA src/dst_bypass makes op-to-op reads DRAM-coherent)
        //   bits  8..11: power_mode (HTP_POWER_MODE_*, see dsp-ctx.h power_mode)
        //   bit  12    : power_mode valid (set when bits 8..11 carry a power_mode)
        //   bit  16    : dsp_cache_trace_bit0 (1 = emit [NPU-CACHE-TRACE-BIT0] per bit 0 decision)
        //   bit  17    : dsp_cache_trace_bit1 (1 = emit [NPU-CACHE-TRACE-BIT1] per bit 1 decision)
        // See the dsp_cache_mode and dsp_cache_trace_bit{0,1} comments in hexagon_appcfg_t.
        //
        // Note: must run AFTER ggmlhexagon_init_rpcmempool(). The NPU-side
        // 0xFFFC handler in entry.c asserts mempool_dsp_base != NULL; without the
        // mempool registered first it returns AEE_EBADPARM (0x8000040e) and
        // the bitmask is silently dropped.
        {
            const uint32_t mode_bits    = (uint32_t)g_hexagon_appcfg.dsp_cache_mode & 0x2Fu;
            const uint32_t power_bits   = (((uint32_t)g_hexagon_appcfg.power_mode & 0xFu) << 8) | 0x1000u;
            const uint32_t trace_bit0   = (g_hexagon_appcfg.dsp_cache_trace_bit0 ? 0x10000u : 0u);
            const uint32_t trace_bit1   = (g_hexagon_appcfg.dsp_cache_trace_bit1 ? 0x20000u : 0u);
            const uint32_t payload      = trace_bit1 | trace_bit0 | power_bits | mode_bits;
            int opts_err = ggml_htp_execute_batch(ctx->ggmlop_handle, payload, 0xFFFC);
            if (AEE_SUCCESS != opts_err) {
                GGMLHEXAGON_LOG_WARN("set dsp_cache_mode=0x%x + power_mode=%s + dsp_cache_trace_bit0=%d + dsp_cache_trace_bit1=%d failed: 0x%x (NPU-side optimizations disabled)",
                                     mode_bits, ggmlhexagon_power_mode_to_str(g_hexagon_appcfg.power_mode),
                                     g_hexagon_appcfg.dsp_cache_trace_bit0,
                                     g_hexagon_appcfg.dsp_cache_trace_bit1, opts_err);
                g_hexagon_appcfg.dsp_cache_mode = 0;  // fall back to baseline
                g_hexagon_appcfg.dsp_cache_trace_bit0 = 0;
                g_hexagon_appcfg.dsp_cache_trace_bit1 = 0;
            } else {
                GGMLHEXAGON_LOG_ALWAYS("[AP-CACHE-MODE] dsp_cache_mode=0x%x + power_mode=%s + dsp_cache_trace_bit0=%d + dsp_cache_trace_bit1=%d pushed to NPU (payload=0x%x)",
                                     mode_bits, ggmlhexagon_power_mode_to_str(g_hexagon_appcfg.power_mode),
                                     g_hexagon_appcfg.dsp_cache_trace_bit0,
                                     g_hexagon_appcfg.dsp_cache_trace_bit1, payload);
            }

            /* Warmup FastRPC/mempool path once before first real inference.
             * This triggers delayed mempool mapping and touches the NPU entry path
             * so the first real batch does not pay cold-state penalty. */
            int warmup_err = ggml_htp_execute_batch(ctx->ggmlop_handle, 0, 0xFFFB);
            if (AEE_SUCCESS != warmup_err) {
                GGMLHEXAGON_LOG_ERROR("warmup execute_batch failed: 0x%x", warmup_err);
            } else {
                GGMLHEXAGON_LOG_ALWAYS("[AP-WARMUP] FastRPC/mempool warmup done");
            }
        }
    } else {
        GGMLHEXAGON_LOG_ERROR("error 0x%x: failed to open domain %d(%s)", hexagon_error, domain_id, ggmlhexagon_get_dsp_name(domain_id));
        goto bail;
    }

    snprintf(ctx->name, sizeof(ctx->name), "HTP%d", ctx->device);
    GGMLHEXAGON_LOG_ALWAYS("leave %s", __FUNCTION__);
    return 0;

bail:
    ggmlhexagon_deinit_cdsp(ctx);
    GGMLHEXAGON_LOG_ALWAYS("leave %s", __FUNCTION__);
    return -1;
}

// =================================================================================================
//  section-7: pack & repack helper functions
// =================================================================================================
// since hexagon-kernel 2.0(aka ggml-hexagon 2.0, github.com/ggml-org/llama.cpp/pull/32582)
// fastrpc-based ggml-hexagon re-use upstream htp-repack.cpp
//
// ---- Tiled repack for HVX-quant MUL_MAT ----
// HVX-quant kernels (hvx_mm_2d_repacked_*_flat etc.) expect tile-based weight
// layout: each 32x32 tile is tile_size bytes, organized as (ct, kt) major with
// (cp, row) minor inside each tile. Standard GGML row-major layout must be
// converted before passing to NPU.

static size_t ggml_hexagon_repacked_size(enum ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    // non-quantized tiled weights are lowered to F16 by htp_repack_tensor_tiled;
    // F32 has no tile geometry of its own (htp_tensor_get_tile_size(F32) == 0)
    if (type == GGML_TYPE_F32) type = GGML_TYPE_F16;
    const int dsp_type = (int)ggml_hexagon_weight_dsp_type(type);
    const uint32_t tile_size = htp_tensor_get_tile_size(dsp_type);
    if (tile_size == 0) return 0;
    // Q1_0/Q2_0 use non-square tiles (K=128/64); column tiles stay 32 rows.
    const uint32_t tile_k = htp_tensor_get_tile_k(dsp_type);
    const uint32_t ne0_p = hex_round_up((uint32_t)ne0, tile_k);
    const uint32_t ne1_p = hex_round_up((uint32_t)ne1, 32);
    return (size_t)(ne0_p / tile_k) * (ne1_p / 32) * tile_size * ne2 * ne3;
}

// =================================================================================================
//  section-8: Qualcomm compatibility layer(ported from Qualcomm's dspqueue-based ggml-hexagon)
// =================================================================================================
static inline size_t htp_mm_hvx_get_vtcm_sizes(
    int kernel_type, int wtype, uint32_t ne10, uint32_t src1_nrows,
    uint32_t n_hvx,
    size_t dst_row_size, size_t src0_row_size, size_t src1_row_size,
    size_t src2_row_size,
    uint32_t n_prefetch,
    size_t * vtcm_src0_size, size_t * vtcm_src1_size, size_t * vtcm_dst_size
) {
    struct htp_mm_hvx_vtcm_layout vtcm_layout;
    htp_mm_hvx_vtcm_layout_build(&vtcm_layout, kernel_type, wtype, ne10, src1_nrows, n_hvx,
                                 dst_row_size, src0_row_size, src1_row_size, src2_row_size, n_prefetch,
                                 false, false);
    *vtcm_src0_size = vtcm_layout.src0_bytes;
    *vtcm_src1_size = vtcm_layout.act_bytes;
    *vtcm_dst_size  = vtcm_layout.dst_bytes;
    return vtcm_layout.total_bytes;
}

static inline size_t htp_mm_hvx_id_get_vtcm_sizes(
    int wtype, uint32_t ne10, uint32_t src1_nrows, uint32_t n_hvx,
    size_t src0_row_size, uint32_t n_prefetch,
    size_t * vtcm_src0_size, size_t * vtcm_src1_size, size_t * vtcm_dst_size
) {
    struct htp_mm_hvx_vtcm_layout vtcm_layout;
    htp_mm_hvx_vtcm_layout_build(&vtcm_layout, 0, wtype, ne10, src1_nrows, n_hvx,
                                 0, src0_row_size, 0, 0, n_prefetch,
                                 true, false);
    *vtcm_src0_size = vtcm_layout.src0_bytes;
    *vtcm_src1_size = vtcm_layout.act_bytes;
    *vtcm_dst_size  = vtcm_layout.dst_bytes;
    return vtcm_layout.total_bytes;
}

// Returns false if the op is not a precompute-required unary.

static bool ggml_hexagon_matmul_is_hmx_eligible(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    bool is_matmul_id,
    bool is_batched
) {
    const int ne00  = src0->ne[0];
    const int ne11  = src1->ne[1];
    const int ne12  = src1->ne[2];
    // weights may be stored in a different format (see set_tensor)
    const int wtype = ggml_hexagon_weight_dsp_type(src0->type);

    // HMX weight tiles accept non-32-aligned N for non-matmul_id; the solver
    // sizes VTCM for the rounded-up N (see ne01_padded). MUL_MAT_ID still
    // requires aligned N.
    if (src0->ne[1] % HTP_TENSOR_TILE_N_ROWS != 0 && is_matmul_id) {
        return false;
    }

    if (!ggml_hexagon_is_hmx_weight_type((ggml_type) wtype)) {
        return false;
    }

    // Q1_0/Q2_0 use non-square tiles (K=128/64); other types use K=32.
    if (ne00 % (int) htp_tensor_get_tile_k(wtype) != 0) {
        return false;
    }

    if (!is_matmul_id && is_batched && wtype != GGML_TYPE_F16) {
        return false;
    }

    if (src0->nb[0] > src0->nb[1] || src1->nb[0] > src1->nb[1]) {
        return false;
    }

    const int m = is_matmul_id ? ne12 : ne11;
    if (m <= HTP_MM_HMX_MIN_NROWS) {
        return false;
    }

    return true;
}

// A MUL_MAT is fusion-eligible when:
//   - src0 is quantized (Q4_0/Q8_0/etc.)
//   - src1 is F32 (fusion kernels read F32 activations)
// NOTE: fusion is only attempted for MUL_MATs that match the QKV/FFN pattern.
// HMX-eligible MUL_MATs are mergeable too: the fused NX precompute tries the
// HMX path first (ggml_hexagon_precompute_fused_mmnx_params).
// TEMP-DEBUG: fusion reject-reason counters for the F16-lowering bring-up.
// Phase-3 fusion drops 726 -> 831 ops once lowering is on; these record which
// condition of the mergeability predicates actually rejects. #if 0 out once
// settled (keep the code, per the project rule).
#define FUSE_REJECT_DBG 0
#if FUSE_REJECT_DBG
static int dbg_fuse_mm_src1_type;    // is_mergeable_mul_mat: src1->type != F32
static int dbg_fuse_mm_src1_null;    // is_mergeable_mul_mat: src1 missing
static int dbg_fuse_mm_other;        // is_mergeable_mul_mat: any other reason
static int dbg_fuse_mm_pass;
static int dbg_fuse_pair_src1_ptr;   // pair: activations are different tensors
static int dbg_fuse_pair_other;
static int dbg_fuse_pair_pass;
static int dbg_fuse_qkv_src1_ptr;    // qkv: activations are different tensors
static int dbg_fuse_qkv_other;
static int dbg_fuse_qkv_pass;
static int dbg_fuse_src1_type_seen = -1;  // last failing src1->type value
static int dbg_fuse_reg_skip;             // register_node_tensors returned false
static int dbg_fuse_prefuse_ops;          // hex_ops.size() before Phase-3 fusion
static int dbg_fuse_rms_norm_mul;         // RMS_NORM_MUL fusions actually performed
static int dbg_fuse_add_short, dbg_fuse_add_usecount, dbg_fuse_add_notadd;
static int dbg_fuse_add_sametensor, dbg_fuse_add_layout, dbg_fuse_add_solve, dbg_fuse_add_pass;
static void dbg_fuse_dump(void) {
    // Print once per process: the counters are cumulative and per-call dumps
    // flood the log during decode.
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    // VERBOSE (LEVEL_CONT) not ALWAYS: on Android only ERROR/LEVEL_CONT reach
    // stdout via printf, ALWAYS goes to logcat alone.
    GGMLHEXAGON_LOG_VERBOSE("[FUSE-DBG] mm: src1_type=%d (last seen %d) src1_null=%d other=%d pass=%d | "
                           "pair: src1_ptr=%d other=%d pass=%d | qkv: src1_ptr=%d other=%d pass=%d | "
                           "reg_skip=%d prefuse_ops=%d rms_norm_mul=%d | "
                           "addfold: short=%d usecount=%d notadd=%d sametensor=%d layout=%d solve=%d pass=%d",
                           dbg_fuse_mm_src1_type, dbg_fuse_src1_type_seen, dbg_fuse_mm_src1_null,
                           dbg_fuse_mm_other, dbg_fuse_mm_pass,
                           dbg_fuse_pair_src1_ptr, dbg_fuse_pair_other, dbg_fuse_pair_pass,
                           dbg_fuse_qkv_src1_ptr, dbg_fuse_qkv_other, dbg_fuse_qkv_pass,
                           dbg_fuse_reg_skip, dbg_fuse_prefuse_ops, dbg_fuse_rms_norm_mul,
                           dbg_fuse_add_short, dbg_fuse_add_usecount, dbg_fuse_add_notadd,
                           dbg_fuse_add_sametensor, dbg_fuse_add_layout, dbg_fuse_add_solve,
                           dbg_fuse_add_pass);
}
#endif

static bool is_mergeable_mul_mat(const ggml_hexagon_session * ctx, const ggml_tensor * t) {
    GGML_UNUSED(ctx);
    if (!t || t->op != GGML_OP_MUL_MAT)   return false;
    if (ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
    if (!t->src[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_mm_src1_null++;
#endif
        return false;
    }
    if (t->src[1]->type != GGML_TYPE_F32) {
#if FUSE_REJECT_DBG
        dbg_fuse_mm_src1_type++;
        dbg_fuse_src1_type_seen = (int)t->src[1]->type;
#endif
        return false;
    }
    if (t->src[0]->ne[2] != 1 || t->src[0]->ne[3] != 1) {
#if FUSE_REJECT_DBG
        dbg_fuse_mm_other++;
#endif
        return false;
    }
    if (!ggml_is_quantized(t->src[0]->type)) {
#if FUSE_REJECT_DBG
        dbg_fuse_mm_other++;
#endif
        return false;
    }
#if FUSE_REJECT_DBG
    dbg_fuse_mm_pass++;
#endif
    return true;
}

static bool is_mergeable_mul_mat_pair(const ggml_hexagon_session * ctx, const ggml_tensor * n1, const ggml_tensor * n2) {
    if (!is_mergeable_mul_mat(ctx, n1) || !is_mergeable_mul_mat(ctx, n2)) {
        return false;
    }
    if (n1->src[1] != n2->src[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_pair_src1_ptr++;
#endif
        return false;
    }
    if (n1->src[0]->ne[0] != n2->src[0]->ne[0] ||
        n1->src[0]->ne[1] != n2->src[0]->ne[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_pair_other++;
#endif
        return false;
    }
    if (n1->src[0]->type != n2->src[0]->type) {
#if FUSE_REJECT_DBG
        dbg_fuse_pair_other++;
#endif
        return false;
    }
#if FUSE_REJECT_DBG
    dbg_fuse_pair_pass++;
#endif
    return true;
}

static bool is_qkv_mergeable(const ggml_hexagon_session * ctx, const ggml_tensor * n_q, const ggml_tensor * n_k, const ggml_tensor * n_v) {
    if (!is_mergeable_mul_mat(ctx, n_q) || !is_mergeable_mul_mat(ctx, n_k) || !is_mergeable_mul_mat(ctx, n_v)) {
        return false;
    }
    if (n_q->src[1] != n_k->src[1] || n_q->src[1] != n_v->src[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_qkv_src1_ptr++;
#endif
        return false;
    }
    if (n_q->src[0]->type != n_k->src[0]->type || n_q->src[0]->type != n_v->src[0]->type) {
#if FUSE_REJECT_DBG
        dbg_fuse_qkv_other++;
#endif
        return false;
    }
    if (n_k->src[0]->ne[0] != n_v->src[0]->ne[0] ||
        n_k->src[0]->ne[1] != n_v->src[0]->ne[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_qkv_other++;
#endif
        return false;
    }
    if (n_q->src[0]->ne[0] != n_k->src[0]->ne[0]) {
#if FUSE_REJECT_DBG
        dbg_fuse_qkv_other++;
#endif
        return false;
    }
    // Verify all three outputs share the same sequence/batch dimension (ne[1])
    if (n_q->ne[1] != n_k->ne[1] || n_q->ne[1] != n_v->ne[1]) {
#if FUSE_REJECT_DBG
        dbg_fuse_qkv_other++;
#endif
        return false;
    }
#if FUSE_REJECT_DBG
    dbg_fuse_qkv_pass++;
#endif
    return true;
}

static bool ggml_hexagon_precompute_hmx_mm_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t src2_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
);

// Precompute htp_mm_kernel_params for fused NX matmul (QKV 3-weight or FFN 2-weight).
// src0 = W0 (representative weight), act = shared activation, n_weights = weight count.
// NPU-side op_matmul_nx expects src[0..n_weights-1] = weights, src[n_weights] = activation.
// Mirrors ggml_hexagon_precompute_fused_mmnx_params() in ggml-hexagon.cpp: the extra
// weights share one prefetch slot (is_fused_nx layout), so there is no per-weight VTCM size.
static void ggml_hexagon_precompute_fused_mmnx_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->n_hvx = (uint8_t) ctx->n_hvx;

    // F16-lowered activations: solve against the lowered view so the elem-size
    // derivations match the shipped tensor descriptor. Identity when untagged.
    ggml_tensor act_l;
    ggml_tensor dst_l;
    if (act && htp_tensor_is_stored_f16(act)) {
        act_l = htp_tensor_lower_f16(act);
        act   = &act_l;
    }
    if (dst && htp_tensor_is_stored_f16(dst)) {
        dst_l = htp_tensor_lower_f16(dst);
        dst   = &dst_l;
    }

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne10 = act->ne[0];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    int wtype = (int) ggml_hexagon_weight_dsp_type((ggml_type) src0->type);
    // F32 weights stored as F16 tiles: pick kernels and VTCM layout by the
    // storage type like htp-kparams.cpp does (is_tiled && (F32||BF16) -> F16).
    // tile_size(F32) is 0, which would silently route tiled F32 to the flat kernel.
    if (wtype == GGML_TYPE_F32 && ggml_hexagon_weight_tiles_in_pool(ctx, src0)) {
        wtype = GGML_TYPE_F16;
    }
    const bool is_repack = ggml_hexagon_is_repack_type((ggml_type) wtype);
    const uint32_t tile_k = htp_tensor_get_tile_k(wtype);
    const int ne00_padded = is_repack ? (int) hex_round_up((uint32_t) ne00, tile_k) : ne00;
    const int ne01_padded = is_repack ? (int) hex_round_up((uint32_t) ne01, 32) : ne01;
    const int ne11_padded = (int) hex_round_up((uint32_t) ne11, 32);
    const int ne01_tiled  = (int) hex_round_up((uint32_t) ne01_padded, 32);

    const size_t vtcm_budget = ctx->vtcm_size;
    const bool is_batched = (src0->ne[2] * src0->ne[3] > 1 || ne12 * ne13 > 1);

    if (ctx->has_hmx &&
        ggml_hexagon_matmul_is_hmx_eligible(src0, act, dst, false, is_batched)) {
        if (ggml_hexagon_precompute_hmx_mm_params(ctx, src0, act, dst, wtype, ne00_padded, ne01_tiled,
                    src0->ne[2], ne11, ne12, ne11_padded, false, is_batched, 0, vtcm_budget, kparams)) {
            kparams->n_weights = (uint8_t) n_weights;
            goto finalize;
        }
    }

    if (!is_repack || !ggml_hexagon_weight_tiles_in_pool(ctx, src0)) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    {
        const int act_nrows = ne11 * ne12 * ne13;
        const size_t act_row_size = htp_mm_weight_has_offset(wtype)
            ? htp_mm_q8_1_tiled_row_size(ne10) : htp_mm_q8_0_tiled_row_size(ne10);
        const size_t src0_row_size = src0->nb[1];

        uint32_t best_n_prefetch = 16;
        const uint32_t max_prefetch = (act_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
        best_n_prefetch = 2;
        for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
            struct htp_mm_hvx_vtcm_layout L;
            htp_mm_hvx_vtcm_layout_build(
                &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, (uint32_t) ne10, (uint32_t) act_nrows, (uint32_t) ctx->n_hvx,
                0, src0_row_size, act_row_size, 0, d, false, true
            );
            if (L.total_bytes <= vtcm_budget) {
                best_n_prefetch = d;
                break;
            }
        }

        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(
            &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, (uint32_t) ne10, (uint32_t) act_nrows, (uint32_t) ctx->n_hvx,
            0, src0_row_size, act_row_size, 0, best_n_prefetch, false, true
        );

        if (L.total_bytes <= vtcm_budget) {
            // Mirror htp-kparams.cpp: small batches use the block-wise HVX path.
            kparams->kernel_type    = (act_nrows < (int) ctx->n_hvx)
                ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            // hvx_mm_nx_2d_tiled drives weight-tile DMA from tile_size /
            // aligned_tile_size (tile_row_stride = n_k_tiles_w * tile_size).
            // Zero here silently reads every tile from the same address.
            // Follows htp_kparams_solve_hvx_mm: packed tiles report unpadded tile_size.
            kparams->tile_size      = (int32_t) htp_tensor_get_tile_size(wtype);
            kparams->aligned_tile_size = (int32_t) htp_mm_hvx_aligned_tile_size(wtype, (uint32_t) ne10);
            kparams->act_row_size   = (int32_t) act_row_size;
            kparams->vtcm_bias_size = 0;
            kparams->vtcm_size      = (int32_t) L.total_bytes;
            kparams->n_prefetch     = (uint8_t) best_n_prefetch;
            kparams->n_weights      = (uint8_t) n_weights;
        } else {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
    }

finalize:
    kparams->vtcm_wtype = (uint8_t) wtype;
    kparams->div_ne12_ne1 = init_fastdiv_values((uint32_t)(ne12 * ne11));
    kparams->div_ne1      = init_fastdiv_values((uint32_t) ne11);
    kparams->div_r2       = init_fastdiv_values((uint32_t)(src0->ne[2] > 0 ? ne12 / src0->ne[2] : 1));
    kparams->div_r3       = init_fastdiv_values((uint32_t)(src0->ne[3] > 0 ? ne13 / src0->ne[3] : 1));
    kparams->div_ne12     = init_fastdiv_values((uint32_t) ne12);
    // K superblocks (1 outside INT HMX) + K-tile count for the kernel's tile-loop fastdivs.
    // INT HMX splits K into HTP_MM_HMX_W8A8_KGROUP-sized groups (act scales and
    // weight superblock rescale), so n_groups must come from the selected kernel:
    // hardwiring 1 here garbled every W8A8 NX matmul with K > 2048.
    {
        const uint32_t hmx_n_groups = htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type)
            ? (((uint32_t) ne00_padded + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP)
            : 1u;
        const uint32_t n_k_tiles    = (ne10 > 0) ? ((uint32_t) ne10 / 32u) : 1u;
        kparams->hmx_n_groups       = (int32_t) hmx_n_groups;
        kparams->div_hmx_n_groups   = init_fastdiv_values(hmx_n_groups);
        kparams->div_n_k_tiles      = init_fastdiv_values(n_k_tiles > 0 ? n_k_tiles : 1u);
    }
}

static void ggml_hexagon_precompute_fused_qkv_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    ggml_hexagon_precompute_fused_mmnx_params(ctx, src0, src1, dst, 3, kparams);
}

static void ggml_hexagon_precompute_fused_ffn_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    ggml_hexagon_precompute_fused_mmnx_params(ctx, src0, src1, dst, 2, kparams);
}

// Precompute htp_mm_kernel_params on AP side for MUL_MAT in FastRPC/mempool batch path.
// Mirrors build_mm_kernel_params in htp/entry.c (F32/F16 HVX paths only).
// Writes directly to op.kernel_params; NPU side consumes via memcpy.
// For unsupported weight types (quant/HMX), leaves kernel_type=0 so NPU falls
// back to build_mm_kernel_params which emits the error.
// When is_matmul_id=false, the node is a plain MUL_MAT (not MUL_MAT_ID).
// The HMX-first-then-HVX-fallback policy is preserved.
static bool ggml_hexagon_precompute_hmx_mm_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t src2_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    const int n_hvx = (int) ctx->n_hvx;
    const int ne10      = src1->ne[0];
    // Match upstream's pipeline policy. (This used to be forced on for plain
    // MUL_MAT to dodge a corrupted synchronous branch with ubatch<=32.)
    const bool pipeline = is_matmul_id ? false : htp_mm_hmx_pipeline((uint32_t) ne11);

    const bool is_batched_val   = is_matmul_id ? false : is_batched;
    const int group_size        = (ne02 > 0 ? ne12 / ne02 : 1);
    // Tiled-ness is a data-state decision (mirrors the solver's will_tile).
    // F16/F32/BF16 weights repacked into 32x32 F16 tiles must report a nonzero
    // tile_size: hmx_mm_2d_f32 picks its tiled path via (tile_size > 0).
    const bool is_tiled_w       = ggml_hexagon_weight_tiles_in_pool(ctx, src0);
    const int aligned_tile_size = is_tiled_w ? (int) htp_tensor_get_tile_padded_size(wtype) : 0;
    const size_t res_out_elem_size = ggml_type_size(dst->type);

    size_t m_chunk              = 0;
    size_t n_chunk              = 0;
    size_t vtcm_size            = 0;
    bool use_grouped            = false;
    int act_threads_selected    = 0;

    GGMLHEXAGON_LOG_DEBUG("ne00 %d, ne01 %d, ne02 %d, ne10 %d, ne11 %d, ne12 %d", src0->ne[0], src0->ne[1], src0->ne[2], src1->ne[0], src1->ne[1], src1->ne[2]);

    // Mirror htp-kparams.cpp: prefer INT-HMX (W8A8) for tiled quantized weights
    // when opt_mm_select >= 3. The chunk solver must be told which kernel runs
    // (it changes the m alignment), so it is called with the selected type.
    const uint32_t min_k          = htp_hmx_w8a8_min_k(wtype);
    const bool     allow_w8a8     = (opt_mm_select >= 3) &&
                                    (!dst || ggml_prec_get_acc(dst) != GGML_PREC_F32);
    const bool     use_int_hmx    = is_tiled_w && htp_is_hmx_w8a8_weight_type(wtype) && allow_w8a8 &&
                                    ne00_padded >= (int) min_k && (ne00_padded % min_k) == 0;
    const int      solve_ktype    = use_int_hmx
        ? (is_batched ? (int) HTP_MM_KERNEL_HMX_W8A8_BATCHED : (int) HTP_MM_KERNEL_HMX_W8A8_2D)
        : (is_batched ? (int) HTP_MM_KERNEL_HMX_F16_BATCHED : (int) HTP_MM_KERNEL_HMX_F16_2D);

    if (is_batched_val && wtype == GGML_TYPE_F16 && group_size > 1) {
        // Try grouped path first
        if (htp_mm_hmx_solve_batched_params(wtype, ne00_padded, ne01_padded, ne11,
                    group_size, n_hvx, pipeline,
                    src2_size, res_out_elem_size, vtcm_budget, &m_chunk, &n_chunk,
                    &act_threads_selected, &vtcm_size)) {
            use_grouped = true;
        }
    }

    if (!use_grouped) {
        // Fallback to simple 2D path (group_size = 1)
        const int m_id_rows = (int) ((size_t) dst->ne[1] * dst->ne[2]);
        if (!htp_mm_hmx_solve_2d_params_ex(solve_ktype, wtype, ne00_padded, m_id_rows,
                    ne01_padded, ne11_padded, ne11, n_hvx, pipeline,
                    is_matmul_id, aligned_tile_size, src2_size, /*res_in_elem_size=*/0, res_out_elem_size, vtcm_budget,
                    &m_chunk, &n_chunk, &act_threads_selected, &vtcm_size)) {
            return false;
        }
    }

    kparams->n_hmx              = 1;
    {
        uint8_t flags = 0;
        if (pipeline) {
            flags |= HTP_MM_FLAG_PIPELINE;
        }
        if (htp_mm_kernel_is_hmx_w8a8(solve_ktype)) {
            const struct ggml_tensor * a = (src1 && src1->view_src) ? src1->view_src : src1;
            const bool use_fwht = (opt_mm_fwht >= 2) ||
                (opt_mm_fwht == 1 && !htp_is_hadamard(src1) && !htp_is_hadamard(a) &&
                 (wtype == GGML_TYPE_Q6_K || wtype == GGML_TYPE_Q8_0 || wtype == GGML_TYPE_F8_E4M3));
            if (use_fwht) {
                flags |= HTP_MM_FLAG_FWHT;
            }
        }
        if (use_grouped) {
            flags |= HTP_MM_FLAG_GROUPED;
        }
        kparams->flags = flags;
    }
    kparams->m_chunk            = (int32_t) m_chunk;
    kparams->n_chunk            = (int32_t) n_chunk;
    kparams->n_hvx          = n_hvx;
    kparams->n_act_hvx      = act_threads_selected;
    // tile_size/aligned_tile_size follow the solver (htp_kparams_solve_hmx_mm):
    // nonzero iff the weight storage is tiled, whatever the logical type is.
    kparams->tile_size          = is_tiled_w ? (int32_t) htp_tensor_get_tile_size(wtype) : 0;
    kparams->aligned_tile_size  = (int32_t) aligned_tile_size;
    // act_row_size is only consumed by the HVX kernels; the HMX solver leaves
    // it 0 (see htp_kparams_solve_hmx_mm), so mirror that here.
    kparams->act_row_size      = 0;
    kparams->vtcm_size          = (int32_t) vtcm_size;
    kparams->div_n_act_hvx  = init_fastdiv_values((uint32_t) act_threads_selected);
    kparams->div_ne00_padded    = init_fastdiv_values((uint32_t) ne00_padded);
    kparams->vtcm_bias_size     = (int32_t) src2_size;
    // K superblocks (INT-HMX splits K into 2048-element groups; FP16 HMX uses 1)
    // + K-tile count; the kernel's tile loop fastdivs through these.
    const uint32_t hmx_n_groups = htp_mm_kernel_is_hmx_w8a8(solve_ktype)
        ? (((uint32_t) ne00_padded + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP)
        : 1u;
    const uint32_t n_k_tiles    = std::max(1u, (uint32_t) ne00_padded / 32u);
    kparams->hmx_n_groups       = (int32_t) hmx_n_groups;
    kparams->div_hmx_n_groups   = init_fastdiv_values(hmx_n_groups);
    kparams->div_n_k_tiles      = init_fastdiv_values(n_k_tiles);

    kparams->kernel_type = use_grouped ? (uint8_t) HTP_MM_KERNEL_HMX_F16_BATCHED : (uint8_t) solve_ktype;
    kparams->vtcm_wtype = (uint8_t) wtype;
    GGMLHEXAGON_LOG_DEBUG("wtype=%d k=%lld n=%lld m=%lld pip=%d mc=%d nc=%d act=%d vtcm=%d nt=%d",
            (int) wtype, (long long) src0->ne[0], (long long) src0->ne[1], (long long) ne11,
            (int) pipeline, kparams->m_chunk, kparams->n_chunk, kparams->n_act_hvx,
            kparams->vtcm_size, ctx->n_hvx);

    return true;
}

static void ggml_hexagon_precompute_hvx_mm_params(
    const ggml_hexagon_session * ctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    int ne02,
    int ne03,
    int ne10,
    int ne11,
    int ne12,
    int ne13,
    bool is_matmul_id,
    const size_t src2_row_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    kparams->n_hmx = 0;

    const int src1_nrows    = ne11 * ne12 * ne13;

    // Mirror htp-kparams.cpp htp_kparams_solve_hvx_mm: tiled weights (incl.
    // F32/BF16 lowered to F16 tiles by set_tensor) take the QUANT_ROW/BLOCK
    // kernel types - hvx_mm_init_tiled_vec_dot covers the float tile formats.
    // HVX_F16_F16/F32_F32 are the flat path for non-repacked float weights;
    // with the TILED tensor flag they select the *_tiled task functions, which
    // call vec_dot_32x* (never set for those kernel types).
    const bool is_tiled_w   = ggml_hexagon_weight_tiles_in_pool(ctx, src0);
    if (is_tiled_w && (wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_BF16)) {
        wtype = GGML_TYPE_F16;
    }
    kparams->vtcm_wtype = (uint8_t) wtype;
    const bool is_quant     = is_tiled_w || (wtype != GGML_TYPE_F16 && wtype != GGML_TYPE_F32);

    if (is_quant) {
        // Quantized HVX
        kparams->tile_size = (int32_t) htp_tensor_get_tile_size(wtype);
        kparams->aligned_tile_size = (int32_t) htp_mm_hvx_aligned_tile_size(wtype, (uint32_t) ne10);

        const bool k_align = (ne10 % (int) htp_tensor_get_tile_k(wtype) == 0);

        if (is_matmul_id) {
            kparams->kernel_type   = (src1_nrows < (int) ctx->n_hvx)
                ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size = (int32_t) htp_mm_tiled_act_row_size(wtype, (uint32_t) ne10);

            size_t vtcm_src0_size = 0, vtcm_src1_size = 0, vtcm_dst_size = 0;
            uint32_t max_prefetch = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
            uint32_t best_n_prefetch = 2;
            size_t total_size = 0;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                total_size = htp_mm_hvx_id_get_vtcm_sizes(
                    wtype, ne10, src1_nrows, (uint32_t)ctx->n_hvx,
                    src0->nb[1], d,
                    &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
                );
                if (total_size <= vtcm_budget) {
                    best_n_prefetch = d;
                    break;
                }
            }
            if (best_n_prefetch == 2 && total_size > vtcm_budget) {
                total_size = htp_mm_hvx_id_get_vtcm_sizes(
                    wtype, ne10, src1_nrows, (uint32_t)ctx->n_hvx,
                    src0->nb[1], 2,
                    &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
                );
            }
            kparams->n_prefetch = (int32_t) best_n_prefetch;
            kparams->vtcm_size      = (int32_t) total_size;
        } else {
            if (k_align) {
                kparams->act_row_size = (int32_t) htp_mm_tiled_act_row_size(wtype, (uint32_t) ne10);
                if (src1_nrows < (int)ctx->n_hvx) {
                    kparams->kernel_type = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
                } else {
                    kparams->kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW;
                }

                uint32_t max_prefetch = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
                uint32_t best_n_prefetch = 2;
                size_t vtcm_src0_size = 0, vtcm_src1_size = 0, vtcm_dst_size = 0;
                size_t total_size = 0;
                for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                    total_size = htp_mm_hvx_get_vtcm_sizes(
                        kparams->kernel_type, wtype, ne10, src1_nrows,
                        (uint32_t)ctx->n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, d,
                        &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
                    );
                    if (total_size <= vtcm_budget) {
                        best_n_prefetch = d;
                        break;
                    }
                }
                if (best_n_prefetch == 2 && total_size > vtcm_budget) {
                    total_size = htp_mm_hvx_get_vtcm_sizes(
                        kparams->kernel_type, wtype, ne10, src1_nrows,
                        (uint32_t)ctx->n_hvx,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, 2,
                        &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
                    );
                }

                kparams->n_prefetch = (int32_t) best_n_prefetch;

                if (total_size <= vtcm_budget) {
                    kparams->vtcm_size = (int32_t) total_size;
                    goto done_quant;
                }
                GGMLHEXAGON_LOG_DEBUG("precompute_hvx: tiled path VTCM too large "
                    "(need=%zu budget=%zu), no FLAT fallback in upstream PR #29197",
                    total_size, vtcm_budget);
            }

            // FLAT HVX fallback was removed in upstream PR #29197. Mark this
            // HVX path as unsupported so the caller (HMX-first HVX-fallback)
            // skips HVX and either keeps the HMX kernel or rejects the op.
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            kparams->vtcm_size   = (int32_t)(vtcm_budget + 1);
        }

    done_quant:;
    } else if (wtype == GGML_TYPE_F16) {
        // F16 HVX
        const bool is_batched  = (ne02 > 1) || (ne03 > 1);
        const bool is_permuted = ggml_is_permuted(src0) || ggml_is_permuted(src1);

        size_t vtcm_src0_size = 0, vtcm_src1_size = 0, vtcm_dst_size = 0;
        size_t vtcm_size = htp_mm_hvx_get_vtcm_sizes(
            HTP_MM_KERNEL_HVX_F16_F16_VTCM, wtype, ne10, src1_nrows,
            (uint32_t)ctx->n_hvx,
            dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, 16,
            &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
        );

        if (!is_batched && !is_permuted && vtcm_size <= vtcm_budget) {
            kparams->kernel_type    = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
            kparams->act_row_size  = (int32_t) hex_round_up(ne10 * 2, 128);
            kparams->vtcm_size      = (int32_t) vtcm_size;
            kparams->vtcm_bias_size = (int32_t) hex_round_up(src2_row_size, 128);
            kparams->n_prefetch     = 16;
        } else {
            // DDR fallback removed in upstream PR #29197. Report UNSUPPORTED
            // and let the caller skip HVX for this op.
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            kparams->vtcm_size   = (int32_t)(vtcm_budget + 1);
        }
    } else {
        // F32 HVX
        const bool is_batched  = (ne02 > 1) || (ne03 > 1);
        const bool is_permuted = ggml_is_permuted(src0) || ggml_is_permuted(src1);

        size_t vtcm_src0_size = 0, vtcm_src1_size = 0, vtcm_dst_size = 0;
        size_t vtcm_size = htp_mm_hvx_get_vtcm_sizes(
            HTP_MM_KERNEL_HVX_F32_F32_VTCM, wtype, ne10, src1_nrows,
            (uint32_t)ctx->n_hvx,
            dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, 16,
            &vtcm_src0_size, &vtcm_src1_size, &vtcm_dst_size
        );

        if (!is_batched && !is_permuted && vtcm_size <= vtcm_budget) {
            kparams->kernel_type = HTP_MM_KERNEL_HVX_F32_F32_VTCM;
            kparams->act_row_size = (int32_t) hex_round_up(ne10 * 4, 128);
            kparams->vtcm_size = (int32_t) vtcm_size;
            kparams->vtcm_bias_size = (int32_t) hex_round_up(src2_row_size, 128);
            kparams->n_prefetch = 16;
        } else {
            // DDR fallback removed in upstream PR #29197. Report UNSUPPORTED
            // and let the caller skip HVX for this op.
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            kparams->vtcm_size   = (int32_t)(vtcm_budget + 1);
        }
    }

    // K superblocks (1 outside INT HMX) + K-tile count for the kernel's tile-loop fastdivs
    {
        const uint32_t hmx_n_groups = 1;
        const uint32_t n_k_tiles    = (ne10 > 0) ? ((uint32_t) ne10 / 32u) : 1u;
        kparams->hmx_n_groups       = (int32_t) hmx_n_groups;
        kparams->div_hmx_n_groups   = init_fastdiv_values(hmx_n_groups);
        kparams->div_n_k_tiles      = init_fastdiv_values(n_k_tiles > 0 ? n_k_tiles : 1u);
    }
}

static void ggml_hexagon_precompute_mm_params(
    ggml_hexagon_session * ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    hex_op_desc & op,
    bool is_matmul_id,
    const ggml_tensor * src2
) {
    struct htp_mm_kernel_params * kparams =
        (struct htp_mm_kernel_params *) op.kernel_params;
    memset(kparams, 0, sizeof(*kparams));

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    // F16-lowered activations: solve against the lowered view so the elem-size
    // derivations (res_out_elem_size, act_row_size) match the shipped tensor
    // descriptor. Identity copy when the tag is absent.
    ggml_tensor src1_l;
    ggml_tensor dst_l;
    if (src1 && htp_tensor_is_stored_f16(src1)) {
        src1_l = htp_tensor_lower_f16(src1);
        src1   = &src1_l;
    }
    if (dst && htp_tensor_is_stored_f16(dst)) {
        dst_l = htp_tensor_lower_f16(dst);
        dst   = &dst_l;
    }

    // PR-31071: collapse is host-side; DSP no longer rewrites shapes.
    // Mirror htp_kparams_solve_matmul() and feed the solver the collapsed view.
    ggml_tensor src1_c;
    ggml_tensor dst_c;
    if (!is_matmul_id && src1 && dst && htp_matmul_can_collapse(src0, src1, dst)) {
        src1_c = htp_tensor_collapse_rows(src1);
        dst_c  = htp_tensor_collapse_rows(dst);
        src1   = &src1_c;
        dst    = &dst_c;
    }

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    // weights may be stored in a different format (see set_tensor);
    // select kernels and VTCM layout by the storage type
    int wtype               = ggml_hexagon_weight_dsp_type(src0->type);
    // F32 weights stored as F16 tiles: pick kernels by the storage type like
    // htp-kparams.cpp does (is_tiled && (F32||BF16) -> F16).
    if (wtype == GGML_TYPE_F32 && ggml_hexagon_weight_tiles_in_pool(ctx, src0)) {
        wtype = GGML_TYPE_F16;
    }
    // Raw quantized weights (views over tables, heap mirrors) are not in the
    // tile layout the kernels expect; mirror htp-kparams.cpp which leaves them
    // UNSUPPORTED so the op falls back to CPU.
    if (htp_is_quantized_weight_type((enum ggml_type) wtype) && !ggml_hexagon_weight_tiles_in_pool(ctx, src0)) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }
    // Tiled storage pads K to the tile K (mirrors htp_kparams_solve_mmnx:
    // ne00_padded = is_tiled ? round_up(ne00, tile_k(wtype)) : ne00).
    const bool is_tiled_w   = ggml_hexagon_weight_tiles_in_pool(ctx, src0);
    const int ne00_padded   = is_tiled_w ? (int) hex_round_up((uint32_t) ne00, htp_tensor_get_tile_k(wtype)) : ne00;
    // VTCM has to hold whole 32-row weight tiles, so size for the rounded-up N
    // even when the tensor itself is ragged. Matches dspqueue ne01_tiled.
    const int ne01_padded   = (int) hex_round_up((uint32_t) ne01, 32);
    const int ne11_padded   = (int) hex_round_up((uint32_t) ne11, 32);

    const bool is_batched   = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    // Fused MUL_MAT+ADD: bias/residual slice in VTCM (see upstream
    // ggml_hexagon_precompute_fused_matmul_add_params)
    const size_t src2_size     = src2 ? hex_round_up(ggml_nbytes(src2), 128) : 0;
    const size_t src2_row_size = src2 ? src2->nb[1] : 0;

    const size_t vtcm_budget  = ctx->vtcm_size;

    // Cache key: tensor ptr (unique per weight object) ^ data ptr (stable
    // mempool offset) ^ ne11 (varies for PP batched matmul, fixed for TG).
    // Including src0 tensor ptr avoids mempool-region-reuse collisions: if the
    // mempool is recycled across model loads, the same data ptr may point
    // to a different weight tensor, but src0 will differ.
    // Fused (src2) params are not cached: the cache key has no src2 dimension.
    const uintptr_t cache_key = (uintptr_t) src0 ^ (uintptr_t) src0->data ^ ((uintptr_t) ne11 << 32);
    if (!src2) {
        auto it = ctx->mm_params_cache.find(cache_key);
        if (it != ctx->mm_params_cache.end()) {
            *kparams = it->second;
#if 0 // TEMP-DEBUG: scan-site n_hmx composition (2026-12-03), re-enable when needed
            printf("[MM-HIT] name=%s ne11=%d n_hmx=%u ktype=%u\n",
                   dst->name[0] ? dst->name : "?", (int)ne11,
                   (unsigned)kparams->n_hmx, (unsigned)kparams->kernel_type);
#endif
            return;
        }
    }

    // HMX-first policy: try HMX precomputation if eligible, fall back to HVX.
    bool hmx_enabled = ctx->has_hmx;
    bool hmx_basic = hmx_enabled && ggml_hexagon_matmul_is_hmx_eligible(
            src0, src1, dst, is_matmul_id, is_batched);

    // HMX eligibility diagnostic: categorize why basic check failed
    if (!hmx_enabled) {
        // HMX not available on this SoC; nothing to count
    } else if (hmx_basic) {
        ctx->n_hmx_basic_pass++;
#if 0 // TEMP-DEBUG: identify small_n matmuls (2026-12-03), re-enable when needed
        printf("[MM-PASS] name=%s id=%d ne00=%d ne01=%d ne11=%d ne12=%d\n",
               dst->name[0] ? dst->name : "?", (int)is_matmul_id,
               (int)ne00, (int)ne01, (int)ne11, (int)ne12);
#endif
    } else {
        // Diagnose which condition failed (order matches ggml_hexagon_matmul_is_hmx_eligible)
        if (src0->ne[1] % HTP_TENSOR_TILE_N_ROWS != 0 && is_matmul_id) {
            ctx->n_hmx_basic_fail_ne01++;
        } else if (!ggml_hexagon_is_hmx_weight_type((ggml_type) wtype)) {
            ctx->n_hmx_basic_fail_wtype++;
        } else if (ne00 % (int) htp_tensor_get_tile_k(wtype) != 0) {
            ctx->n_hmx_basic_fail_ne00++;
        } else if (!is_matmul_id && is_batched && wtype != GGML_TYPE_F16) {
            ctx->n_hmx_basic_fail_batched++;
        } else if (src0->nb[0] > src0->nb[1] || src1->nb[0] > src1->nb[1]) {
            ctx->n_hmx_basic_fail_permuted++;
        } else {
            int m = is_matmul_id ? (int)ne12 : (int)ne11;
            if (m <= HTP_MM_HMX_MIN_NROWS) {
                ctx->n_hmx_basic_fail_small_n++;
#if 0 // TEMP-DEBUG: identify small_n matmuls (2026-12-03), re-enable when needed
                printf("[MM-SMALLN] name=%s id=%d ne00=%d ne01=%d ne11=%d ne12=%d m=%d\n",
                       dst->name[0] ? dst->name : "?", (int)is_matmul_id,
                       (int)ne00, (int)ne01, (int)ne11, (int)ne12, m);
#endif
            }
        }
    }

    if (hmx_basic) {
        if (ggml_hexagon_precompute_hmx_mm_params(
                ctx, src0, src1, dst, wtype, ne00_padded, ne01_padded,
                ne02, ne11, ne12, ne11_padded, is_matmul_id, is_batched,
                src2_size, vtcm_budget, kparams)) {
            ctx->n_hmx_vtcm_pass++;
            goto finalize;
        }
        ctx->n_hmx_vtcm_fail++;
    }

    // Fallback to HVX parameter computation
    ggml_hexagon_precompute_hvx_mm_params(
        ctx, src0, src1, dst, wtype,
        ne02, ne03, ne10, ne11, ne12, ne13,
        is_matmul_id, src2_row_size, vtcm_budget, kparams);

finalize:
    kparams->n_hvx    = (uint8_t) ctx->n_threads;
    kparams->div_ne12_ne1 = init_fastdiv_values((uint32_t)(ne12 * ne11));
    kparams->div_ne1      = init_fastdiv_values((uint32_t) ne11);
    kparams->div_ne12     = init_fastdiv_values((uint32_t) ne12);
    kparams->div_r2       = init_fastdiv_values(ne02 > 0 ? (uint32_t)(ne12 / ne02) : 1);
    kparams->div_r3       = init_fastdiv_values(ne03 > 0 ? (uint32_t)(ne13 / ne03) : 1);

    // Cache populated: key includes src0 tensor ptr to avoid mempool-reuse
    // collisions. The cached kparams are valid for the session lifetime
    // because weights are static (never modified after model load).
    if (!src2) {
        ctx->mm_params_cache[cache_key] = *kparams;
    }
}

// A MUL_MAT with GGML_HINT_SRC0_IS_HADAMARD is an FWHT over src1, not a
// real matmul: src0 is only a Hadamard-matrix hint and is never read.
static bool ggml_hexagon_op_mul_mat_use_fwht(const struct ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(dst, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t n = src1->ne[0];
    if (n < 32 || (n & (n - 1)) != 0) {
        return false;
    }

    return src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
           ggml_is_contiguous_rows(src1) && ggml_is_contiguous(dst) &&
           ggml_are_same_shape(src1, dst);
}

// =================================================================================================
//  section-9: backend implementation
// =================================================================================================
static bool ggmlhexagon_supported_mul_mat(const struct ggml_tensor * dst,
                                          ggml_hexagon_session * ctx) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        if (!ggml_hexagon_op_mul_mat_use_fwht(dst)) {
            return false;
        }
        struct htp_unary_kernel_params ukparams;
        return ggmlhexagon_solve_kparams(ctx, dst, &ukparams) != HTP_OP_INVALID;
    }

    const int64_t m                 = src0->ne[1];
    const int64_t k                 = src0->ne[0];
    const int64_t n                 = src1->ne[1];
    const uint32_t src0_rank        = ggml_n_dims(src0);
    const uint32_t src1_rank        = ggml_n_dims(src1);
    GGML_UNUSED(m);
    GGML_UNUSED(k);
    GGML_UNUSED(n);
    GGML_UNUSED(src0_rank);
    GGML_UNUSED(src1_rank);
    GGMLHEXAGON_LOG_DEBUG("MUL_MAT check: m=%lld, n=%lld, k=%lld, src0_rank=%d, src1_rank=%d", (long long)m, (long long)n, (long long)k, src0_rank, src1_rank);

    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }

    if (ggml_prec_get_src(dst, 1) == GGML_PREC_BF16 || ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_F8_E4M3:
        {
            if (src0->ne[0] % ggml_blck_size(src0->type)) {
                return false;
            }

            if (src1->ne[2] != 1 || src1->ne[3] != 1) {
                return false;  // no broadcasting (for now)
            }

            // src0 (weights) must be repacked
            if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
                return false;
            }
            break;
        }

        case GGML_TYPE_BF16:
            if (src0->buffer && !ggml_backend_buffer_is_hexagon_repack(src0->buffer)) {
                return false;
            }
            // fall through
        case GGML_TYPE_F16:
            if (src0->nb[1] < src0->nb[0]) {
                GGMLHEXAGON_LOG_WARN("permuted F16 src0 not supported\n");
                return false;
            }
            if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3]) {
                GGMLHEXAGON_LOG_WARN("src1 broadcasting not supported\n");
                return false;
            }
            break;

        case GGML_TYPE_F32:
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[1] < src0->nb[0]) {
                GGMLHEXAGON_LOG_WARN("permuted F32 src0 not supported\n");
                return false;
            }
            if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3]) {
                GGMLHEXAGON_LOG_WARN("src1 broadcasting not supported\n");
                return false;
            }
            break;

        default:
            return false;
    }

    // Model-load probe: llama-model-loader weight_buft_supported (and
    // llama-model.cpp buft_supported) attach a temporary zero-size dummy
    // buffer and call supports_op to pick the weight's buffer type. The
    // weight has no data yet, so tiling/pool state is unknowable; the probe
    // only needs the static gates above (and the repack-buft gate) to decide
    // placement. Dispatch validity is re-checked per graph where data state
    // is real. Rejecting here would route the weight to the CPU buffer
    // permanently (and it can never come back).
    if (src0->data == nullptr) {
        return true;
    }

    // Precompute kernel params to get the actual VTCM size
    hex_op_desc tmp_op;
    memset(&tmp_op, 0, sizeof(tmp_op));
    tmp_op.opcode = dst->op;
    bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
    ggml_hexagon_precompute_mm_params(ctx, dst->src[0], dst->src[1], dst, tmp_op, is_matmul_id, NULL);
    const struct htp_mm_kernel_params * kparams =
        (const struct htp_mm_kernel_params *)tmp_op.kernel_params;

    // Mirror htp_kparams_solve_mmnx's return-false on UNSUPPORTED: raw
    // quantized weights (gather tables, views) must fall back to CPU. Accepting
    // here ships ktype=0 to the NPU where entry.c's build_mm_kernel_params
    // assumes tiled quantized layout and silently corrupts the result.
    if (kparams->kernel_type == HTP_MM_KERNEL_UNSUPPORTED) {
        return false;
    }

    const size_t vtcm_budget = ctx->vtcm_size;
    if ((size_t)kparams->vtcm_size > vtcm_budget) {
        GGMLHEXAGON_LOG_ALWAYS("MUL_MAT VTCM too small: needed=%d budget=%zu\n",
                               kparams->vtcm_size, vtcm_budget);
        return false;
    }

    return true;
}

static bool ggmlhexagon_supported_flash_attn(
    const ggml_hexagon_session * ctx, const struct ggml_tensor * dst) {
    const struct ggml_tensor * q     = dst->src[0];
    const struct ggml_tensor * k     = dst->src[1];
    const struct ggml_tensor * v     = dst->src[2];
    const struct ggml_tensor * mask  = dst->src[3];
    const struct ggml_tensor * sinks = dst->src[4];

    if (!q || !k || !v) {
        return false;
    }
    if ((q->type != GGML_TYPE_F16 && q->type != GGML_TYPE_F32) ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (mask && mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (sinks && sinks->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    struct htp_fa_kernel_params kparams;
    if (ggmlhexagon_solve_kparams(ctx, dst, &kparams) == HTP_OP_INVALID) {
        return false;
    }
    // WORKAROUND (2026-10-25): upstream FA kernel has a NULL+offset crash
    // (Bad VA 0x1D80/0x2080 at op_flash_attn_ext+0x828) in both HMX and HVX
    // paths for DK<=128. The exact faulting instruction is inside LTO-inlined
    // shared-kernel code and cannot be patched per the stop-loss rule.
    // Reject all FA on the NPU for DK<=128; fall back to CPU.
    // gemma4-e2b (DK=256) is unaffected. Revisit if upstream fixes the bug.
    if (mask && q->ne[0] <= 128) {
        GGMLHEXAGON_LOG_ALWAYS("flash_attn_ext: masked FA DK=%lld rejected (upstream FA NULL-offset bug), falling back to CPU",
                               (long long) q->ne[0]);
        return false;
    }
    return true;
}

// Function pointer table for ggmlhexagon_can_handle_op_through_cdsp.
// Replaces the large switch statement with individual validator functions
// indexed by GGML_OP. Each validator receives the Hexagon context and the
// op tensor; returns true if the NPU can handle the op.
typedef bool (*hexagon_op_validator_t)(ggml_hexagon_session * ctx, const ggml_tensor * op);

// Binary element-wise ops: ADD, SUB, MUL, DIV
static bool hexagon_validate_binary_op(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op;
    if (src0->type == GGML_TYPE_F32) {
        if (!src1 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)
            return false;
    } else if (src0->type == GGML_TYPE_F16) {
        if (!src1 || src1->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F16)
            return false;
    } else {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) return false;
    if (!ggml_can_repeat(src1, src0) || ggml_is_permuted(src1))
        return false;

    // Pre-check via the shared solver so validate and dispatch agree.
    struct htp_binary_kernel_params dummy_kp;
    return ggmlhexagon_solve_kparams(ctx, op, &dummy_kp) != HTP_OP_INVALID;
}

static bool hexagon_validate_mul_mat(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    return ggmlhexagon_supported_mul_mat(op, ctx);
}

static bool hexagon_validate_rms_norm(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32)
        return false;
    // Accept non-contiguous views (Qwen3Next per-head reshape)
    if (src0->nb[0] != sizeof(float))
        return false;
    return true;
}

// Common validator for unary-family ops (NORM, L2_NORM, SCALE, CLAMP,
// LEAKY_RELU, SQR, SQRT, LOG, ...).  Mirrors ggml_hexagon_supported_unary()
// in ggml-hexagon.cpp: F32/F16, same shape, contiguous dst.
static bool ggml_hexagon_supported_unary(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != src0->type) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0)) {
        return false;
    }

    // DIAGNOSTIC: reject SCALE on wide rows (e.g. the final-logit softcap on
    // [n_vocab, M], n_vocab > 65536). Those rows exceed the unary VTCM row
    // budget and fall through to the col_tile/tiled path, the prime suspect for
    // the MUL_MAT+SCALE corruption. Narrow-row SCALE sites stay on the NPU.
    // DISABLED while the tiled-path probe runs (we need the buggy path live).
    if (0 && op->op == GGML_OP_SCALE && src0->ne[0] > 65536) {
        return false;
    }

    // F16 device kernels only cover this explicit whitelist (must stay in sync with
    // the is_f16 whitelist in execute_op_unary(), unary-ops.c).
    if (src0->type == GGML_TYPE_F16) {
        switch (op->op) {
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SCALE:
            case GGML_OP_CLAMP:
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
                break;
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(op) != GGML_UNARY_OP_ABS &&
                    ggml_get_unary_op(op) != GGML_UNARY_OP_STEP) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    // dst must be contiguous; src0 may be non-contiguous
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    // VTCM-layout fit gate: the solver builds the same layout the DSP will
    // (htp_collapse_dims included) and fails when it cannot fit the VTCM.
    // Reject here so the op falls back to CPU; a validator/execute disagreement
    // would otherwise skip the node at batch-build time and leave its dst
    // unwritten. This is the CPU-fallback half of the overflow guard - the
    // in-kernel half is execute_op_unary's L.total_bytes check.
    {
        htp_opnode tmp(htp_op_remap(op), op);
        if (!htp_kparams_solve(ctx, tmp)) {
            return false;
        }
    }

    return true;
}

static bool hexagon_validate_rope(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * src2 = op->src[2];
    const ggml_tensor * dst  = op;

    // match htp_kparams_solve_rope: truncate=false RoPE is not supported on HTP
    if (!ggml_rope_get_truncate(op)) {
        return false;
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    const bool is_f32 = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const bool is_f16 = (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16);
    if ((!is_f32 && !is_f16) || src1->type != GGML_TYPE_I32) {
        return false;
    }

    if (src0->ne[0] <= 0) {
        return false;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    if (src0_nrows == 0) {
        return false;
    }

    const int32_t * op_params = &op->op_params[0];
    const int n_dims = op_params[1];
    const int mode   = op_params[2];
    const int n_offs = op_params[15];

    if (n_dims < 0 || n_dims % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset: HVX kernels need a VLEN-aligned window start (32 f32 elems)
    if (n_offs < 0 || (n_offs % 32 != 0) || (n_offs + n_dims > src0->ne[0])) {
        return false;
    }

    float freq_base;
    memcpy(&freq_base, op_params + 5, sizeof(float));
    if (freq_base < 0.0f) {
        return false;
    }

    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_VISION &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;

    // n_dims == ne0/2, so the rotation spans the full row
    if (mode == GGML_ROPE_TYPE_VISION) {
        if (n_dims != (int) (src0->ne[0] / 2) || n_offs != 0) {
            return false;
        }
    }

    if (is_mrope) {
        const int32_t * sections = op_params + 11;
        if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
            return false;
        }
    }

    const int64_t min_pos_len = (is_mrope || mode == GGML_ROPE_TYPE_VISION) ? src0->ne[2] * 4 : src0->ne[2];
    if (src1->ne[0] < min_pos_len || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
            return false;
        }
        if (src2->ne[0] < (n_dims / 2)) {
            return false;
        }
    }

    // src0/dst elements within a row must be contiguous (nb[0] == elem_size).
    // nb[1] may exceed ne[0]*elem_size when the tensor is a strided view of a larger one
    const size_t elem_size = is_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
    if (src0->nb[0] != elem_size || dst->nb[0] != elem_size) {
        return false;
    }
    if (src0->nb[1] < src0->ne[0] * elem_size || dst->nb[1] < dst->ne[0] * elem_size) {
        return false;
    }

    const uint32_t n_hvx = (std::min)((uint32_t) ctx->n_hvx, src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;
    const size_t vtcm_budget = ctx->vtcm_size;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], elem_size, n_hvx, n_freq_factors);
    if (layout.total_bytes > vtcm_budget) {
        return false;
    }

    return true;
}

static bool hexagon_validate_soft_max(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * src2 = op->src[2];
    const ggml_tensor * dst  = op;

    // match htp_kparams_solve_softmax gates
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (dst->type  != GGML_TYPE_F32 && dst->type  != GGML_TYPE_F16)) {
        return false;
    }
    if (src0->ne[2] > 512) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 ||
            src2->ne[0] != src0->ne[2] ||
            src2->ne[1] != 1 || src2->ne[2] != 1 || src2->ne[3] != 1 ||
            !ggml_is_contiguous(src2)) {
            return false;
        }
    }

    if (src1) {
        if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
            return false;
        }
        if (src0->ne[0] != src1->ne[0]) {
            return false;
        }
        if (src1->ne[1] < src0->ne[1]) {
            return false;
        }
        if (src0->ne[2] % src1->ne[2] != 0) {
            return false;
        }
        if (src0->ne[3] % src1->ne[3] != 0) {
            return false;
        }
    }

    if (src1) {
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
            return false;
        }
    } else {
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
            return false;
        }
    }

    return true;
}

static bool hexagon_validate_glu(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)
        return false;
    if (!ggml_is_contiguous_1(src0) || !ggml_is_contiguous(dst))
        return false;

    if (src1) {
        if (src1->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_are_same_shape(src0, src1)) {
            return false;
        }
        if (!ggml_is_contiguous_1(src1)) {
            return false;
        }
    }

    const int glu_op = (int)op->op_params[0];
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
        case GGML_GLU_OP_SWIGLU_OAI:
        case GGML_GLU_OP_SWIGLU_CLAMP:
        case GGML_GLU_OP_GEGLU:
        case GGML_GLU_OP_GEGLU_QUICK:
        case GGML_GLU_OP_GEGLU_ERF:
        case GGML_GLU_OP_REGLU:
            return true;
        default:
            return false;
    }
}

static bool hexagon_validate_cpy(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 &&
        src0->type != GGML_TYPE_I32) return false;
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 &&
        dst->type != GGML_TYPE_I32) return false;

    const bool is_scalar  = (ggml_nelements(src0) == 1 && ggml_nelements(dst) == 1);
    const bool sametype   = (src0->type == dst->type);
    const bool transposed = !is_scalar && (ggml_is_transposed(src0) || ggml_is_transposed(dst));
    const bool sameshape  = is_scalar || (!transposed && ggml_are_same_shape(src0, dst));

    if (src0->type == GGML_TYPE_I32 || dst->type == GGML_TYPE_I32) {
        if (!sameshape) return false;
        if (sametype) return true;
        if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
            (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32)) {
            return true;
        }
        return false;
    }

    // can handle any shape and any same-type (pretty slow if reshaping is required)
    if (sametype) return true;

    // cannot handle re-shaping and type conversion at the same time
    if (!sameshape) return false;

    struct htp_copy_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_get_rows(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op;

    const ggml_tensor * src0_base = src0->view_src ? src0->view_src : src0;
    const bool is_repack_type = ggml_hexagon_is_repack_type(src0->type);

    // Match htp_kparams_solve_repeat_get_rows's type acceptance exactly: a
    // looser validator ships un-filled kparams, a stricter one silently
    // forfeits the capability (e.g. Q5_K gather tables).
    if (src0->type != GGML_TYPE_F32  && src0->type != GGML_TYPE_F16  && src0->type != GGML_TYPE_BF16 &&
        src0->type != GGML_TYPE_I32  && src0->type != GGML_TYPE_Q1_0 && src0->type != GGML_TYPE_Q2_0 &&
        src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q8_0 &&
        src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }

    // Views cannot address tile-shuffled storage: t->extra flags do not
    // propagate to views, so the solver would pick the flat kernel over tiled
    // bytes. Reject unless the view's root is raw (data state, not buffer type).
    if (src0->view_src && (is_repack_type || ggml_hexagon_tensor_is_tiled(src0_base))) {
        return false;
    }

    if (src0->type != dst->type && src0->ne[0] < 32) {
        return false;
    }

    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
        (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || src0->ne[0] % QK_K)) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    if (src0->type == dst->type) {
        if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_F16) {
            return false;
        }
    } else if (src0->type == GGML_TYPE_I32) {
        return false;
    } else if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    // Empty recurrent-state gathers are skipped at execution; do not split the graph for them.
    if (ggml_is_empty(op)) {
        return true;
    }

    struct htp_get_rows_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_set_rows(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op->src[2] ? op->src[2] : op;

    if (dst->type == GGML_TYPE_Q8_0 && src0->ne[0] < 32) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32)
        return false;

    if (!src1 || (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64))
        return false;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_Q8_0)
        return false;

    return true;
}

static bool hexagon_validate_sum_rows(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32)
        return false;
    if (dst->type != GGML_TYPE_F32)
        return false;

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst))
        return false;

    return true;
}

static bool hexagon_validate_cont(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    // CONT is same-type only and supports F32, F16, and I32.
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 &&
        src0->type != GGML_TYPE_I32)
        return false;
    struct htp_copy_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_concat(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    int dim = ((const int32_t *) op->op_params)[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * src = op->src[i];
        if (!src) {
            continue;
        }
        if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_I32 && src->type != GGML_TYPE_F16) {
            return false;
        }
    }

    struct htp_concat_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_repeat(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) return false;

    if (src0->type != dst->type) return false;

    if (dst->ne[0] % src0->ne[0] != 0) return false;
    if (dst->ne[1] % src0->ne[1] != 0) return false;
    if (dst->ne[2] % src0->ne[2] != 0) return false;
    if (dst->ne[3] % src0->ne[3] != 0) return false;

    if (ggml_is_transposed(src0) || ggml_is_transposed(dst)) return false;

    return true;
}

static bool hexagon_validate_cumsum(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)
        return false;

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst))
        return false;

    return true;
}

static bool hexagon_validate_diag(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)
        return false;

    // Input must have ne[1] == 1 (vector input)
    if (src0->ne[1] != 1)
        return false;

    // Output must be square in first two dimensions
    if (dst->ne[0] != dst->ne[1] || dst->ne[0] != src0->ne[0])
        return false;

    return true;
}


static bool hexagon_validate_argsort(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows = (uint32_t)(src0->ne[1] * src0->ne[2] * src0->ne[3]);
    const uint32_t n_hvx_max = ctx->n_hvx > 0 ? (uint32_t) ctx->n_hvx : 4;
    const size_t vtcm_budget = ctx->socinfo.vtcm_size_in_mb > 0
        ? ctx->vtcm_size
        : (8 * 1024 * 1024);

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, (uint32_t) src0->ne[0], total_rows,
                               (uint32_t) dst->ne[0], n_hvx_max, vtcm_budget, false)) {
        return false;
    }

    return true;
}

static bool hexagon_validate_top_k(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0]; // values
    const ggml_tensor * dst  = op;         // indices

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows = (uint32_t)(src0->ne[1] * src0->ne[2] * src0->ne[3]);
    const uint32_t n_hvx_max = ctx->n_hvx > 0 ? (uint32_t) ctx->n_hvx : 4;
    const size_t vtcm_budget = ctx->socinfo.vtcm_size_in_mb > 0
        ? ctx->vtcm_size
        : (8 * 1024 * 1024);

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, (uint32_t) src0->ne[0], total_rows,
                               (uint32_t) dst->ne[0], n_hvx_max, vtcm_budget, true)) {
        return false;
    }

    return true;
}

static bool hexagon_validate_sum(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;
}

static bool hexagon_validate_argmax(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;
}

static bool hexagon_validate_pad(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)
        return false;

    return true;
}

static bool hexagon_validate_im2col(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;
    // F32 image -> F16/F32 columns only
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
}

static bool hexagon_validate_im2col_3d(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_im2col_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

// Qwen3.5-2B delta net: offload conv1d to avoid cgraph split

static bool hexagon_validate_ssm_conv(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int d_conv  = src1->ne[0];
    const int d_inner = src0->ne[1];
    const int n_t     = dst->ne[1];
    const int n_s     = dst->ne[2];

    if (src0->ne[0] != d_conv - 1 + n_t || src0->ne[1] != d_inner || src0->ne[2] != n_s) {
        return false;
    }
    if (src1->ne[0] != d_conv || src1->ne[1] != d_inner) {
        return false;
    }
    if (dst->ne[0] != d_inner || dst->ne[1] != n_t || dst->ne[2] != n_s) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] != src0->ne[0] * sizeof(float) || src1->nb[1] != src1->ne[0] * sizeof(float)) {
        return false;
    }

    // Pre-check via the shared solver so validate and dispatch agree.
    struct htp_ssm_conv_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

// Qwen3.5-2B delta net: offload solve_tri to avoid cgraph split
static bool hexagon_validate_solve_tri(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0]; // A
    const ggml_tensor * src1 = op->src[1]; // B
    const ggml_tensor * dst  = op;         // X
    if (!src0 || !src1) return false;
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] != src0->ne[1]) return false;          // A must be square
    if (src0->ne[1] != src1->ne[1]) return false;          // A.rows == B.rows
    if (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3]) return false;
    if (dst->ne[0] != src1->ne[0] || dst->ne[1] != src1->ne[1] ||
        dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }
    return true;
}

static bool hexagon_validate_tri(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) return false;
    if (dst->type  != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(src0, dst)) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) return false;

    return true;
}

static bool hexagon_validate_fill(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16)
        return false;
    return true;
}

static bool hexagon_validate_roll(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    GGML_UNUSED(ctx);
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    if (src0->nb[0] != ggml_type_size(src0->type) || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }

    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    return true;
}


static bool ggml_hexagon_pool_shape_fits(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst
) {
    return ggml_nbytes(src0) <= UINT32_MAX - 256 && ggml_nbytes(dst) <= UINT32_MAX - 256;
}


static bool hexagon_validate_pool_2d(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const int32_t * params = op->op_params;

    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!ggml_hexagon_pool_shape_fits(src0, op)) {
        return false;
    }

    const int32_t kernel_x = params[1];
    const int32_t kernel_y = params[2];
    const int32_t stride_x = params[3];
    const int32_t stride_y = params[4];
    const int32_t pad_x    = params[5];
    const int32_t pad_y    = params[6];

    // Keep invalid parameters on CPU, avoiding unsafe unsigned values in HTP.
    if (kernel_x <= 0 || kernel_y <= 0 || stride_x <= 0 || stride_y <= 0 ||
        pad_x < 0 || pad_y < 0) {
        return false;
    }

    const uint32_t planes = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const uint32_t n_hvx = (std::min)((uint32_t) ctx->n_hvx, planes > 0 ? planes : 1);

    const size_t vtcm_budget = ctx->vtcm_size;
    struct htp_pool_vtcm_layout layout;
    return htp_pool_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1],
                                 (uint32_t) op->ne[0], (uint32_t) op->ne[1],
                                 n_hvx, vtcm_budget);
}

static bool hexagon_validate_pool_1d(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const int32_t * params = op->op_params;

    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!ggml_hexagon_pool_shape_fits(src0, op)) {
        return false;
    }

    const int32_t kernel = params[1];
    const int32_t stride = params[2];
    const int32_t pad    = params[3];
    if (kernel <= 0 || stride <= 0 || pad < 0) {
        return false;
    }

    const uint32_t planes = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    const uint32_t n_hvx = (std::min)((uint32_t) ctx->n_hvx, planes > 0 ? planes : 1);

    const size_t vtcm_budget = ctx->vtcm_size;
    struct htp_pool_vtcm_layout layout;
    return htp_pool_solve_layout(&layout, (uint32_t) src0->ne[0], 1, (uint32_t) op->ne[0], 1, n_hvx, vtcm_budget);
}

static bool hexagon_validate_flash_attn(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    return ggmlhexagon_supported_flash_attn(ctx, op);
}

static bool hexagon_validate_gated_delta_net(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_gdn_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_conv_2d(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_conv2d_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_conv_2d_dw(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_conv2d_dw_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

// UPSCALE is routed through the htp_opnode path in htp_kparams_solve, which
// copies the full kernel_params blob, so the buffer must be that size.
static bool hexagon_validate_upscale(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    int32_t kparams[HTP_OP_MAX_KERN_PARAMS];
    return ggmlhexagon_solve_kparams(ctx, op, kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_conv_3d(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_conv2d_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_top_k_mask(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_top_k_mask_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_dsv4_hc_pre(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_dsv4_hc_pre_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_dsv4_hc_post(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_dsv4_hc_post_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_dsv4_hc_comb(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_dsv4_hc_comb_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_lightning_indexer(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_lid_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_ssm_scan(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_ssm_scan_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

static bool hexagon_validate_timestep_embedding(ggml_hexagon_session * ctx, const ggml_tensor * op) {
    struct htp_timestep_kernel_params kparams;
    return ggmlhexagon_solve_kparams(ctx, op, &kparams) != HTP_OP_INVALID;
}

// Static lookup table: one validator per GGML_OP, indexed by op_tensor->op.
// NULL entries mean "not supported on NPU" (returns false).
// Initialized once at first call via init_op_validators().
static hexagon_op_validator_t s_op_validators[GGML_OP_COUNT];

static void init_op_validators(void) {
    static bool s_initialized = false;
    if (s_initialized) return;
    s_initialized = true;

    s_op_validators[GGML_OP_ADD]            = hexagon_validate_binary_op;
    s_op_validators[GGML_OP_SUB]            = hexagon_validate_binary_op;
    s_op_validators[GGML_OP_MUL]            = hexagon_validate_binary_op;
    s_op_validators[GGML_OP_DIV]            = hexagon_validate_binary_op;

    s_op_validators[GGML_OP_MUL_MAT]        = hexagon_validate_mul_mat;
    s_op_validators[GGML_OP_MUL_MAT_ID]     = hexagon_validate_mul_mat;

    // unary-family: NORM, L2_NORM, RMS_NORM, SCALE, CLAMP, LEAKY_RELU
    // (mirrors the ggml_backend_hexagon_device_supports_op grouping)
    s_op_validators[GGML_OP_NORM]           = ggml_hexagon_supported_unary;
    s_op_validators[GGML_OP_L2_NORM]        = ggml_hexagon_supported_unary;
    // RMS_NORM: stricter than ggml_hexagon_supported_unary – F32 only,
    // accepts non-contiguous views (Qwen3Next per-head reshape).
    s_op_validators[GGML_OP_RMS_NORM]       = hexagon_validate_rms_norm;
    s_op_validators[GGML_OP_SCALE]          = ggml_hexagon_supported_unary;
    s_op_validators[GGML_OP_CLAMP]          = ggml_hexagon_supported_unary;
    s_op_validators[GGML_OP_LEAKY_RELU]     = ggml_hexagon_supported_unary;

    // unary-family: SQR, SQRT, LOG
    s_op_validators[GGML_OP_SQR]            = ggml_hexagon_supported_unary;
    s_op_validators[GGML_OP_SQRT]           = ggml_hexagon_supported_unary;
    s_op_validators[GGML_OP_LOG]            = ggml_hexagon_supported_unary;

    // GGML_OP_UNARY sub-ops (NEG, TANH, SIGMOID, EXP, SOFTPLUS, ABS, RELU, ...)
    s_op_validators[GGML_OP_UNARY]          = ggml_hexagon_supported_unary;

    s_op_validators[GGML_OP_ROPE]           = hexagon_validate_rope;
    s_op_validators[GGML_OP_SOFT_MAX]       = hexagon_validate_soft_max;
    s_op_validators[GGML_OP_GLU]            = hexagon_validate_glu;
    s_op_validators[GGML_OP_CPY]            = hexagon_validate_cpy;
    s_op_validators[GGML_OP_GET_ROWS]       = hexagon_validate_get_rows;
    s_op_validators[GGML_OP_SET_ROWS]       = hexagon_validate_set_rows;
    s_op_validators[GGML_OP_SUM]            = hexagon_validate_sum;
    s_op_validators[GGML_OP_SUM_ROWS]       = hexagon_validate_sum_rows;
    s_op_validators[GGML_OP_SSM_CONV]       = hexagon_validate_ssm_conv;
    s_op_validators[GGML_OP_CONT]           = hexagon_validate_cont;
    s_op_validators[GGML_OP_DUP]            = hexagon_validate_cont;
    s_op_validators[GGML_OP_CONCAT]         = hexagon_validate_concat;
    s_op_validators[GGML_OP_REPEAT]         = hexagon_validate_repeat;
    s_op_validators[GGML_OP_CUMSUM]         = hexagon_validate_cumsum;
    s_op_validators[GGML_OP_DIAG]           = hexagon_validate_diag;
    s_op_validators[GGML_OP_ARGSORT]        = hexagon_validate_argsort;
    s_op_validators[GGML_OP_TOP_K]          = hexagon_validate_top_k;
    s_op_validators[GGML_OP_ARGMAX]         = hexagon_validate_argmax;
    s_op_validators[GGML_OP_PAD]            = hexagon_validate_pad;
    s_op_validators[GGML_OP_IM2COL]         = hexagon_validate_im2col;
    s_op_validators[GGML_OP_IM2COL_3D]      = hexagon_validate_im2col_3d;
    s_op_validators[GGML_OP_CONV_2D]        = hexagon_validate_conv_2d;
    s_op_validators[GGML_OP_CONV_2D_DW]     = hexagon_validate_conv_2d_dw;
    s_op_validators[GGML_OP_GATED_DELTA_NET]= hexagon_validate_gated_delta_net;
    s_op_validators[GGML_OP_TRI]            = hexagon_validate_tri;
    s_op_validators[GGML_OP_SOLVE_TRI]      = hexagon_validate_solve_tri;
    s_op_validators[GGML_OP_FILL]           = hexagon_validate_fill;
    s_op_validators[GGML_OP_ROLL]           = hexagon_validate_roll;
    s_op_validators[GGML_OP_UPSCALE]        = hexagon_validate_upscale;
    s_op_validators[GGML_OP_CONV_3D]        = hexagon_validate_conv_3d;
    s_op_validators[GGML_OP_TOP_K_MASK]     = hexagon_validate_top_k_mask;
    s_op_validators[GGML_OP_DSV4_HC_PRE]    = hexagon_validate_dsv4_hc_pre;
    s_op_validators[GGML_OP_DSV4_HC_POST]   = hexagon_validate_dsv4_hc_post;
    s_op_validators[GGML_OP_DSV4_HC_COMB]   = hexagon_validate_dsv4_hc_comb;
    s_op_validators[GGML_OP_LIGHTNING_INDEXER] = hexagon_validate_lightning_indexer;
    s_op_validators[GGML_OP_SSM_SCAN]          = hexagon_validate_ssm_scan;
    s_op_validators[GGML_OP_TIMESTEP_EMBEDDING] = hexagon_validate_timestep_embedding;
    s_op_validators[GGML_OP_POOL_2D]        = hexagon_validate_pool_2d;
    s_op_validators[GGML_OP_POOL_1D]        = hexagon_validate_pool_1d;
    s_op_validators[GGML_OP_FLASH_ATTN_EXT] = hexagon_validate_flash_attn;
}

static bool ggmlhexagon_can_handle_op_through_cdsp(ggml_backend_dev_t dev, const struct ggml_tensor * op_tensor) {
    if (ggmlhexagon_is_metadata_op(op_tensor->op)) {
        return true;
    }

    // scaled quants (fp8/nvfp4 sidecars) are not supported on this backend yet;
    // mirror ggml-hexagon.cpp device_supports_op so they fall back to CPU.
    if (ggml_get_src_scale(op_tensor, 0)) {
        return false;
    }

    if (!ggmlhexagon_op_is_enabled(op_tensor->op)) {
        return false;
    }

    if (!ggmlhexagon_is_op_on_device(dev, op_tensor)) {
        return false;
    }

    init_op_validators();

    ggml_hexagon_session * ctx = (ggml_hexagon_session *)dev->context;
    hexagon_op_validator_t validator = s_op_validators[op_tensor->op];
    if (validator) {
        const bool ok = validator(ctx, op_tensor);
        if (!ok && 1 == g_hexagon_appcfg.dump_debug_info) {
            GGMLHEXAGON_LOG_ALWAYS("[HEX-VAL] REJECT ggml_op=%s ne=[%lld,%lld,%lld,%lld]",
                ggml_op_name(op_tensor->op),
                (long long)op_tensor->ne[0], (long long)op_tensor->ne[1],
                (long long)op_tensor->ne[2], (long long)op_tensor->ne[3]);
        }
        return ok;
    }
    return false;
}

struct ggml_backend_hexagon_buffer_context {
    ~ggml_backend_hexagon_buffer_context() {
        if (buffer) {
            if (is_mempool_buffer) {
                if (backend_ctx && backend_ctx->rpc_mempool) {
                    // Mark the mempool region as free so it can be reused
                    const char * buf_ptr = (const char *)buffer;
                    const char * pool_base = (const char *)backend_ctx->rpc_mempool;
                    if (buf_ptr >= pool_base && buf_ptr < pool_base + (ptrdiff_t)backend_ctx->rpc_mempool_len) {
                        size_t buf_offset = (size_t)(buf_ptr - pool_base);
                        for (size_t ri = 0; ri < backend_ctx->ion_regions.size(); ri++) {
                            auto & r = backend_ctx->ion_regions[ri];
                            if (r.in_use && r.offset == buf_offset) {
                                r.in_use = false;
                                GGMLHEXAGON_LOG_ALWAYS("[FREE] device=%d region offset=%zu size=%zu",
                                                      backend_ctx->device, r.offset, r.size);
                                // Coalesce with adjacent free regions to reduce external fragmentation
                                // 1) Merge with next region if free and contiguous
                                if (ri + 1 < backend_ctx->ion_regions.size()) {
                                    auto & next = backend_ctx->ion_regions[ri + 1];
                                    if (!next.in_use && r.offset + r.size == next.offset) {
                                        GGMLHEXAGON_LOG_ALWAYS("[FREE] device=%d merge-next: offset=%zu size=%zu + offset=%zu size=%zu -> size=%zu",
                                                              backend_ctx->device, r.offset, r.size, next.offset, next.size, r.size + next.size);
                                        r.size += next.size;
                                        backend_ctx->ion_regions.erase(
                                            backend_ctx->ion_regions.begin() + ri + 1);
                                    }
                                }
                                // 2) Merge with previous region if free and contiguous
                                if (ri > 0) {
                                    auto & prev = backend_ctx->ion_regions[ri - 1];
                                    if (!prev.in_use && prev.offset + prev.size == r.offset) {
                                        GGMLHEXAGON_LOG_ALWAYS("[FREE] device=%d merge-prev: offset=%zu size=%zu + offset=%zu size=%zu -> size=%zu",
                                                              backend_ctx->device, prev.offset, prev.size, r.offset, r.size, prev.size + r.size);
                                        prev.size += r.size;
                                        backend_ctx->ion_regions.erase(
                                            backend_ctx->ion_regions.begin() + ri);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            } else {
                GGMLHEXAGON_LOG_ALWAYS("it shouldn't come here");
                GGML_ABORT("it shouldn't come here");
            }
        }
    }

    void * buffer       = nullptr;
    size_t buffer_size  = 0;
    bool   is_mempool_buffer= false;

    struct ggml_hexagon_session * backend_ctx = nullptr;
};

// set_tensor stores raw bytes; the pre-Phase-2 repack pass in
// graph_compute_batch tiles the matmul weights and marks them with
// HTP_TENSOR_TILED (mirrors dspqueue's set_tensor + graph_repack split).
static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                               ggml_tensor * tensor, const void * data,
                                               size_t offset, size_t size) {
    ggml_hexagon_session * hctx        = (ggml_hexagon_session *)buffer->buft->context;
    bool is_repack                             = ggml_backend_buffer_is_hexagon_repack(buffer);
    if (is_repack) {
        GGMLHEXAGON_LOG_DEBUG("[SET_TENSOR] #%llu name=%s type=%d(%s) ne=[%d,%d,%d,%d] nbytes=%zu is_repack=%d offset=%zu size=%zu\n",
                               (unsigned long long)hctx->set_tensor_call_count, tensor->name, (int)tensor->type, ggml_type_name(tensor->type),
                               (int)tensor->ne[0], (int)tensor->ne[1], (int)tensor->ne[2], (int)tensor->ne[3],
                               ggml_nbytes(tensor), (int)is_repack, offset, size);
    }
    hctx->set_tensor_call_count++;

    // Track max layer index from the last contiguous digit run in tensor name.
    // One-time cost per tensor during model load, never in graph_compute hot path.
    if (tensor->name[0] != '\0') {
        const char * name = tensor->name;
        size_t name_len = strlen(name);
        // find end of last contiguous digit run
        const char * digit_end = nullptr;
        for (size_t i = name_len; i > 0; --i) {
            if (name[i - 1] >= '0' && name[i - 1] <= '9') {
                digit_end = name + i;
                break;
            }
        }
        if (digit_end) {
            // walk back to find start of digit run
            const char * digit_start = digit_end;
            while (digit_start > name && *(digit_start - 1) >= '0' && *(digit_start - 1) <= '9') {
                --digit_start;
            }
            char * parse_end = nullptr;
            long idx = strtol(digit_start, &parse_end, 10);
            if (parse_end == digit_end && idx >= 0) {
                ggml_hexagon_session * ctx = (ggml_hexagon_session *) buffer->buft->context;
                if ((uint32_t)idx > ctx->max_layer_idx_seen) {
                    ctx->max_layer_idx_seen = (uint32_t)idx;
                }
            }
        }
    }

    // Weight layout contract (mirrors dspqueue): set_tensor stores raw bytes;
    // the pre-Phase-2 repack pass tiles matmul weights and marks them via the
    // HTP_TENSOR_TILED flag. Views and gather-only tables stay raw with raw
    // descriptors. A write to an already-repacked tensor re-packs it.
    if ((ggml_hexagon_tensor_get_flags(tensor) & HTP_TENSOR_TILED) &&
        offset == 0 && size == ggml_nbytes(tensor)) {
        GGMLHEXAGON_LOG_DEBUG("repack-update");
        htp_repack_tensor_tiled(tensor, data, size);
    } else {
        GGMLHEXAGON_LOG_DEBUG("[SET_TENSOR] #%llu name=%s type=%d(%s) ne=[%d,%d,%d,%d] nbytes=%zu is_repack=%d offset=%zu size=%zu\n",
                               (unsigned long long)hctx->set_tensor_call_count, tensor->name, (int)tensor->type, ggml_type_name(tensor->type),
                               (int)tensor->ne[0], (int)tensor->ne[1], (int)tensor->ne[2], (int)tensor->ne[3],
                               ggml_nbytes(tensor), (int)is_repack, offset, size);
        memcpy((char *)tensor->data + offset, data, size);
    }

    // Invalidate the weight mirror cache entry for this tensor. Runtime weight
    // updates (e.g. LoRA) overwrite the host buffer; without this the next
    // graph_compute would reuse the stale cached mirror offset and read old data.
    //
    // We mark the entry dirty (rather than erasing it) so the next
    // graph_compute re-copies the updated host data into the SAME persistent
    // mirror region. Erasing would orphan the old region: persistent regions
    // are never reclaimed by the end-of-call bump-pointer rollback, so each
    // runtime update would leak one mirror_size until the pool is exhausted.
    //
    // Walk to the root tensor: cache keys are root->data, and a view tensor
    // shares its root's mirror region.
    ggml_tensor * root = tensor;
    while (root->view_src) {
        root = root->view_src;
    }
    auto wm_it = hctx->weight_mirror_cache.find(root->data);
    if (wm_it != hctx->weight_mirror_cache.end()) {
        wm_it->second.dirty = true;
    }
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                               const ggml_tensor * tensor,
                                               void * data, size_t offset, size_t size) {
    GGMLHEXAGON_LOG_DEBUG("enter %s", __FUNCTION__);
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
    // Un-repack tiled layout back to canonical GGML format only when the
    // tensor was repacked (same flag Phase 6 sets).
    if ((ggml_hexagon_tensor_get_flags(tensor) & HTP_TENSOR_TILED) &&
        size == ggml_nbytes(tensor)) {
        // Share upstream's unpack (htp-repack.cpp) so pack/unpack cannot
        // drift apart; it covers every repack type.
        GGMLHEXAGON_LOG_DEBUG("unpack");
        htp_unpack_tensor_tiled(data, tensor, offset, size);
        return;
    }
    memcpy(data, (const char *)tensor->data + offset, size);
    GGML_UNUSED(buffer);
}

static void ggml_backend_hexagon_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                                  struct ggml_tensor * tensor,
                                                  uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memset((char *)tensor->data + offset, value, size);
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                               const struct ggml_tensor * src,
                                               struct ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    // take the slow path via get/set_tensor (which handles repack/un-repack)
    return false;
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_hexagon_buffer_context * ctx = (ggml_backend_hexagon_buffer_context *)buffer->context;
    memset(ctx->buffer, value, ctx->buffer_size);
}

static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_hexagon_buffer_context * ctx = (ggml_backend_hexagon_buffer_context *)buffer->context;
    // Buffers are freed on model unload. Clear the caches keyed by tensor
    // pointers so a reload that reuses the same addresses does not hit stale entries.
    struct ggml_hexagon_session * bctx = ctx->backend_ctx;
    if (bctx) {
        bctx->cgraph_cache.clear();
        bctx->mm_params_cache.clear();
        bctx->ever_dst_ptrs.clear();
        bctx->tiled_pool_offsets.clear();
        bctx->warned_non_repack.clear();
        bctx->warned_qkv_name = false;
        bctx->set_tensor_call_count = 0;
        bctx->weight_mirror_cache.clear();
        bctx->dsp_need_weight_inval_reset = true;
    }
    delete ctx;
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_hexagon_buffer_context * ctx = (ggml_backend_hexagon_buffer_context *)buffer->context;
    return ctx->buffer;
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_hexagon_buffer_context * ctx = (ggml_backend_hexagon_buffer_context *)buffer->context;
    GGML_UNUSED(tensor);
    GGML_UNUSED(ctx);
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
        /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
        /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
        /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
        /* .memset_tensor   = */ ggml_backend_hexagon_buffer_memset_tensor,
        /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
        /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
        /* .set_tensor_2d   = */ nullptr,
        /* .get_tensor_2d   = */ nullptr,
        /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
        /* .clear           = */ ggml_backend_hexagon_buffer_clear,
        /* .reset           = */ nullptr,
        /* .set_tensor_n    = */ nullptr,
        /* .get_tensor_n    = */ nullptr,
        /* .cpy_tensor_n    = */ nullptr,
};

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buft) {
    struct ggml_hexagon_session * ctx = static_cast<ggml_hexagon_session *>(buft->context);
    if (ctx) {
        if (buft == &ctx->repack_buffer_type) {
            return ctx->repack_buft_name;
        }
        return ctx->buft_name;
    }
    return "hexagon-ion-buffer";
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    struct ggml_hexagon_session * ctx = static_cast<ggml_hexagon_session *>(buft->context);
    GGML_ASSERT(nullptr != ctx);
    GGMLHEXAGON_LOG_ALWAYS("[ALLOC] ENTER device=%d size=%zu bytes (%.2f MiB)", ctx->device, size, (double)size / (1024.0 * 1024.0));
    ggml_backend_hexagon_buffer_context * buffer_ctx = new ggml_backend_hexagon_buffer_context;
    buffer_ctx->backend_ctx = ctx;
    buffer_ctx->is_mempool_buffer = true;

    size_t size_page = 4096;  // default page size if sysconf is unavailable
#if defined(__ANDROID__) || defined(__linux__)
    long ps = sysconf(_SC_PAGESIZE);
    if (ps > 0) size_page = (size_t)ps;
#endif
    size_t size_aligned = size;
    if (size_page > 0 && 0 != (size_aligned % size_page)) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    GGMLHEXAGON_LOG_ALWAYS("device %d(%s)", ctx->device, ctx->name);
    GGML_ASSERT(nullptr != ctx->rpc_mempool);
    GGMLHEXAGON_LOG_ALWAYS("device=%d size %zu (%zu MiB), rpc_mempool_usage %zu (%zu MiB), rpc_mempool_len %zu (%zu MiB)",
                          ctx->device, size, size / SIZE_IN_MB, ctx->rpc_mempool_usage, ctx->rpc_mempool_usage / SIZE_IN_MB,
                          ctx->rpc_mempool_len, ctx->rpc_mempool_len / SIZE_IN_MB);

    size_t data_limit = ctx->rpc_mempool_len;

    // Try to reuse a free region (best fit)
    size_t best_idx = (size_t)-1;
    size_t best_waste = (size_t)-1;
    for (size_t ri = 0; ri < ctx->ion_regions.size(); ri++) {
        const auto & r = ctx->ion_regions[ri];
        if (!r.in_use && r.size >= size_aligned) {
            size_t waste = r.size - size_aligned;
            if (waste < best_waste) {
                best_waste = waste;
                best_idx = ri;
            }
        }
    }

    if (best_idx != (size_t)-1) {
        // Reuse free region
        auto & r = ctx->ion_regions[best_idx];
        buffer_ctx->buffer      = (char *)ctx->rpc_mempool + r.offset;
        buffer_ctx->buffer_size = size_aligned;  // actual requested size, not region size
        r.in_use = true;
        // split oversized free region to avoid internal fragmentation
        // save r before insert; vector insert may invalidate references
        size_t r_offset = r.offset;
        size_t r_size   = r.size;
        if (r_size > size_aligned + 128) {
            size_t tail_offset = r_offset + size_aligned;
            size_t tail_size   = r_size - size_aligned;
            ctx->ion_regions[best_idx].size = size_aligned;
            ion_pool_region tail;
            tail.offset = tail_offset;
            tail.size   = tail_size;
            tail.in_use = false;
            ctx->ion_regions.insert(ctx->ion_regions.begin() + best_idx + 1, tail);
            GGMLHEXAGON_LOG_ALWAYS("[ALLOC] device=%d split region: offset=%zu size=%zu -> used=%zu free=%zu",
                                  ctx->device, r_offset, r_size, size_aligned, tail_size);
        }
        if (r_offset + size_aligned > ctx->rpc_mempool_usage) {
            ctx->rpc_mempool_usage = r_offset + size_aligned;
        }
        GGMLHEXAGON_LOG_ALWAYS("[ALLOC] device=%d reuse free region: offset=%zu size=%zu (requested=%zu, waste=%zu)",
                             ctx->device, r_offset, ctx->ion_regions[best_idx].size, size_aligned,
                             ctx->ion_regions[best_idx].size - size_aligned);
        memset(buffer_ctx->buffer, 0, buffer_ctx->buffer_size);
    } else {
        // Allocate new region from bump allocator tail
        size_t aligned_offset = ((ctx->rpc_mempool_usage + 127) / 128) * 128;
        if (aligned_offset + size_aligned <= data_limit) {
            buffer_ctx->buffer      = (char *)ctx->rpc_mempool + aligned_offset;
            buffer_ctx->buffer_size = size_aligned;
            ctx->rpc_mempool_usage  = aligned_offset + size_aligned;
            // Record new region
            ion_pool_region new_region;
            new_region.offset = aligned_offset;
            new_region.size   = size_aligned;
            new_region.in_use = true;
            ctx->ion_regions.push_back(new_region);
            GGMLHEXAGON_LOG_ALWAYS("[ALLOC] device=%d new region: offset=%zu size=%zu", ctx->device, aligned_offset, size_aligned);
        } else {
            GGMLHEXAGON_LOG_ALWAYS("device=%d ion pool exhausted: needed %zu MiB, remaining %zu MiB -- falling back to CPU buffer",
                                 ctx->device, size_aligned / SIZE_IN_MB,
                                 (data_limit - ctx->rpc_mempool_usage) / SIZE_IN_MB);
            // Do not keep a heap-backed hexagon buft buffer here: the scheduler
            // would still assign ops to hexagon, but the per-token mempool mirror
            // cannot fit (the pool is full), so compute would fail. Instead return
            // a CPU (host) buffer so the scheduler routes these tensors' ops to the
            // CPU backend, which reads the raw ggml layout directly. This mirrors
            // the documented Q5_K weights -> CPU behavior.
#if 1 //FIXME: OOM guard is aggressive, but it is the workaround to prevent phone reboots when running Spark‑4B inference
            // OOM guard: an oversized CPU fallback (e.g. 8 GB BF16 weights) plus
            // the 4 GB mempool can exhaust host RAM and trigger LMK / reboot.
            // Reject the allocation so the caller falls back to CPU scheduling
            // without doubling the model footprint.
            {
                size_t avail = 0;
                FILE * f = fopen("/proc/meminfo", "r");
                if (f) {
                    char line[128];
                    while (fgets(line, sizeof(line), f)) {
                        if (strncmp(line, "MemAvailable:", 13) == 0) {
                            avail = (size_t)atoll(line + 13) * 1024;  // kB -> bytes
                            break;
                        }
                    }
                    fclose(f);
                }
                if (avail > 0 && size_aligned > avail / 5 * 4) {
                    GGMLHEXAGON_LOG_ERROR("device=%d CPU fallback %zu MiB would consume >80%% of available %zu MiB -- rejecting to avoid OOM",
                                          ctx->device, size_aligned / SIZE_IN_MB, avail / SIZE_IN_MB);
                    delete buffer_ctx;
                    return nullptr;
                }
            }
#endif
            delete buffer_ctx;
            return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size_aligned);
        }
    }

    if (nullptr == buffer_ctx->buffer) {
        GGMLHEXAGON_LOG_ERROR("%s: failed to allocate %zu MiB\n", __func__, size / SIZE_IN_MB);
        delete buffer_ctx;
        return nullptr;
    } else {
        GGMLHEXAGON_LOG_ALWAYS("%s: succeed to allocate %zu MiB\n", __func__, size / SIZE_IN_MB);
    }
    // Report allocation result and current mempool state
    if (buffer_ctx->is_mempool_buffer) {
        const char * mem_type = "heap";
        const char * data_ptr = (const char *)buffer_ctx->buffer;
        const char * pool_base = (const char *)ctx->rpc_mempool;
        const char * pool_end  = pool_base + ctx->rpc_mempool_len;
        if (data_ptr >= pool_base && data_ptr < pool_end) {
            mem_type = "mempool";
        }
        GGMLHEXAGON_LOG_ALWAYS("[ALLOC] device=%d LEAVE size=%zu (%.2f MiB) -> %s, pool_used=%zu/%zu (%.2f%%)",
                             ctx->device, size, (double)size / (1024.0 * 1024.0),
                             mem_type,
                             ctx->rpc_mempool_usage, ctx->rpc_mempool_len,
                             ctx->rpc_mempool_len > 0 ? (double)ctx->rpc_mempool_usage * 100.0 / ctx->rpc_mempool_len : 0.0);
    } else {
        GGMLHEXAGON_LOG_ALWAYS("[ALLOC] device=%d LEAVE size=%zu (%.2f MiB) -> heap", ctx->device, size, (double)size / (1024.0 * 1024.0));
    }
    return ggml_backend_buffer_init(buft, ggml_backend_hexagon_buffer_interface, buffer_ctx, size);
}

static size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    //Alignment requirement in bytes
    return 128;
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    struct ggml_hexagon_session * ctx = static_cast<ggml_hexagon_session *>(buft->context);
    GGML_ASSERT(nullptr != ctx);
    return ctx->rpc_mempool_len;
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    // For quantized weight types that will be repacked to tile-based layout
    // in set_tensor, allocate enough space for the repacked data.
    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_F8_E4M3: {
            size_t repacked = ggml_hexagon_repacked_size(tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
            size_t raw      = ggml_nbytes(tensor);
            return repacked > raw ? repacked : raw;
        }
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16: {
            // matmul weights are lowered to F16 tiles; row padding can exceed
            // the raw size (e.g. ne1 < 32), so take the max like the quantized case.
            // ggml_op_is_empty gate: weights only (mirrors dspqueue's get_alloc_size);
            // activations must keep ggml_nbytes or ggml-backend.cpp:207 asserts.
            if (!ggml_op_is_empty(tensor->op) || !htp_is_tiled_weight_tensor(tensor)) return ggml_nbytes(tensor);
            size_t repacked = ggml_hexagon_repacked_size(tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
            size_t raw      = ggml_nbytes(tensor);
            return repacked > raw ? repacked : raw;
        }
        default:
            return ggml_nbytes(tensor);
    }
}

static bool ggml_backend_buft_is_hexagon(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_hexagon_buffer_type_name;
}

// fastrpc mempool: all tensors share one contiguous pool, so alloc_buffer_n is a
// single allocation covering the whole tensor list (no per-chunk split needed).
static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t total = 0;
    for (int i = 0; i < n_tensors; i++) {
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }
    }
    if (total == 0) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, total);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), total);
        return NULL;
    }

    struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);
    for (int i = 0; i < n_tensors; i++) {
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL) {
            if (t->view_src == NULL) {
                if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                    GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
                    ggml_backend_buffer_free(buffer);
                    return NULL;
                }
            } else if (t->buffer == NULL) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    GGML_LOG_ERROR("%s: failed to initialize view %s\n", __func__, t->name);
                    ggml_backend_buffer_free(buffer);
                    return NULL;
                }
            }
        } else if (t->view_src != NULL && t->buffer == NULL) {
            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: failed to initialize view %s\n", __func__, t->name);
                ggml_backend_buffer_free(buffer);
                return NULL;
            }
        }
    }
    return buffer;
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t total = 0;
    for (int i = 0; i < n_tensors; i++) {
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }
    }
    return total;
}

// Repack buft is identified by comparing the buft pointer against the
// repack_buffer_type member stored in ggml_hexagon_session (both
// main and repack bufts share the same context pointer). Used by
// supports_buft to allow GGML core to route quantized weights through
// set_tensor (which does the in-place tile repack).
static bool ggml_backend_buft_is_hexagon_repack(ggml_backend_buffer_type_t buft) {
    auto * ctx = (ggml_hexagon_session *)buft->context;
    return buft == &ctx->repack_buffer_type;
}

static bool ggml_backend_hexagon_buffer_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

// Repack buffer type: is_host=false forces GGML core to call set_tensor
// (which does the repack) instead of reading model data directly into
// tensor->data. Both main and repack buffer types manage the same mempool
// shared memory pool.
static bool ggml_backend_hexagon_repack_buffer_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

// Check if a tensor's buffer is compatible with this device's hexagon session.
// Returns true if:
//   - tensor or buffer is null (not yet allocated, scheduler will route)
//   - buffer belongs to this device's hexagon context
// Returns false if:
//   - buffer is non-hexagon (e.g. CPU)
//   - buffer belongs to a different hexagon device (wrong session)
static bool ggmlhexagon_is_tensor_buffer_on_device(ggml_backend_dev_t dev, const struct ggml_tensor * t) {
    if (!t || !t->buffer) {
        return true;
    }
    ggml_backend_buffer_type_t buft = t->buffer->buft;
    if (!ggml_backend_buft_is_hexagon(buft) && !ggml_backend_buft_is_hexagon_repack(buft)) {
        return false;
    }
    ggml_hexagon_session * dev_ctx  = (ggml_hexagon_session *)dev->context;
    ggml_hexagon_session * buft_ctx = (ggml_hexagon_session *)buft->context;
    return buft_ctx->device == dev_ctx->device;
}

// All srcs and the dst of the op must be mapped to the same hexagon session
// (device). Tensors with no buffer are treated as neutral. Without this,
// the scheduler can incorrectly assign an op to a device whose tensors live
// in another device's mempool region, which would fault on the NPU since
// mempool mappings are not shared across separate FastRPC sessions.
static bool ggmlhexagon_is_op_on_device(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!ggmlhexagon_is_tensor_buffer_on_device(dev, op)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (!ggmlhexagon_is_tensor_buffer_on_device(dev, op->src[i])) {
            return false;
        }
    }
    return true;
}

static const char * ggml_backend_hexagon_name(ggml_backend_t backend) {
    ggml_hexagon_session * ctx = (ggml_hexagon_session *) backend->context;
    return ctx->name;
}

ggml_hexagon_session::ggml_hexagon_session(int dev_id, ggml_backend_dev_t dev)
    : device(dev_id),
      backend(nullptr),
      socinfo(),
      n_threads(6),
      physical_idx(0),
      virtual_idx(0),
      domain_id(CDSP_DOMAIN_ID),
      session_id(0),
      ggmlop_handle(0),
      rpc_mempool_capacity(0),
      rpc_mempool_len(0),
      rpc_mempool_usage(0),
      rpc_mempool_handle(0),
      rpc_mempool(nullptr),
      rpc_mempool_dsp_base(nullptr),
      dsp_need_weight_inval_reset(false),
      rpc_batch_call_count(0),
      cumulative_graph_us(0),
      last_graph_end_us(0),
      max_nodes_per_graph(0),
      min_nodes_per_graph(0),
      total_nodes_processed(0),
      min_graph_us(0),
      max_graph_us(0),
      max_graph_n_nodes(0),
      max_graph_n_ops(0),
      min_n_ops_per_call(0),
      max_n_ops_per_call(0),
      min_p9_us(0),
      max_p9_us(0),
      max_layer_idx_seen(0),
      min_rpc_overhead_us(0),
      max_rpc_overhead_us(0),
      sum_rpc_overhead_us(0),
      cum_p1_us(0),
      cum_p2_us(0),
      cum_p3_us(0),
      cum_p4_us(0),
      cum_p5_us(0),
      cum_p6_us(0),
      cum_p7_us(0),
      cum_p8_us(0),
      cum_p2_repack_us(0),
      cum_p2_loop_us(0),
      cum_p2_lower_us(0),
      cum_p2_collapse_us(0),
      cum_p9_us(0),
      cum_p9_rpc_setup_us(0),
      cum_p9_dsp_exec_us(0),
      cum_p10_us(0),
      cum_unaccounted_us(0),
      rpc_overhead_min_us(0),
      rpc_overhead_max_us(0),
      rpc_overhead_sum_us(0),
      rpc_overhead_count(0),
      n_mul_mat_total_cum(0),
      n_hmx_used_cum(0),
      n_fused_qkv_cum(0),
      n_fused_ffn_cum(0),
      n_fused_mm_add_cum(0),
      n_hmx_basic_pass(0),
      n_hmx_basic_fail_ne01(0),
      n_hmx_basic_fail_ne00(0),
      n_hmx_basic_fail_wtype(0),
      n_hmx_basic_fail_batched(0),
      n_hmx_basic_fail_permuted(0),
      n_hmx_basic_fail_small_n(0),
      n_hmx_vtcm_pass(0),
      n_hmx_vtcm_fail(0),
      buffer_type{},
      repack_buffer_type{},
      has_vtcm(false),
      has_hvx(false),
      has_hmx(false),
      has_async_fastrpc(false),
      has_extended_map(false),
      warned_qkv_name(false),
      set_tensor_call_count(0) {
    snprintf(name, sizeof(name), "HTP%d", dev_id);
    snprintf(desc, sizeof(desc), "Qualcomm NPU(HTP%d)", dev_id);
    snprintf(buft_name, sizeof(buft_name), "hexagon-ion-buffer-%s", name);
    snprintf(repack_buft_name, sizeof(repack_buft_name), "hexagon-ion-buffer-%s-REPACK", name);
    lib[0] = '\0';

    buffer_type.iface.get_name         = ggml_backend_hexagon_buffer_type_name;
    buffer_type.iface.alloc_buffer     = ggml_backend_hexagon_buffer_type_alloc_buffer;
    buffer_type.iface.alloc_buffer_n   = ggml_backend_hexagon_buffer_type_alloc_buffer_n;
    buffer_type.iface.get_alignment    = ggml_backend_hexagon_buffer_type_get_alignment;
    buffer_type.iface.get_max_size     = ggml_backend_hexagon_buffer_type_get_max_size;
    buffer_type.iface.get_alloc_size   = ggml_backend_hexagon_buffer_type_get_alloc_size;
    buffer_type.iface.get_alloc_size_n = ggml_backend_hexagon_buffer_type_get_alloc_size_n;
    buffer_type.iface.is_host          = ggml_backend_hexagon_buffer_is_host;
    buffer_type.device  = dev;
    buffer_type.context = this;

    // Repack buffer type: same mempool as buffer_type, but is_host=false
    repack_buffer_type.iface.get_name         = ggml_backend_hexagon_buffer_type_name;
    repack_buffer_type.iface.alloc_buffer     = ggml_backend_hexagon_buffer_type_alloc_buffer;
    repack_buffer_type.iface.alloc_buffer_n   = ggml_backend_hexagon_buffer_type_alloc_buffer_n;
    repack_buffer_type.iface.get_alignment    = ggml_backend_hexagon_buffer_type_get_alignment;
    repack_buffer_type.iface.get_max_size     = ggml_backend_hexagon_buffer_type_get_max_size;
    repack_buffer_type.iface.get_alloc_size   = ggml_backend_hexagon_buffer_type_get_alloc_size;
    repack_buffer_type.iface.get_alloc_size_n = ggml_backend_hexagon_buffer_type_get_alloc_size_n;
    repack_buffer_type.iface.is_host          = ggml_backend_hexagon_repack_buffer_is_host;
    repack_buffer_type.device  = dev;
    repack_buffer_type.context = this;

    // Pre-size the cgraph cache to avoid rehashing during inference. With
    // max_load_factor=0.5 and reserve(1024) the bucket array can hold ~1024
    // entries before rehash; observed peak is ~227 (gemma-4/qwen3), so this keeps the
    // load low and lookup latency stable.
    cgraph_cache.max_load_factor(0.5f);
    cgraph_cache.reserve(1024);

    int result = ggmlhexagon_init_dsp(this);
    if (0 != result) {
        GGMLHEXAGON_LOG_ERROR("init hexagon dsp failure for device %d", dev_id);
        throw std::runtime_error("ggml-hexagon: failed to init NPU session");
    }
}

ggml_hexagon_session::~ggml_hexagon_session() {
    ggmlhexagon_deinit_cdsp(this);
    ggmlhexagon_print_running_timestamp(NULL);
}

static void ggml_backend_hexagon_free(ggml_backend_t backend) {
    GGMLHEXAGON_LOG_DEBUG("enter %s", __func__ );
    // only delete the backend here; the context (including buffer types)
    // must persist across inferences so that model tensors which reference
    // buffer types remain valid. The context is owned by the device and
    // freed during registry shutdown.
    ggml_hexagon_session * ctx = (ggml_hexagon_session *)backend->context;
    ctx->backend = nullptr;
    delete backend;

    GGMLHEXAGON_LOG_DEBUG("leave %s", __func__ );
}

// Repack every tileable matmul weight to tiled layout and flag it. Must run
// BEFORE any kparams solve: the shared solvers key GET_ROWS on
// htp_tensor_is_tiled() and the cached kparams permanently select the flat
// kernels over tiled data without the flags in place. Selection is dspqueue's:
// compute nodes, MUL_MAT/MUL_MAT_ID src[0], can_tile + in-pool.
static void ggmlhexagon_repack_graph_weights(ggml_hexagon_session * ctx, const struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        if (ggml_op_is_empty(n->op) || ggml_is_empty(n) || !(n->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) continue;
        ggml_tensor * w = n->src[0];
        if (!ggml_hexagon_weight_tiles_in_pool(ctx, w)) continue;
        if (ggml_hexagon_tensor_get_flags(w) & HTP_TENSOR_TILED) continue;
        std::vector<uint8_t> raw(ggml_nbytes(w));
        memcpy(raw.data(), w->data, raw.size());
        htp_repack_tensor_tiled(w, raw.data(), raw.size());
        ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_TILED);
    }
}

static enum ggml_status ggmlhexagon_backend_graph_compute_batch(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status result             = GGML_STATUS_SUCCESS;
    int64_t begin_time                  = ggml_time_us();
    ggml_hexagon_session * ctx  = (ggml_hexagon_session *)backend->context;
    int64_t gap_from_prev               = ctx->last_graph_end_us ? (begin_time - ctx->last_graph_end_us) : 0;
    (void)gap_from_prev; // used only in GGMLHEXAGON_LOG_DEBUG
    uint32_t graph_n_nodes              = (uint32_t)cgraph->n_nodes;
    const char * pool_base              = (const char *)ctx->rpc_mempool;
    const size_t pool_size              = ctx->rpc_mempool_len;
    size_t saved_mempool_usage          = ctx->rpc_mempool_usage;
    uint32_t n_tensors                  = 0;
    uint32_t n_ops                      = 0;
    bool cache_hit                      = false;

    // Snapshot cumulative phase counters at entry so we can compute the
    // current call's accounted time at exit (used for unaccounted-time).
    int64_t snap_p1                     = ctx->cum_p1_us;
    int64_t snap_p2                     = ctx->cum_p2_us;
    int64_t snap_p3                     = ctx->cum_p3_us;
    int64_t snap_p4                     = ctx->cum_p4_us;
    int64_t snap_p7                     = ctx->cum_p7_us;
    int64_t snap_p9                     = ctx->cum_p9_us;

    // Phase timing: declare all timers here, used across the pipeline
    int64_t t_start, t_p1, t_p2, t_p3, t_p4, t_p5, t_p6, t_p7, t_p8, t_p9, t_p10;

    // Track temporary mempool regions (mirrors, batch descriptors) allocated in
    // this call. Cleanup erases these entries from ion_regions and restores
    // rpc_mempool_usage, letting the bump allocator reuse the space next call.
    // Note: indices are valid only because graph_compute_batch is single-threaded
    // and no other code erases from ion_regions between push_back and final erase.
    std::vector<size_t>         temp_region_indices;
    // Persistent weight mirror regions: not freed after each call, surviving across
    // graph_compute calls so cached weight data stays valid in the mempool.
    std::vector<size_t>         persistent_region_indices;

    // Storage for the cache-disabled fallback path. When the graph cache is on,
    // the cache entry owns this state instead (see cgraph_cache_entry).
    std::vector<ggml_tensor *>  local_tensor_src;
    std::deque<ggml_tensor>     local_collapsed_pool;
    std::vector<hex_op_desc>    local_hex_ops;
    std::vector<uint8_t>        local_is_weight;
    std::vector<uint32_t>       local_mirror_offset;  // per-tensor heap mirror mempool offset, UINT32_MAX = none

    // supported_nodes is only required to build descriptors on cache miss.
    // On a cache hit we restore the derived descriptors directly, skipping this
    // second cgraph pass and the vector allocation (the content hash still scans
    // every node on every call).
    std::vector<ggml_tensor *>  supported_nodes;

    ggml_hexagon_session::cgraph_cache_entry * cached_entry = nullptr;

    // Track per-graph node statistics (what ggml core assigned to this backend)
    ctx->total_nodes_processed += graph_n_nodes;
    if (ctx->min_nodes_per_graph == 0 || graph_n_nodes < ctx->min_nodes_per_graph) {
        ctx->min_nodes_per_graph = graph_n_nodes;
    }
    if (graph_n_nodes > ctx->max_nodes_per_graph) {
        ctx->max_nodes_per_graph = graph_n_nodes;
    }

    t_start = ggml_time_us();

    // ---- Phase 1: collect unique tensor objects + cgraph cache lookup ----
    // Hash over each node's {op, ne[4], nb[4], non-null src[0..GGML_MAX_SRC-1] ptr,
    // data ptr, op_params}. NULL srcs contribute nothing; the slot index is folded
    // into non-null src values so the same tensor seen at different slots hashes
    // differently. op_params is included so two graphs that differ only in node
    // parameters (eps/scale/theta etc.) never share cached descriptors. The
    // node's own data pointer is kept because distinct dst tensors can share the
    // same op/shape/srcs (e.g., buffer reuse), and omitting it caused cache hits
    // to restore descriptors pointing to stale tensors.
    // cgraph pointer is NOT used: the scheduler rebuilds split->graph every
    // call, so the pointer churns. The content is stable.
    // Hash over each node's {op, ne[4], nb[4], non-null src[0..GGML_MAX_SRC-1] ptr
    // AND each src's ne[4]/nb[4], data ptr, op_params}. NULL srcs contribute
    // nothing. Including src ne/nb/data ensures that KV-cache shape evolution
    // across token-generation steps invalidates stale cache entries (otherwise
    // cached kernel_params computed from old shapes would ship wrong fastdiv/VTCM
    // values to the NPU).
    auto compute_content_hash = [&]() -> uint64_t {
        uint64_t h = 0xcbf29ce484222325ULL;  // FNV-1a 64-bit offset basis
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (!node) continue;
            h ^= (uint64_t)node->op; h *= 0x100000001b3ULL;
            h ^= (uint64_t)node->type; h *= 0x100000001b3ULL;
            for (int j = 0; j < 4; j++) { h ^= (uint64_t)node->ne[j]; h *= 0x100000001b3ULL; }
            for (int j = 0; j < 4; j++) { h ^= (uint64_t)node->nb[j]; h *= 0x100000001b3ULL; }
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                ggml_tensor * src = node->src[j];
                if (src) {
                    h ^= (uint64_t)(uintptr_t)src ^ (uint64_t)j;
                    h *= 0x100000001b3ULL;
                    h ^= (uint64_t)src->type; h *= 0x100000001b3ULL;
                    // Hash src shape/strides so KV-cache ne[2] growth
                    // across TG steps invalidates the cache entry.
                    for (int k = 0; k < 4; k++) { h ^= (uint64_t)src->ne[k]; h *= 0x100000001b3ULL; }
                    for (int k = 0; k < 4; k++) { h ^= (uint64_t)src->nb[k]; h *= 0x100000001b3ULL; }
                    h ^= (uint64_t)(uintptr_t)src->data; h *= 0x100000001b3ULL;
                }
            }
            h ^= (uint64_t)(uintptr_t)node->data; h *= 0x100000001b3ULL;
            for (int j = 0; j < (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)); j++) {
                h ^= (uint64_t)(uint32_t) node->op_params[j]; h *= 0x100000001b3ULL;
            }
        }
        return h;
    };

    const uint64_t content_hash = compute_content_hash();
    if (g_hexagon_appcfg.enable_graph_cache) {
        auto it = ctx->cgraph_cache.find(content_hash);
        if (it != ctx->cgraph_cache.end() &&
            it->second.n_nodes == cgraph->n_nodes &&
            it->second.hex_ops.size() > 0) {
            cached_entry = &it->second;
            cache_hit = true;
            ctx->cgraph_cache_hits++;
        } else {
            ctx->cgraph_cache_misses++;
        }
    } else {
        ctx->cgraph_cache_misses++;
    }

    // Where the derived registration state lives. On hit the cached entry
    // already holds it; on miss we build straight into a fresh entry so the
    // dummy-view pointers stay valid across calls. Only the cache-disabled
    // path falls back to locals. The content hash covers node->op/ne/nb,
    // every src's ptr/ne/nb/data, node->data and op_params, so the derived
    // views are pure functions of what was hashed - the same trust already
    // placed in the cached hex_ops.
    ggml_hexagon_session::cgraph_cache_entry * entry_ptr = nullptr;
    if (cache_hit) {
        entry_ptr = cached_entry;
    } else if (g_hexagon_appcfg.enable_graph_cache) {
        entry_ptr = &ctx->cgraph_cache[content_hash];
        entry_ptr->content_hash = content_hash;
        entry_ptr->n_nodes = cgraph->n_nodes;
        // operator[] can hand back a stale half-built entry (e.g. a previous
        // batch aborted mid-build); start from empty so indices line up.
        entry_ptr->tensor_src.clear();
        entry_ptr->collapsed_pool.clear();
        entry_ptr->supported_nodes.clear();
        entry_ptr->hex_ops.clear();
        entry_ptr->is_weight.clear();
    }
    std::vector<ggml_tensor *> & tensor_src     = entry_ptr ? entry_ptr->tensor_src     : local_tensor_src;
    std::deque<ggml_tensor>    & collapsed_pool = entry_ptr ? entry_ptr->collapsed_pool : local_collapsed_pool;
    std::vector<hex_op_desc>   & hex_ops        = cache_hit ? cached_entry->hex_ops     : local_hex_ops;
    std::vector<uint8_t>       & is_weight      = cache_hit ? cached_entry->is_weight   : local_is_weight;

    if (cache_hit) {
        n_tensors = (uint32_t)cached_entry->n_tensors;
        n_ops     = (uint32_t)cached_entry->n_ops;
    }

    // ---- Collect supported ops (always: the miss path builds from it, the hit
    // path compares its size against the cached entry as a collision guard) ----
    {
        supported_nodes.reserve(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];

            if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE
                || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW
                || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
                continue;
            }

            supported_nodes.push_back(node);
        }

        if (supported_nodes.empty()) {
            GGMLHEXAGON_LOG_ALWAYS("return result %d", result);
            if (entry_ptr) {
                ctx->cgraph_cache.erase(content_hash);
            }
            return result;
        }

        // F16 activation lowering: tag internal F32 activation roots so kernels
        // store them as F16 (dspqueue reports saved=1.079 GB/batch). The tag
        // analysis re-solves kparams and is expensive, so it runs only when the
        // graph descriptors are rebuilt (cache miss) - matching dspqueue.
        //
        // Candidate roots: DSP-produced + F32 + not INPUT/OUTPUT/PARAM + not a
        // weight. htp_lower_is_root_candidate additionally rejects host-mapped
        // buffers, which on fastrpc would reject every activation (the mempool
        // is host-MAPPED even though the CPU never reads internal activations),
        // so opt_lower_hostbuf relaxes that one condition.
        //
        // Phase-3 fusion identity goes through htp_tensor_data_ptr, which is
        // derivation-independent across raw / collapse_rows / lower_f16
        // registrations - without it the lowered dummy views break adjacency
        // (observed as 726 -> 831 ops/batch).
        if (!cache_hit) {
            std::vector<htp_opnode> lower_nodes;
            lower_nodes.reserve(supported_nodes.size());
            for (auto * node : supported_nodes) {
                lower_nodes.emplace_back(htp_op_remap(node), node);
            }
            htp_lower_reset_graph(cgraph);
            htp_lower_graph(ctx, cgraph, lower_nodes);
        }

        tensor_src.reserve(cgraph->n_nodes);
        if (!cache_hit) {
            hex_ops.reserve(supported_nodes.size());
        }
    }

    t_p1 = t_start; t_start = ggml_time_us(); ctx->cum_p1_us += t_start - t_p1;

    // Fallback repack pass: normally runs at graph_optimize (reserve time) so
    // the one-time cost stays out of the first prompt-eval window. Still needed
    // when graph_optimize is disabled or graph_compute runs without a scheduler.
    // On cache hit the weights are already tiled (HTP_TENSOR_TILED), so skip the scan.
    if (!cache_hit) {
        const int64_t ts = ggml_time_us();
        ggmlhexagon_repack_graph_weights(ctx, cgraph);
        ctx->cum_p2_repack_us += ggml_time_us() - ts;
    }

    // ---- Phase 2: rebuild tensor_src always; build op descriptors on miss ----
    const int64_t t_p2_loop = ggml_time_us();
    {
        // p2 sub-breakdown accumulators; drained into ctx at the end of Phase 2
        int64_t p2_lower_acc   = 0;
        int64_t p2_collapse_acc = 0;
        std::unordered_map<ggml_tensor *, int32_t> tensor_index_map;
        tensor_index_map.reserve(cgraph->n_nodes * 2);
        auto get_or_add_tensor_idx = [&](ggml_tensor * t) -> int32_t {
            if (!t) return -1;
            auto it = tensor_index_map.find(t);
            if (it != tensor_index_map.end()) return it->second;
            int32_t idx = (int32_t)tensor_src.size();
            tensor_index_map[t] = idx;
            tensor_src.push_back(t);
            return idx;
        };
        // PR-31071: pack a node-local collapsed view so the DSP sees the same
        // shape the solver used. Copy out of the htp_opnode dummy pool before
        // the node goes out of scope.
        auto get_or_add_dummy_idx = [&](const ggml_tensor * t) -> int32_t {
            if (!t) return -1;
            collapsed_pool.push_back(*t);
            return get_or_add_tensor_idx(&collapsed_pool.back());
        };
        auto get_or_add_collapsed_idx = [&](ggml_tensor * t) -> int32_t {
            if (!t) return -1;
            const int64_t ts = ggml_time_us();
            collapsed_pool.push_back(htp_tensor_collapse_rows(t));
            p2_collapse_acc += ggml_time_us() - ts;
            return get_or_add_tensor_idx(&collapsed_pool.back());
        };

        // Register this node's tensors in a fixed order so cache-hit rebuild
        // produces the same indices as cache-miss. Writes src_idx/dst_idx when
        // op_out is non-null. Returns false if the node should be skipped.
        // With op_out null (cache hit) the kparams solves are skipped: a solve
        // only writes kernel_params back and never mutates the views registered
        // below, so the indices stay identical.
        auto register_node_tensors = [&](ggml_tensor * node, hex_op_desc * op_out) -> bool {
            auto set_src = [&](int s, int32_t idx) { if (op_out) op_out->src_idx[s] = idx; };
            auto set_dst = [&](int d, int32_t idx) { if (op_out) op_out->dst_idx[d] = idx; };

            if (node->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                htp_opnode tmp(HTP_OP_HADAMARD, node);
                if (op_out && !htp_kparams_solve(ctx, tmp)) {
                    return false;
                }
                if (op_out) {
                    memcpy(op_out->kernel_params, tmp.kernel_params, sizeof(op_out->kernel_params));
                    op_out->htp_opcode = HTP_OP_HADAMARD;
                }
                set_src(0, get_or_add_dummy_idx(tmp.inputs.empty() ? nullptr : tmp.inputs[0]));
                for (int k = 1; k < HTP_OP_MAX_INPUTS; k++) set_src(k, -1);
                set_dst(0, get_or_add_dummy_idx(tmp.outputs.empty() ? nullptr : tmp.outputs[0]));
                return true;
            }

            if (node->op == GGML_OP_MUL_MAT && htp_matmul_can_collapse(node->src[0], node->src[1], node)) {
                set_src(0, get_or_add_tensor_idx(node->src[0]));
                for (int s = 1; s < HTP_OP_MAX_INPUTS; s++) {
                    set_src(s, node->src[s] ? get_or_add_tensor_idx(node->src[s]) : -1);
                }
                set_dst(0, get_or_add_tensor_idx(node));
                set_src(1, get_or_add_collapsed_idx(node->src[1]));
                set_dst(0, get_or_add_collapsed_idx(node));
                return true;
            }

            if (ggmlhexagon_uses_opnode_views(node)) {
                htp_opnode tmp(htp_op_remap(node), node);
                // Collapse here, not only inside htp_kparams_solve: the solve
                // lowers a local copy and only kernel_params come back, so the
                // descriptors would keep the original shape while the kparams
                // were solved for the collapsed one. That mismatch inflated the
                // wide-row unary VTCM layout past the VTCM (n_hvx/block sized
                // for 16 KB rows applied to 1 MB rows). htp_lower_opnode with a
                // null scratch keeps the collapsed views in tmp's dummy pool,
                // which is exactly what get_or_add_dummy_idx packs below.
                {
                    const int64_t ts = ggml_time_us();
                    htp_lower_opnode(ctx, tmp);
                    p2_lower_acc += ggml_time_us() - ts;
                }
                if (op_out && !htp_kparams_solve(ctx, tmp)) {
                    return false;
                }
                if (op_out) {
                    memcpy(op_out->kernel_params, tmp.kernel_params, sizeof(op_out->kernel_params));
                    op_out->htp_opcode = (int32_t) htp_op_remap(node);
                }
                for (int s = 0; s < HTP_OP_MAX_INPUTS; s++) {
                    set_src(s, (s < (int) tmp.inputs.size()) ? get_or_add_dummy_idx(tmp.inputs[s]) : -1);
                }
                for (int d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
                    set_dst(d, (d < (int) tmp.outputs.size())
                                   ? get_or_add_dummy_idx(tmp.outputs[d])
                                   : (d == 0 ? get_or_add_tensor_idx(node) : -1));
                }
                return true;
            }

            set_src(0, get_or_add_tensor_idx(node->src[0]));
            for (int s = 1; s < HTP_OP_MAX_INPUTS; s++) {
                set_src(s, node->src[s] ? get_or_add_tensor_idx(node->src[s]) : -1);
            }
            set_dst(0, get_or_add_tensor_idx(node));
            return true;
        };

        if (!cache_hit) {
            for (auto * node : supported_nodes) {
                hex_op_desc op;
                memset(&op, 0, sizeof(op));
                for (int k = 0; k < 4; k++) op.dst_idx[k] = -1;
                for (int k = 0; k < HTP_OP_MAX_INPUTS; k++) op.src_idx[k] = -1;
                op.opcode   = node->op;
                memcpy(op.params, node->op_params, sizeof(op.params));
                if (node->op == GGML_OP_MUL_MAT &&
                    ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                    if (!register_node_tensors(node, &op)) {
#if FUSE_REJECT_DBG
                        dbg_fuse_reg_skip++;
#endif
                        continue;
                    }
                    hex_ops.push_back(op);
                    continue;
                }
                if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
                    const bool is_matmul_id = (node->op == GGML_OP_MUL_MAT_ID);
                    ggml_hexagon_precompute_mm_params(ctx, node->src[0], node->src[1], node, op, is_matmul_id, NULL);
#if 0 // TEMP-DEBUG: scan-site n_hmx composition (2026-12-03), re-enable when needed
                    {
                        const struct htp_mm_kernel_params * kp_dbg =
                            (const struct htp_mm_kernel_params *) op.kernel_params;
                        printf("[MM-SCAN] name=%s id=%d raw_ne11=%d raw_ne12=%d raw_ne13=%d n_hmx=%u ktype=%u vtcm=%d\n",
                               node->name[0] ? node->name : "?", (int)is_matmul_id,
                               (int)node->src[1]->ne[1], (int)node->src[1]->ne[2], (int)node->src[1]->ne[3],
                               (unsigned)kp_dbg->n_hmx, (unsigned)kp_dbg->kernel_type, (int)kp_dbg->vtcm_size);
                    }
#endif
                    ctx->n_mul_mat_total_cum++;
                    if (((const struct htp_mm_kernel_params *) op.kernel_params)->n_hmx) {
                        ctx->n_hmx_used_cum++;
                    }
                    // Never ship ktype=0: entry.c's build_mm_kernel_params would
                    // assume tiled quantized layout and corrupt the output. The
                    // validator (ggmlhexagon_supported_mul_mat) must have routed
                    // this node to CPU already; reaching here means the two
                    // disagree and the batch must not run.
                    if (((const struct htp_mm_kernel_params *) op.kernel_params)->kernel_type ==
                        HTP_MM_KERNEL_UNSUPPORTED) {
                        GGMLHEXAGON_LOG_ERROR("mempool-batch: MUL_MAT '%s' UNSUPPORTED at execute time "
                                              "(validator/execute disagree); aborting batch",
                                              node->name[0] ? node->name : "?");
                        std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
                        for (size_t ri : temp_region_indices) {
                            ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
                        }
                        ctx->rpc_mempool_usage = saved_mempool_usage;
                        // The eager cache entry is only half-built here; drop it
                        // so the next call does not take it for a hit.
                        if (entry_ptr) {
                            ctx->cgraph_cache.erase(content_hash);
                        }
                        return GGML_STATUS_FAILED;
                    }
                } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    // Use the shared solver too so FA kparams track upstream; the
                    // HVX masked multi-block shape is rejected earlier in
                    // ggmlhexagon_supported_flash_attn() as a workaround for an
                    // upstream fa_scan_active_blocks NULL-pop bug.
                    const enum htp_op_code fa_op = ggmlhexagon_solve_kparams(ctx, node,
                        (struct htp_fa_kernel_params *) op.kernel_params);
                    if (fa_op != HTP_OP_INVALID) {
                        op.htp_opcode = (int32_t) fa_op;
                    }
                } else if (ggmlhexagon_uses_opnode_views(node)) {
                    if (!register_node_tensors(node, &op)) {
#if FUSE_REJECT_DBG
                        dbg_fuse_reg_skip++;
#endif
                        continue;
                    }
                    hex_ops.push_back(op);
                    continue;
                } else {
                    // Base kparams for every non-fused op through the shared
                    // upstream solver (htp-kparams.cpp). This is the single source
                    // of truth for the AP<->DSP kparams contract; do NOT add
                    // per-op precompute here (PR-30843 showed how fast parallel
                    // copies drift).
                    const enum htp_op_code solved_op = ggmlhexagon_solve_kparams(ctx, node, op.kernel_params);
                    if (solved_op != HTP_OP_INVALID) {
                        op.htp_opcode = (int32_t) solved_op;
                    } else if (node->op == GGML_OP_GATED_DELTA_NET) {
                        // Zeroed GDN kparams make the DSP kernel no-op or fault.
                        // Do not ship the op; CPU keeps the node.
                        GGMLHEXAGON_LOG_ERROR("gdn: kparams solve failed, skip dispatch ne=[%lld,%lld,%lld,%lld]",
                                              (long long) node->ne[0], (long long) node->ne[1],
                                              (long long) node->ne[2], (long long) node->ne[3]);
                        continue;
                    }
                }
                if (!register_node_tensors(node, &op)) {
#if FUSE_REJECT_DBG
                    dbg_fuse_reg_skip++;
#endif
                    continue;
                }
                hex_ops.push_back(op);
            }

            n_tensors = (uint32_t)tensor_src.size();

            GGMLHEXAGON_LOG_DEBUG("mempool-batch %zu ops, %u unique tensors", hex_ops.size(), n_tensors);
            if (1 == g_hexagon_appcfg.dump_debug_info) {
                for (size_t i = 0; i < hex_ops.size(); i++) {
                    const hex_op_desc & o = hex_ops[i];
                    ggml_tensor * dst_t = (o.dst_idx[0] >= 0 && (size_t)o.dst_idx[0] < tensor_src.size())
                                              ? tensor_src[o.dst_idx[0]]
                                              : nullptr;
                    GGMLHEXAGON_LOG_ALWAYS("  ion-op[%zu] %s htp_op=%d ne=[%lld,%lld,%lld,%lld] src0[t%d] src1[t%d] src2[t%d] dst[t%d]",
                                      i, ggml_op_name((ggml_op)o.opcode), o.htp_opcode,
                                      dst_t ? (long long)dst_t->ne[0] : 0,
                                      dst_t ? (long long)dst_t->ne[1] : 0,
                                      dst_t ? (long long)dst_t->ne[2] : 0,
                                      dst_t ? (long long)dst_t->ne[3] : 0,
                                      o.src_idx[0], o.src_idx[1], o.src_idx[2], o.dst_idx[0]);
                }
            }

            // Identify weight tensors: src0 of MUL_MAT that is NOT dst of any op.
            // Weights are read-only across batches; AP never modifies them per batch,
            // so NPU-side first-touch invalidation can be skipped for them.
            // A tensor that was dst of any op in ANY cgraph (not just this one) is
            // not a read-only weight: check the session-global ever-dst set, else
            // cross-graph staleness occurs with bit 0 (e.g. qwen3-mtp garble).
            {
                for (const auto & op : hex_ops) {
                    uint32_t didx = op.dst_idx[0];
                    if (didx < n_tensors) ctx->ever_dst_ptrs.insert(tensor_src[didx]->data);
                }
                is_weight.assign(n_tensors, 0);
                std::vector<uint8_t> dst_indices(n_tensors, 0);   // indices of tensors that are dst of any op
                for (const auto & op : hex_ops) {
                    uint32_t didx = op.dst_idx[0];
                    if (didx < n_tensors) dst_indices[didx] = 1;
                }
                for (const auto & op : hex_ops) {
                    if (op.opcode == GGML_OP_MUL_MAT && op.htp_opcode != HTP_OP_HADAMARD) {
                        uint32_t sidx = op.src_idx[0];
                        if (sidx < n_tensors && !dst_indices[sidx] &&
                            !ctx->ever_dst_ptrs.count(tensor_src[sidx]->data)) {
                            is_weight[sidx] = 1;
                            GGMLHEXAGON_LOG_DEBUG("weight-cache: tensor[%d] identified as weight (type=%d)",
                                                  sidx, (int)tensor_src[sidx]->type);
                        }
                    }
                }
            }
        } else {
            // Cache hit: tensor_src and collapsed_pool already hold the derived
            // registration state from the miss that built this entry, so the
            // register loop is skipped entirely.
            //
            // Cheap collision guard: the entry was keyed on content_hash alone,
            // so a 64-bit collision would hand us another graph's descriptors.
            // The supported-node count is free to compare here (p1 rebuilt it)
            // and differs for any real collision. Fail closed: erasing the entry
            // invalidates the tensor_src/collapsed_pool references bound above,
            // so the batch cannot keep running on them.
            if (entry_ptr->supported_nodes.size() != supported_nodes.size()) {
                GGMLHEXAGON_LOG_ERROR("graph-cache: node count mismatch: cached=%zu live=%zu; "
                                      "invalidating cache entry and aborting batch",
                                      entry_ptr->supported_nodes.size(), supported_nodes.size());
                ctx->cgraph_cache.erase(content_hash);
                return GGML_STATUS_FAILED;
            }
        }
        ctx->cum_p2_lower_us    += p2_lower_acc;
        ctx->cum_p2_collapse_us += p2_collapse_acc;
    }  // end Phase 2
    ctx->cum_p2_loop_us += ggml_time_us() - t_p2_loop;

    t_p2 = t_start; t_start = ggml_time_us(); ctx->cum_p2_us += t_start - t_p2;

    // ---- Phase 3: op fusion ----
#if FUSE_REJECT_DBG
    dbg_fuse_prefuse_ops = (int)hex_ops.size();
#endif
    // Supported fusions:
    //   RMS_NORM + MUL      -> HTP_OP_RMS_NORM_MUL
    //   RMS_NORM + MUL + ADD-> HTP_OP_RMS_NORM_MUL_ADD (post-norm residual)
    //   MUL_MAT + ADD       -> HTP_OP_MUL_MAT_ADD     (bias add inside kernel)
    //   3x MUL_MAT (Q,K,V)  -> HTP_OP_MUL_MAT_NX      (via NPU execute_op)
    //   2x MUL_MAT (gate,up)-> HTP_OP_MUL_MAT_NX      (via NPU execute_op)
    //
    // QKV/FFN fusion eligibility:
    //   quantized src0 + F32 src1 + !mm_is_hmx_eligible.
    //   HMX-eligible MUL_MATs are excluded: fusion redirects to HVX fused
    //   kernels, while HMX-eligible ops benefit more from the HMX pipeline.
    if (!cache_hit) {
        // Count src usages of each ORIGINAL ggml tensor from the FULL compute
        // graph. Fusable intermediates must have exactly one consumer in the
        // entire graph (not just DSP ops), otherwise fusion would break other
        // consumers. Keyed by the original tensor pointer; fusion checks look
        // up through the generic-registered side of each link (unary/GLU ops
        // register via the opnode dummy pool, so their slots hold copies).
        std::unordered_map<const ggml_tensor *, int> src_use_count;
        {
            for (int ni = 0; ni < cgraph->n_nodes; ni++) {
                const ggml_tensor * node = cgraph->nodes[ni];
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (node->src[s]) {
                        src_use_count[node->src[s]]++;
                    }
                }
            }
        }

        // Same-tensor link across op descriptor slots (see src_use_count note).
        // Compared through htp_tensor_data_ptr rather than ->data: raw,
        // htp_tensor_collapse_rows and htp_tensor_lower_f16 registrations of one
        // source disagree on ->data once F16 lowering is on (only the lowered
        // path compacts a view's pointer), while the effective data pointer is
        // derivation-independent. With no lowering flag set it returns ->data
        // unchanged, so this is a no-op today.
        auto same_tensor = [&](int32_t a_idx, int32_t b_idx) {
            return a_idx >= 0 && b_idx >= 0 &&
                   htp_tensor_data_ptr(tensor_src[a_idx]) != nullptr &&
                   htp_tensor_data_ptr(tensor_src[a_idx]) == htp_tensor_data_ptr(tensor_src[b_idx]);
        };

        std::vector<hex_op_desc> fused_ops;
        fused_ops.reserve(hex_ops.size());
        size_t n_rms_norm_mul = 0;
        size_t n_mul_mat_add  = 0;
        size_t n_mul_mat_qkv  = 0;
        size_t n_mul_mat_ffn  = 0;
        size_t n_mm_add_skip_use_count    = 0;  // MUL_MAT+ADD candidate but src_use_count > 1
        size_t n_mm_add_skip_not_adjacent = 0;  // MUL_MAT not followed by ADD
        size_t n_mm_add_skip_vtcm         = 0;  // MUL_MAT+ADD candidate but VTCM budget exceeded

        const size_t vtcm_budget = ctx->vtcm_size;
        // QKV/FFN fusion prerequisites:
        //   - dispatches via NPU execute_op, which provides
        //     op_matmul_nx as dedicated fused kernel (htp/matmul-ops.c).
        // htp_arch>=V73 is required because op_matmul_nx uses HMX instructions.
        bool qkv_ffn_enabled = (ctx->socinfo.htp_arch >= V73 && is_opfusion_enabled(OPFUSE_QKV_FFN_NX));
        for (size_t i = 0; i < hex_ops.size(); i++) {
            hex_op_desc op = hex_ops[i];

            // RMS_NORM + MUL -> RMS_NORM_MUL
            // RMS_NORM + MUL + ADD -> RMS_NORM_MUL_ADD (post-norm residual, PR-31822)
            if (is_opfusion_enabled(OPFUSE_RMS_NORM_MUL) && op.opcode == GGML_OP_RMS_NORM && i + 1 < hex_ops.size()) {
                const hex_op_desc & next = hex_ops[i + 1];
                if (next.opcode == GGML_OP_MUL &&
                    same_tensor(next.src_idx[0], op.dst_idx[0]) &&
                    src_use_count[tensor_src[next.src_idx[0]]] == 1) {
                    // Fused kparams via the shared solver. Solve BEFORE mutating
                    // the op: the solver declines some shapes (e.g. 3-D norm
                    // inputs) and a declined solve must keep the unfused pair
                    // instead of shipping zeroed kparams.
                    struct htp_unary_kernel_params tk;
                    const ggml_tensor * t_in  = tensor_src[op.src_idx[0]];
                    const ggml_tensor * t_w   = tensor_src[next.src_idx[1]];
                    const ggml_tensor * t_out = tensor_src[next.dst_idx[0]];
                    size_t consumed = 2;
                    bool  fused     = false;
                    htp_opnode rn_tmp(HTP_OP_RMS_NORM_MUL);
                    rn_tmp.inputs  = { t_in, t_w };
                    rn_tmp.outputs = { t_out };
                    if (op.src_idx[0] >= 0 && next.src_idx[1] >= 0 && next.dst_idx[0] >= 0 &&
                        htp_kparams_solve(ctx, rn_tmp)) {
                        memcpy(&tk, rn_tmp.kernel_params, sizeof(tk));
                        op.htp_opcode = HTP_OP_RMS_NORM_MUL;
                        op.src_idx[1] = next.src_idx[1];
                        op.dst_idx[0] = next.dst_idx[0];
                        memcpy(op.kernel_params, &tk, sizeof(tk));
                        fused = true;
                        // fold a trailing residual add: dst = rms_norm(x) * w + r
                        if (i + 2 >= hex_ops.size()) {
#if FUSE_REJECT_DBG
                            dbg_fuse_add_short++;
#endif
                        } else if (src_use_count[tensor_src[op.dst_idx[0]]] != 1) {
#if FUSE_REJECT_DBG
                            dbg_fuse_add_usecount++;
#endif
                        } else {
                            const hex_op_desc & add = hex_ops[i + 2];
                            int32_t r_idx = -1;
                            if (add.opcode == GGML_OP_ADD && add.dst_idx[0] >= 0) {
                                if (same_tensor(add.src_idx[0], op.dst_idx[0])) {
                                    r_idx = add.src_idx[1];
                                } else if (same_tensor(add.src_idx[1], op.dst_idx[0])) {
                                    r_idx = add.src_idx[0];
                                }
#if FUSE_REJECT_DBG
                                else { dbg_fuse_add_sametensor++; }
#endif
                            }
#if FUSE_REJECT_DBG
                            else { dbg_fuse_add_notadd++; }
#endif
                            const ggml_tensor * r = (r_idx >= 0) ? tensor_src[r_idx] : nullptr;
                            // Not ggml_are_same_layout: F16 lowering rewrites a
                            // registered copy's type to F16 and halves nb, so a
                            // lowered registration and a raw one disagree there
                            // while describing the same logical elementwise
                            // layout (that asymmetry alone killed every residual
                            // fold). Compare element counts and dtype-normalized
                            // strides; whether the fused kernel accepts a mixed
                            // storage format is left to the kparams solve below.
                            bool same_layout = false;
                            if (r_idx >= 0 && r) {
                                const size_t ea = ggml_type_size(t_in->type);
                                const size_t eb = ggml_type_size(r->type);
                                same_layout = ea > 0 && eb > 0;
                                for (int d = 0; d < GGML_MAX_DIMS && same_layout; d++) {
                                    if (t_in->ne[d] != r->ne[d] || t_in->nb[d] * eb != r->nb[d] * ea) {
                                        same_layout = false;
                                    }
                                }
                            }
                            if (r_idx >= 0 && r && same_layout) {
                                struct htp_unary_kernel_params tk2;
                                htp_opnode rnm_tmp(HTP_OP_RMS_NORM_MUL_ADD);
                                rnm_tmp.inputs  = { t_in, t_w, r };
                                rnm_tmp.outputs = { tensor_src[add.dst_idx[0]] };
                                if (htp_kparams_solve(ctx, rnm_tmp)) {
                                    memcpy(&tk2, rnm_tmp.kernel_params, sizeof(tk2));
                                    op.htp_opcode = HTP_OP_RMS_NORM_MUL_ADD;
                                    op.src_idx[2] = r_idx;
                                    op.dst_idx[0] = add.dst_idx[0];
                                    memcpy(op.kernel_params, &tk2, sizeof(tk2));
                                    consumed = 3;
#if FUSE_REJECT_DBG
                                    dbg_fuse_add_pass++;
#endif
                                }
#if FUSE_REJECT_DBG
                                else { dbg_fuse_add_solve++; }
#endif
                            }
#if FUSE_REJECT_DBG
                            else { dbg_fuse_add_layout++; }
#endif
                        }
                    }
                    if (fused) {
                        fused_ops.push_back(op);
                        i += consumed - 1;
                        n_rms_norm_mul++;
#if FUSE_REJECT_DBG
                        dbg_fuse_rms_norm_mul++;
#endif
                        continue;
                    }
                }
            }

            if (qkv_ffn_enabled && op.opcode == GGML_OP_MUL_MAT && op.htp_opcode != HTP_OP_HADAMARD) {
                // QKV fusion: 3 MUL_MAT (Q,K,V) -> HTP_OP_MUL_MAT_NX.
                // The Q/K/V MUL_MATs may appear in either Q,K,V or Q,V,K order
                // depending on the model (e.g. Gemma4/Llama3 uses Q,K,V, Qwen3 uses Q,V,K).
                // Detect the actual order from tensor names and map src/dst accordingly.
                // NX layout: src[0..n_weights-1] = weights, src[n_weights] = activation;
                //            dst[0..n_weights-1] = outputs.
                if (i + 2 < hex_ops.size()) {
                    const hex_op_desc & next1 = hex_ops[i + 1];
                    const hex_op_desc & next2 = hex_ops[i + 2];
                    if (next1.opcode == GGML_OP_MUL_MAT && next2.opcode == GGML_OP_MUL_MAT) {
                        const ggml_tensor * n_q = tensor_src[op.dst_idx[0]];
                        const ggml_tensor * n1  = tensor_src[next1.dst_idx[0]];
                        const ggml_tensor * n2  = tensor_src[next2.dst_idx[0]];
                        if (is_qkv_mergeable(ctx, n_q, n1, n2)) {
                            // Determine which of n1/n2 is K and which is V by tensor name.
                            // Models name their Q/K/V projection outputs as Qcur-* / Kcur-* /Vcur-*.
                            auto is_k = [](const ggml_tensor * t) { return t && strstr(t->name, "Kcur"); };
                            auto is_v = [](const ggml_tensor * t) { return t && strstr(t->name, "Vcur"); };

                            const ggml_tensor * n_k = nullptr;
                            const ggml_tensor * n_v = nullptr;
                            (void)n_v; // used in GGMLHEXAGON_LOG_DEBUG
                            const hex_op_desc * op_k = nullptr;
                            const hex_op_desc * op_v = nullptr;
                            bool k_name_match = is_k(n1) && is_v(n2);
                            bool v_name_match = is_v(n1) && is_k(n2);
                            bool can_fuse_qkv = true;
                            if (k_name_match) {
                                // Q, K, V order (Gemma4, Llama3)
                                n_k = n1; op_k = &next1;
                                n_v = n2; op_v = &next2;
                            } else if (v_name_match) {
                                // Q, V, K order (Qwen3)
                                n_k = n2; op_k = &next2;
                                n_v = n1; op_v = &next1;
                            } else {
                                // K and V weights have identical shapes (verified by
                                // is_qkv_mergeable), so structural check cannot tell K
                                // from V. Skip fusion to avoid silent misordering.
                                if (!ctx->warned_qkv_name) {
                                    ctx->warned_qkv_name = true;
                                    GGMLHEXAGON_LOG_ALWAYS(
                                        "QKV fusion: cannot identify K/V by tensor name "
                                        "(n1='%s', n2='%s'), skipping fusion. "
                                        "Expected names containing 'Kcur'/'Vcur'.",
                                        n1->name[0] ? n1->name : "?",
                                        n2->name[0] ? n2->name : "?");
                                }
                                can_fuse_qkv = false;
                            }

                            if (can_fuse_qkv) {
                                struct htp_mm_kernel_params kparams;
                                ggml_hexagon_precompute_fused_qkv_params(ctx, n_k->src[0], n_k->src[1], n_q, &kparams);
                                kparams.n_weights = 3;
                                // Mempool-pressure guard: when the model doesn't fit the
                                // single ION mempool, NX-fused weights and the shared activation
                                // span the per-batch mirror window in ways Phase 3 cannot predict
                                // and the fuse path can produce stale or overlapping reads. Skip
                                // NX and fall back to three independent MUL_MATs when utilization
                                // crosses mirror_threshold (config [cdsp] mirror_threshold).
                                const bool mempool_overflow =
                                    ctx->rpc_mempool_len > 0 &&
                                    (double) ctx->rpc_mempool_usage / (double) ctx->rpc_mempool_len > (double) g_hexagon_appcfg.mirror_threshold;
                                if (mempool_overflow) {
                                    GGMLHEXAGON_LOG_ALWAYS("skip QKV fusion: mempool pressure (usage=%zu/%zu)",
                                        (size_t) ctx->rpc_mempool_usage, (size_t) ctx->rpc_mempool_len);
                                } else if (kparams.kernel_type != HTP_MM_KERNEL_UNSUPPORTED &&
                                           (size_t)kparams.vtcm_size <= vtcm_budget) {
                                    int32_t wq_idx  = op.src_idx[0];
                                    int32_t x_idx   = op.src_idx[1];
                                    int32_t q_dst   = op.dst_idx[0];
                                     op.htp_opcode   = HTP_OP_MUL_MAT_NX;
                                    // NX layout: src[0..n_weights-1] = weights, src[n_weights] = activation
                                    op.src_idx[0]   = wq_idx;            // Wq
                                    op.src_idx[1]   = op_k->src_idx[0];  // Wk
                                    op.src_idx[2]   = op_v->src_idx[0];  // Wv
                                    op.src_idx[3]   = x_idx;             // x (activation, last)
                                    op.dst_idx[0]   = q_dst;             // Q
                                    op.dst_idx[1]   = op_k->dst_idx[0];  // K
                                    op.dst_idx[2]   = op_v->dst_idx[0];  // V
                                    op.dst_idx[3]   = -1;
                                    for (int s = 4; s < HTP_OP_MAX_INPUTS; s++) op.src_idx[s] = -1;
                                    memcpy(op.kernel_params, &kparams, sizeof(kparams));
                                    fused_ops.push_back(op);
                                    i += 2;
                                    n_mul_mat_qkv++;
                                    ctx->n_fused_qkv_cum++;
                                    GGMLHEXAGON_LOG_DEBUG("DBG QKV fusion: q=%s k=%s v=%s | Wq[t%d] Wk[t%d] Wv[t%d] x[t%d] | Q[t%d] K[t%d] V[t%d]",
                                                             n_q->name ? n_q->name : "?",
                                                             n_k->name ? n_k->name : "?",
                                                             n_v->name ? n_v->name : "?",
                                                             wq_idx, op_k->src_idx[0], op_v->src_idx[0], x_idx,
                                                             q_dst, op_k->dst_idx[0], op_v->dst_idx[0]);
                                    continue;
                                } else {
                                    GGMLHEXAGON_LOG_INFO("skip QKV fusion: VTCM needed (%d) > budget (%zu)", (int)kparams.vtcm_size, vtcm_budget);
                                }
                            }
                        }
                    }
                }

                // FFN fusion: 2 MUL_MAT (gate,up) -> HTP_OP_MUL_MAT_NX.
                // Current op is gate, next is up.
                // NX layout: src[0]=Wgate, src[1]=Wup, src[2]=y(activation);
                //            dst[0]=gate, dst[1]=up.
                // Only triggers when is_mergeable_mul_mat returns true
                // (quantized src0 + F32 src1 + !mm_is_hmx_eligible).
                if (i + 1 < hex_ops.size()) {
                    const hex_op_desc & next = hex_ops[i + 1];
                    if (next.opcode == GGML_OP_MUL_MAT) {
                        const ggml_tensor * n_gate = tensor_src[op.dst_idx[0]];
                        const ggml_tensor * n_up   = tensor_src[next.dst_idx[0]];
                        if (is_mergeable_mul_mat_pair(ctx, n_gate, n_up)) {
                            struct htp_mm_kernel_params kparams;
                            ggml_hexagon_precompute_fused_ffn_params(ctx, n_gate->src[0], n_gate->src[1], n_gate, &kparams);
                            kparams.n_weights = 2;
                            // Mempool-pressure guard: see QKV fusion comment for rationale;
                            // crosses mirror_threshold (config [cdsp] mirror_threshold).
                            const bool mempool_overflow =
                                ctx->rpc_mempool_len > 0 &&
                                (double) ctx->rpc_mempool_usage / (double) ctx->rpc_mempool_len > (double) g_hexagon_appcfg.mirror_threshold;
                            if (mempool_overflow) {
                                GGMLHEXAGON_LOG_ALWAYS("skip FFN fusion: mempool pressure (usage=%zu/%zu)",
                                    (size_t) ctx->rpc_mempool_usage, (size_t) ctx->rpc_mempool_len);
                            } else if (kparams.kernel_type != HTP_MM_KERNEL_UNSUPPORTED &&
                                       (size_t)kparams.vtcm_size <= vtcm_budget) {
                                op.htp_opcode = HTP_OP_MUL_MAT_NX;
                                // NX layout: src[0..n_weights-1] = weights, src[n_weights] = activation
                                int32_t wgate_idx = op.src_idx[0];
                                int32_t y_idx     = op.src_idx[1];  // activation (save before overwrite)
                                op.src_idx[0] = wgate_idx;           // Wgate
                                op.src_idx[1] = next.src_idx[0];     // Wup
                                op.src_idx[2] = y_idx;               // y (activation, last)
                                op.src_idx[3] = -1;
                                // dst[0]=gate (keep)
                                op.dst_idx[1] = next.dst_idx[0];
                                op.dst_idx[2] = -1;
                                op.dst_idx[3] = -1;
                                for (int s = 4; s < HTP_OP_MAX_INPUTS; s++) op.src_idx[s] = -1;
                                size_t consumed = 1;
                                // Fold a trailing GLU (gate/up -> GEGLU) into the NX so the
                                // gate/up activations never round-trip through VTCM/DRAM.
                                // Mirrors htp-fusion.cpp fuse_mul_mat_nx_glu: the fused op
                                // must ship opcode MUL_MAT_NX_GLU (the kernel routes the GLU
                                // output path on the opcode, not on kparams.glu_op) and the
                                // gate/up order must follow the GLU's src order.
                                if (i + 2 < hex_ops.size()) {
                                    const hex_op_desc & glu = hex_ops[i + 2];
                                    if (htp_op_is_glu((uint32_t) glu.htp_opcode) &&
                                        src_use_count[tensor_src[op.dst_idx[0]]] == 1 &&
                                        src_use_count[tensor_src[op.dst_idx[1]]] == 1) {
                                        int32_t w_gate_i = -1, w_up_i = -1;
                                        if (same_tensor(glu.src_idx[0], op.dst_idx[0]) &&
                                            same_tensor(glu.src_idx[1], op.dst_idx[1])) {
                                            w_gate_i = op.src_idx[0];
                                            w_up_i   = op.src_idx[1];
                                        } else if (same_tensor(glu.src_idx[0], op.dst_idx[1]) &&
                                                   same_tensor(glu.src_idx[1], op.dst_idx[0])) {
                                            w_gate_i = op.src_idx[1];
                                            w_up_i   = op.src_idx[0];
                                        }
                                        if (w_gate_i >= 0 && w_up_i >= 0) {
                                            const ggml_tensor * w_gate = tensor_src[w_gate_i];
                                            const ggml_tensor * w_up   = tensor_src[w_up_i];
                                            const ggml_tensor * act    = tensor_src[op.src_idx[2]];
                                            const ggml_tensor * dst    = tensor_src[glu.dst_idx[0]];
                                            const bool collapse =
                                                htp_matmul_can_collapse(w_gate, act, dst) &&
                                                htp_matmul_can_collapse(w_up, act, dst);
                                            const ggml_tensor x_c = collapse ? htp_tensor_collapse_rows(act) : *act;
                                            const ggml_tensor d_c = collapse ? htp_tensor_collapse_rows(dst) : *dst;
                                            struct htp_mm_kernel_params gk;
                                            memset(&gk, 0, sizeof(gk));
                                            gk.glu_op = (uint8_t) glu.htp_opcode;
                                            htp_opnode glu_tmp(HTP_OP_MUL_MAT_NX_GLU);
                                            glu_tmp.inputs  = { w_gate, w_up, &x_c };
                                            glu_tmp.outputs = { &d_c };
                                            glu_tmp.set_kparams(gk);
                                            if (htp_kparams_solve(ctx, glu_tmp)) {
                                                memcpy(&gk, glu_tmp.kernel_params, sizeof(gk));
                                                memcpy(op.kernel_params, &gk, sizeof(gk));
                                                op.htp_opcode = HTP_OP_MUL_MAT_NX_GLU;
                                                op.src_idx[0] = w_gate_i;
                                                op.src_idx[1] = w_up_i;
                                                op.dst_idx[0] = glu.dst_idx[0];
                                                op.dst_idx[1] = -1;
                                                consumed = 2;
                                            }
                                        }
                                    }
                                }
                                if (consumed == 1) {
                                    memcpy(op.kernel_params, &kparams, sizeof(kparams));
                                }
                                fused_ops.push_back(op);
                                i += consumed;
                                n_mul_mat_ffn++;
                                ctx->n_fused_ffn_cum++;
                                GGMLHEXAGON_LOG_DEBUG("DBG FFN fusion: gate=%s up=%s | Wgate[t%d] y[t%d] Wup[t%d] | gate[t%d] up[t%d]",
                                                          n_gate->name ? n_gate->name : "?",
                                                          n_up->name ? n_up->name : "?",
                                                          wgate_idx, y_idx, next.src_idx[0],
                                                          op.dst_idx[0], next.dst_idx[0]);
                                continue;
                            } else {
                                GGMLHEXAGON_LOG_DEBUG("skip FFN fusion: VTCM needed (%d) > budget (%zu)",
                                                      (int)kparams.vtcm_size, vtcm_budget);
                            }
                        }
                    }
                }
            }

            // MUL_MAT + ADD -> MUL_MAT_ADD (bias add inside matmul kernel)
            // Only applies to pre-norm models where MUL_MAT (down_proj)
            // is immediately followed by residual ADD. Gemma uses post-norm
            // (MUL_MAT -> RMS_NORM -> MUL -> ADD), so this won't trigger there.
            //
            // Gate: only fuse for HMX-eligible or single-row (decode).
            // Multi-row HVX matmuls benefit less from fusing the bias add
            // and the VTCM layout would need to accommodate src2.
            if (is_opfusion_enabled(OPFUSE_MUL_MAT_ADD) && op.opcode == GGML_OP_MUL_MAT &&
                op.htp_opcode != HTP_OP_HADAMARD && i + 1 < hex_ops.size()) {
                const hex_op_desc & next = hex_ops[i + 1];
                if (next.opcode == GGML_OP_ADD &&
                    (same_tensor(next.src_idx[0], op.dst_idx[0]) || same_tensor(next.src_idx[1], op.dst_idx[0]))) {
                    if (src_use_count[tensor_src[op.dst_idx[0]]] != 1) {
                        n_mm_add_skip_use_count++;
                    } else {
                        int32_t bias_idx = -1;
                        if (next.src_idx[0] == op.dst_idx[0]) {
                            bias_idx = next.src_idx[1];
                        } else if (next.src_idx[1] == op.dst_idx[0]) {
                            bias_idx = next.src_idx[0];
                        }
                        if (bias_idx >= 0) {
                            const ggml_tensor * bias_tensor = tensor_src[bias_idx];
                            const ggml_tensor * w_tensor    = tensor_src[op.src_idx[0]];
                            const ggml_tensor * a_tensor    = tensor_src[op.src_idx[1]];
                            const ggml_tensor * d_tensor    = tensor_src[next.dst_idx[0]];
                            const int src1_nrows = a_tensor->ne[1] * a_tensor->ne[2] * a_tensor->ne[3];

                            // keep the unfused params: restore them if the fusion is skipped
                            struct htp_mm_kernel_params kparams_orig;
                            memcpy(&kparams_orig, op.kernel_params, sizeof(kparams_orig));

                            // Recompute the full kernel params with the bias slice,
                            // mirroring upstream ggml_hexagon_precompute_fused_matmul_add_params:
                            // the DSP reads vtcm_bias_size as the bias DMA size and the
                            // VTCM solvers must account for the extra bias region.
                            ggml_hexagon_precompute_mm_params(ctx, w_tensor, a_tensor, d_tensor, op, false, bias_tensor);
                            const struct htp_mm_kernel_params * kparams_fused =
                                (const struct htp_mm_kernel_params *) op.kernel_params;

                            bool can_fuse = bias_tensor->type == GGML_TYPE_F32 &&
                                ((kparams_fused->n_hmx > 0) || (src1_nrows == 1));
                            if (!can_fuse) {
                                GGMLHEXAGON_LOG_DEBUG("[AP-FUSE-MM_ADD-SKIP-CANFUSE] src0='%s' src1='%s' "
                                    "n_hmx=%u src1_nrows=%d kernel_type=%d",
                                    w_tensor->name, a_tensor->name,
                                    kparams_fused->n_hmx, src1_nrows, kparams_fused->kernel_type);
                            }

                            if (can_fuse && kparams_fused->n_hmx > 0 && kparams_orig.n_hmx > 0 &&
                                (kparams_fused->m_chunk < kparams_orig.m_chunk ||
                                 kparams_fused->n_chunk < kparams_orig.n_chunk ||
                                 kparams_fused->n_act_hvx < kparams_orig.n_act_hvx)) {
                                can_fuse = false;  // HMX efficiency reduced
                            }

                            if (can_fuse &&
                                (kparams_fused->kernel_type == HTP_MM_KERNEL_UNSUPPORTED ||
                                 (size_t) kparams_fused->vtcm_size > vtcm_budget)) {
                                can_fuse = false;
                                GGMLHEXAGON_LOG_INFO("skip MUL_MAT_ADD fusion: VTCM needed (%d) > budget (%zu)",
                                                       kparams_fused->vtcm_size, vtcm_budget);
                                n_mm_add_skip_vtcm++;
                            }

                            if (can_fuse) {
                                op.htp_opcode = HTP_OP_MUL_MAT_ADD;
                                op.src_idx[2] = bias_idx;
                                op.dst_idx[0] = next.dst_idx[0];
                                fused_ops.push_back(op);
                                i++;
                                n_mul_mat_add++;
                                ctx->n_fused_mm_add_cum++;
                                continue;
                            }

                            memcpy(op.kernel_params, &kparams_orig, sizeof(kparams_orig));
                            n_mm_add_skip_use_count++;
                        }
                    }
                } else {
                    n_mm_add_skip_not_adjacent++;
                }
            }

            fused_ops.push_back(op);
        }

        if (n_rms_norm_mul + n_mul_mat_add + n_mul_mat_qkv + n_mul_mat_ffn > 0) {
            GGMLHEXAGON_LOG_DEBUG("op-fusion: %zu ops -> %zu ops (%zu RMS_NORM_MUL, %zu MUL_MAT_ADD, %zu MUL_MAT_QKV, %zu MUL_MAT_FFN)",
                                    hex_ops.size(), fused_ops.size(),
                                    n_rms_norm_mul, n_mul_mat_add, n_mul_mat_qkv, n_mul_mat_ffn);
            hex_ops = std::move(fused_ops);
        }
        if (n_mm_add_skip_use_count > 0 || n_mm_add_skip_not_adjacent > 0 || n_mm_add_skip_vtcm > 0) {
            GGMLHEXAGON_LOG_DEBUG("mm_add fusion diag: skip_use_count=%zu skip_not_adjacent=%zu skip_vtcm=%zu",
                                    n_mm_add_skip_use_count, n_mm_add_skip_not_adjacent, n_mm_add_skip_vtcm);
        }
    }  // end if (!cache_hit) for Phase 3
#if FUSE_REJECT_DBG
    dbg_fuse_dump();
#endif

    n_ops = (uint32_t)hex_ops.size();

    // ---- Cache save: store Phase 1/2/3 result keyed by content_hash ----
    // Only on miss, and only when the cache is on. tensor_src/collapsed_pool
    // were built straight into the entry above, so only the remaining fields
    // are copied over here.
    if (!cache_hit && entry_ptr) {
        auto & entry = *entry_ptr;
        entry.n_tensors = (int)n_tensors;
        entry.n_ops     = (int)n_ops;
        entry.supported_nodes.assign(supported_nodes.begin(), supported_nodes.end());
        entry.hex_ops.assign(hex_ops.begin(), hex_ops.end());
        entry.is_weight.assign(is_weight.begin(), is_weight.end());
        // Bound the cache to avoid unbounded growth across many distinct graphs.
        // unordered_map iteration order is arbitrary, so evict the true
        // FIFO-oldest entry by sequence number instead of erase(begin()).
        // Linear scan is fine: eviction is rare and the map holds at most
        // CGRAPH_CACHE_MAX + 1 entries.
        entry.insert_seq = ++ctx->cgraph_cache_seq;
        if (ctx->cgraph_cache.size() > ctx->CGRAPH_CACHE_MAX) {
            auto oldest = ctx->cgraph_cache.begin();
            for (auto it = ctx->cgraph_cache.begin(); it != ctx->cgraph_cache.end(); ++it) {
                if (it->second.insert_seq < oldest->second.insert_seq) {
                    oldest = it;
                }
            }
            ctx->cgraph_cache.erase(oldest);
        }
    }

    t_p3 = t_start; t_start = ggml_time_us(); ctx->cum_p3_us += t_start - t_p3;

    // ---- Phase 4: compute layout sizes ----
    const uint32_t hdr_size      = (uint32_t)sizeof(hex_batch_hdr);                 // 24 bytes
    const uint32_t ops_region    = (uint32_t)(n_ops * sizeof(hex_op_desc));         // 240*N
    const uint32_t tens_region   = (uint32_t)(n_tensors * sizeof(hex_tensor_desc)); // 112*M
    // align ops/tensors regions to HEX_OP_ALIGN (128B) for NPU cache-line/DMA friendliness
    const uint32_t ops_offset       = (hdr_size + HEX_OP_ALIGN - 1) & ~(HEX_OP_ALIGN - 1);
    const uint32_t tensors_offset   = ops_offset + ((ops_region + HEX_OP_ALIGN - 1) & ~(HEX_OP_ALIGN - 1));
    const uint32_t total_desc_size  = tensors_offset + tens_region;

    t_p4 = t_start; t_start = ggml_time_us(); ctx->cum_p4_us += t_start - t_p4;

    // AP-side guard: fail early if batch exceeds NPU static array limits.
    // Values must stay in sync with htp/entry.c. The tensor limit fails the
    // batch; the weight limit only warns because entry.c degrades gracefully
    // when WEIGHT_INVAL_MAX_PTRS overflows (per-use invalidate).
    enum {
        AP_NPU_MAX_TENSORS   = 4096,   // NPU_OPT_MAX_TENSORS in entry.c
        AP_NPU_MAX_WEIGHTS   = 4096,   // WEIGHT_INVAL_MAX_PTRS in entry.c
    };
    if (n_tensors > AP_NPU_MAX_TENSORS) {
        GGMLHEXAGON_LOG_ERROR("mempool-batch: n_tensors=%u exceeds NPU limit %u; reduce graph size or split batch",
                              n_tensors, (uint32_t)AP_NPU_MAX_TENSORS);
        return GGML_STATUS_FAILED;
    }
    if (n_ops > (uint32_t)AP_NPU_MAX_TENSORS * 4) {
        // entry.c rejects n_ops > NPU_OPT_MAX_TENSORS * 4
        GGMLHEXAGON_LOG_ERROR("mempool-batch: n_ops=%u exceeds NPU limit %d", n_ops, AP_NPU_MAX_TENSORS * 4);
        return GGML_STATUS_FAILED;
    }
    {
        uint32_t n_weights = 0;
        for (uint32_t i = 0; i < n_tensors; i++) {
            n_weights += is_weight[i] ? 1u : 0u;
        }
        if (n_weights > (uint32_t)AP_NPU_MAX_WEIGHTS) {
            GGMLHEXAGON_LOG_WARN("mempool-batch: %u weights exceed WEIGHT_INVAL_MAX_PTRS %d; "
                                 "NPU will re-invalidate weights on every use (perf degraded)",
                                 n_weights, AP_NPU_MAX_WEIGHTS);
        }
    }

    // ---- Phase 5: handle heap tensors -> mirror into mempool ----
    int64_t t_prev = ggml_time_us();
    if (g_hexagon_appcfg.dump_debug_info) {
        GGMLHEXAGON_LOG_ALWAYS("[AP-DIAG-ENTRY] batch_call=%llu n_tensors=%u n_ops=%zu",
            (unsigned long long)ctx->rpc_batch_call_count, n_tensors, hex_ops.size());
    }
    // Three-step approach:
    //   Step 1: Collect unique data pointers and compute max mirror size per buffer
    //   Step 2: Allocate one mirror per unique buffer (not per tensor)
    //   Step 3: Build per-tensor mirror offset lookup and mirrors list for copy-back
    // This ensures: (a) shared buffers get one mirror with max size,
    //               (b) each tensor descriptor gets correct ne/nb.
    //
    // Mirrors are keyed by the root parent's data pointer (following the
    // view_src chain). View tensors with non-zero view_offs share their
    // parent's mirror: the per-tensor data_offset is parent_mirror_offset +
    // view_offs. This prevents stale data when a producer op (e.g. MUL_MAT)
    // writes to the parent mirror and a consumer op (e.g. ROPE) reads via a
    // view with a non-zero offset.
    struct ion_mirror {
        int32_t  tensor_idx;
        void *   original_data;
        uint32_t mirror_offset;
        uint32_t data_len;
    };
    std::vector<ion_mirror> mirrors;

    // Step 1: Collect unique data pointers and max sizes
    struct buffer_mirror_info {
        uint32_t mirror_offset;
        uint32_t max_data_len;
        bool     allocated;
        bool     is_f32;
    };
    std::unordered_map<void *, buffer_mirror_info> buffer_mirrors_map;

    for (int32_t tidx = 0; tidx < (int32_t)n_tensors; tidx++) {
        ggml_tensor * t = tensor_src[tidx];
        if (!t->data) continue;

        const char * data_ptr = (const char *)t->data;
        if (data_ptr >= pool_base && data_ptr < pool_base + (ptrdiff_t)pool_size) {
            continue;  // already in mempool
        }

        // Find root parent: view tensors with non-zero view_offs must share
        // their parent's mirror so that producer writes (to parent mirror) are
        // visible to consumer reads (via view mirror at parent+offset).
        ggml_tensor * root = t;
        while (root->view_src) {
            root = root->view_src;
        }
        void * mirror_key = root->data;
        if (!mirror_key) continue;

        // If root parent lives in the mempool, the view is also in-pool
        // (view data = root data + view_offs, both within pool bounds).
        const char * root_ptr = (const char *)mirror_key;
        if (root_ptr >= pool_base && root_ptr < pool_base + (ptrdiff_t)pool_size) {
            continue;
        }

        // Size mirror to cover root parent's full allocation so that all
        // views (at various offsets) fit within the same mirror region.
        uint32_t t_size = (uint32_t)ggml_nbytes(root);
        bool is_quant_weight = is_weight[tidx] && root->type != GGML_TYPE_F32 && root->type != GGML_TYPE_F16 && root->type != GGML_TYPE_BF16;
        if (is_quant_weight) {
            size_t repacked = ggml_hexagon_repacked_size(root->type, root->ne[0], root->ne[1], root->ne[2], root->ne[3]);
            if (repacked > 0) t_size = (uint32_t)repacked;
        }

        // Weight mirror cache: skip re-mirroring unchanged weight tensors.
        // Weights are read-only and their data doesn't change between calls,
        // so reuse the mirror allocation from a previous graph_compute call.
        // Dirty entries (set_tensor since last compute) also skip allocation;
        // Step 3 re-copies the updated host data into the existing region.
        if (is_weight[tidx]) {
            auto cache_it = ctx->weight_mirror_cache.find((const void *)mirror_key);
            if (cache_it != ctx->weight_mirror_cache.end() &&
                cache_it->second.mirror_size == t_size) {
                continue;  // cache hit; offset resolved in Step 3
            }
        }

        auto it = buffer_mirrors_map.find(mirror_key);
        if (it == buffer_mirrors_map.end()) {
            buffer_mirrors_map[mirror_key] = {0, t_size, false, root->type == GGML_TYPE_F32};
        } else if (t_size > it->second.max_data_len) {
            it->second.max_data_len = t_size;
        }
    }

    // Step 2: Allocate mirrors for each unique data pointer.
    // Weight (persistent) mirrors are allocated before temp mirrors so persistent
    // regions stay contiguous at low offsets: buffer_mirrors_map is unordered, so
    // a single interleaved pass would let saved_mempool_usage swallow temp space
    // allocated before a weight mirror (leaking it on every call).
    size_t data_limit = pool_size;

    // Partition data pointers into weight (persistent) and temp mirrors.
    std::vector<void *> weight_bufs;
    std::vector<void *> temp_bufs;
    for (auto & kv : buffer_mirrors_map) {
        void * data_ptr = kv.first;
        bool is_weight_mirror = false;
        for (int32_t tidx = 0; tidx < (int32_t)n_tensors; tidx++) {
            ggml_tensor * t = tensor_src[tidx];
            if (!t->data || !is_weight[tidx]) continue;
            ggml_tensor * root = t;
            while (root->view_src) root = root->view_src;
            if (root->data == data_ptr) { is_weight_mirror = true; break; }
        }
        (is_weight_mirror ? weight_bufs : temp_bufs).push_back(data_ptr);
    }

    // Allocate one mirror; returns false on pool exhaustion.
    auto alloc_mirror = [&](void * data_ptr, bool is_weight_mirror) -> bool {
        buffer_mirror_info & info = buffer_mirrors_map[data_ptr];
        size_t mirror_size = info.max_data_len;
        size_t aligned_offset = (ctx->rpc_mempool_usage + 127u) & ~127u;

        if (aligned_offset + mirror_size > data_limit) {
            GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for mirror (%zu bytes)", mirror_size);
            return false;
        }

        uint32_t moff = (uint32_t)aligned_offset;
        void * ion_buf = (char *)ctx->rpc_mempool + moff;
        ctx->rpc_mempool_usage = aligned_offset + mirror_size;

        // Record mirror region. Weight mirrors are persistent (survive across calls);
        // non-weight mirrors are temporary (freed after each call).
        ion_pool_region mirror_region;
        mirror_region.offset = aligned_offset;
        mirror_region.size   = mirror_size;
        mirror_region.in_use = true;
        ctx->ion_regions.push_back(mirror_region);
        if (is_weight_mirror) {
            persistent_region_indices.push_back(ctx->ion_regions.size() - 1);
        } else {
            temp_region_indices.push_back(ctx->ion_regions.size() - 1);
        }

        memcpy(ion_buf, data_ptr, mirror_size);

        info.mirror_offset = moff;
        info.allocated = true;

        // Store weight mirrors in cache for reuse on subsequent calls.
        if (is_weight_mirror) {
            ctx->weight_mirror_cache[(const void *)data_ptr] = {moff, (uint32_t)mirror_size, false};
            GGMLHEXAGON_LOG_DEBUG("mempool-batch: weight cache store %p (size=%zu, offset=0x%x)",
                                  data_ptr, mirror_size, moff);
        }

        // copy-in integrity: NaN in source heap data, or mirror != source after memcpy
        if (g_hexagon_appcfg.dump_debug_info && info.is_f32 && mirror_size >= 16) {
            const float * s4 = (const float *)data_ptr;
            if (s4[0] != s4[0] || s4[1] != s4[1] || s4[2] != s4[2] || s4[3] != s4[3]) {
                GGMLHEXAGON_LOG_ALWAYS("[AP-DIAG-P2D-SRC-NAN] root=%p -> mpool=0x%x size=%zu src_first4=[%.4f, %.4f, %.4f, %.4f]",
                    data_ptr, moff, mirror_size, s4[0], s4[1], s4[2], s4[3]);
            }
            if (memcmp(data_ptr, ion_buf, 16) != 0) {
                const float * m4 = (const float *)ion_buf;
                GGMLHEXAGON_LOG_ALWAYS("[AP-DIAG-P2D-MISMATCH] root=%p -> mpool=0x%x size=%zu src=[%.4f, %.4f] mirror=[%.4f, %.4f]",
                    data_ptr, moff, mirror_size, s4[0], s4[1], m4[0], m4[1]);
            }
        }

        GGMLHEXAGON_LOG_DEBUG("mempool-batch: mirror buffer %p -> mempool offset=0x%x (%zu bytes) %s",
                              data_ptr, moff, mirror_size, is_weight_mirror ? "[persistent]" : "[temp]");
        return true;
    };

    bool mirror_alloc_ok = true;
    // Pass 1: weight (persistent) mirrors, contiguous at low offsets.
    for (void * data_ptr : weight_bufs) {
        if (!alloc_mirror(data_ptr, true)) { mirror_alloc_ok = false; break; }
    }
    if (mirror_alloc_ok) {
        // Weight mirrors now occupy a contiguous low range; raise the rollback point
        // once so the temp mirrors allocated below are fully reclaimed at call end.
        saved_mempool_usage = ctx->rpc_mempool_usage;
        // Pass 2: temp mirrors, reclaimed by the end-of-call bump-pointer rollback.
        for (void * data_ptr : temp_bufs) {
            if (!alloc_mirror(data_ptr, false)) { mirror_alloc_ok = false; break; }
        }
    }
    if (!mirror_alloc_ok) {
        std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
        for (size_t ri : temp_region_indices) {
            ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
        }
        ctx->rpc_mempool_usage = saved_mempool_usage;
        return GGML_STATUS_ALLOC_FAILED;
    }

    // Step 3: Build per-tensor mirror offset lookup and mirrors list for copy-back.
    local_mirror_offset.assign(n_tensors, UINT32_MAX);
    for (int32_t tidx = 0; tidx < (int32_t)n_tensors; tidx++) {
        ggml_tensor * t = tensor_src[tidx];
        if (!t->data) continue;

        const char * data_ptr = (const char *)t->data;
        if (data_ptr >= pool_base && data_ptr < pool_base + (ptrdiff_t)pool_size) {
            continue;  // already in mempool
        }

        // Find root parent to locate the shared mirror; accumulate view_offs
        // along the view chain (each view_offs is relative to its direct parent).
        ggml_tensor * root = t;
        uint32_t accumulated_view_offs = 0;
        while (root->view_src) {
            accumulated_view_offs += (uint32_t)root->view_offs;
            root = root->view_src;
        }
        void * mirror_key = root->data;
        if (!mirror_key) continue;

        const char * root_ptr = (const char *)mirror_key;
        if (root_ptr >= pool_base && root_ptr < pool_base + (ptrdiff_t)pool_size) {
            continue;  // root in mempool, view is also in mempool
        }

        // Weight mirror cache: use cached offset for unchanged weight tensors.
        // These were skipped in Step 1 (not added to buffer_mirrors_map).
        if (is_weight[tidx]) {
            auto cache_it = ctx->weight_mirror_cache.find((const void *)mirror_key);
            if (cache_it != ctx->weight_mirror_cache.end()) {
                uint32_t tensor_mirror_offset = cache_it->second.mirror_offset + accumulated_view_offs;
                local_mirror_offset[tidx] = tensor_mirror_offset;
                if (cache_it->second.dirty) {
                    // set_tensor ran since the last compute: re-copy the updated
                    // host data into the SAME persistent region (avoids leaking a
                    // new persistent mirror per runtime weight update).
                    void * ion_buf = (char *)ctx->rpc_mempool + cache_it->second.mirror_offset;
                    memcpy(ion_buf, mirror_key, cache_it->second.mirror_size);
                    cache_it->second.dirty = false;
                }
                // Cached weight mirrors are NOT added to the mirrors list:
                // they must not be copied back in Phase 10 (weights are read-only).
                continue;
            }
        }

        auto it = buffer_mirrors_map.find(mirror_key);
        if (it == buffer_mirrors_map.end() || !it->second.allocated) {
            GGMLHEXAGON_LOG_ERROR("mempool-batch: Step3 SKIP tensor[%d/%d] '%s' data=%p"
                " root=%p op=%d ne=[%lld,%lld,%lld,%lld] type=%d in_map=%d allocated=%d map_size=%zu",
                tidx, (int)n_tensors, (t->name[0] != 0) ? t->name : "?",
                t->data, (void*)root, (int)t->op,
                (long long)t->ne[0], (long long)t->ne[1],
                (long long)t->ne[2], (long long)t->ne[3],
                (int)t->type,
                it != buffer_mirrors_map.end() ? 1 : 0,
                (it != buffer_mirrors_map.end() && it->second.allocated) ? 1 : 0,
                buffer_mirrors_map.size());
            continue;
        }

        // For view tensors, data_offset must point to root_mirror_offset + the
        // accumulated view_offs (sum along the view chain) so the NPU reads the
        // view's data, not the root's start.
        uint32_t tensor_mirror_offset = it->second.mirror_offset + accumulated_view_offs;
        local_mirror_offset[tidx] = tensor_mirror_offset;

        ion_mirror m;
        m.tensor_idx    = tidx;
        m.original_data = t->data;
        m.mirror_offset = tensor_mirror_offset;
        m.data_len      = (uint32_t)ggml_nbytes(t);
        mirrors.push_back(m);
    }

    t_p5 = ggml_time_us() - t_prev; t_prev = ggml_time_us();

    // ---- Phase 6: track mempool offsets for repacked tiled weights ----
    // The pre-Phase-2 pass is the one repack site (mirrors dspqueue's
    // graph_repack): it tiles matmul weights in place and sets HTP_TENSOR_TILED.
    // Here we only record the pool offset of each flagged tensor so Phase 8 can
    // build the tiled NPU descriptor. Flag = data state: never tile (or claim
    // tiled) anything the repack pass skipped, e.g. gather tables in
    // COMPUTE-usage buffers and raw views over them.
    {
        for (uint32_t i = 0; i < n_tensors; i++) {
            ggml_tensor * t = tensor_src[i];
            if (!t || !t->data) continue;
            if ((ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_TILED) == 0) continue;

            if (ctx->tiled_pool_offsets.find(t->data) != ctx->tiled_pool_offsets.end()) {
                continue;  // already recorded on a prior graph_compute call
            }

            // Record the offset for Phase 8 - pool-resident weights only.
            // Heap-mirrored weights are deliberately skipped: their mirror
            // offset changes per call, so a cached value would point at
            // unrelated pool data. Phase 8 then leaves such tensors on the
            // generic descriptor path with the fresh mirror offset.
            const char * dp = (const char *)t->data;
            if (dp >= pool_base && dp < pool_base + (ptrdiff_t)pool_size) {
                ctx->tiled_pool_offsets[t->data] = (uint32_t)(dp - pool_base);
            }
        }
    }

    t_p6 = ggml_time_us() - t_prev; t_prev = ggml_time_us();

    // ---- Phase 7: allocate batch descriptor region in mempool ----
    size_t batch_align = HEX_BATCH_ALIGN;
    size_t batch_offset_raw = ctx->rpc_mempool_usage;
    size_t batch_offset_aligned = (batch_offset_raw + batch_align - 1) & ~(batch_align - 1);

    if (batch_offset_aligned + total_desc_size > data_limit) {
        GGMLHEXAGON_LOG_ERROR("mempool-batch: mempool full for batch desc (%zu bytes at offset %zu)",
                              total_desc_size, batch_offset_aligned);
        // free temp mirrors (descending order to keep indices valid), rollback bump
        std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
        for (size_t ri : temp_region_indices) {
            ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
        }
        ctx->rpc_mempool_usage = saved_mempool_usage;
        return GGML_STATUS_ALLOC_FAILED;
    }

    uint32_t batch_offset = (uint32_t)batch_offset_aligned;
    ctx->rpc_mempool_usage = batch_offset_aligned + total_desc_size;
    // Record batch descriptor as a temporary mempool region
    ion_pool_region batch_region;
    batch_region.offset = batch_offset_aligned;
    batch_region.size   = total_desc_size;
    batch_region.in_use = true;
    ctx->ion_regions.push_back(batch_region);
    temp_region_indices.push_back(ctx->ion_regions.size() - 1);

    t_p7 = t_prev; t_prev = ggml_time_us(); ctx->cum_p7_us += t_prev - t_p7;

    // ---- Phase 8: build descriptors directly in mempool ----
    t_prev = ggml_time_us();
    uint8_t *ion_batch = (uint8_t *)ctx->rpc_mempool + batch_offset;
    hex_batch_hdr * hdr = (hex_batch_hdr *)ion_batch;
    memset(hdr, 0, sizeof(*hdr));
    hdr->n_ops         = n_ops;
    hdr->n_tensors    = n_tensors;
    hdr->ops_offset   = ops_offset;
    hdr->tensors_offset = tensors_offset;
    hdr->total_size   = total_desc_size;

    // write op descriptors
    hex_op_desc * ops_out = (hex_op_desc *)(ion_batch + ops_offset);
    memcpy(ops_out, hex_ops.data(), ops_region);

    // write tensor descriptors with computed offsets
    hex_tensor_desc * tens_out = (hex_tensor_desc *)(ion_batch + tensors_offset);
    for (uint32_t i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensor_src[i];
        hex_tensor_desc * td = &tens_out[i];

        // weights may be stored in a different format (see set_tensor);
        // the NPU only knows the storage-type kernels
        // F16-lowered activations (HTP_TENSOR_LOWERED_F16) are stored compacted:
        // report the lowered type/strides/pointer/size so the descriptor matches
        // the kparams solved for the same view. htp_tensor_lower_f16 is an
        // identity copy when the tag is absent.
        const struct ggml_tensor lt = htp_tensor_lower_f16(t);
        td->type  = (int32_t)ggml_hexagon_weight_dsp_type(lt.type);
        td->ne[0] = (int32_t)lt.ne[0]; td->ne[1] = (int32_t)lt.ne[1];
        td->ne[2] = (int32_t)lt.ne[2]; td->ne[3] = (int32_t)lt.ne[3];
        td->nb[0] = (int32_t)lt.nb[0]; td->nb[1] = (int32_t)lt.nb[1];
        td->nb[2] = (int32_t)lt.nb[2]; td->nb[3] = (int32_t)lt.nb[3];
        memcpy(td->op_params, t->op_params, sizeof(td->op_params));
        td->data_len = (uint32_t)htp_tensor_nbytes(t);

        const char * data_ptr = (const char *)htp_tensor_data_ptr(t);
        if (data_ptr >= pool_base && data_ptr < pool_base + (ptrdiff_t)pool_size) {
            // mempool tensor: direct offset
            td->data_offset = (uint32_t)(data_ptr - pool_base);
            td->flags = is_weight[i] ? 2 : 0;  // 2=weight (skip NPU first-touch invalidation)
        } else {
            // heap tensor: look up mempool offset
            uint32_t moff = local_mirror_offset[i];
            if (moff != UINT32_MAX) {
                td->data_offset = moff;
                td->flags = 1;  // writable (mirrored)
            } else {
                // No mirror means t->data was NULL (Phase 5 mirrors every
                // non-pool tensor). Offset 0 would alias the first pool region,
                // so refuse the batch instead of letting the NPU stomp weights.
                GGMLHEXAGON_LOG_ERROR("mempool-batch: tensor[%d] has no data and no mirror; aborting batch"
                    " name='%s' op=%d data=%p view_src=%p view_offs=%zu"
                    " ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]"
                    " buffer=%p type=%d local_mirror_offset_size=%zu",
                    i,
                    (t->name[0] != 0) ? t->name : "?",
                    (int)t->op, t->data,
                    t->view_src, (size_t)t->view_offs,
                    (long long)t->ne[0], (long long)t->ne[1],
                    (long long)t->ne[2], (long long)t->ne[3],
                    t->nb[0], t->nb[1], t->nb[2], t->nb[3],
                    t->buffer, (int)t->type,
                    local_mirror_offset.size());
                std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
                for (size_t ri : temp_region_indices) {
                    ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
                }
                ctx->rpc_mempool_usage = saved_mempool_usage;
                return GGML_STATUS_FAILED;
            }
        }

        // tiled: update descriptor to match tile-based repacked layout. The
        // repack flag is the data state (set by the pre-Phase-2 pass), so the
        // tiled descriptor follows the flag, never the type. Non-quantized
        // tiled weights hold F16 tiles (htp_repack_tensor_tiled lowers
        // F32/BF16 to F16), so the descriptor must report F16 too.
        if (ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_TILED) {
            auto it = ctx->tiled_pool_offsets.find(t->data);
            if (it != ctx->tiled_pool_offsets.end()) {
                const bool is_quant = htp_is_quantized_weight_type(t->type);
                const int dsp_type = is_quant
                    ? (int)ggml_hexagon_weight_dsp_type(t->type) : (int)GGML_TYPE_F16;
                td->type = (int32_t)dsp_type;
                const int32_t tile_k = (int32_t)htp_tensor_get_tile_k(dsp_type);
                const int32_t ne0_p = (int32_t)hex_round_up((uint32_t)t->ne[0], (uint32_t)tile_k);
                const int32_t ne1_p = (int32_t)hex_round_up((uint32_t)t->ne[1], 32);
                // keep logical ne[] (matches upstream); pad only in the tiled nb[] math
                td->ne[0] = (int32_t)t->ne[0];
                td->ne[1] = (int32_t)t->ne[1];
                if (!is_quant) {
                    td->nb[0] = (int32_t)sizeof(ggml_fp16_t);
                }
                // nb[1] is used by NPU DMA as weight_stride = weight + nc * nb[1].
                // Tiles are stored (ne1_p/32) x (ne0_p/tile_k) of tile_size bytes each,
                // so the byte offset of column nc is (nc/32)*(ne0_p/tile_k)*tile_size.
                td->nb[1] = (int32_t)((ne0_p / tile_k) * (int32_t)htp_tensor_get_tile_size(dsp_type) / 32);
                td->nb[2] = td->nb[1] * ne1_p;
                td->nb[3] = td->nb[2] * (int32_t)t->ne[2];
                td->data_len = (uint32_t)ggml_hexagon_repacked_size(
                    is_quant ? t->type : GGML_TYPE_F16,
                    t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
                td->data_offset = it->second;
                // 3 = weight + tiled-repacked (incl. F16/F32/BF16 lowered to F16
                // tiles). entry.c maps 3 -> HTP_TENSOR_WEIGHT|HTP_TENSOR_TILED so
                // the matmul kernels pick the tiled path (mirrors dspqueue's fl=3).
                td->flags = 3;
            }
        }

        if (g_hexagon_appcfg.dump_debug_info) {
            GGMLHEXAGON_LOG_ALWAYS("[AP-DIAG-TMAP] t[%u] '%s' data=%p mpool_off=0x%x flags=%d ne=[%lld,%lld,%lld,%lld] type=%d len=%u",
                i, (t->name[0] != 0) ? t->name : "?", t->data, td->data_offset, td->flags,
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                (int)t->type, td->data_len);
        }
    }

    GGMLHEXAGON_LOG_DEBUG("mempool-batch: submitted offset=0x%x size=%u (%u ops, %u tensors)", batch_offset, total_desc_size, n_ops, n_tensors);

    t_p8 = ggml_time_us() - t_prev; t_prev = ggml_time_us();

    // ---- Phase 9: FastRPC doorbell call (only 2 scalars!) ----
    // 2-way split for fine-grained perf:
    //   rpc_setup: AP-side work before invoke() entry
    //   dsp_exec:  the synchronous invoke() call itself (RPC round-trip
    //              + NPU-side work + NPU->AP reply)
    ctx->rpc_batch_call_count++;

    // If a model was unloaded since last batch, reset NPU first-touch weight
    // tracking so new weights at reused mempool addresses get properly invalidated.
    if (ctx->dsp_need_weight_inval_reset) {
        const uint32_t mode_bits  = (uint32_t)g_hexagon_appcfg.dsp_cache_mode & 0x2Fu;
        const uint32_t trace_bit0 = (g_hexagon_appcfg.dsp_cache_trace_bit0 ? 0x10000u : 0u);
        const uint32_t trace_bit1 = (g_hexagon_appcfg.dsp_cache_trace_bit1 ? 0x20000u : 0u);
        const uint32_t reset_bit  = 0x10u;
        const uint32_t reset_payload = mode_bits | trace_bit0 | trace_bit1 | reset_bit;
        int rst_err = ggml_htp_execute_batch(ctx->ggmlop_handle, reset_payload, 0xFFFC);
        if (AEE_SUCCESS != rst_err) {
            GGMLHEXAGON_LOG_ERROR("NPU weight_inval reset failed: 0x%x, aborting batch", rst_err);
            // Free temp regions (mirrors, batch desc) and rollback mempool bump
            std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
            for (size_t ri : temp_region_indices) {
                ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
            }
            ctx->rpc_mempool_usage = saved_mempool_usage;
            return GGML_STATUS_FAILED;
        } else {
            ctx->dsp_need_weight_inval_reset = false;
            GGMLHEXAGON_LOG_DEBUG("NPU weight_inval array reset (model reload)");
        }
    }

    int64_t t_p9_pre = ggml_time_us();
    int hexagon_error = ggml_htp_execute_batch(ctx->ggmlop_handle, batch_offset, total_desc_size);
    int64_t t_p9_post = ggml_time_us();

    if (AEE_SUCCESS != hexagon_error) {
        GGMLHEXAGON_LOG_ERROR("ggml_htp_execute_batch failed: 0x%x", hexagon_error);
        // Dump every op of the failed batch: opcode, src/dst tensor indices,
        // and for MUL_MAT the key kernel params (kernel_type, n_threads, n_hmx,
        // vtcm carve-out) so fused vs unfused layouts can be compared.
        for (size_t i = 0; i < hex_ops.size(); i++) {
            const hex_op_desc & o = hex_ops[i];
            if (o.opcode == GGML_OP_MUL_MAT) {
                GGMLHEXAGON_LOG_INFO("failed-batch op[%zu/%zu] %s htp_op=%d src=[%d,%d,%d] dst=%d "
                                     "ktype=%d nth=%d n_hmx=%d vtcm=%d (s0=%d s1=%d s2=%d s3=%d d=%d)",
                                     i, hex_ops.size(), ggml_op_name((ggml_op)o.opcode), o.htp_opcode,
                                     o.src_idx[0], o.src_idx[1], o.src_idx[2], o.dst_idx[0],
                                     o.kernel_params[0], o.kernel_params[4], o.kernel_params[6],
                                     o.kernel_params[11], o.kernel_params[12], o.kernel_params[13],
                                     o.kernel_params[14], o.kernel_params[15], o.kernel_params[16]);
            } else {
                GGMLHEXAGON_LOG_INFO("failed-batch op[%zu/%zu] %s htp_op=%d src=[%d,%d,%d] dst=%d",
                                     i, hex_ops.size(), ggml_op_name((ggml_op)o.opcode), o.htp_opcode,
                                     o.src_idx[0], o.src_idx[1], o.src_idx[2], o.dst_idx[0]);
            }
        }
        result =  GGML_STATUS_FAILED;
    }

    t_p9 = t_p9_post - t_p9_pre;
    ctx->cum_p9_us += t_p9;
    ctx->cum_p9_dsp_exec_us  += t_p9;
    // rpc_setup = AP-side cost before the invoke entry
    int64_t p9_rpc_setup = t_p9_pre - t_prev;
    ctx->cum_p9_rpc_setup_us  += p9_rpc_setup;
    t_prev = ggml_time_us();

    // Reset bump pointer so next graph_compute reuses the same mempool region.
    // Without this, rpc_mempool_usage only grows and eventually exhausts the pool,
    // causing mirror alloc failure (data_offset=0 -> NPU corrupts model weights).
    ctx->rpc_mempool_usage = saved_mempool_usage;

    // ---- Phase 10: copy-back mirrored results to heap ----
    // Only copy back tensors that are actual NPU outputs (destinations of ops).
    // Input-only / weight mirrors must NOT be copied back: when two tensors
    // share the same heap address (ggml buffer reuse), copying back an input
    // mirror overwrites the NPU-computed result → garbled output.
    if (hexagon_error == AEE_SUCCESS && !mirrors.empty()) {
        // Build set of NPU output tensor indices (dst_idx[0] of every op).
        std::unordered_set<uint32_t> npu_output_tensors;
        npu_output_tensors.reserve(hex_ops.size());
        for (const auto & op : hex_ops) {
            uint32_t didx = op.dst_idx[0];
            if (didx < n_tensors) {
                npu_output_tensors.insert(didx);
            }
        }

        // For each heap address, keep only NPU-output mirrors.
        // Key: orig_data -> {mirror_offset, data_len, tensor_idx}
        struct copyback_entry {
            uint32_t moff;
            uint32_t len;
            uint32_t tidx;
        };
        std::unordered_map<void *, copyback_entry> copyback_map;
        for (const auto & m : mirrors) {
            // Skip non-output tensors: weight or input-only mirrors
            if (!npu_output_tensors.count(m.tensor_idx)) continue;

            auto it = copyback_map.find(m.original_data);
            if (it == copyback_map.end()) {
                copyback_map[m.original_data] = {m.mirror_offset, m.data_len, static_cast<uint32_t>(m.tensor_idx)};
            } else {
                // Multiple outputs share same heap address: keep largest
                if (m.data_len > it->second.len) {
                    it->second = {m.mirror_offset, m.data_len, static_cast<uint32_t>(m.tensor_idx)};
                }
            }
        }

        for (const auto & kv : copyback_map) {
            void *  orig_data = kv.first;
            uint32_t moff    = kv.second.moff;
            uint32_t max_len = kv.second.len;
            uint32_t tidx    = kv.second.tidx;

            if (g_hexagon_appcfg.dump_debug_info && max_len >= 16 &&
                tidx < n_tensors && tensor_src[tidx]->type == GGML_TYPE_F32) {
                const float * f4 = (const float *)((const char *)ctx->rpc_mempool + moff);
                GGMLHEXAGON_LOG_ALWAYS("[AP-DIAG-D2P] mpool=0x%x -> heap=%p tidx=%u len=%u first4=[%.4f, %.4f, %.4f, %.4f]",
                    moff, orig_data, tidx, max_len, f4[0], f4[1], f4[2], f4[3]);
            }

            // NaN guard: skip copyback if mirror contains NaN
            bool skip_copyback = false;
            if (max_len >= 16) {
                const float * f4 = (const float *)((const char *)ctx->rpc_mempool + moff);
                bool has_nan = (f4[0] != f4[0] || f4[1] != f4[1] || f4[2] != f4[2] || f4[3] != f4[3]);
                if (has_nan) {
                    GGMLHEXAGON_LOG_ALWAYS("P10 NaN-guard: mpool=0x%x -> heap=%p len=%u SKIPPING",
                        moff, orig_data, max_len);
                    skip_copyback = true;
                }
            }
            if (!skip_copyback) {
                memmove(orig_data, (const char *)ctx->rpc_mempool + moff, max_len);
            }
        }
    }

    // free temp regions (mirrors, batch desc); erase in descending order so
    // indices stay valid. Dead entries must be removed to prevent unbounded
    // vector growth and best-fit scan slowdown.
    std::sort(temp_region_indices.begin(), temp_region_indices.end(), std::greater<size_t>());
    for (size_t ri : temp_region_indices) {
        ctx->ion_regions.erase(ctx->ion_regions.begin() + ri);
    }

    t_p10 = ggml_time_us() - t_prev;

    int64_t end_time = ggml_time_us();
    int64_t graph_dur = end_time - begin_time;
    // (cum_p9_us is already updated at the end of the Phase 9 invoke()
    //  block; do not add t_p9 a second time here.)

    // compute unaccounted time (wall-clock not covered by phase timers above)
    // Use entry snapshots so the subtraction yields this call's contribution only.
    {
        int64_t accounted_this_call = (ctx->cum_p1_us  - snap_p1)
                                    + (ctx->cum_p2_us  - snap_p2)
                                    + (ctx->cum_p3_us  - snap_p3)
                                    + (ctx->cum_p4_us  - snap_p4)
                                    + (ctx->cum_p7_us  - snap_p7)
                                    + (ctx->cum_p9_us  - snap_p9)
                                    + t_p5 + t_p6 + t_p8 + t_p10;
        int64_t unaccounted = graph_dur - accounted_this_call;
        if (unaccounted < 0) unaccounted = 0;  // guard against measurement noise
        ctx->cum_unaccounted_us += unaccounted;
    }

    // update cumulative stats
    ctx->cumulative_graph_us += graph_dur;
    ctx->last_graph_end_us   =  end_time;

    // per-phase cumulative time: p1-p4, p7, p9 (incl. its 2-way split) and
    // p10 accumulate inline at their phase; p5, p6, p8 use the
    // trailing accumulators below.
    ctx->cum_p5_us  += t_p5;
    ctx->cum_p6_us  += t_p6;
    ctx->cum_p8_us  += t_p8;
    ctx->cum_p10_us += t_p10;

    // per-call min/max
    if (ctx->min_p9_us == 0 || t_p9 < ctx->min_p9_us)   ctx->min_p9_us = t_p9;
    if (t_p9 > ctx->max_p9_us)                           ctx->max_p9_us = t_p9;
    if (ctx->min_n_ops_per_call == 0 || n_ops < ctx->min_n_ops_per_call) {
        ctx->min_n_ops_per_call = n_ops;
    }
    if (n_ops > ctx->max_n_ops_per_call) {
        ctx->max_n_ops_per_call = n_ops;
    }

    {
        int64_t rpc_overhead = graph_dur - t_p9;
        if (rpc_overhead < 0) rpc_overhead = 0;
        if (ctx->min_rpc_overhead_us == 0 || rpc_overhead < ctx->min_rpc_overhead_us) {
            ctx->min_rpc_overhead_us = rpc_overhead;
        }
        if (rpc_overhead > ctx->max_rpc_overhead_us) {
            ctx->max_rpc_overhead_us = rpc_overhead;
        }
        ctx->sum_rpc_overhead_us += rpc_overhead;
    }

    if (ctx->min_graph_us == 0 || graph_dur < ctx->min_graph_us) ctx->min_graph_us = graph_dur;

    if (graph_dur > ctx->max_graph_us) {
        ctx->max_graph_us     = graph_dur;
        ctx->max_graph_n_nodes = graph_n_nodes;
        ctx->max_graph_n_ops   = n_ops;
        GGMLHEXAGON_LOG_DEBUG("new max graph_dur=%lld us (n_nodes=%u n_ops=%u p9=%lld p10=%lld)",
                              (long long)graph_dur, graph_n_nodes, n_ops,
                              (long long)t_p9, (long long)t_p10);
    }
    GGMLHEXAGON_LOG_DEBUG("mempool-batch timing: p5=%lld p6=%lld p8=%lld p9=%lld p10=%lld (us) ops=%u",
                          (long long)t_p5, (long long)t_p6, (long long)t_p8, (long long)t_p9,
                          (long long)t_p10, n_ops);
    GGMLHEXAGON_LOG_DEBUG("graph n_ops   %u", n_ops);
    GGMLHEXAGON_LOG_DEBUG("graph inference duration %lld microseconds (gap_from_prev=%lld us)", (long long)graph_dur, (long long)gap_from_prev);
    GGMLHEXAGON_LOG_DEBUG("rpc stats: batch_calls=%llu cum_p9=%lld us cum_graph=%lld us avg_p9=%lld us avg_graph=%lld us",
                          (unsigned long long)ctx->rpc_batch_call_count,
                          (long long)ctx->cum_p9_us, (long long)ctx->cumulative_graph_us,
                          ctx->rpc_batch_call_count ? (long long)(ctx->cum_p9_us / (int64_t)ctx->rpc_batch_call_count) : 0,
                          ctx->rpc_batch_call_count ? (long long)(ctx->cumulative_graph_us / (int64_t)ctx->rpc_batch_call_count) : 0);

    return result;
}

// Reorder cgraph nodes to improve NPU VTCM cache locality.
// Stack MUL_MAT ops sharing the same src1 (input activation) so the NPU can
// reuse VTCM-resident dynamically quantized src1 across consecutive matmuls.
//
// Fusion pairs recognized by Phase 3 inline fusion in graph_compute_batch
// (RMS_NORM+MUL, MUL_MAT+ADD) are kept adjacent so the inline fusion still
// triggers. Only independent MUL_MAT groups (single node, quantized src0) are
// eligible for reordering.
static void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * gf, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    GGML_ASSERT(gf);

    // Repack at reserve time (dspqueue's placement) so the one-time
    // tiled-weight repack is not billed to the first prompt-eval call.
    ggmlhexagon_repack_graph_weights((ggml_hexagon_session *)backend->context, gf);

    const int n = gf->n_nodes;
    if (n < 2) {
        return;
    }

    // Step 1: mark fusion pairs (Phase 3 patterns). Nodes sharing group_id
    // must stay adjacent and in order so Phase 3 can still detect (i, i+1).
    std::vector<int> group_id(n, -1);
    int next_group = 0;
    int n_mm_add_groups = 0;  // count of MUL_MAT+ADD fusion pairs found
    int n_rms_mul_groups = 0; // count of RMS_NORM+MUL fusion pairs found
    (void)n_mm_add_groups; (void)n_rms_mul_groups; // used in GGMLHEXAGON_LOG_DEBUG
    for (int i = 0; i < n; i++) {
        if (group_id[i] != -1) {
            continue;
        }
        struct ggml_tensor * node = gf->nodes[i];

        if (node->op == GGML_OP_RMS_NORM && i + 1 < n) {
            struct ggml_tensor * next = gf->nodes[i + 1];
            if (next->op == GGML_OP_MUL && next->src[0] == node) {
                group_id[i]     = next_group;
                group_id[i + 1] = next_group;
                next_group++;
                n_rms_mul_groups++;
                i++;
                continue;
            }
        }

        if (node->op == GGML_OP_MUL_MAT && i + 1 < n) {
            struct ggml_tensor * next = gf->nodes[i + 1];
            if (next->op == GGML_OP_ADD &&
                (next->src[0] == node || next->src[1] == node)) {
                group_id[i]     = next_group;
                group_id[i + 1] = next_group;
                next_group++;
                n_mm_add_groups++;
                i++;
                continue;
            }
        }
    }

    GGMLHEXAGON_LOG_DEBUG("graph_optimize: n_nodes=%d n_mm_add_groups=%d n_rms_mul_groups=%d",
                           n, n_mm_add_groups, n_rms_mul_groups);

    // Step 2: build group list (each group is 1 or 2 contiguous node indices).
    std::vector<std::vector<int>> groups;
    {
        std::vector<bool> visited(n, false);
        for (int i = 0; i < n; i++) {
            if (visited[i]) {
                continue;
            }
            std::vector<int> g;
            if (group_id[i] != -1) {
                for (int j = i; j < n; j++) {
                    if (group_id[j] == group_id[i]) {
                        g.push_back(j);
                        visited[j] = true;
                    }
                }
            } else {
                g.push_back(i);
                visited[i] = true;
            }
            groups.push_back(std::move(g));
        }
    }

    // Step 3: reorder. Move stackable MUL_MAT groups with the same src1 close
    // together via a forward 16-group window. Non-stackable groups stay put.
    auto is_stackable_mul_mat = [](const struct ggml_tensor * node) -> bool {
        if (node == nullptr) {
            return false;
        }
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            return false;
        }
        return node->src[0] && ggml_is_quantized(node->src[0]->type);
    };

    auto same_src1 = [](const struct ggml_tensor * a, const struct ggml_tensor * b) -> bool {
        return a->src[1] != nullptr && a->src[1] == b->src[1];
    };

    std::vector<int> new_node_order;
    new_node_order.reserve(n);
    std::vector<bool> group_used(groups.size(), false);
    constexpr int N_FORWARD = 16;

    for (size_t g0 = 0; g0 < groups.size(); g0++) {
        if (group_used[g0]) {
            continue;
        }
        group_used[g0] = true;
        for (int idx : groups[g0]) {
            new_node_order.push_back(idx);
        }

        if (groups[g0].size() != 1) {
            continue;
        }
        const struct ggml_tensor * node0 = gf->nodes[groups[g0][0]];
        if (!is_stackable_mul_mat(node0)) {
            continue;
        }

        for (size_t g1 = g0 + 1; g1 < groups.size() && g1 <= g0 + N_FORWARD; g1++) {
            if (group_used[g1] || groups[g1].size() != 1) {
                continue;
            }
            const struct ggml_tensor * node1 = gf->nodes[groups[g1][0]];
            if (!is_stackable_mul_mat(node1) || !same_src1(node0, node1)) {
                continue;
            }
            group_used[g1] = true;
            for (int idx : groups[g1]) {
                new_node_order.push_back(idx);
            }
        }
    }

    // Step 4: write back reordered nodes. Only order changes; tensor pointers
    // remain valid, so all src/dst links stay intact.
    std::vector<struct ggml_tensor *> new_nodes(n);
    for (int i = 0; i < n; i++) {
        new_nodes[i] = gf->nodes[new_node_order[i]];
    }
    for (int i = 0; i < n; i++) {
        gf->nodes[i] = new_nodes[i];
    }
}

static const char * ggml_backend_hexagon_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "HTP";
}

static const char * ggml_backend_hexagon_device_get_name(ggml_backend_dev_t dev) {
    struct ggml_hexagon_session * ctx = static_cast<ggml_hexagon_session *>(dev->context);
    if (nullptr != ctx) {
        return ctx->name;
    }
    // Before lazy init, dev->context is null.  Resolve the device index from
    // the registry and return the name from opt_device_configs.
    auto * reg_ctx = (ggml_backend_hexagon_reg_context *)g_reg_ctx;
    if (reg_ctx) {
        for (size_t i = 0; i < reg_ctx->devices.size(); i++) {
            if (reg_ctx->devices[i] == dev) {
                return opt_device_configs[i].name.c_str();
            }
        }
    }
    return "unknown";
}

static void ggml_backend_hexagon_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    struct ggml_hexagon_session * ctx = static_cast<ggml_hexagon_session *>(dev->context);
    if ((nullptr == ctx) || (ctx->device >= GGML_HEXAGON_MAX_DEVICES)) {
        GGMLHEXAGON_LOG_ALWAYS("pls check params");
        if (free)  *free  = 0;
        if (total) *total = 0;
        return;
    }

    GGMLHEXAGON_LOG_WARN("get_memory: enter device=%d domain_id=%d", ctx->device, ctx->domain_id);

    // ggml backend has domain_id == -1 (not a real CDSP PD)
    if (-1 == ctx->domain_id) {
        *total = ggmlhexagon_get_system_total_memory_in_bytes();
        *free = ggmlhexagon_get_system_free_memory_in_bytes();
    } else {
        size_t rpc_ion_memsize = 0;
        size_t rpc_ion_usage   = 0;
        rpc_ion_memsize = ctx->rpc_mempool_capacity;
        rpc_ion_usage   = ctx->rpc_mempool_usage;
        *total = rpc_ion_memsize;
        *free = (rpc_ion_memsize - rpc_ion_usage);
        GGMLHEXAGON_LOG_WARN("get_memory: device %d, rpc memsize %zu MiB, usage %zu MiB, free %zu MiB",
                             ctx->device, rpc_ion_memsize / SIZE_IN_MB,
                             rpc_ion_usage / SIZE_IN_MB, (rpc_ion_memsize - rpc_ion_usage) / SIZE_IN_MB);
    }
}

static enum ggml_backend_dev_type ggml_backend_hexagon_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_hexagon_device_get_props(ggml_backend_dev_t dev,
                                              struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_hexagon_device_get_name(dev);
    props->description = ggml_backend_hexagon_device_get_description(dev);
    props->type        = ggml_backend_hexagon_device_get_type(dev);
    props->device_id   = nullptr;
    ggml_backend_hexagon_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
            /* .async                 = */ false,
            /* .host_buffer           = */ false,
            /* .buffer_from_host_ptr  = */ false,
            /* .events                = */ false,
            /* .mmap_support          = */ false,
            /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_i ggml_backend_hexagon_interface = {
        /* .get_name                = */ ggml_backend_hexagon_name,
        /* .free                    = */ ggml_backend_hexagon_free,
        /* .set_tensor_async        = */ nullptr,
        /* .get_tensor_async        = */ nullptr,
        /* .set_tensor_2d_async     = */ nullptr,
        /* .get_tensor_2d_async     = */ nullptr,
        /* .cpy_tensor_async        = */ nullptr,
        /* .synchronize             = */ nullptr,
        /* .graph_plan_create       = */ nullptr,
        /* .graph_plan_free         = */ nullptr,
        /* .graph_plan_update       = */ nullptr,
        /* .graph_plan_compute      = */ nullptr,
        /* .graph_compute           = */ ggmlhexagon_backend_graph_compute_batch,
        /* .event_record            = */ nullptr,
        /* .event_wait              = */ nullptr,
        /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_hexagon_guid() {
    static ggml_guid guid = { 0x7b, 0x57, 0xdc, 0xaf, 0xde, 0x12, 0x1d, 0x49,
                              0x12, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12, 0x12 };
    return &guid;
}

ggml_backend_hexagon_reg_context::~ggml_backend_hexagon_reg_context() {
    for (auto * dev : devices) {
        // context persists across inferences (not freed in ggml_backend_hexagon_free),
        // so it is always present and must be cleaned up here.
        if (dev->context) {
            auto * hctx = static_cast<ggml_hexagon_session *>(dev->context);
            delete hctx;
        }
        delete dev;
    }
}

// Lazily create the context (NPU session + mempool) if it doesn't exist yet.
// The ggml framework calls get_buffer_type / supports_buft BEFORE init_backend
// during model loading, so the context must exist by then.
// Called from get_buffer_type, get_repack_buffer_type, supports_buft, and
// device_init_backend. Context persists across inferences (ggml_backend_hexagon_free
// only deletes the backend, not the context) and is freed during registry shutdown.
static ggml_hexagon_session * ggml_backend_hexagon_ensure_context(ggml_backend_dev_t dev) {
    if (nullptr != dev && nullptr != dev->context) {
        return (ggml_hexagon_session *)dev->context;
    }

    ggmlhexagon_load_cfg();
    ggmlhexagon_check_valid_appcfg();

    // Find dev_index by matching dev in the registry
    int dev_index = 0;
    if (nullptr != dev) {
        auto * reg_ctx = (ggml_backend_hexagon_reg_context *)g_reg_ctx;
        if (reg_ctx) {
            for (size_t i = 0; i < reg_ctx->devices.size(); i++) {
                if (reg_ctx->devices[i] == dev) {
                    dev_index = (int)i;
                    break;
                }
            }
        }
    }
    if (dev_index >= GGML_HEXAGON_MAX_DEVICES) {
        GGMLHEXAGON_LOG_ERROR("invalid dev_index %d", dev_index);
        return nullptr;
    }

    GGMLHEXAGON_LOG_ALWAYS("creating context for dev_index=%d", dev_index);
    ggml_hexagon_session * ctx = nullptr;
    try {
        ctx = new ggml_hexagon_session(dev_index, dev);
    } catch (const std::exception & e) {
        GGMLHEXAGON_LOG_ERROR("%s", e.what());
        return nullptr;
    }
    GGML_ASSERT(0 != ctx->ggmlop_handle);
    if (nullptr != dev) {
        dev->context = ctx;
    }
    return ctx;
}

static ggml_backend_t ggml_backend_hexagon_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggmlhexagon_load_cfg();
    ggmlhexagon_check_valid_appcfg();

    // Get the device from registry if not provided
    if (nullptr == dev) {
        int dev_index = 0;
        if (nullptr != params) {
            dev_index = (int)(intptr_t)params;
            if (dev_index < 0) dev_index = 0;
        }
        auto * reg_ctx = (ggml_backend_hexagon_reg_context *)g_reg_ctx;
        if (reg_ctx && dev_index < (int)reg_ctx->devices.size()) {
            dev = reg_ctx->devices[dev_index];
        }
    }

    // Ensure context exists (may have been created by get_buffer_type)
    auto * ctx = ggml_backend_hexagon_ensure_context(dev);
    if (nullptr == ctx) {
        GGMLHEXAGON_LOG_ERROR("failed to create context");
        return nullptr;
    }

    // If backend already exists for this context, return it
    if (nullptr != ctx->backend) {
        GGMLHEXAGON_LOG_ALWAYS("backend already exists for device %d, reusing", ctx->device);
        return ctx->backend;
    }

    ggml_backend_hexagon_interface.graph_optimize =
        g_hexagon_appcfg.enable_graph_optimize ? ggml_backend_hexagon_graph_optimize : nullptr;
    GGMLHEXAGON_LOG_ALWAYS("graph_optimize: %s", g_hexagon_appcfg.enable_graph_optimize ? "enabled" : "disabled");

    ggml_backend_t hexagon_backend = new ggml_backend{
            /* .guid      = */ ggml_backend_hexagon_guid(),
            /* .iface     = */ ggml_backend_hexagon_interface,
            /* .device    = */ dev,
            /* .context   = */ ctx
    };

    ctx->backend = hexagon_backend;
    return hexagon_backend;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_hexagon_session * ctx = ggml_backend_hexagon_ensure_context(dev);
    if (nullptr == ctx) {
        GGMLHEXAGON_LOG_ERROR("get_buffer_type: failed to create context");
        return nullptr;
    }
    GGMLHEXAGON_LOG_WARN("get_buffer_type: device=%d domain_id=%d buft=%p", ctx->device, ctx->domain_id, (void*)&ctx->buffer_type);
    return &ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_repack_buffer_type(ggml_backend_dev_t dev) {
    ggml_hexagon_session * ctx = ggml_backend_hexagon_ensure_context(dev);
    if (nullptr == ctx) {
        GGMLHEXAGON_LOG_ERROR("get_repack_buffer_type: failed to create context");
        return nullptr;
    }
    return &ctx->repack_buffer_type;
}

static ggml_backend_buffer_type_t * ggml_backend_hexagon_device_get_extra_buffers_type(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type_t bufts[2];
    bufts[0] = ggml_backend_hexagon_device_get_repack_buffer_type(dev);
    bufts[1] = NULL;
    return bufts;
}

static bool ggml_backend_hexagon_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (ggml_backend_buft_is_hexagon(buft) || ggml_backend_buft_is_hexagon_repack(buft)) {
        ggml_hexagon_session * dev_ctx  = ggml_backend_hexagon_ensure_context(dev);
        if (nullptr == dev_ctx) {
            GGMLHEXAGON_LOG_ERROR("supports_buft: failed to create context");
            return false;
        }
        ggml_hexagon_session * buft_ctx = (ggml_hexagon_session *)buft->context;
        return buft_ctx->device == dev_ctx->device;
    }
    return false;
}

static struct ggml_backend_device_i ggml_backend_hexagon_device_interface = {
        /* .get_name             = */ ggml_backend_hexagon_device_get_name,
        /* .get_description      = */ ggml_backend_hexagon_device_get_description,
        /* .get_memory           = */ ggml_backend_hexagon_device_get_memory,
        /* .get_type             = */ ggml_backend_hexagon_device_get_type,
        /* .get_props            = */ ggml_backend_hexagon_device_get_props,
        /* .init_backend         = */ ggml_backend_hexagon_device_init_backend,
        /* .get_buffer_type      = */ ggml_backend_hexagon_device_get_buffer_type,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ ggmlhexagon_can_handle_op_through_cdsp,
        /* .supports_buft        = */ ggml_backend_hexagon_device_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
};

bool ggml_backend_is_hexagon(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_hexagon_guid());
}

static void ggml_backend_hexagon_set_n_threads(ggml_backend_t backend, int n_threads) {
    GGML_ASSERT(ggml_backend_is_hexagon(backend));

    struct ggml_hexagon_session * ctx = (struct ggml_hexagon_session *)backend->context;
    // Safe cap reported by the NPU at init (max_hw_threads - 2). Fall back to
    // cfg value if set_n_threads is called before NPU init completes.
    const int cap = (ctx->dsp_thread_counts_max > 0) ? ctx->dsp_thread_counts_max : g_hexagon_appcfg.thread_counts;
    int new_threads = (n_threads < cap) ? n_threads : cap;
    if (new_threads != ctx->n_threads) {
        // The DSP partitions work (per-thread VTCM slices, row ranges) with its
        // own worker count, while kparams (VTCM layout, fusion eligibility)
        // are precomputed on AP with ctx->n_threads. The two must match:
        // a mismatch left the fused MUL_MAT+ADD bias slice misaligned on DSP
        // while AP considered it aligned. setclocks re-creates the DSP work
        // queue and is safe to re-call between graph computes.
        if (ctx->ggmlop_handle && ctx->dsp_thread_counts > 0 && new_threads != ctx->dsp_thread_counts) {
            int32_t actual = 0;
            int rc = ggml_htp_setclocks(ctx->ggmlop_handle, g_hexagon_appcfg.dump_diag_info, new_threads, &actual);
            if (AEE_SUCCESS == rc && actual > 0) {
                ctx->dsp_thread_counts = actual;
                g_hexagon_appcfg.thread_counts = actual;
                new_threads = actual;
                GGMLHEXAGON_LOG_INFO("set_n_threads: DSP worker count synced to %d", actual);
            } else {
                GGMLHEXAGON_LOG_WARN("set_n_threads: DSP sync failed (0x%x), keeping AP threads at DSP value %d",
                                     rc, ctx->dsp_thread_counts);
                new_threads = ctx->dsp_thread_counts;
            }
        }
        if (new_threads != ctx->n_threads) {
            ctx->n_threads = new_threads;
            ctx->n_hvx = ggmlhexagon_calc_n_hvx(ctx);
            // VTCM partitioning depends on thread count. Cached mm params and cached
            // graph descriptors both embed it, so drop both.
            ctx->mm_params_cache.clear();
            ctx->cgraph_cache.clear();
        }
    }
}

static int ggml_backend_hexagon_get_device_count() {
    return g_hexagon_appcfg.ndev;
}

static void ggml_backend_hexagon_atexit_cleanup() {
    if (g_reg_ctx) {
        delete g_reg_ctx;
        g_reg_ctx = nullptr;
    }
}

static const char * ggml_backend_hexagon_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "HTP";
}

static size_t ggml_backend_hexagon_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_hexagon_reg_context * ctx = (ggml_backend_hexagon_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_hexagon_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_hexagon_reg_context * ctx = (ggml_backend_hexagon_reg_context *)reg->context;
    GGMLHEXAGON_LOG_WARN("reg_get_device: index=%zu count=%zu", index, ctx->devices.size());
    if (index >= ctx->devices.size()) {
        GGMLHEXAGON_LOG_ERROR("invalid device index %zu (count=%zu)", index, ctx->devices.size());
        return nullptr;
    }
    return ctx->devices[index];
}

// ** communication context for tensor-split allreduce

struct ggml_backend_hexagon_comm_context {
    std::vector<ggml_backend_t> backends;
    size_t                      n_backends = 0;
};

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || n_backends > GGML_HEXAGON_MAX_DEVICES) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    auto * ctx = new ggml_backend_hexagon_comm_context();
    ctx->backends.assign(backends, backends + n_backends);
    ctx->n_backends = n_backends;

    GGMLHEXAGON_LOG_ALWAYS("comm_init: %zu backends", n_backends);
    return ctx;
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    GGMLHEXAGON_LOG_ALWAYS("comm_free: %zu backends", ctx->n_backends);
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (!comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > GGML_HEXAGON_MAX_DEVICES) return false;

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buft_is_hexagon(tensors[i]->buffer->buft)) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    // AP-side allreduce: each CDSP only sees its own mempool, so cross-device
    // reduction must happen on the AP CPU.  Read all devices' partial results,
    // average them in-place, and write back.
    const size_t ne = ggml_nelements(tensors[0]);
    const size_t elem_size = ggml_element_size(tensors[0]);

    // Pointers into each device's mempool (AP can see all via mmap)
    std::vector<char *> data_ptrs(n_backends);
    for (size_t r = 0; r < n_backends; r++) {
        auto * ctx = (ggml_hexagon_session *) comm_ctx->backends[r]->context;
        char * pool_base = (char *)ctx->rpc_mempool;
        char * data_ptr = (char *)tensors[r]->data;
        if (!pool_base || !data_ptr) {
            GGMLHEXAGON_LOG_ERROR("comm_allreduce: null ptr (device %zu, pool=%p, data=%p)", r, (void*)pool_base, (void*)data_ptr);
            return false;
        }
        data_ptrs[r] = data_ptr;
    }

    if (tensors[0]->type == GGML_TYPE_F32) {
        // f32 allreduce: accumulate into first device's buffer, average, write back
        float * dst = (float *)data_ptrs[0];
        for (size_t j = 0; j < ne; j++) {
            float sum = dst[j];
            for (size_t r = 1; r < n_backends; r++) {
                sum += ((const float *)data_ptrs[r])[j];
            }
            dst[j] = sum / (float)n_backends;
        }
        // Write averaged result to other devices
        for (size_t r = 1; r < n_backends; r++) {
            memcpy(data_ptrs[r], dst, ne * elem_size);
        }
    } else if (tensors[0]->type == GGML_TYPE_F16) {
        // f16 allreduce: convert to f32, average, convert back
        std::vector<float> tmp(ne);
        // Accumulate from all ranks
        memset(tmp.data(), 0, ne * sizeof(float));
        for (size_t r = 0; r < n_backends; r++) {
            const ggml_fp16_t * src = (const ggml_fp16_t *)data_ptrs[r];
            for (size_t j = 0; j < ne; j++) {
                tmp[j] += ggml_fp16_to_fp32(src[j]);
            }
        }
        // Average and write back to all devices
        const float inv_n = 1.0f / (float)n_backends;
        for (size_t r = 0; r < n_backends; r++) {
            ggml_fp16_t * fp16_dst = (ggml_fp16_t *)data_ptrs[r];
            for (size_t j = 0; j < ne; j++) {
                fp16_dst[j] = ggml_fp32_to_fp16(tmp[j] * inv_n);
            }
        }
    }

    GGMLHEXAGON_LOG_DEBUG("comm_allreduce: %zu ranks, %zu elements, type=%s",
                          n_backends, ne, tensors[0]->type == GGML_TYPE_F32 ? "f32" : "f16");
    return true;
}

static void * ggml_backend_hexagon_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);

    if (nullptr == name)
        return nullptr;

    if (0 == strcmp(name, "ggml_backend_set_n_threads")) {
        return (void *)ggml_backend_hexagon_set_n_threads;
    }
    if (0 == strcmp(name, "ggml_backend_dev_get_extra_bufts")) {
        return (void *)ggml_backend_hexagon_device_get_extra_buffers_type;
    }
    if (0 == strcmp(name, "ggml_backend_comm_init")) {
        return (void *)ggml_backend_hexagon_comm_init;
    }
    if (0 == strcmp(name, "ggml_backend_comm_free")) {
        return (void *)ggml_backend_hexagon_comm_free;
    }
    if (0 == strcmp(name, "ggml_backend_comm_allreduce_tensor")) {
        return (void *)ggml_backend_hexagon_comm_allreduce_tensor;
    }

    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_hexagon_reg_interface = {
        /* .get_name          = */ ggml_backend_hexagon_reg_get_name,
        /* .get_device_count  = */ ggml_backend_hexagon_reg_get_device_count,
        /* .get_device        = */ ggml_backend_hexagon_reg_get_device,
        /* .get_proc_address  = */ ggml_backend_hexagon_reg_get_proc_address,
};

ggml_backend_reg_t ggml_backend_hexagon_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    ggmlhexagon_load_cfg();
    ggmlhexagon_check_valid_appcfg();

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            // Basic sanity checks to make sure definitions match
            static_assert((unsigned int) HTP_TYPE_Q4_0 == (unsigned int) GGML_TYPE_Q4_0,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q4_1 == (unsigned int) GGML_TYPE_Q4_1,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q5_0 == (unsigned int) GGML_TYPE_Q5_0,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q5_1 == (unsigned int) GGML_TYPE_Q5_1,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q8_0 == (unsigned int) GGML_TYPE_Q8_0,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_MXFP4 == (unsigned int) GGML_TYPE_MXFP4,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_NVFP4 == (unsigned int) GGML_TYPE_NVFP4,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_IQ2_XXS == (unsigned int) GGML_TYPE_IQ2_XXS,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_IQ4_NL == (unsigned int) GGML_TYPE_IQ4_NL,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_IQ4_XS == (unsigned int) GGML_TYPE_IQ4_XS,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q4_K == (unsigned int) GGML_TYPE_Q4_K,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q6_K == (unsigned int) GGML_TYPE_Q6_K,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q3_K == (unsigned int) GGML_TYPE_Q3_K,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q2_K == (unsigned int) GGML_TYPE_Q2_K,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_BF16 == (unsigned int) GGML_TYPE_BF16,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q1_0 == (unsigned int) GGML_TYPE_Q1_0,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_Q2_0 == (unsigned int) GGML_TYPE_Q2_0,
                          "please update hexagon_type to match ggml_type");
            static_assert((unsigned int) HTP_TYPE_F8_E4M3 == (unsigned int) GGML_TYPE_F8_E4M3,
                          "please update hexagon_type to match ggml_type");

            int ret = htpdrv_init();
            if (AEE_SUCCESS != ret) {
                GGMLHEXAGON_LOG_ERROR("htpdrv_init failed with error %d", ret);
                return nullptr;
            }

            ggmlhexagon_discover_devices();

            int ndev = g_hexagon_appcfg.ndev;
            ggml_backend_hexagon_reg_context * ctx = new ggml_backend_hexagon_reg_context;
            GGMLHEXAGON_LOG_ALWAYS("registering %d Hexagon device(s), ndev=%d", ndev, g_hexagon_appcfg.ndev);

            for (int i = 0; i < ndev; i++) {
                if (i >= GGML_HEXAGON_MAX_DEVICES) {
                    GGMLHEXAGON_LOG_WARN("ndev=%d exceeds GGML_HEXAGON_MAX_DEVICES=%d, only %d devices registered",
                                         ndev, GGML_HEXAGON_MAX_DEVICES, i);
                    break;
                }

                GGMLHEXAGON_LOG_ALWAYS("register backend device %d (context created lazily)", i);
                // Only register the device struct here. Context (NPU session,
                // mempool) is created lazily by ggml_backend_hexagon_ensure_context
                // (called from get_buffer_type or init_backend) and persists across
                // inferences. It is freed during registry shutdown.
                ggml_backend_dev_t dev = new ggml_backend_device{
                        /* .iface       = */ ggml_backend_hexagon_device_interface,
                        /* .reg         = */ &reg,
                        /* .context     = */ nullptr  // set in device_init_backend
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                    /* .api_version = */ GGML_BACKEND_API_VERSION,
                    /* .iface       = */ ggml_backend_hexagon_reg_interface,
                    /* .context     = */ ctx
            };

            g_reg_ctx = ctx;
            std::atexit(ggml_backend_hexagon_atexit_cleanup);
        }

        initialized = true;
    }
    return &reg;
}

static const char * ggml_backend_hexagon_get_devname(size_t dev_num) {
    // HTP devices: HTP0, HTP1, ...
    static char dev_names[GGML_HEXAGON_MAX_DEVICES][32];
    if (dev_num < GGML_HEXAGON_MAX_DEVICES) {
        snprintf(dev_names[dev_num], sizeof(dev_names[dev_num]), "HTP%zu", dev_num);
        return dev_names[dev_num];
    }
    return "unknown";
}

static ggml_backend_t ggml_backend_hexagon_init_ext(size_t device) {
    ggmlhexagon_load_cfg();
    ggmlhexagon_check_valid_appcfg();

    GGMLHEXAGON_LOG_ALWAYS("device %d", device);
    if (device >= GGML_HEXAGON_MAX_DEVICES) {
        GGMLHEXAGON_LOG_ERROR("invalid device %d", device);
        return nullptr;
    }

    // Get the device from registry
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_hexagon_reg(), device);

    // Ensure context exists (lazy creation, same as device_init_backend)
    auto * ctx = ggml_backend_hexagon_ensure_context(dev);
    if (nullptr == ctx) {
        GGMLHEXAGON_LOG_ERROR("failed to create context");
        return nullptr;
    }

    if (nullptr != ctx->backend) {
        GGMLHEXAGON_LOG_ALWAYS("backend already exists for device %d, reusing", ctx->device);
        return ctx->backend;
    }

    ggml_backend_hexagon_interface.graph_optimize =
        g_hexagon_appcfg.enable_graph_optimize ? ggml_backend_hexagon_graph_optimize : nullptr;
    GGMLHEXAGON_LOG_ALWAYS("graph_optimize: %s", g_hexagon_appcfg.enable_graph_optimize ? "enabled" : "disabled");

    ggml_backend_t hexagon_backend = new ggml_backend{
            /* .guid      = */ ggml_backend_hexagon_guid(),
            /* .iface     = */ ggml_backend_hexagon_interface,
            /* .device    = */ dev,
            /* .context   = */ ctx
    };

    ctx->backend = hexagon_backend;
    return hexagon_backend;
}

ggml_backend_t ggml_backend_hexagon_init(void) {
    return ggml_backend_hexagon_init_ext(0);
}

GGML_BACKEND_DL_IMPL(ggml_backend_hexagon_reg)
