// Kernels of the Nenya Metal engine (batch 1, one token per step, plus the batched prompt path), for the Nenya models
// (MoE, MLA, GDN-2, Engram, mHC, document masking).
//
// Every dimension is a macro supplied by the host at pipeline-compile time (engine.mm, from the weight
// file's config): D NS NH GK GV MHD LAT KR E TOPK DL HID SHH DFF VOCAB VT DMEM DHE ENG_K ENG_NO
// ENG_MAXO SINK_IT NC_MLA CACHE_T EMB_NORM DOC_EOT.  All activations and recurrent state are fp32; weights are
// f32/f16/q8/q4 (see convert.py for the layouts).
//
// A decode step is a chain of dependent dispatches (engine.mm::encode_layers, then encode_head). The layers read
// the token from GPU memory (toks[st.pos]) and advance st.pos at the end; the head then predicts toks[st.pos]
// and the sampler writes it, so many steps can be queued without a CPU round trip.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Kernels compile with fast math (engine.mm), but transcendentals whose approximation error would accumulate
// over long sequences (recurrent state, softmax/sigmoid gates feeding MoE routing) can be made precise:
//   PRECISE_FN 1: exp, log      2: also rsqrt, sqrt      (OE_PRECISE_FN; OE_PRECISE_MATH turns fast math off)
#ifndef PRECISE_FN
#define PRECISE_FN 0
#endif
#if PRECISE_FN == 1 || PRECISE_FN == 2
#define exp(x) precise::exp(x)
#define log(x) precise::log(x)
#endif
#if PRECISE_FN == 2
#define rsqrt(x) precise::rsqrt(x)
#define sqrt(x) precise::sqrt(x)
#endif
// PRECISE_FN 3: precise exp/log only in the GDN-2 decay exp(-exp(A) softplus(.)), whose rounding error
// multiplies into the recurrent state every step
#if PRECISE_FN == 3
#define DEXP(x) precise::exp(x)
#define DLOG(x) precise::log(x)
#else
#define DEXP(x) exp(x)
#define DLOG(x) log(x)
#endif

#ifndef SINK_MUL
#define SINK_MUL 60.0f       // mHC Sinkhorn: logit spread below which the multiplicative form is exact enough
#endif

#define NSD (NS * D)
#define NTH (2 * NS + NS * NS)
#define NEG_INF (-3.0e38f)   // finite: kernels are compiled with fast math (no-inf assumptions)

#ifndef EMB_NORM
#define EMB_NORM 0           // RMSNorm (eps 1e-5) on the looked-up embedding (the model's emb_norm)
#endif
#ifndef DOC_EOT
#define DOC_EOT (-1)         // document masking: the token after this id starts a new document (-1: off)
#endif

#define MAX_STOP 8
struct State {
    int pos;        // tokens processed: the next layer step reads toks[pos], the head predicts toks[pos]
    int n_prompt;   // toks[0 .. n_prompt) are given; the sampler writes toks[pos] only when pos >= n_prompt
    int max_tok;    // capacity of toks[]
    int doc_start;  // first position of the current document (document masking; 0 otherwise)
    float temp;     // sampling temperature (mode 0 ignores it)
    uint seed;
    int top_k;      // 0: off
    float top_p;    // 1: off
    float min_p;    // 0: off
    int mode;       // 0 greedy, 1 Gumbel-max (temperature only), 2 truncated (top-k / top-p / min-p), 3 full head
    int use_full;   // this step's sampler reads the full logits (mode 3, or the screened head overflowed)
    int stopped;    // a stop id was sampled: later steps change no state and write no tokens
    int n_stop;
    int stop_ids[MAX_STOP];
    int last_tok;   // the sampler's last choice (also in logits mode; for tests)
    int n_overflow; // screened head: steps whose candidates exceeded the re-scoring capacity (fell back to full)
    int n_cand;     // screened head: candidate threadgroups in the last step
    int n_kept;     // truncated sampling: tokens left after top-k / top-p / min-p in the last step
};

inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float log1p_(float u) {              // accurate log(1 + u) for small u (Goldberg's trick)
    float w = 1.0f + u;
    return (w == 1.0f) ? u : log(w) * u / (w - 1.0f);
}
inline float softplus(float x) { return x > 20.0f ? x : log1p_(exp(x)); }   // torch threshold 20
inline float softplus_d(float x) {                                          // for the GDN decay (DEXP/DLOG)
    if (x > 20.0f) return x;
    float u = DEXP(x), w = 1.0f + u;
    return (w == 1.0f) ? u : DLOG(w) * u / (w - 1.0f);
}
inline float gelu_tanh(float x) {
    const float c = 0.7978845608028654f;    // sqrt(2/pi)
    return 0.5f * x * (1.0f + precise::tanh(c * (x + 0.044715f * x * x * x)));
}

// A loop over i = start, start + step, ... < n in which every lane of a simdgroup runs the same number of
// iterations (the body is skipped past n instead of the lane leaving the loop early). Use it for any loop whose
// result feeds a SIMD-group function (simd_sum, simd_max, shuffles): those combine the ACTIVE lanes only, and Metal
// does not promise that lanes which left a loop early are active again right after it -- on macOS 14 / M2,
// head_rescore's simd_sum ran without them (24 of 32 lanes summed). Per lane the iterations are unchanged.
#define FOR_UNIFORM(i, start, n, step) \
    for (uint i##_0 = 0, i = (start); i##_0 < (n); i##_0 += (step), i = i##_0 + (start)) if (i < (n))

// Sum M per-thread values over the whole threadgroup. red: [nsg * M] scratch, tot: [M] result.
// Callers must copy what they need out of `tot` before the next call.
template <int M>
inline void tg_sum(thread float *p, threadgroup float *red, threadgroup float *tot, uint lane, uint sg, uint nsg) {
    for (int o = 0; o < M; o++) {
        float r = simd_sum(p[o]);
        if (lane == 0) red[sg * M + o] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int o = lane; o < M; o += 32) {
            float t = 0.0f;
            for (uint g = 0; g < nsg; g++) t += red[g * M + o];
            tot[o] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ------------------------------------------------------------------------------------------ weight formats
// Each format: wrow/srow give a row's weight and scale pointers (64-bit math once per row); dot8 is 8
// consecutive weights starting at column k (k % 8 == 0) against xa|xb, with 32-bit offsets only.
struct FmtF32 {
    static device const uchar *wrow(device const uchar *W, ulong row, uint K) { return W + row * K * 4; }
    static device const uchar *srow(device const uchar *S, ulong row, uint K) { return S; }
    static float dot8(device const uchar *w, device const uchar *s, uint k, float4 xa, float4 xb) {
        device const float4 *p = (device const float4 *)(w + k * 4);
        return dot(p[0], xa) + dot(p[1], xb);
    }
    static void load8(device const uchar *w, device const uchar *s, uint k, thread float4 &a, thread float4 &b) {
        device const float4 *p = (device const float4 *)(w + k * 4);
        a = p[0]; b = p[1];
    }
};
struct FmtF16 {
    static device const uchar *wrow(device const uchar *W, ulong row, uint K) { return W + row * K * 2; }
    static device const uchar *srow(device const uchar *S, ulong row, uint K) { return S; }
    static float dot8(device const uchar *w, device const uchar *s, uint k, float4 xa, float4 xb) {
        device const half4 *p = (device const half4 *)(w + k * 2);
        return dot(float4(p[0]), xa) + dot(float4(p[1]), xb);
    }
    static void load8(device const uchar *w, device const uchar *s, uint k, thread float4 &a, thread float4 &b) {
        device const half4 *p = (device const half4 *)(w + k * 2);
        a = float4(p[0]); b = float4(p[1]);
    }
};
struct FmtQ8 {
    static device const uchar *wrow(device const uchar *W, ulong row, uint K) { return W + row * K; }
    static device const uchar *srow(device const uchar *S, ulong row, uint K) { return S + row * (K / 32) * 2; }
    static float dot8(device const uchar *w, device const uchar *s, uint k, float4 xa, float4 xb) {
        device const char4 *p = (device const char4 *)(w + k);
        float sc = float(((device const half *)s)[k / 32]);
        return sc * (dot(float4(p[0]), xa) + dot(float4(p[1]), xb));
    }
    static void load8(device const uchar *w, device const uchar *s, uint k, thread float4 &a, thread float4 &b) {
        device const char4 *p = (device const char4 *)(w + k);
        float sc = float(((device const half *)s)[k / 32]);
        a = sc * float4(p[0]); b = sc * float4(p[1]);
    }
};
struct FmtQ4 {
    static device const uchar *wrow(device const uchar *W, ulong row, uint K) { return W + row * (K / 2); }
    static device const uchar *srow(device const uchar *S, ulong row, uint K) { return S + row * (K / 32) * 4; }
    static float dot8(device const uchar *w, device const uchar *s, uint k, float4 xa, float4 xb) {
        uint q = *(device const uint *)(w + k / 2);
        float2 sm = float2(((device const half2 *)s)[k / 32]);
        float4 qa = float4(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u);
        float4 qb = float4((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28);
        return sm.x * (dot(qa, xa) + dot(qb, xb)) + sm.y * (xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w);
    }
    static void load8(device const uchar *w, device const uchar *s, uint k, thread float4 &a, thread float4 &b) {
        uint q = *(device const uint *)(w + k / 2);
        float2 sm = float2(((device const half2 *)s)[k / 32]);
        a = sm.x * float4(q & 15u, (q >> 4) & 15u, (q >> 8) & 15u, (q >> 12) & 15u) + sm.y;
        b = sm.x * float4((q >> 16) & 15u, (q >> 20) & 15u, (q >> 24) & 15u, q >> 28) + sm.y;
    }
};

// dot of a full row (length K, K % 8 == 0) with x (device fp32), one simdgroup, result in every lane
template <typename F>
inline float row_dot(device const uchar *W, device const uchar *S, ulong row, uint K, device const float *x, uint lane) {
    device const uchar *wr = F::wrow(W, row, K), *sr = F::srow(S, row, K);
    float acc = 0.0f;
    FOR_UNIFORM(k, lane * 8, K, 256) {
        float4 xa = *(device const float4 *)(x + k), xb = *(device const float4 *)(x + k + 4);
        acc += F::dot8(wr, sr, k, xa, xb);
    }
    return simd_sum(acc);
}

// ------------------------------------------------------------------------------------------ GEMV
// y[r] = W[r, :] . x  (+ bias[r]) (then GELU-tanh). One simdgroup per row.
// The heavy kernels return at once when generation has stopped (st.stopped): steps queued after a stop id cost
// little and change nothing.
struct GemvArgs { uint N; uint K; uint flags; uint pad; };   // flags: 1 bias, 2 gelu_tanh

template <typename F>
kernel void gemv(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                 device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                 device const float *bias [[buffer(4)]], constant GemvArgs &a [[buffer(5)]],
                 device const State &st [[buffer(15)]],
                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint row = tg * nsg + sg;
    if (row >= a.N || st.stopped) return;
    float acc = row_dot<F>(W, S, row, a.K, x, lane);
    if (lane == 0) {
        if (a.flags & 1u) acc += bias[row];
        if (a.flags & 2u) acc = gelu_tanh(acc);
        y[row] = acc;
    }
}
#define GEMV_INST(F, NAME) template [[host_name(NAME)]] kernel void gemv<F>(device const uchar*, device const uchar*, \
    device const float*, device float*, device const float*, constant GemvArgs&, device const State&, uint, uint, uint, uint);
GEMV_INST(FmtF32, "gemv_f32") GEMV_INST(FmtF16, "gemv_f16") GEMV_INST(FmtQ8, "gemv_q8") GEMV_INST(FmtQ4, "gemv_q4")

// SwiGLU in-projection (dense FFN, FeedForward: fc3(silu(fc1 x) * fc2 x)): W = [fc1 | fc2] stacked as rows
// [2 * a.N, K]; act[r] = silu(W[r] . x) * (W[a.N + r] . x). Gate and up rows interleaved, as in moe_gate_up.
template <typename F>
kernel void gemv_glu(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                     device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                     constant GemvArgs &a [[buffer(5)]], device const State &st [[buffer(15)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint row = tg * nsg + sg;
    if (row >= a.N || st.stopped) return;
    device const uchar *wg = F::wrow(W, row, a.K), *sg_ = F::srow(S, row, a.K);
    device const uchar *wu = F::wrow(W, ulong(a.N) + row, a.K), *su = F::srow(S, ulong(a.N) + row, a.K);
    float g = 0.0f, u = 0.0f;
    FOR_UNIFORM(k, lane * 8, a.K, 256) {
        float4 xa = *(device const float4 *)(x + k), xb = *(device const float4 *)(x + k + 4);
        g += F::dot8(wg, sg_, k, xa, xb);
        u += F::dot8(wu, su, k, xa, xb);
    }
    g = simd_sum(g); u = simd_sum(u);
    if (lane == 0) y[row] = silu(g) * u;
}
#define GLU_INST(F, NAME) template [[host_name(NAME)]] kernel void gemv_glu<F>(device const uchar*, device const uchar*, \
    device const float*, device float*, constant GemvArgs&, device const State&, uint, uint, uint, uint);
GLU_INST(FmtF32, "gemv_glu_f32") GLU_INST(FmtF16, "gemv_glu_f16") GLU_INST(FmtQ8, "gemv_glu_q8") GLU_INST(FmtQ4, "gemv_glu_q4")

// ------------------------------------------------------------------------------------------ LM head + sampling
// The head predicts toks[st.pos] from the final hidden state x (after the layers advanced st.pos). Paths:
//   screened (q4x heads, modes 0-2): head_screen -> head_select -> head_rescore (exact fp16 rows) -> sample_final
//   full (mode 3 = top-p without top-k, logits requests, non-screened heads, or a screened-head overflow):
//       head_full (every row) -> sample_final
// Sampling is exact for the fp16 head: temperature, then top-k, top-p, min-p (transformers' order), then a draw by
// Gumbel-max, argmax(l / T + G) over the kept tokens, with G from a hash of (seed, position, row). Rows >= VT (the
// padding rows) are never chosen.
inline float uhash(uint a, uint b, uint c) {
    uint h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);   // (0, 1)
}
inline float gumbel(uint seed, int pos, uint row) { return -log(-log(uhash(seed, uint(pos), row))); }

// Every row's logit (one simdgroup per row), for the full path. Dispatched directly, or indirectly as the screened
// head's fallback (head_select sets 0 threadgroups unless the candidates overflowed).
template <typename F>
kernel void head_full(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                      device const float *x [[buffer(2)]], device float *logits [[buffer(3)]],
                      constant GemvArgs &a [[buffer(5)]], device const State &st [[buffer(15)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint row = tg * nsg + sg;
    if (row >= a.N || st.stopped) return;
    float acc = row_dot<F>(W, S, row, a.K, x, lane);
    if (lane == 0) logits[row] = acc;
}
#define HEADF_INST(F, NAME) template [[host_name(NAME)]] kernel void head_full<F>(device const uchar*, device const uchar*, \
    device const float*, device float*, constant GemvArgs&, device const State&, uint, uint, uint, uint);
HEADF_INST(FmtF32, "head_full_f32") HEADF_INST(FmtF16, "head_full_f16") HEADF_INST(FmtQ8, "head_full_q8")
HEADF_INST(FmtQ4, "head_full_q4")


// ------------------------------------------------------------------------------------------ screened LM head
// q4 screening of every row + exact fp16 re-scoring of the few rows that can still be chosen.
// head_screen: l = q4 logit and sigma = std of its quantisation error, estimated from the group scales
// (uniform rounding: var = sum_g s_g^2 / 12 * ||x_g||^2). Per threadgroup of 16 rows:
//   part[tg] = (max over rows of l - Z sigma, max over rows of l + Z sigma)   (rows >= VT excluded)
// with Gumbel noise added to l in mode 1. A row whose exact logit can matter lies in a threadgroup whose upper
// bound reaches head_select's threshold, unless an error exceeds Z = 6 sigma.
#define ZSIG 6.0f
#define SCR_NR 2                              // rows per simdgroup (8 simdgroups: 16 rows per threadgroup)
#define SCR_ROWS 16
#define SCR_P ((D + 255) / 256)               // passes over K = D (static: fully unrolled, no spills)
#ifndef HEAD_G
#define HEAD_G 32                             // screening copy's quantisation group along K
#endif
kernel void head_screen(device const uchar *W [[buffer(0)]], device const uchar *Sc [[buffer(1)]],
                        device const float *x [[buffer(2)]], device float2 *part [[buffer(4)]],
                        constant GemvArgs &a [[buffer(5)]], device const State &st [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (st.stopped) return;
    threadgroup float blo[32], bhi[32];
    // x for this lane's columns, pre-scaled so a masked-but-unshifted nibble (q & (0xF << 4i)) times xp[i]
    // equals nibble * x: no shifts in the inner loop. Plus per-pass sum(x) and sum(x^2).
    float xp[SCR_P][8], xs[SCR_P], x2[SCR_P];
    for (uint p = 0; p < SCR_P; p++) {
        uint k = min(lane * 8 + 256 * p, uint(D - 8));
        float4 xa = *(device const float4 *)(x + k), xb = *(device const float4 *)(x + k + 4);
        xp[p][0] = xa.x; xp[p][1] = xa.y * (1.0f / 16); xp[p][2] = xa.z * (1.0f / 256); xp[p][3] = xa.w * (1.0f / 4096);
        xp[p][4] = xb.x * (1.0f / 65536); xp[p][5] = xb.y * (1.0f / 1048576); xp[p][6] = xb.z * (1.0f / 16777216);
        xp[p][7] = xb.w * (1.0f / 268435456);
        xs[p] = xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
        x2[p] = dot(xa, xa) + dot(xb, xb);
    }
    uint row0 = (tg * nsg + sg) * SCR_NR;
    float acc[SCR_NR], var[SCR_NR];
    for (uint r = 0; r < SCR_NR; r++) {
        uint row = min(row0 + r, a.N - 1);
        device const uint *wr = (device const uint *)(W + ulong(row) * (D / 2));
        device const half2 *sr = (device const half2 *)(Sc + ulong(row) * (D / HEAD_G) * 4);
        acc[r] = 0.0f; var[r] = 0.0f;
        for (uint p = 0; p < SCR_P; p++) {
            uint k = lane * 8 + 256 * p;
            if (k >= D) continue;                     // (not break: every lane stays in the loop, see FOR_UNIFORM)
            uint qq = wr[k / 8];
            float2 sm = float2(sr[k / HEAD_G]);
            float d = xp[p][0] * float(qq & 0xFu) + xp[p][1] * float(qq & 0xF0u) + xp[p][2] * float(qq & 0xF00u)
                    + xp[p][3] * float(qq & 0xF000u) + xp[p][4] * float(qq & 0xF0000u) + xp[p][5] * float(qq & 0xF00000u)
                    + xp[p][6] * float(qq & 0xF000000u) + xp[p][7] * float(qq & 0xF0000000u);
            acc[r] += sm.x * d + sm.y * xs[p];
            var[r] += sm.x * sm.x * x2[p];
        }
    }
    float lo = NEG_INF, hi = NEG_INF;
    bool gum = st.mode == 1;
    for (uint r = 0; r < SCR_NR; r++) {
        uint row = row0 + r;
        float A = simd_sum(acc[r]);
        float sd = sqrt(simd_sum(var[r]) * (1.0f / 12.0f)) + 1e-4f * fabs(A) + 1e-4f;
        if (row < VT) {
            float v = A;
            if (gum) { v = A / st.temp + gumbel(st.seed, st.pos, row); sd /= st.temp; }
            lo = max(lo, v - ZSIG * sd); hi = max(hi, v + ZSIG * sd);
        }
    }
    if (lane == 0) { blo[sg] = lo; bhi[sg] = hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float l = blo[0], h = bhi[0];
        for (uint g = 1; g < nsg; g++) { l = max(l, blo[g]); h = max(h, bhi[g]); }
        part[tg] = float2(l, h);
    }
}

// One threadgroup (1024 threads). The threshold every possibly chosen row's upper bound must reach:
//   modes 0 / 1   the best lower bound (the argmax of l, or of l / T + G, lies above it)
//   mode 2        max(top-k bound, min-p bound): a value with at least top_k threadgroup lower bounds above it
//                 (so <= the top_k-th largest logit), and best + T ln(min_p) (<= l_max + T ln(min_p))
// then the candidate threadgroups (upper bound >= threshold), capped at cap. cand[0] = count. The indirect
// arguments: ind[0..2] head_rescore's threadgroups, ind[4..6] head_full's (the fallback when the candidates
// overflowed: then the sampler reads the full logits).
#define TK_BINS 1024
#define TK_W 0.0625f                          // histogram bin width (logit units): 1024 bins cover 64 below the best
kernel void head_select(device const float2 *part [[buffer(0)]], constant uint &np [[buffer(1)]],
                        device uint *cand [[buffer(2)]], device State &st [[buffer(3)]], constant uint &cap [[buffer(4)]],
                        device uint *ind [[buffer(5)]], constant uint &rows_per_tg [[buffer(6)]],
                        constant uint &n_full_tg [[buffer(7)]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32];
    threadgroup float best;
    threadgroup atomic_uint count;
    threadgroup atomic_uint hist[TK_BINS];
    threadgroup uint wsum[32];
    threadgroup float thr_s;
    if (st.stopped) {
        if (tid == 0) { cand[0] = 0; ind[0] = 0; ind[1] = 1; ind[2] = 1; ind[4] = 0; ind[5] = 1; ind[6] = 1; }
        return;
    }
    if (tid == 0) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    float m = NEG_INF;
    FOR_UNIFORM(i, tid, np, 1024) m = max(m, part[i].x);               // coalesced
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float b = red[0]; for (uint g = 1; g < nsg; g++) b = max(b, red[g]); best = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = best;
    float thr = b;
    if (st.mode == 2) {
        thr = (st.min_p > 0.0f) ? b + st.temp * log(st.min_p) : NEG_INF;
        if (st.top_k > 0) {
            for (uint j = tid; j < TK_BINS; j += 1024) atomic_store_explicit(&hist[j], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < np; i += 1024) {
                float dd = (b - part[i].x) * (1.0f / TK_W);
                if (dd < float(TK_BINS)) atomic_fetch_add_explicit(&hist[uint(dd)], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // inclusive prefix sum over the bins (thread j = bin j), then the first bin reaching top_k
            uint c = (tid < TK_BINS) ? atomic_load_explicit(&hist[tid], memory_order_relaxed) : 0u;
            uint inc = simd_prefix_inclusive_sum(c);
            if (lane == 31) wsum[sg] = inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0;
            for (uint g = 0; g < sg; g++) off += wsum[g];
            uint cum = inc + off;
            if (tid == 0) thr_s = NEG_INF;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool first = cum >= uint(st.top_k) && (cum - c) < uint(st.top_k);    // exactly one bin
            if (tid < TK_BINS && first) thr_s = b - float(tid + 1) * TK_W;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            thr = max(thr, thr_s);
        }
    }
    for (uint i = tid; i < np; i += 1024)                               // order does not matter
        if (part[i].y >= thr) {
            uint o = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
            if (o < cap) cand[1 + o] = i;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = atomic_load_explicit(&count, memory_order_relaxed);
        bool over = total > cap;
        uint n = over ? 0u : total;
        cand[0] = n;
        st.n_cand = int(total);
        st.use_full = over ? 1 : 0;
        if (over) st.n_overflow += 1;
        ind[0] = (n * rows_per_tg + 7) / 8; ind[1] = 1; ind[2] = 1;      // head_rescore: 8 rows per threadgroup
        ind[4] = over ? n_full_tg : 0u; ind[5] = 1; ind[6] = 1;          // head_full fallback
    }
}

// Exact fp16 logits (the tied embedding table, or the untied head's fp16 copy) of every row of every candidate
// threadgroup; one simdgroup per row. Writes (logit, row) per slot; rows >= VT get -inf.
kernel void head_rescore(device const half *emb [[buffer(0)]], device const float *x [[buffer(1)]],
                         device const uint *cand [[buffer(2)]], device float2 *res [[buffer(3)]],
                         device const State &st [[buffer(4)]], constant uint &rows_per_tg [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint slot = tg * nsg + sg;                  // candidate row slot
    uint ci = slot / rows_per_tg, j = slot % rows_per_tg;
    if (ci >= cand[0]) return;                  // the sampler reads only cand[0] * rows_per_tg slots
    uint row = cand[1 + ci] * rows_per_tg + j;
    // every lane runs the same iterations and reaches simd_sum (padding rows: computed on a valid row, then -inf)
    device const uchar *wr = FmtF16::wrow((device const uchar *)emb, min(row, uint(VT - 1)), D);
    float acc = 0.0f;
    FOR_UNIFORM(k, lane * 8, D, 256) {
        float4 xa = *(device const float4 *)(x + k), xb = *(device const float4 *)(x + k + 4);
        acc += FmtF16::dot8(wr, nullptr, k, xa, xb);
    }
    float v = simd_sum(acc);
    if (row >= VT) v = NEG_INF;
    if (lane == 0) res[slot] = float2(v, as_type<float>(row));
}

// ------------------------------------------------------------------------------------------ sampler
// Threadgroup-wide reductions for a 1024-thread threadgroup; every thread gets the result.
inline float tg_allsum(float v, threadgroup float *sh, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < nsg ? sh[lane] : 0.0f);
}
inline float tg_allmax(float v, threadgroup float *sh, uint lane, uint sg, uint nsg) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_max(lane < nsg ? sh[lane] : NEG_INF);
}
inline float tg_allmin(float v, threadgroup float *sh, uint lane, uint sg, uint nsg) {
    v = simd_min(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_min(lane < nsg ? sh[lane] : -NEG_INF);
}
// float <-> order-preserving uint
inline uint fkey(float v) { uint b = as_type<uint>(v); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
inline float kval(uint k) { return as_type<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }

#define VALID(v) ((v) > -1.0e38f)
// One threadgroup of 1024 threads. Reads the re-scored candidates (res: cand[0] * SCR_ROWS slots) or, on the full
// path, the logits of rows < VT; picks the token and writes it to toks[st.pos] (generated positions only).
//   kind 0: sample with st.mode    kind 1: greedy over the full logits (a logits request; writes no token)
// Modes 2 and 3 (truncated; 3 on the full logits): thresholds, each the exact value for its own rule (bisection over the order-preserving keys):
//   top-k  tk = the top_k-th largest logit (ties at it are kept, as transformers' TopKLogitsWarper)
//   top-p  tp = the largest value whose tokens (>= it, within top-k) carry >= top_p of the top-k mass
//   min-p  tm = l_max + T ln(min_p)
// and the draw is argmax over l >= max(tk, tp, tm) of l / T + G.
kernel void sample_final(device const float2 *res [[buffer(0)]], device const uint *cand [[buffer(1)]],
                         device const float *logits [[buffer(2)]], device State &st [[buffer(3)]],
                         device int *toks [[buffer(4)]], constant uint &kind [[buffer(5)]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float bv[32];
    threadgroup uint bi[32];
    if (st.stopped) return;
    const bool full = kind == 1 || st.use_full != 0 || st.mode == 3;
    const uint n = full ? uint(VT) : cand[0] * SCR_ROWS;
    const int mode = (kind == 1) ? 0 : st.mode;
    const float T = st.temp;
    const int pos = st.pos;
    const uint seed = st.seed;
#define FETCH(i, v, r) { if (full) { v = logits[i]; r = i; } else { float2 p_ = res[i]; v = p_.x; r = as_type<uint>(p_.y); } }
    float thr = NEG_INF;
    int kept = 1;
    if (mode >= 2) {
        float m = NEG_INF, mn = -NEG_INF;
        FOR_UNIFORM(i, tid, n, 1024) { float v; uint r; FETCH(i, v, r); if (VALID(v)) { m = max(m, v); mn = min(mn, v); } }
        m = tg_allmax(m, sh, lane, sg, nsg);
        mn = tg_allmin(mn, sh, lane, sg, nsg);
        float tk = NEG_INF, tp = NEG_INF, tm = NEG_INF;
        if (st.top_k > 0) {                       // largest key with count(key(v) >= key) >= top_k
            uint lo = fkey(mn), hi = fkey(m);
            while (lo < hi) {
                uint mid = lo + (hi - lo + 1) / 2;
                float t = kval(mid), c = 0.0f;
                FOR_UNIFORM(i, tid, n, 1024) { float v; uint r; FETCH(i, v, r); c += (VALID(v) && v >= t) ? 1.0f : 0.0f; }
                c = tg_allsum(c, sh, lane, sg, nsg);
                if (c >= float(st.top_k)) lo = mid; else hi = mid - 1;
            }
            tk = kval(lo);
        }
        if (st.top_p < 1.0f) {                    // largest key whose mass (within top-k) reaches top_p of the top-k mass
            const float iT = 1.0f / T;
            float z = 0.0f;
            FOR_UNIFORM(i, tid, n, 1024) { float v; uint r; FETCH(i, v, r); if (VALID(v) && v >= tk) z += exp((v - m) * iT); }
            z = tg_allsum(z, sh, lane, sg, nsg);
            float target = st.top_p * z;
            uint lo = fkey(max(mn, tk)), hi = fkey(m);
            while (lo < hi) {
                uint mid = lo + (hi - lo + 1) / 2;
                float t = kval(mid), s = 0.0f;
                FOR_UNIFORM(i, tid, n, 1024) { float v; uint r; FETCH(i, v, r); if (VALID(v) && v >= t && v >= tk) s += exp((v - m) * iT); }
                s = tg_allsum(s, sh, lane, sg, nsg);
                if (s >= target) lo = mid; else hi = mid - 1;
            }
            tp = kval(lo);
        }
        if (st.min_p > 0.0f) tm = m + T * log(st.min_p);
        thr = max(max(tk, tp), tm);
        float c = 0.0f;
        FOR_UNIFORM(i, tid, n, 1024) { float v; uint r; FETCH(i, v, r); c += (VALID(v) && v >= thr) ? 1.0f : 0.0f; }
        kept = int(tg_allsum(c, sh, lane, sg, nsg));
    }
    // the pick: argmax of l (mode 0) or of l / T + G over the kept tokens (modes 1-3); ties to the lower row
    float b = NEG_INF; uint ib = 0xFFFFFFFFu;
    FOR_UNIFORM(i, tid, n, 1024) {
        float v; uint r; FETCH(i, v, r);
        if (!VALID(v) || v < thr) continue;
        if (mode != 0) v = v / T + gumbel(seed, pos, r);
        if (v > b || (v == b && r < ib)) { b = v; ib = r; }
    }
#undef FETCH
    for (uint off = 16; off > 0; off >>= 1) {
        float ob = simd_shuffle_down(b, off); uint oi = simd_shuffle_down(ib, off);
        if (ob > b || (ob == b && oi < ib)) { b = ob; ib = oi; }
    }
    if (lane == 0) { bv[sg] = b; bi[sg] = ib; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint g = 1; g < nsg; g++) if (bv[g] > b || (bv[g] == b && bi[g] < ib)) { b = bv[g]; ib = bi[g]; }
        st.last_tok = int(ib);
        st.n_kept = kept;
        if (kind == 0 && pos < st.max_tok && pos >= st.n_prompt) {
            toks[pos] = int(ib);
            for (int s = 0; s < st.n_stop; s++) if (st.stop_ids[s] == int(ib)) st.stopped = 1;
        }
    }
}

// Teacher-forcing loss for validation runs: nll[pos] = logsumexp(l) - l[toks[pos]] over every row (training's
// cross-entropy scores all rows, padding included), after head_full. One threadgroup of 1024 threads.
kernel void nll_final(device const float *logits [[buffer(0)]], device const State &st [[buffer(1)]],
                      device const int *toks [[buffer(2)]], device float *nll [[buffer(3)]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float sh[32];
    float m = NEG_INF;
    FOR_UNIFORM(i, tid, VOCAB, 1024) m = max(m, logits[i]);
    m = tg_allmax(m, sh, lane, sg, nsg);
    float s = 0.0f;
    FOR_UNIFORM(i, tid, VOCAB, 1024) s += exp(logits[i] - m);
    s = tg_allsum(s, sh, lane, sg, nsg);
    if (tid == 0) {
        int p = st.pos;
        if (p < st.max_tok) nll[p] = m + log(s) - logits[toks[p]];
    }
}

// ------------------------------------------------------------------------------------------ embedding + Engram gather
// x0 = tok_emb[tok] (then emb_norm, EMB_NORM: RMSNorm with eps 1e-5 and gain enw); the mHC lanes start as NS
// copies of it. One threadgroup of 256 threads.
kernel void embed(device const State &st [[buffer(0)]], device const int *toks [[buffer(1)]],
                  device const half *emb [[buffer(2)]], device float *xres [[buffer(3)]],
                  device const float *enw [[buffer(4)]],
                  uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (st.stopped) return;
    int tok = toks[st.pos];
    constexpr int PT = (D + 255) / 256;
    float v[PT];
    for (int j = 0; j < PT; j++) {
        uint d = tid + 256 * j;
        v[j] = (d < D) ? float(emb[ulong(tok) * D + d]) : 0.0f;
    }
#if EMB_NORM
    threadgroup float red[8], tot[1];
    float p[1] = {0.0f};
    for (int j = 0; j < PT; j++) p[0] += v[j] * v[j];
    tg_sum<1>(p, red, tot, lane, sg, nsg);
    float rn = rsqrt(tot[0] / D + 1e-5f);
    for (int j = 0; j < PT; j++) {
        uint d = tid + 256 * j;
        if (d < D) v[j] = v[j] * rn * enw[d];
    }
#endif
    for (int j = 0; j < PT; j++) {
        uint d = tid + 256 * j;
        if (d < D)
            for (int s = 0; s < NS; s++) xres[s * D + d] = v[j];
    }
}

// Engram hashing (the model's compress_and_get_indices) for one layer and one token, then the gather of the
// ENG_NO * ENG_K table rows into e [DMEM] (paper Eq. 1-2). 64-bit wrap-around arithmetic as in torch.
struct EngArgs { int pad_id; int orders[4]; };
kernel void engram_gather(device const State &st [[buffer(0)]], device const int *toks [[buffer(1)]],
                          device const int *lookup [[buffer(2)]], device const long *mult [[buffer(3)]],
                          device const long *mods [[buffer(4)]], device const long *offs [[buffer(5)]],
                          device const half *table [[buffer(6)]], device float *e [[buffer(7)]],
                          constant EngArgs &a [[buffer(8)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup long rowidx[ENG_NO * ENG_K];
    if (st.stopped) return;
    if (tid < ENG_NO * ENG_K) {
        int pos = st.pos;
        uint oi = tid / ENG_K;
        int order = a.orders[oi];
        long mix = 0;
        for (int k = 0; k < order; k++) {      // tokens before the document start read as "nothing precedes"
            long c = (pos - k >= st.doc_start) ? long(lookup[toks[pos - k]]) : long(a.pad_id);
            long m = c * mult[k];
            mix = (k == 0) ? m : (mix ^ m);
        }
        long md = mods[tid];
        long r = mix % md;
        if (r < 0) r += md;                  // torch's % is a floor-mod
        rowidx[tid] = r + offs[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DMEM; i += 256) {
        uint t = i / DHE, j = i % DHE;
        e[i] = float(table[ulong(rowidx[t]) * DHE + j]);
    }
}

// mHC gates from the projection theta(x) (lane l < NTH holds output l) and the sum of squares ss of the
// whole NS*D stream: h_pre = sigmoid, h_post = 2 sigmoid, H_res = Sinkhorn (log domain, 20 iterations,
// columns then rows as in mHC.sinkhorn). Called by ONE simdgroup.
inline void mhc_gates(float th, float ss, device const float *prm, uint lane,
                      threadgroup float *gpre, threadgroup float *gpost, threadgroup float *gres) {
    float r = rsqrt(ss / float(NSD) + 1e-20f);                // theta(x) / rms(x): Eq. 16 form
    float o_ = (lane < NTH) ? th * r : 0.0f;
    if (lane < NS) gpre[lane] = sigm(prm[0] * o_ + prm[3 + lane]);
    if (lane >= NS && lane < 2 * NS) gpost[lane - NS] = 2.0f * sigm(prm[1] * o_ + prm[3 + lane]);
    // H_res: lane l < 16 holds entry (row l/4, col l%4), Sinkhorn with columns inner, rows outer, 20 iterations,
    // as mHC.sinkhorn. Two forms of the same iterates (exp(z - lse) == e / sum e):
    //   spread (max - min of the logits) < SINK_MUL: multiplicative -- one exp, then alternate column / row
    //     normalisation by division (no exp/log per iteration); with the max subtracted nothing under/overflows
    //   otherwise: log domain, z -= logsumexp(z) per column / row, as trained. Trained models do have such
    //     matrices (logit spreads up to ~200: entries far below fp32's range that the iterations scale back up),
    //     where the multiplicative form loses whole columns to underflow (errors ~1e-3).
    float zm = simd_shuffle(o_, (lane + 2 * NS) & 31u);
    bool live = lane < NS * NS;
    float z = live ? prm[2] * zm + prm[3 + 2 * NS + lane] : NEG_INF;
    float zmax = simd_max(z), zmin = simd_min(live ? z : -NEG_INF);
    float e;
    if (zmax - zmin < SINK_MUL) {
        e = exp(z - zmax);                                    // lanes >= 16: exp(-inf) = 0
        for (int it = 0; it < SINK_IT; it++) {
            float c = e + simd_shuffle_xor(e, 4u); c += simd_shuffle_xor(c, 8u);      // column sums
            e = e / max(c, 1e-37f);
            float r = e + simd_shuffle_xor(e, 1u); r += simd_shuffle_xor(r, 2u);      // row sums
            e = e / max(r, 1e-37f);
        }
    } else {
        z = live ? z : 0.0f;            // lanes >= 16 run along on a harmless copy; their result is discarded
        for (int it = 0; it < SINK_IT; it++) {
            float m = max(z, simd_shuffle_xor(z, 4u)); m = max(m, simd_shuffle_xor(m, 8u));   // column max
            float s = exp(z - m); s += simd_shuffle_xor(s, 4u); s += simd_shuffle_xor(s, 8u);
            z -= m + log(s);
            m = max(z, simd_shuffle_xor(z, 1u)); m = max(m, simd_shuffle_xor(m, 2u));         // row max
            s = exp(z - m); s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u);
            z -= m + log(s);
        }
        e = exp(z);
    }
    if (live) gres[lane] = e;
}

// ------------------------------------------------------------------------------------------ mHC boundary
// One threadgroup of D threads; thread d owns channel d of every stream. In order (each optional):
//   POST    x_res = H_res x_res + h_post (x) x_layer          (mHC.mix + mHC.write of the sublayer just run)
//   ENGRAM  x_res += Engram(x_res)                            (Engram.engram_context_aware_gating)
//   PRE     theta GEMV / rms, gates, Sinkhorn, read, RMSNorm   (mHC.gemm_projection + read + norm1/norm2)
//   FINAL   x = final_norm(sum over streams)
// gates[0:NS] = h_post, gates[NS:NS+NS*NS] = H_res of the sublayer that PRE prepares.
struct BndArgs { uint flags; float eng_eps; uint pad0, pad1; };
#define F_POST 1u
#define F_ENG 2u
#define F_PRE 4u
#define F_FINAL 8u

kernel void boundary(device State &st [[buffer(0)]], device float *xres [[buffer(1)]],
                     device const float *xl [[buffer(2)]], device float *gates [[buffer(3)]],
                     device const half *theta [[buffer(4)]], device const float *prm [[buffer(5)]],
                     device const float *nw [[buffer(6)]], device float *xin [[buffer(7)]],
                     device const float *evk [[buffer(8)]], device const float *enh [[buffer(9)]],
                     device const float *enk [[buffer(10)]], device const float *env [[buffer(11)]],
                     device const float *ecw [[buffer(12)]], device float *ering [[buffer(13)]],
                     constant BndArgs &a [[buffer(14)]], device const int *toks [[buffer(16)]],
                     uint d [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32 * (NTH + 1)];
    threadgroup float tot[NTH + 1];
    threadgroup float gpre[NS], gpost[NS], gres[NS * NS];
    if (st.stopped) return;
    float x[NS];
    for (int s = 0; s < NS; s++) x[s] = xres[s * D + d];

    if (a.flags & F_POST) {
        float hp[NS], hr[NS * NS];
        for (int s = 0; s < NS; s++) hp[s] = gates[s];
        for (int i = 0; i < NS * NS; i++) hr[i] = gates[NS + i];
        float xl_ = xl[d];
        float nx[NS];
        for (int s = 0; s < NS; s++) {
            float acc = 0.0f;
            for (int q = 0; q < NS; q++) acc += hr[s * NS + q] * x[q];
            nx[s] = acc + hp[s] * xl_;
        }
        for (int s = 0; s < NS; s++) x[s] = nx[s];
    }

    if (a.flags & F_ENG) {
        float eps = a.eng_eps;
        float v = evk[d];
        float k[NS];
        for (int s = 0; s < NS; s++) k[s] = evk[D + s * D + d];
        float p[2 * NS];
        for (int s = 0; s < NS; s++) { p[s] = x[s] * x[s]; p[NS + s] = k[s] * k[s]; }
        tg_sum<2 * NS>(p, red, tot, lane, sg, nsg);
        float rx[NS], rk[NS];
        for (int s = 0; s < NS; s++) { rx[s] = rsqrt(tot[s] / D + eps); rk[s] = rsqrt(tot[NS + s] / D + eps); }
        float hn = enh[d], kn = enk[d];
        for (int s = 0; s < NS; s++) p[s] = (x[s] * rx[s] * hn) * (k[s] * rk[s] * kn);
        tg_sum<NS>(p, red, tot, lane, sg, nsg);
        float vg[NS];
        for (int s = 0; s < NS; s++) {
            float z = tot[s] / sqrt(float(D));
            float zz = sqrt(max(fabs(z), 1e-6f)) * sign(z);      // signed sqrt before the sigmoid
            vg[s] = sigm(zz) * v;
            p[s] = vg[s] * vg[s];
        }
        tg_sum<NS>(p, red, tot, lane, sg, nsg);
        int pos = st.pos, d0 = st.doc_start;
        float vn = env[d];
        for (int s = 0; s < NS; s++) {
            float c = vg[s] * rsqrt(tot[s] / D + eps) * vn;
            // depthwise causal conv, kernel 4, dilation = the largest n-gram order (Engram: dilation =
            // max(n_gram)): taps at t, t-d, t-2d, t-3d (zeros before the document start); ring of the last 3d
            // values of c
            float y = ecw[(3 * NS + s) * D + d] * c;
            for (int tap = 0; tap < 3; tap++) {
                int back = (3 - tap) * ENG_MAXO;
                if (pos - back >= d0)
                    y += ecw[(tap * NS + s) * D + d] * ering[(((pos - back) % (3 * ENG_MAXO)) * NS + s) * D + d];
            }
            ering[((pos % (3 * ENG_MAXO)) * NS + s) * D + d] = c;
            x[s] += silu(y) + vg[s];
        }
    }

    if (a.flags & (F_POST | F_ENG))
        for (int s = 0; s < NS; s++) xres[s * D + d] = x[s];

    if (a.flags & F_PRE) {
        float p[NTH + 1];
        float ss = 0.0f;
        for (int s = 0; s < NS; s++) ss += x[s] * x[s];
        p[NTH] = ss;
        for (int o = 0; o < NTH; o++) {
            float acc = 0.0f;
            for (int s = 0; s < NS; s++) acc += float(theta[o * NSD + s * D + d]) * x[s];
            p[o] = acc;
        }
        tg_sum<NTH + 1>(p, red, tot, lane, sg, nsg);
        if (sg == 0) mhc_gates(tot[lane < NTH ? lane : 0], tot[NTH], prm, lane, gpre, gpost, gres);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < NS) gates[d] = gpost[d];
        if (d < NS * NS) gates[NS + d] = gres[d];
        float xi = 0.0f;
        for (int s = 0; s < NS; s++) xi += gpre[s] * x[s];
        float q2[1] = {xi * xi};
        tg_sum<1>(q2, red, tot, lane, sg, nsg);
        xin[d] = xi * rsqrt(tot[0] / D + 1e-5f) * nw[d];
    }

    if (a.flags & F_FINAL) {
        float xs = 0.0f;
        for (int s = 0; s < NS; s++) xs += x[s];
        float q2[1] = {xs * xs};
        tg_sum<1>(q2, red, tot, lane, sg, nsg);
        xin[d] = xs * rsqrt(tot[0] / D + 1e-5f) * nw[d];
        // the step's last layer kernel: the token at pos is done. Advance; after <|endoftext|> the next token
        // starts a new document (the model's document layout)
        if (d == 0) {
            int p = st.pos;
            if (DOC_EOT >= 0 && toks[p] == DOC_EOT) st.doc_start = p + 1;
            st.pos = p + 1;
        }
    }
}

// ------------------------------------------------------------------------------------------ folded mHC boundary
// theta . x_new is linear in x_new = H_res x_old + h_post (x) x_layer, so the next sublayer's projection
// splits into terms on the OLD stream (theta_pre, run in parallel while the sublayer computes) and terms on
// the sublayer output (accumulated in the epilogue of its last GEMV, gemv_bnd). The same for the RMS via the
// Gram matrix of the old streams. bnd_fold then combines a few hundred numbers instead of streaming theta
// through one threadgroup.
//   A[(s*NS + q)*NTH + o] = theta[o, s-block] . x_old[q]        G[pair(q, q')] = x_old[q] . x_old[q']
//   P[tg][s*NTH + o] = sum over the tg's rows r of theta[o, s*D + r] * y[r]
//   P[tg][NS*NTH + q] = sum_r x_old[q][r] * y[r]       P[tg][NS*NTH + NS] = sum_r y[r]^2
#define NPB (NS * NTH + NS + 1)
#define NGRAM (NS * (NS + 1) / 2)
inline uint gram_index(uint q, uint p) {         // q <= p
    return q * NS - q * (q - 1) / 2 + (p - q);
}

kernel void theta_pre(device const half *theta [[buffer(0)]], device const float *xres [[buffer(1)]],
                      device float *A [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint w = tg * nsg + sg;
    if (w < NS * NTH) {
        uint s = w / NTH, o = w % NTH;
        device const half4 *th = (device const half4 *)(theta + o * NSD + s * D);
        float acc[NS];
        for (int q = 0; q < NS; q++) acc[q] = 0.0f;
        FOR_UNIFORM(i, lane, D / 4, 32) {
            float4 t = float4(th[i]);
            for (int q = 0; q < NS; q++) acc[q] += dot(t, ((device const float4 *)(xres + q * D))[i]);
        }
        for (int q = 0; q < NS; q++) {
            float r = simd_sum(acc[q]);
            if (lane == 0) A[(s * NS + q) * NTH + o] = r;
        }
    } else if (w < NS * NTH + NGRAM) {
        uint k = w - NS * NTH, q = 0;
        while (k >= NS - q) { k -= NS - q; q++; }
        uint p = q + k;
        float acc = 0.0f;
        FOR_UNIFORM(i, lane, D / 4, 32)
            acc += dot(((device const float4 *)(xres + q * D))[i], ((device const float4 *)(xres + p * D))[i]);
        acc = simd_sum(acc);
        if (lane == 0) A[NS * NS * NTH + gram_index(q, p)] = acc;
    }
}

// The sublayer's last GEMV (N = D rows, 8 per threadgroup) plus the boundary partials above.
template <typename F>
kernel void gemv_bnd(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                     device const float *x [[buffer(2)]], device float *y [[buffer(3)]],
                     device const float *bias [[buffer(4)]], constant GemvArgs &a [[buffer(5)]],
                     device const half *theta [[buffer(6)]], device const float *xold [[buffer(7)]],
                     device float *P [[buffer(8)]], device const State &st [[buffer(15)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float ty[32];
    if (st.stopped) return;
    uint row = tg * nsg + sg;
    float acc = row_dot<F>(W, S, row, a.K, x, lane);
    if (a.flags & 1u) acc += bias[row];
    if (lane == 0) { y[row] = acc; ty[sg] = acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = sg * 32 + lane, r0 = tg * nsg;
    float p = 0.0f;
    if (t < NS * NTH) {
        uint s = t / NTH, o = t % NTH;
        device const half *th = theta + o * NSD + s * D + r0;
        for (uint r = 0; r < nsg; r++) p += float(th[r]) * ty[r];
    } else if (t < NS * NTH + NS) {
        device const float *xo = xold + (t - NS * NTH) * D + r0;
        for (uint r = 0; r < nsg; r++) p += xo[r] * ty[r];
    } else if (t == NS * NTH + NS) {
        for (uint r = 0; r < nsg; r++) p += ty[r] * ty[r];
    }
    if (t < NPB) P[t * a.pad + tg] = p;                    // [value][threadgroup]: coalesced for bnd_fold
}
#define GB_INST(F, NAME) template [[host_name(NAME)]] kernel void gemv_bnd<F>(device const uchar*, device const uchar*, \
    device const float*, device float*, device const float*, constant GemvArgs&, device const half*, device const float*, \
    device float*, device const State&, uint, uint, uint, uint);
GB_INST(FmtF32, "gemv_bnd_f32") GB_INST(FmtF16, "gemv_bnd_f16") GB_INST(FmtQ8, "gemv_bnd_q8") GB_INST(FmtQ4, "gemv_bnd_q4")

// Direct form, for streams that were not produced by a plain post (start of the step, after Engram):
// P[o] = theta[o] . x (o < NTH), P[NTH] = ||x||^2. One simdgroup per output.
kernel void theta_full(device const half *theta [[buffer(0)]], device const float *xres [[buffer(1)]],
                       device float *P [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint o = tg * nsg + sg;
    if (o > NTH) return;
    float acc = 0.0f;
    device const float4 *x4 = (device const float4 *)xres;
    if (o < NTH) {
        device const half4 *th = (device const half4 *)(theta + o * NSD);
        for (uint i = lane; i < NSD / 4; i += 32) acc += dot(float4(th[i]), x4[i]);
    } else {
        for (uint i = lane; i < NSD / 4; i += 32) acc += dot(x4[i], x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) P[o] = acc;
}

// The boundary itself (one threadgroup of D threads). FOLD: post + pre from A, G and the GEMV partials.
// DIRECT: pre only, from theta_full's P (the stream in xres is already final).
struct FoldArgs { uint fold; uint ntg; uint dbg; uint pad1; };   // fold: 0 direct, 1 GEMV partials, 2 folded rows
kernel void bnd_fold(device float *xres [[buffer(0)]], device const float *xl [[buffer(1)]],
                     device float *gates [[buffer(2)]], device const float *prm [[buffer(3)]],
                     device const float *nw [[buffer(4)]], device float *xin [[buffer(5)]],
                     device const float *A [[buffer(6)]], device const float *P [[buffer(7)]],
                     constant FoldArgs &a [[buffer(8)]],
                     uint d [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32], tot[1];
    threadgroup float pv[NPB];
    threadgroup float gpre[NS], gpost[NS], gres[NS * NS];
    threadgroup float tA[NS * NS * NTH + NGRAM], tg_[NS + NS * NS];
    threadgroup float red2[32 * (NS + 1)], tot2[NS + 1];
    float x[NS];
    for (int s = 0; s < NS; s++) x[s] = xres[s * D + d];
    if (a.fold) {
        for (uint i = d; i < NS * NS * NTH + NGRAM; i += D) tA[i] = A[i];
        if (d < NS + NS * NS) tg_[d] = gates[d];
        if (a.fold == 2) {                               // B = theta_next . xl came from the folded rows (P)
            for (uint i = d; i < NS * NTH; i += D) pv[i] = P[i];
            float xl0 = xl[d];
            float cp[NS + 1];
            for (int q = 0; q < NS; q++) cp[q] = x[q] * xl0;
            cp[NS] = xl0 * xl0;
            tg_sum<NS + 1>(cp, red2, tot2, lane, sg, nsg);
            if (d <= NS) pv[NS * NTH + d] = tot2[d];
        } else if (!(a.dbg & 1u)) {                      // reduce the GEMV partials: all loads first
            constexpr int VPS = (NPB + 23) / 24;          // values per simdgroup (D >= 768: >= 24 simdgroups)
            float acc[VPS];
            for (int k = 0; k < VPS; k++) {
                uint v = sg + k * nsg;
                acc[k] = 0.0f;
                if (v < NPB)
                    FOR_UNIFORM(i, lane, a.ntg, 32) acc[k] += P[v * a.ntg + i];
            }
            for (int k = 0; k < VPS; k++) {
                uint v = sg + k * nsg;
                float r = simd_sum(acc[k]);
                if (lane == 0 && v < NPB) pv[v] = r;
            }
            for (uint v = sg + VPS * nsg; v < NPB; v += nsg) {   // only if fewer than 24 simdgroups
                float r = 0.0f;
                FOR_UNIFORM(i, lane, a.ntg, 32) r += P[v * a.ntg + i];
                r = simd_sum(r);
                if (lane == 0) pv[v] = r;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float xl_ = xl[d];
        float nx[NS];
        for (int s = 0; s < NS; s++) {
            float acc = 0.0f;
            for (int q = 0; q < NS; q++) acc += tg_[NS + s * NS + q] * x[q];
            nx[s] = acc + tg_[s] * xl_;
        }
        for (int s = 0; s < NS; s++) { x[s] = nx[s]; xres[s * D + d] = nx[s]; }
        if (sg == 0 && !(a.dbg & 2u)) {
            float th = 0.0f;
            if (lane < NTH) {
                for (int s = 0; s < NS; s++) {
                    for (int q = 0; q < NS; q++) th += tg_[NS + s * NS + q] * tA[(s * NS + q) * NTH + lane];
                    th += tg_[s] * pv[s * NTH + lane];
                }
            }
            // ||x_new||^2 from the Gram matrix: lane s < NS does stream s (gates read from threadgroup
            // memory: indexing a private array by lane would spill it), then a 4-lane sum
            float part = 0.0f;
            if (lane < NS) {
                uint s = lane;
                float hps = tg_[s];
                float L = pv[NS * NTH + NS], quad = 0.0f, cross = 0.0f;
                for (uint q = 0; q < NS; q++) {
                    float hq = tg_[NS + s * NS + q];
                    cross += hq * pv[NS * NTH + q];
                    float inner = 0.0f;
                    for (uint p = 0; p < NS; p++)
                        inner += tg_[NS + s * NS + p] * tA[NS * NS * NTH + (q <= p ? gram_index(q, p) : gram_index(p, q))];
                    quad += hq * inner;
                }
                part = quad + 2.0f * hps * cross + hps * hps * L;
            }
            float ss = simd_sum(part);
            mhc_gates(th, ss, prm, lane, gpre, gpost, gres);
        }
    } else if (sg == 0) {
        mhc_gates(P[lane < NTH ? lane : 0], P[NTH], prm, lane, gpre, gpost, gres);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < NS) gates[d] = gpost[d];
    if (d < NS * NS) gates[NS + d] = gres[d];
    float xi = 0.0f;
    for (int s = 0; s < NS; s++) xi += gpre[s] * x[s];
    float q2[1] = {xi * xi};
    tg_sum<1>(q2, red, tot, lane, sg, nsg);
    xin[d] = xi * rsqrt(tot[0] / D + 1e-5f) * nw[d];
}

// ------------------------------------------------------------------------------------------ GDN-2 decode step
// Everything between the in-projection and o_proj for one head per threadgroup:
// short conv (+ state shift) + SiLU on q/k/v, erase/write gates, decay g = -exp(A_log) softplus(f + dt_bias)
// with the low-rank f, output gate act(g_proj) (sigmoid as trained, GDN_GATE_SIGMOID; silu for old files),
// L2 norms, the recurrence, and the gated RMSNorm.
// y = [q KD | k KD | v VD | b KD | w VD | f0 GV | g0 GV]; conv [3, C3] (oldest first); S [NH, GV, GK].
#define KD (NH * GK)
#define VD (NH * GV)
#define C3 (2 * KD + VD)
#ifndef GDN_NT
#define GDN_NT 512                            // threads per head (threadgroup); 16 simdgroups
#endif
[[max_total_threads_per_threadgroup(GDN_NT)]]
kernel void gdn_step(device const float *y [[buffer(0)]], device float *conv [[buffer(1)]],
                     device float *S [[buffer(2)]], device const half *f1 [[buffer(3)]],
                     device const half *g1 [[buffer(4)]], device const float *g1b [[buffer(5)]],
                     device const float *cw [[buffer(6)]], device const float *A_log [[buffer(7)]],
                     device const float *dt_bias [[buffer(8)]], device const float *onw [[buffer(9)]],
                     device float *o_out [[buffer(10)]], device const State &stt [[buffer(11)]],
                     uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tq[GK], tk[GK], tv[GV], td[GK], tb[GK], tw[GV], tgp[GV], tf0[GV], tg0[GV], to[GV];
    threadgroup float red[2];
    if (stt.stopped) return;
    // document masking (fla's varlen path): at a document start the recurrent state is zero, and the short conv
    // sees zeros for positions before it. age = positions since the document start.
    const int age = stt.pos - stt.doc_start;
#define GDN_STAGE ((GK * GV + GV * GV) * 2 <= 16384)   // stage the low-rank slices in threadgroup memory if small
#if GDN_STAGE
    threadgroup half4 tf1[GK * GV / 4], tg1[GV * GV / 4];     // this head's f_proj[1] / g_proj[1] slices
#else
    device const half4 *tf1 = (device const half4 *)(f1 + h * GK * GV);   // too big (e.g. 128-wide heads): read
    device const half4 *tg1 = (device const half4 *)(g1 + h * GV * GV);   // straight from device memory
#endif
    constexpr int NSG = GDN_NT / 32, RPS = GV / NSG, CPL = GK / 32;
    // cold data first: this thread's recurrent-state values; the low-rank weights (coalesced, all threads)
    float spre[RPS][CPL];
    for (int a = 0; a < RPS; a++)
        for (int i = 0; i < CPL; i++) spre[a][i] = age > 0 ? S[(ulong(h) * GV + sg * RPS + a) * GK + lane + 32 * i] : 0.0f;
#if GDN_STAGE
    {
        device const half4 *fs = (device const half4 *)(f1 + h * GK * GV);
        device const half4 *gs = (device const half4 *)(g1 + h * GV * GV);
        for (uint i = tid; i < GK * GV / 4; i += GDN_NT) tf1[i] = fs[i];
        for (uint i = tid; i < GV * GV / 4; i += GDN_NT) tg1[i] = gs[i];
    }
#endif
    // phase 1 work items: conv q|k|v (2GK + GV), erase gate (GK), write gate (GV), f0 (GV), g0 (GV)
    for (uint w = tid; w < 3 * GK + 4 * GV; w += GDN_NT) {
        if (w < 2 * GK + GV) {                                // short conv + SiLU, shift the conv state
            uint ch;
            if (w < GK) ch = h * GK + w;
            else if (w < 2 * GK) ch = KD + h * GK + (w - GK);
            else ch = 2 * KD + h * GV + (w - 2 * GK);
            float raw = y[ch];
            float c0 = conv[ch], c1 = conv[C3 + ch], c2 = conv[2 * C3 + ch];
            if (age < 3) { c0 = 0.0f; if (age < 2) { c1 = 0.0f; if (age < 1) c2 = 0.0f; } }
            float acc = cw[ch] * c0 + cw[C3 + ch] * c1 + cw[2 * C3 + ch] * c2 + cw[3 * C3 + ch] * raw;
            float act = silu(acc);
            if (w < GK) tq[w] = act; else if (w < 2 * GK) tk[w - GK] = act; else tv[w - 2 * GK] = act;
            conv[ch] = c1; conv[C3 + ch] = c2; conv[2 * C3 + ch] = raw;
        } else if (w < 3 * GK + GV) {
            uint j = w - (2 * GK + GV);
            tb[j] = sigm(y[2 * KD + VD + h * GK + j]);
        } else if (w < 3 * GK + 2 * GV) {
            uint j = w - (3 * GK + GV);
            tw[j] = sigm(y[3 * KD + VD + h * GV + j]);
        } else if (w < 3 * GK + 3 * GV) {
            uint j = w - (3 * GK + 2 * GV);
            tf0[j] = y[3 * KD + 2 * VD + j];
        } else {
            uint j = w - (3 * GK + 3 * GV);
            tg0[j] = y[3 * KD + 2 * VD + GV + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2 work items: decay (GK), output gate (GV), then two simdgroups for the L2 norms
    for (uint w = tid; w < GK + GV; w += GDN_NT) {
        if (w < GK) {                                         // decay multiplier exp(g)
            float f = 0.0f;
            for (int i = 0; i < GV / 4; i++)
                f += dot(float4(tf1[w * (GV / 4) + i]), float4(tf0[4 * i], tf0[4 * i + 1], tf0[4 * i + 2], tf0[4 * i + 3]));
            float g = -DEXP(A_log[h]) * softplus_d(f + dt_bias[h * GK + w]);
            td[w] = DEXP(g);
        } else {                                              // output gate silu(g_proj(x))
            uint j = w - GK;
            float gg = g1b[h * GV + j];
            for (int i = 0; i < GV / 4; i++)
                gg += dot(float4(tg1[j * (GV / 4) + i]), float4(tg0[4 * i], tg0[4 * i + 1], tg0[4 * i + 2], tg0[4 * i + 3]));
#if GDN_GATE_SIGMOID
            tgp[j] = sigm(gg);                                // fla FusedRMSNormGated(activation="sigmoid")
#else
            tgp[j] = silu(gg);
#endif
        }
    }
    if (sg == NSG - 2) {                                      // L2 norms of q (with the Dk^-0.5 scale) and k
        float ss = 0.0f;
        for (uint i = lane; i < GK; i += 32) ss += tq[i] * tq[i];
        ss = simd_sum(ss);
        if (lane == 0) red[0] = rsqrt(ss + 1e-6f) * rsqrt(float(GK));
    } else if (sg == NSG - 1) {
        float ss = 0.0f;
        for (uint i = lane; i < GK; i += 32) ss += tk[i] * tk[i];
        ss = simd_sum(ss);
        if (lane == 0) red[1] = rsqrt(ss + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = tid; w < 2 * GK; w += GDN_NT) {
        if (w < GK) tq[w] *= red[0]; else tk[w - GK] *= red[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // recurrence: simdgroup sg owns value rows [sg*RPS, (sg+1)*RPS); lane owns key channels lane + 32*i
    for (int a = 0; a < RPS; a++) {
        uint r = sg * RPS + a;
        device float *Sr = S + (ulong(h) * GV + r) * GK;
        float st[CPL];
        float kv = 0.0f;
        for (int i = 0; i < CPL; i++) {
            uint c = lane + 32 * i;
            st[i] = spre[a][i] * td[c];
            kv += st[i] * tb[c] * tk[c];
        }
        kv = simd_sum(kv);
        float vn = tw[r] * tv[r] - kv;
        float o = 0.0f;
        for (int i = 0; i < CPL; i++) {
            uint c = lane + 32 * i;
            st[i] += tk[c] * vn;
            o += st[i] * tq[c];
            Sr[c] = st[i];
        }
        o = simd_sum(o);
        if (lane == 0) to[r] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {                                            // gated RMSNorm (o_norm), eps 1e-5
        float ss = 0.0f;
        for (uint i = lane; i < GV; i += 32) ss += to[i] * to[i];
        ss = simd_sum(ss);
        float rn = rsqrt(ss / GV + 1e-5f);
        for (uint i = lane; i < GV; i += 32) o_out[h * GV + i] = to[i] * rn * onw[i] * tgp[i];
    }
}

// ------------------------------------------------------------------------------------------ MLA (absorbed) decode
// in = [latent LAT | shared key KR | q NH*(MHD+KR) | gate D]. The cache holds the RMS-normed latent
// (C) and the un-normed shared key (R): LAT + KR values per token.
// mla_prep: kv_norm, cache write (threadgroup 0), and per head (threadgroup h) the absorbed query
//   q_lat[h] = scale * W_KU[h]^T q_nope[h]   and   q_r[h] = scale * q_rope[h].
#define QW (MHD + KR)
#define NHP_ (((NH + 7) / 8) * 8)
kernel void mla_prep(device const State &st [[buffer(0)]], device const float *in [[buffer(1)]],
                     device const float *kvw [[buffer(2)]], device const half *wku [[buffer(3)]],
                     device CACHE_T *C [[buffer(4)]], device CACHE_T *R [[buffer(5)]],
                     device float *qlat [[buffer(6)]], device float *qr [[buffer(7)]],
                     device float *qT [[buffer(8)]],
                     uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32], tot[1];
    threadgroup float qn[MHD];
    const float scale = rsqrt(float(QW));
    int pos = st.pos;
    if (st.stopped) return;
    if (h == 0) {
        float p[1] = {0.0f};
        for (uint j = tid; j < LAT; j += 256) p[0] += in[j] * in[j];
        tg_sum<1>(p, red, tot, lane, sg, nsg);
        float rn = rsqrt(tot[0] / LAT + 1e-6f);
        for (uint j = tid; j < LAT; j += 256) C[ulong(pos) * LAT + j] = CACHE_T(in[j] * rn * kvw[j]);
        if (tid < KR) R[ulong(pos) * KR + tid] = CACHE_T(in[LAT + tid]);
    }
    if (tid < MHD) qn[tid] = in[LAT + KR + h * QW + tid];
    if (tid < KR) {
        float v = scale * in[LAT + KR + h * QW + MHD + tid];
        qr[h * KR + tid] = v;
        qT[(LAT + tid) * NHP_ + h] = v;                     // [LAT+KR][NHP] for the matrix-unit kernel
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < LAT; j += 256) {
        float acc = 0.0f;
        for (int i = 0; i < MHD; i++) acc += float(wku[(h * MHD + i) * LAT + j]) * qn[i];
        qlat[h * LAT + j] = scale * acc;
        qT[j * NHP_ + h] = scale * acc;
    }
}

// mla_attn: split-K over the cache. Threadgroup c handles rows [c*CH, min(L, (c+1)*CH)), L = pos + 1,
// for ALL heads (one simdgroup per head), so each cache row is read once. Writes un-normalised partial
// outputs with their running max / sum for mla_out to combine.
#define TILE 16
#define LPL (LAT / 32)
#define NHP (((NH + 7) / 8) * 8)          // heads padded to whole 8x8 matrix tiles (outputs are strided by NHP)
kernel void mla_attn(device const State &st [[buffer(0)]], device const CACHE_T *C [[buffer(1)]],
                     device const CACHE_T *R [[buffer(2)]], device const float *qlat [[buffer(3)]],
                     device const float *qr [[buffer(4)]], device float *Op [[buffer(5)]],
                     device float2 *ML [[buffer(6)]],
                     uint c [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint h [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tC[TILE * LAT];
    threadgroup float tR[TILE * KR];
    if (st.stopped) return;
    int L = st.pos + 1, d0 = st.doc_start;          // rows [d0, L): the current document (document masking)
    int CH = ((L - d0 + NC_MLA - 1) / NC_MLA + 3) & ~3;
    int r0 = d0 + int(c) * CH, r1 = min(r0 + CH, L);
    float q[LPL];
    for (int i = 0; i < LPL; i++) q[i] = qlat[h * LAT + lane * LPL + i];
    float qrv = (lane < KR) ? qr[h * KR + lane] : 0.0f;
    float o[LPL];
    for (int i = 0; i < LPL; i++) o[i] = 0.0f;
    float m = NEG_INF, l = 0.0f;
    for (int t0 = r0; t0 < r1; t0 += TILE) {
        int nrow = min(TILE, r1 - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < TILE * LAT; i += NH * 32) {
            int rr = i / LAT;
            tC[i] = (rr < nrow) ? float(C[ulong(t0 + rr) * LAT + (i % LAT)]) : 0.0f;
        }
        for (int i = tid; i < TILE * KR; i += NH * 32) {
            int rr = i / KR;
            tR[i] = (rr < nrow) ? float(R[ulong(t0 + rr) * KR + (i % KR)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int rr = 0; rr < nrow; rr += 4) {
            float s4[4];
            for (int u = 0; u < 4; u++) {
                float s = (lane < KR) ? qrv * tR[(rr + u) * KR + lane] : 0.0f;
                for (int i = 0; i < LPL; i++) s += q[i] * tC[(rr + u) * LAT + lane * LPL + i];
                s4[u] = s;
            }
            for (int u = 0; u < 4; u++) s4[u] = (rr + u < nrow) ? simd_sum(s4[u]) : NEG_INF;
            float mn = max(max(max(m, s4[0]), max(s4[1], s4[2])), s4[3]);
            float corr = exp(m - mn);
            float pw[4];
            for (int u = 0; u < 4; u++) pw[u] = exp(s4[u] - mn);
            l = l * corr + pw[0] + pw[1] + pw[2] + pw[3];
            for (int i = 0; i < LPL; i++) {
                float acc = o[i] * corr;
                for (int u = 0; u < 4; u++) acc += pw[u] * tC[(rr + u) * LAT + lane * LPL + i];
                o[i] = acc;
            }
            m = mn;
        }
    }
    for (int i = 0; i < LPL; i++) Op[(c * NHP + h) * LAT + lane * LPL + i] = o[i];
    if (lane == 0) ML[c * NHP + h] = float2(m, l);
}


// mla_attn_mma: the same split-K attention on the 8x8 matrix units (FlashMLA-style). Per 32-row tile:
//   S = Q [NHP x (LAT+KR)] . [C | R]_tile^T            (one 8x8 block of S per simdgroup)
//   online softmax per head (one simdgroup per NHP/8 heads, lane = tile row)
//   O = diag(exp(m_old - m_new)) O + P . C_tile        (O blocks live in registers across the chunk)
// Each cache row is read once per threadgroup and no per-row simd reductions are needed. fp32 cache;
// requires NHP == 16, LAT % 32 == 0, KR % 8 == 0 (checked by the host, which falls back to mla_attn).
#define AT 64                                   // cache rows per tile: 8 simdgroups x 8 rows
#if NHP == 16 && (LAT % 64) == 0 && (KR % 8) == 0
kernel void mla_attn_mma(device const State &st [[buffer(0)]], device const float *C [[buffer(1)]],
                         device const float *R [[buffer(2)]], device const float *qT [[buffer(3)]],
                         device const float *qr_unused [[buffer(4)]], device float *Op [[buffer(5)]],
                         device float2 *ML [[buffer(6)]],
                         uint c [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // Each cache value is loaded once per phase: in phase 1 simdgroup sg owns tile rows sg*8..+8 for all 16
    // heads; in phase 3 it owns latent column blocks sg, sg+8, ... for both head blocks.
    threadgroup float sS[AT * NHP];             // S^T, then P^T: row = tile row, column = head
    threadgroup float sD[NHP * 8];              // per head block: 8x8 diagonal of the rescale factors
    threadgroup float sM[NHP], sL[NHP];
    constexpr int OPB = LAT / 64;               // latent column blocks per simdgroup (x 2 head blocks)
    if (st.stopped) return;
    int L = st.pos + 1, d0 = st.doc_start;          // rows [d0, L): the current document (document masking)
    int CH = max(AT, ((L - d0 + NC_MLA - 1) / NC_MLA + AT - 1) / AT * AT);
    int r0 = d0 + int(c) * CH, r1 = min(r0 + CH, L);
    if (r0 >= L) { if (tid < NHP) ML[c * NHP + tid] = float2(NEG_INF, 0.0f); return; }
    if (tid < NHP) { sM[tid] = NEG_INF; sL[tid] = 0.0f; }
    simdgroup_float8x8 o0[OPB], o1[OPB];        // head blocks 0 and 1
    for (int i = 0; i < OPB; i++) { o0[i] = simdgroup_float8x8(0.0f); o1[i] = simdgroup_float8x8(0.0f); }
    for (int t0 = r0; t0 < r1; t0 += AT) {
        {                                       // 1. S^T rows sg*8..+8, all heads: S^T = K Q^T
            simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f), s1 = simdgroup_float8x8(0.0f), a, b0, b1;
            device const float *crow = C + ulong(t0 + sg * 8) * LAT;
            for (int kb = 0; kb < LAT / 8; kb++) {
                simdgroup_load(a, crow + kb * 8, LAT);
                simdgroup_load(b0, qT + kb * 8 * NHP, NHP);
                simdgroup_load(b1, qT + kb * 8 * NHP + 8, NHP);
                simdgroup_multiply_accumulate(s0, a, b0, s0);
                simdgroup_multiply_accumulate(s1, a, b1, s1);
            }
            device const float *rrow = R + ulong(t0 + sg * 8) * KR;
            for (int kb = 0; kb < KR / 8; kb++) {
                simdgroup_load(a, rrow + kb * 8, KR);
                simdgroup_load(b0, qT + (LAT + kb * 8) * NHP, NHP);
                simdgroup_load(b1, qT + (LAT + kb * 8) * NHP + 8, NHP);
                simdgroup_multiply_accumulate(s0, a, b0, s0);
                simdgroup_multiply_accumulate(s1, a, b1, s1);
            }
            simdgroup_store(s0, sS + sg * 8 * NHP, NHP);
            simdgroup_store(s1, sS + sg * 8 * NHP + 8, NHP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hh = 0; hh < NHP / 8; hh++) { // 2. online softmax: simdgroup sg -> 2 heads, lane -> rows lane, lane+32
            uint h = sg * (NHP / 8) + hh;
            bool v0 = t0 + int(lane) < r1, v1 = t0 + int(lane) + 32 < r1;
            float a0 = v0 ? sS[lane * NHP + h] : NEG_INF, a1 = v1 ? sS[(lane + 32) * NHP + h] : NEG_INF;
            float mo = sM[h];
            float mn = max(mo, simd_max(max(a0, a1)));
            float p0 = v0 ? exp(a0 - mn) : 0.0f, p1 = v1 ? exp(a1 - mn) : 0.0f;
            sS[lane * NHP + h] = p0;
            sS[(lane + 32) * NHP + h] = p1;
            float corr = exp(mo - mn);
            float ps = simd_sum(p0 + p1);
            if (lane == 0) { sM[h] = mn; sL[h] = sL[h] * corr + ps; }
            if (lane < 8) sD[(h / 8) * 64 + (h % 8) * 8 + lane] = (lane == h % 8) ? corr : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {                                       // 3. O = diag(corr) O + P V, V block loaded once for both head blocks
            simdgroup_float8x8 d0, d1, p0, p1, vb, tmp;
            simdgroup_load(d0, sD, 8);
            simdgroup_load(d1, sD + 64, 8);
            for (int i = 0; i < OPB; i++) {
                simdgroup_multiply(tmp, d0, o0[i]); o0[i] = tmp;
                simdgroup_multiply(tmp, d1, o1[i]); o1[i] = tmp;
            }
            for (int kk = 0; kk < AT / 8; kk++) {
                simdgroup_load(p0, sS + kk * 8 * NHP, NHP, ulong2(0, 0), true);      // P = (P^T)^T
                simdgroup_load(p1, sS + kk * 8 * NHP + 8, NHP, ulong2(0, 0), true);
                device const float *vrow = C + ulong(t0 + kk * 8) * LAT;
                for (int i = 0; i < OPB; i++) {
                    simdgroup_load(vb, vrow + (sg + 8 * i) * 8, LAT);
                    simdgroup_multiply_accumulate(o0[i], p0, vb, o0[i]);
                    simdgroup_multiply_accumulate(o1[i], p1, vb, o1[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < OPB; i++) {
        simdgroup_store(o0[i], Op + (ulong(c) * NHP) * LAT + (sg + 8 * i) * 8, LAT);
        simdgroup_store(o1[i], Op + (ulong(c) * NHP + 8) * LAT + (sg + 8 * i) * 8, LAT);
    }
    if (tid < NHP) ML[c * NHP + tid] = float2(sM[tid], sL[tid]);
}
#endif

// mla_out: combine the chunks per head (threadgroup h), un-absorb W_VU, apply the Kimi output gate.
// ctx[h*MHD + i] = (W_VU[h*MHD + i] . o_lat[h]) * sigmoid(gate[h*MHD + i])
kernel void mla_out(device const float *Op [[buffer(0)]], device const float2 *ML [[buffer(1)]],
                    device const half *wvu [[buffer(2)]], device const float *in [[buffer(3)]],
                    device float *ctx [[buffer(4)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]]) {
    // threadgroup (h, b): rows [b*nsg, (b+1)*nsg) of head h, one per simdgroup; every threadgroup of a head
    // redoes the (small) chunk combine so that W_VU streams through 8x more threadgroups
    uint h = tgp.x;
    threadgroup float ol[LAT];
    uint i = tgp.y * nsg + sg;
#if (LAT % 128) == 0
    half4 wv[LAT / 128];                                      // this row's W_VU slice, loaded early
    if (i < MHD)
        for (uint t = 0; t < LAT / 128; t++) wv[t] = ((device const half4 *)(wvu + (h * MHD + i) * LAT))[lane + 32 * t];
#endif
    // combine the chunks: simdgroup g takes chunks g, g + nsg, ... (independent loads), then a reduction
    threadgroup float part[8][LAT];
    threadgroup float dpart[8];
    float M = NEG_INF;
    FOR_UNIFORM(c, lane, NC_MLA, 32) { float2 ml = ML[c * NHP + h]; if (ml.y > 0.0f) M = max(M, ml.x); }
    M = simd_max(M);
    float cacc[LPL];
    for (int k = 0; k < LPL; k++) cacc[k] = 0.0f;
    float den = 0.0f;
    for (int c = sg; c < NC_MLA; c += nsg) {
        float2 ml = ML[c * NHP + h];
        if (ml.y > 0.0f) {
            float w = exp(ml.x - M);
            den += w * ml.y;
            device const float *op = Op + (ulong(c) * NHP + h) * LAT + lane * LPL;
            for (int k = 0; k < LPL; k++) cacc[k] += w * op[k];
        }
    }
    for (int k = 0; k < LPL; k++) part[sg][lane * LPL + k] = cacc[k];
    if (lane == 0) dpart[sg] = den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < LAT; j += nsg * 32) {
        float num = 0.0f, dd = 0.0f;
        for (uint g = 0; g < nsg; g++) { num += part[g][j]; dd += dpart[g]; }
        ol[j] = num / dd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= MHD) return;
    const device float *gate = in + LAT + KR + NH * QW;
    float acc = 0.0f;
#if (LAT % 128) == 0
    for (uint t = 0; t < LAT / 128; t++) {
        uint j = 4 * (lane + 32 * t);
        acc += dot(float4(wv[t]), float4(ol[j], ol[j + 1], ol[j + 2], ol[j + 3]));
    }
#else
    for (uint j = lane; j < LAT; j += 32) acc += float(wvu[(h * MHD + i) * LAT + j]) * ol[j];
#endif
    acc = simd_sum(acc);
    if (lane == 0) ctx[h * MHD + i] = acc * sigm(gate[h * MHD + i]);
}

// ------------------------------------------------------------------------------------------ MoE
// Top-k of (router logits + QB bias) -- QuantileBalancer.route -- and softmax over the UNBIASED logits of
// the chosen experts. One simdgroup; ties go to the lower expert id.
#define EPL ((E + 31) / 32)
inline void topk_select(device const float *logit, device const float *bias, uint lane,
                        threadgroup uint *sidx, threadgroup float *swt) {
    float u[EPL], v[EPL];
    for (int i = 0; i < EPL; i++) {
        uint e = lane + 32 * i;
        u[i] = (e < E) ? logit[e] : 0.0f;
        v[i] = (e < E) ? logit[e] + bias[e] : NEG_INF;
    }
    float su[TOPK]; uint si[TOPK];
    for (int r = 0; r < TOPK; r++) {
        float bv = NEG_INF; int bi = 0;
        for (int i = 0; i < EPL; i++) if (v[i] > bv) { bv = v[i]; bi = i; }
        float gmax = simd_max(bv);
        uint cand = (bv == gmax) ? (lane + 32 * uint(bi)) : 0xFFFFFFFFu;
        uint win = simd_min(cand);
        float mine = 0.0f;
        for (int i = 0; i < EPL; i++) if (lane + 32 * uint(i) == win) { mine = u[i]; v[i] = NEG_INF; }
        si[r] = win; su[r] = simd_sum(mine);
    }
    if (lane == 0) {
        float m = su[0];
        for (int r = 1; r < TOPK; r++) m = max(m, su[r]);
        float ex[TOPK], t = 0.0f;
        for (int r = 0; r < TOPK; r++) { ex[r] = exp(su[r] - m); t += ex[r]; }
        for (int r = 0; r < TOPK; r++) { sidx[r] = si[r]; swt[r] = ex[r] / t; }
    }
}

// act[j, c] = silu(Wgu[e_j, c] . xd) * (Wgu[e_j, HID + c] . xd) for the TOPK chosen experts.
// Every threadgroup redoes the (cheap) top-k; threadgroup 0 also publishes it in sel for moe_down.
template <typename F>
kernel void moe_gate_up(device const float *logit [[buffer(0)]], device const float *qb [[buffer(1)]],
                        device const float *xd [[buffer(2)]], device const uchar *W [[buffer(3)]],
                        device const uchar *S [[buffer(4)]], device float *act [[buffer(5)]],
                        device float *sel [[buffer(6)]], device const State &st [[buffer(15)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint sidx[TOPK];
    threadgroup float swt[TOPK];
    if (st.stopped) return;
    if (sg == 0) topk_select(logit, qb, lane, sidx, swt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg == 0 && sg == 0 && lane < TOPK) { sel[lane] = as_type<float>(sidx[lane]); sel[TOPK + lane] = swt[lane]; }
    uint p = tg * nsg + sg;
    if (p >= TOPK * HID) return;
    uint j = p / HID, c = p % HID;
    ulong base = ulong(sidx[j]) * (2 * HID);
    float g = 0.0f, u = 0.0f;
    device const uchar *wg = F::wrow(W, base + c, DL), *sg_ = F::srow(S, base + c, DL);
    device const uchar *wu = F::wrow(W, base + HID + c, DL), *su = F::srow(S, base + HID + c, DL);
    FOR_UNIFORM(k, lane * 8, DL, 256) {                  // gate and up rows interleaved: 2 loads in flight
        float4 xa = *(device const float4 *)(xd + k), xb = *(device const float4 *)(xd + k + 4);
        g += F::dot8(wg, sg_, k, xa, xb);
        u += F::dot8(wu, su, k, xa, xb);
    }
    g = simd_sum(g); u = simd_sum(u);
    if (lane == 0) act[j * HID + c] = silu(g) * u;
}
#define MGU_INST(F, NAME) template [[host_name(NAME)]] kernel void moe_gate_up<F>(device const float*, device const float*, \
    device const float*, device const uchar*, device const uchar*, device float*, device float*, device const State&, \
    uint, uint, uint, uint);
MGU_INST(FmtF16, "moe_gate_up_f16") MGU_INST(FmtQ8, "moe_gate_up_q8") MGU_INST(FmtQ4, "moe_gate_up_q4")

// z[r] = sum_j wts[j] * (Wd[e_j, r] . act[j])  for r < DL (the routed experts' combined output), and
// z[DL + c] = silu(h[DL + c]) * h[DL + SHH + c]  for c < SHH (the shared experts' activation), so z is the
// input of the merged [expert_up | fc3_shared] GEMV.
template <typename F>
kernel void moe_down(device const float *sel [[buffer(0)]], device const float *act [[buffer(1)]],
                     device const uchar *W [[buffer(2)]], device const uchar *S [[buffer(3)]],
                     device const float *hin [[buffer(4)]], device float *z [[buffer(5)]],
                     device const State &st [[buffer(15)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint nsg [[simdgroups_per_threadgroup]]) {
    if (st.stopped) return;
    uint gid = tg * nsg * 32 + tid;
    if (gid < SHH) z[DL + gid] = silu(hin[DL + gid]) * hin[DL + SHH + gid];
    uint r = tg * nsg + sg;
    if (r >= DL) return;
    float acc = 0.0f;
    for (int j = 0; j < TOPK; j++) {
        uint e = as_type<uint>(sel[j]);
        acc += sel[TOPK + j] * row_dot<F>(W, S, ulong(e) * DL + r, HID, act + j * HID, lane);
    }
    if (lane == 0) z[r] = acc;
}
#define MDN_INST(F, NAME) template [[host_name(NAME)]] kernel void moe_down<F>(device const float*, device const float*, \
    device const uchar*, device const uchar*, device const float*, device float*, device const State&, \
    uint, uint, uint, uint, uint);
MDN_INST(FmtF16, "moe_down_f16") MDN_INST(FmtQ8, "moe_down_q8") MDN_INST(FmtQ4, "moe_down_q4")

// ------------------------------------------------------------------------------------------ prefill: GEMM
// The batched prompt path (prefill) runs a chunk of tokens through each layer at once, so the projections are
// matrix-matrix products: Y[M, N] = X[M, K] . W[N, K]^T (+ bias), X fp32 (row stride ldx), W in a weight format
// (row-major; q8/q4 in groups of 32 along K), Y fp32 (row stride ldy). A threadgroup computes a 64 x 64 tile with 8
// simdgroups (2 x 4), each 32 x 16 outputs (4 x 2 accumulators of 8 x 8) on the matrix units; K advances 32 at a
// time through threadgroup memory, the weights dequantised on the way in, the next step's loads in flight during
// the current step's multiplies. fp32 throughout, so the numbers are the decode path's up to summation order.
// Modes: 0 plain; 1 GELU(tanh); 2 GLU: W is [2N, K] (gate rows, then up rows), the tile takes 32 gate rows and the
//   matching 32 up rows, Y = silu(gate) * up (N columns); 3 gated: Y = acc * sigmoid(G[m, n]) (MLA's output gate).
// Batched heads (grid z): X += z * xz, W rows += z * wz, Y += z * yz, bias / G columns += z * bz.
#define PG_M 64
#define PG_N 64
#define PG_K 32
#define PG_LD (PG_K + 4)
struct GemmArgs { uint M, N, K, ldx, ldy, mode, xz, wz, yz, bz, ldg, flags, kz, klen; };   // flags: 1 bias
// Split K (klen > 0): grid z = K slice, k in [z * kz, z * kz + klen), partial sums at Y + z * yz (no epilogue).

template <typename F, int TN>
kernel void gemm_t(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                 device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                 device const float *bias [[buffer(4)]], constant GemmArgs &a [[buffer(5)]],
                 device const float *G [[buffer(6)]],
                 uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[(PG_M + TN) * PG_LD > PG_M * TN ? (PG_M + TN) * PG_LD : PG_M * TN];
    threadgroup float *Xs = smem, *Ws = smem + PG_M * PG_LD;
    const bool glu = a.mode == 2;
    const uint z = tgp.z, m0 = tgp.y * PG_M, n0 = tgp.x * (glu ? TN / 2 : TN);
    const uint kb = a.klen ? z * a.kz : 0u, ke = a.klen ? min(a.K, kb + a.klen) : a.K;   // this threadgroup's K range
    X += ulong(z) * a.xz;
    Y += ulong(z) * a.yz;
    // loader: thread tid moves 8 consecutive k of row tid / 4 of both tiles
    const uint lr = tid / 4, lk = (tid % 4) * 8;
    constexpr int WR = TN / 64;                      // W rows per thread
    device const uchar *wr[WR], *sr[WR]; bool wok[WR];
    for (int q = 0; q < WR; q++) {
        uint l = lr + 64 * q, wrow;
        if (glu) { uint j = l % (TN / 2); wrow = (l < TN / 2 ? 0u : a.N) + n0 + j; wok[q] = n0 + j < a.N; }
        else { wrow = n0 + l; wok[q] = wrow < a.N; }
        const ulong wr_ = ulong(z) * a.wz + (wok[q] ? wrow : 0u);
        wr[q] = F::wrow(W, wr_, a.K); sr[q] = F::srow(S, wr_, a.K);
    }
    const bool xok = m0 + lr < a.M;
    device const float *xr = X + ulong(xok ? m0 + lr : 0u) * a.ldx;
    constexpr int NJ = TN / 32;                      // 8-wide column blocks per simdgroup
    const uint sm = (sg / 4) * 32, sn = (sg % 4) * (TN / 4);
    simdgroup_float8x8 acc[4][NJ];
    for (int i = 0; i < 4; i++) for (int j = 0; j < NJ; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    float4 xa = 0.0f, xb = 0.0f, wa[WR], wb[WR];
    for (int q = 0; q < WR; q++) { wa[q] = 0.0f; wb[q] = 0.0f; }
    if (xok && kb + lk < ke) { xa = *(device const float4 *)(xr + kb + lk); xb = *(device const float4 *)(xr + kb + lk + 4); }
    for (int q = 0; q < WR; q++) if (wok[q] && kb + lk < ke) F::load8(wr[q], sr[q], kb + lk, wa[q], wb[q]);
    for (uint k0 = kb; k0 < ke; k0 += PG_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(Xs + lr * PG_LD + lk) = xa; *(threadgroup float4 *)(Xs + lr * PG_LD + lk + 4) = xb;
        for (int q = 0; q < WR; q++) {
            *(threadgroup float4 *)(Ws + (lr + 64 * q) * PG_LD + lk) = wa[q];
            *(threadgroup float4 *)(Ws + (lr + 64 * q) * PG_LD + lk + 4) = wb[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k0 + PG_K + lk;                     // the next step's loads, in flight during the multiplies
        xa = 0.0f; xb = 0.0f;
        for (int q = 0; q < WR; q++) { wa[q] = 0.0f; wb[q] = 0.0f; }
        if (kn < ke) {
            if (xok) { xa = *(device const float4 *)(xr + kn); xb = *(device const float4 *)(xr + kn + 4); }
            for (int q = 0; q < WR; q++) if (wok[q]) F::load8(wr[q], sr[q], kn, wa[q], wb[q]);
        }
        for (uint kk = 0; kk < PG_K; kk += 8) {
            simdgroup_float8x8 A[4], B[NJ];
            for (int i = 0; i < 4; i++) simdgroup_load(A[i], Xs + (sm + 8 * i) * PG_LD + kk, PG_LD);
            for (int j = 0; j < NJ; j++) simdgroup_load(B[j], Ws + (sn + 8 * j) * PG_LD + kk, PG_LD, ulong2(0, 0), true);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < NJ; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], B[j], acc[i][j]);
        }
    }
    // epilogue through threadgroup memory (64 x 64 staged), guarded stores
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = smem;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < NJ; j++) simdgroup_store(acc[i][j], Cs + (sm + 8 * i) * TN + sn + 8 * j, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.klen) {                                     // split K: raw partial sums
        for (uint e = tid; e < PG_M * TN; e += 256) {
            uint r = e / TN, c = e % TN, m = m0 + r, n = n0 + c;
            if (m < a.M && n < a.N) Y[ulong(m) * a.ldy + n] = Cs[r * TN + c];
        }
        return;
    }
    if (glu) {
        for (uint e = tid; e < PG_M * (TN / 2); e += 256) {
            uint r = e / (TN / 2), c = e % (TN / 2), m = m0 + r, n = n0 + c;
            if (m < a.M && n < a.N) Y[ulong(m) * a.ldy + n] = silu(Cs[r * TN + c]) * Cs[r * TN + TN / 2 + c];
        }
        return;
    }
    for (uint e = tid; e < PG_M * TN; e += 256) {
        uint r = e / TN, c = e % TN, m = m0 + r, n = n0 + c;
        if (m >= a.M || n >= a.N) continue;
        float v = Cs[r * TN + c];
        if (a.flags & 1u) v += bias[z * a.bz + n];
        if (a.mode == 1) v = gelu_tanh(v);
        else if (a.mode == 3) v *= sigm(G[ulong(m) * a.ldg + z * a.bz + n]);
        Y[ulong(m) * a.ldy + n] = v;
    }
}
#define GEMMT_INST(F, TN, NAME) template [[host_name(NAME)]] kernel void gemm_t<F, TN>(device const uchar*, \
    device const uchar*, device const float*, device float*, device const float*, constant GemmArgs&, device const float*, \
    uint3, uint, uint);
GEMMT_INST(FmtF32, 64, "gemm_f32") GEMMT_INST(FmtF16, 64, "gemm_f16") GEMMT_INST(FmtQ8, 64, "gemm_q8")
GEMMT_INST(FmtQ4, 64, "gemm_q4")
// (TN = 128, 32 x 32 per simdgroup, measured 3x slower on the M4: register spills / one threadgroup per core)

// ------------------------------------------------------------------------------------------ prefill: per-token kernels
// A chunk of n prompt tokens at positions start .. start + n - 1, every layer at once (engine.mm encode_prefill). The
// per-token kernels below are the decode kernels' maths with a token index; doc[i] is token i's document start
// (computed by the host from the token ids: the prompt is known).
struct PArgs { uint start, n, ld, ld2; };

// x_res[i] = NS copies of emb[tok] (emb_norm: RMSNorm). One threadgroup of 256 per token.
kernel void p_embed(device const int *toks [[buffer(0)]], device const half *emb [[buffer(1)]],
                    device float *xres [[buffer(2)]], device const float *enw [[buffer(3)]],
                    constant PArgs &a [[buffer(4)]],
                    uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]]) {
    int tok = toks[a.start + i];
    constexpr int PT = (D + 255) / 256;
    float v[PT];
    for (int j = 0; j < PT; j++) {
        uint d = tid + 256 * j;
        v[j] = (d < D) ? float(emb[ulong(tok) * D + d]) : 0.0f;
    }
#if EMB_NORM
    threadgroup float red[8], tot[1];
    float p[1] = {0.0f};
    for (int j = 0; j < PT; j++) p[0] += v[j] * v[j];
    tg_sum<1>(p, red, tot, lane, sg, nsg);
    float rn = rsqrt(tot[0] / D + 1e-5f);
    for (int j = 0; j < PT; j++) { uint d = tid + 256 * j; if (d < D) v[j] = v[j] * rn * enw[d]; }
#endif
    device float *x = xres + ulong(i) * NSD;
    for (int j = 0; j < PT; j++) {
        uint d = tid + 256 * j;
        if (d < D) for (int s = 0; s < NS; s++) x[s * D + d] = v[j];
    }
}

// Engram hashing + gather for token i (engram_gather with a token index). e: [n, DMEM].
kernel void p_engram_gather(device const int *toks [[buffer(0)]], device const int *lookup [[buffer(1)]],
                            device const long *mult [[buffer(2)]], device const long *mods [[buffer(3)]],
                            device const long *offs [[buffer(4)]], device const half *table [[buffer(5)]],
                            device float *e [[buffer(6)]], constant EngArgs &ea [[buffer(7)]],
                            device const int *doc [[buffer(8)]], constant PArgs &a [[buffer(9)]],
                            uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup long rowidx[ENG_NO * ENG_K];
    int pos = int(a.start + i), d0 = doc[i];
    if (tid < ENG_NO * ENG_K) {
        int order = ea.orders[tid / ENG_K];
        long mix = 0;
        for (int k = 0; k < order; k++) {
            long c = (pos - k >= d0) ? long(lookup[toks[pos - k]]) : long(ea.pad_id);
            long m = c * mult[k];
            mix = (k == 0) ? m : (mix ^ m);
        }
        long md = mods[tid];
        long r = mix % md;
        if (r < 0) r += md;
        rowidx[tid] = r + offs[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < DMEM; j += 256) e[ulong(i) * DMEM + j] = float(table[ulong(rowidx[j / DHE]) * DHE + j % DHE]);
}

// Engram gating for token i (one threadgroup of D threads): from vk = [v | k_0 .. k_NS-1] (bias included) and the
// stream, vg = sigmoid(signed sqrt(norm_h(x) . norm_k(k) / sqrt(D))) v and c = norm_v(vg), per stream.
kernel void p_engram_gate(device const float *vk [[buffer(0)]], device const float *xres [[buffer(1)]],
                          device const float *enh [[buffer(2)]], device const float *enk [[buffer(3)]],
                          device const float *env [[buffer(4)]], device float *cbuf [[buffer(5)]],
                          device float *vgbuf [[buffer(6)]], constant float &eps [[buffer(7)]],
                          uint i [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32 * 2 * NS];
    threadgroup float tot[2 * NS];
    device const float *vki = vk + ulong(i) * (1 + NS) * D;
    device const float *x_ = xres + ulong(i) * NSD;
    float x[NS], kk[NS];
    float v = vki[d];
    for (int s = 0; s < NS; s++) { x[s] = x_[s * D + d]; kk[s] = vki[D + s * D + d]; }
    float p[2 * NS];
    for (int s = 0; s < NS; s++) { p[s] = x[s] * x[s]; p[NS + s] = kk[s] * kk[s]; }
    tg_sum<2 * NS>(p, red, tot, lane, sg, nsg);
    float rx[NS], rk[NS];
    for (int s = 0; s < NS; s++) { rx[s] = rsqrt(tot[s] / D + eps); rk[s] = rsqrt(tot[NS + s] / D + eps); }
    float hn = enh[d], kn = enk[d];
    for (int s = 0; s < NS; s++) p[s] = (x[s] * rx[s] * hn) * (kk[s] * rk[s] * kn);
    tg_sum<NS>(p, red, tot, lane, sg, nsg);
    float vg[NS];
    for (int s = 0; s < NS; s++) {
        float z = tot[s] / sqrt(float(D));
        float zz = sqrt(max(fabs(z), 1e-6f)) * sign(z);
        vg[s] = sigm(zz) * v;
        p[s] = vg[s] * vg[s];
    }
    tg_sum<NS>(p, red, tot, lane, sg, nsg);
    float vn = env[d];
    for (int s = 0; s < NS; s++) {
        cbuf[ulong(i) * NSD + s * D + d] = vg[s] * rsqrt(tot[s] / D + eps) * vn;
        vgbuf[ulong(i) * NSD + s * D + d] = vg[s];
    }
}

// Engram's dilated causal conv and the residual add, element (i, d) for all streams: taps at pos - k*ENG_MAXO from
// this chunk's c or, before the chunk, the ring (positions before the document start read zero).
kernel void p_engram_conv(device float *xres [[buffer(0)]], device const float *cbuf [[buffer(1)]],
                          device const float *vgbuf [[buffer(2)]], device const float *ecw [[buffer(3)]],
                          device const float *ering [[buffer(4)]], device const int *doc [[buffer(5)]],
                          constant PArgs &a [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    uint i = gid / D, d = gid % D;
    if (i >= a.n) return;
    int pos = int(a.start + i), d0 = doc[i];
    for (int s = 0; s < NS; s++) {
        float y = ecw[(3 * NS + s) * D + d] * cbuf[ulong(i) * NSD + s * D + d];
        for (int tap = 0; tap < 3; tap++) {
            int p = pos - (3 - tap) * ENG_MAXO;
            if (p < d0) continue;
            float c = (p >= int(a.start)) ? cbuf[ulong(p - int(a.start)) * NSD + s * D + d]
                                          : ering[((p % (3 * ENG_MAXO)) * NS + s) * D + d];
            y += ecw[(tap * NS + s) * D + d] * c;
        }
        xres[ulong(i) * NSD + s * D + d] += silu(y) + vgbuf[ulong(i) * NSD + s * D + d];
    }
}

// The ring the decode path reads: c of the chunk's last 3 * ENG_MAXO positions (after p_engram_conv read the old ring).
kernel void p_engram_ring(device float *ering [[buffer(0)]], device const float *cbuf [[buffer(1)]],
                          constant PArgs &a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    uint R = 3 * ENG_MAXO, j = gid / NSD, sd = gid % NSD;
    uint n0 = a.n > R ? a.n - R : 0u;
    uint i = n0 + j;
    if (i >= a.n) return;
    ering[((a.start + i) % R) * NSD + sd] = cbuf[ulong(i) * NSD + sd];
}

// mHC post (mix + write) of the sublayer just run, element (i, d): x_res = H_res x_res + h_post (x) y.
// gates: [n, PGATES] = h_post (NS) | H_res (NS * NS), written by p_gates_read before the sublayer.
#define PGATES (NS + NS * NS)
kernel void p_post(device float *xres [[buffer(0)]], device const float *y [[buffer(1)]],
                   device const float *gates [[buffer(2)]], constant PArgs &a [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
    uint i = gid / D, d = gid % D;
    if (i >= a.n) return;
    device const float *g = gates + ulong(i) * PGATES;
    device float *x_ = xres + ulong(i) * NSD;
    float x[NS], nx[NS];
    for (int s = 0; s < NS; s++) x[s] = x_[s * D + d];
    float yl = y[ulong(i) * a.ld + d];
    for (int s = 0; s < NS; s++) {
        float acc = 0.0f;
        for (int q = 0; q < NS; q++) acc += g[NS + s * NS + q] * x[q];
        nx[s] = acc + g[s] * yl;
    }
    for (int s = 0; s < NS; s++) x_[s * D + d] = nx[s];
}

// mHC pre for token i (one threadgroup of D threads): theta(x) from the split-K GEMM partials (a.ld2 slices of
// [n, NTH], slice stride a.ld), ||x||^2, the gates and Sinkhorn (mhc_gates), then the read and RMSNorm:
// xin[i] = rmsnorm(sum_s h_pre[s] x_s) * nw; the post gates go to gates[i]. final (a.ld == 0): the final norm of the
// stream sum instead (no gates).
kernel void p_gates_read(device const float *xres [[buffer(0)]], device const float *thp [[buffer(1)]],
                         device const float *prm [[buffer(2)]], device const float *nw [[buffer(3)]],
                         device float *gates [[buffer(4)]], device float *xin [[buffer(5)]],
                         constant PArgs &a [[buffer(6)]], constant uint &i0 [[buffer(7)]],
                         uint ig [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32], tot[1];
    threadgroup float gpre[NS], gpost[NS], gres[NS * NS];
    uint i = i0 + ig;
    device const float *x_ = xres + ulong(i) * NSD;
    float x[NS];
    for (int s = 0; s < NS; s++) x[s] = x_[s * D + d];
    if (a.ld == 0) {                                            // final norm (no mHC gates)
        float xs = 0.0f;
        for (int s = 0; s < NS; s++) xs += x[s];
        float q2[1] = {xs * xs};
        tg_sum<1>(q2, red, tot, lane, sg, nsg);
        xin[ulong(ig) * D + d] = xs * rsqrt(tot[0] / D + 1e-5f) * nw[d];
        return;
    }
    float q1[1] = {0.0f};
    for (int s = 0; s < NS; s++) q1[0] += x[s] * x[s];
    tg_sum<1>(q1, red, tot, lane, sg, nsg);
    float ss = tot[0];
    if (sg == 0) {
        float th = 0.0f;
        if (lane < NTH)
            for (uint k = 0; k < a.ld2; k++) th += thp[ulong(k) * a.ld + ulong(i) * NTH + lane];
        mhc_gates(th, ss, prm, lane, gpre, gpost, gres);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < NS) gates[ulong(i) * PGATES + d] = gpost[d];
    if (d < NS * NS) gates[ulong(i) * PGATES + NS + d] = gres[d];
    float xi = 0.0f;
    for (int s = 0; s < NS; s++) xi += gpre[s] * x[s];
    float q2[1] = {xi * xi};
    tg_sum<1>(q2, red, tot, lane, sg, nsg);
    xin[ulong(i) * D + d] = xi * rsqrt(tot[0] / D + 1e-5f) * nw[d];
}

// ---- GDN-2, prefill. The in-projection P = [q | k | v | b | w | f0 | g0] per token (row stride a.ld) and the two
// low-rank GEMMs (decay pre-activation Dc = f0 . f1^T, output-gate pre-activation OG = g0 . g1^T + g1b) come first.
// p_gdn_prep, token i x head h (threadgroup of 128): short conv (+ the carried conv state, document masking) + SiLU on
// q/k/v, L2 norms (q with the Dk^-0.5 scale), b and w sigmoids, the decay exp(-exp(A) softplus(. + dt_bias)) and the
// output gate, all into [n, NH * G] buffers.
kernel void p_gdn_prep(device const float *P [[buffer(0)]], device const float *conv [[buffer(1)]],
                       device const float *cw [[buffer(2)]], device const float *A_log [[buffer(3)]],
                       device const float *dt_bias [[buffer(4)]], device float *Dc [[buffer(5)]],
                       device float *OG [[buffer(6)]], device float *Qo [[buffer(7)]], device float *Ko [[buffer(8)]],
                       device float *Vo [[buffer(9)]], device float *Bo [[buffer(10)]], device float *Wo [[buffer(11)]],
                       device const int *doc [[buffer(12)]], constant PArgs &a [[buffer(13)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[2][4];
    const uint i = tg.x, h = tg.y;
    const int age = int(a.start + i) - doc[i];
    float qk2[2] = {0.0f, 0.0f};
    float qv[GK / 128 + 1], kv_[GK / 128 + 1];
    for (uint w = tid, c = 0; w < GK; w += 128, c++) {
        for (int which = 0; which < 2; which++) {               // q, k
            uint ch = which * KD + h * GK + w;
            float acc = cw[3 * C3 + ch] * P[ulong(i) * a.ld + ch];
            for (int tap = 1; tap <= 3; tap++) {                // x(t - tap): in the chunk, or the carried state
                if (age < tap) break;
                int j = int(i) - tap;
                float xv = (j >= 0) ? P[ulong(j) * a.ld + ch] : conv[(3 + j) * C3 + ch];
                acc += cw[(3 - tap) * C3 + ch] * xv;
            }
            float act = silu(acc);
            if (which == 0) { qv[c] = act; qk2[0] += act * act; } else { kv_[c] = act; qk2[1] += act * act; }
        }
    }
    for (int q = 0; q < 2; q++) {
        float r = simd_sum(qk2[q]);
        if (lane == 0) red[q][sg] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq = red[0][0] + red[0][1] + red[0][2] + red[0][3], sk = red[1][0] + red[1][1] + red[1][2] + red[1][3];
    float rq = rsqrt(sq + 1e-6f) * rsqrt(float(GK)), rk = rsqrt(sk + 1e-6f);
    for (uint w = tid, c = 0; w < GK; w += 128, c++) {
        ulong o = ulong(i) * KD + h * GK + w;
        Qo[o] = qv[c] * rq;
        Ko[o] = kv_[c] * rk;
        Bo[o] = sigm(P[ulong(i) * a.ld + 2 * KD + VD + h * GK + w]);
        float g = -DEXP(A_log[h]) * softplus_d(Dc[o] + dt_bias[h * GK + w]);
        Dc[o] = DEXP(g);
    }
    for (uint w = tid; w < GV; w += 128) {
        ulong o = ulong(i) * VD + h * GV + w;
        uint ch = 2 * KD + h * GV + w;                          // v: conv + SiLU
        float acc = cw[3 * C3 + ch] * P[ulong(i) * a.ld + ch];
        for (int tap = 1; tap <= 3; tap++) {
            if (age < tap) break;
            int j = int(i) - tap;
            float xv = (j >= 0) ? P[ulong(j) * a.ld + ch] : conv[(3 + j) * C3 + ch];
            acc += cw[(3 - tap) * C3 + ch] * xv;
        }
        Vo[o] = silu(acc);
        Wo[o] = sigm(P[ulong(i) * a.ld + 3 * KD + VD + h * GV + w]);
        float gg = OG[o];
#if GDN_GATE_SIGMOID
        OG[o] = sigm(gg);
#else
        OG[o] = silu(gg);
#endif
    }
}

// The carried short-conv state after the chunk: the raw inputs of its last 3 positions (older ones from the old
// state when the chunk is shorter than 3). One thread per channel; runs after p_gdn_prep read the old state.
kernel void p_gdn_conv_state(device float *conv [[buffer(0)]], device const float *P [[buffer(1)]],
                             constant PArgs &a [[buffer(2)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= C3) return;
    float old[3] = {conv[ch], conv[C3 + ch], conv[2 * C3 + ch]};
    for (int s = 0; s < 3; s++) {
        int j = int(a.n) - 3 + s;                               // chunk index of the position this slot holds
        conv[s * C3 + ch] = (j >= 0) ? P[ulong(j) * a.ld + ch] : old[3 + j];
    }
}

// The recurrence over the chunk's tokens, head tg.x, value rows tg.y * 32 .. + 32 (8 simdgroups x 4 rows; lane owns
// key channels lane + 32 c). The state stays in registers for the whole chunk; a document start zeroes it.
#define PSR 4                                                   // value rows per simdgroup
kernel void p_gdn_scan(device float *S [[buffer(0)]], device const float *Q [[buffer(1)]],
                       device const float *Kk [[buffer(2)]], device const float *V [[buffer(3)]],
                       device const float *Bg [[buffer(4)]], device const float *Wg [[buffer(5)]],
                       device const float *Dc [[buffer(6)]], device float *O [[buffer(7)]],
                       device const int *doc [[buffer(8)]], constant PArgs &a [[buffer(9)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int CPL_ = GK / 32;
    const uint h = tg.x, r0 = tg.y * (8 * PSR) + sg * PSR;
    float st[PSR][CPL_];
    for (int r = 0; r < PSR; r++)
        for (int c = 0; c < CPL_; c++) st[r][c] = S[(ulong(h) * GV + r0 + r) * GK + lane + 32 * c];
    for (uint i = 0; i < a.n; i++) {
        if (int(a.start + i) == doc[i])
            for (int r = 0; r < PSR; r++) for (int c = 0; c < CPL_; c++) st[r][c] = 0.0f;
        float q[CPL_], k[CPL_], bk[CPL_], dd[CPL_];
        ulong ko = ulong(i) * KD + h * GK + lane;
        for (int c = 0; c < CPL_; c++) {
            q[c] = Q[ko + 32 * c]; k[c] = Kk[ko + 32 * c]; bk[c] = Bg[ko + 32 * c] * k[c]; dd[c] = Dc[ko + 32 * c];
        }
        ulong vo = ulong(i) * VD + h * GV + r0;
        for (int r = 0; r < PSR; r++) {
            float s = 0.0f;
            for (int c = 0; c < CPL_; c++) { st[r][c] *= dd[c]; s += st[r][c] * bk[c]; }
            float vn = Wg[vo + r] * V[vo + r] - simd_sum(s);
            float o = 0.0f;
            for (int c = 0; c < CPL_; c++) { st[r][c] += k[c] * vn; o += st[r][c] * q[c]; }
            o = simd_sum(o);
            if (lane == 0) O[vo + r] = o;
        }
    }
    for (int r = 0; r < PSR; r++)
        for (int c = 0; c < CPL_; c++) S[(ulong(h) * GV + r0 + r) * GK + lane + 32 * c] = st[r][c];
}

// Gated RMSNorm (o_norm, eps 1e-5) for token i x head h (threadgroup of GV threads): out = rmsnorm(o) * w * gate.
kernel void p_gdn_out(device const float *O [[buffer(0)]], device const float *OG [[buffer(1)]],
                      device const float *onw [[buffer(2)]], device float *out [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32], tot[1];
    ulong o = ulong(tg.x) * VD + tg.y * GV + j;
    float v = O[o];
    float p[1] = {v * v};
    tg_sum<1>(p, red, tot, lane, sg, nsg);
    out[o] = v * rsqrt(tot[0] / GV + 1e-5f) * onw[j] * OG[o];
}

// ---- MLA, prefill. p_mla_prep, token i (threadgroup of 256): kv_norm and the cache rows of position start + i, and
// the shared-key query parts q_rope[i, h] into Qb[(i NH + h), LAT ..] (row stride QLD; q_lat comes from the absorb GEMM).
#define QLD (LAT + KR)
kernel void p_mla_prep(device const float *P [[buffer(0)]], device const float *kvw [[buffer(1)]],
                       device float *C [[buffer(2)]], device float *R [[buffer(3)]], device float *Qb [[buffer(4)]],
                       constant PArgs &a [[buffer(5)]],
                       uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32], tot[1];
    device const float *in = P + ulong(i) * a.ld;
    ulong pos = a.start + i;
    float p[1] = {0.0f};
    for (uint j = tid; j < LAT; j += 256) p[0] += in[j] * in[j];
    tg_sum<1>(p, red, tot, lane, sg, nsg);
    float rn = rsqrt(tot[0] / LAT + 1e-6f);
    for (uint j = tid; j < LAT; j += 256) C[pos * LAT + j] = in[j] * rn * kvw[j];
    if (tid < KR) R[pos * KR + tid] = in[LAT + tid];
    for (uint e = tid; e < NH * KR; e += 256) {
        uint h = e / KR, c = e % KR;
        Qb[(ulong(i) * NH + h) * QLD + LAT + c] = in[LAT + KR + h * QW + MHD + c];
    }
}

// Causal attention of the chunk's queries over the cache, absorbed form, on the 8x8 matrix units (FlashAttention
// style). Query rows are (token, head) pairs r = i NH + h, 16 per threadgroup (Qb [n NH, QLD], unscaled); row r
// attends cache rows [doc[i], start + i]. Per 64-row cache tile: S^T = [C | R] . Qb^T (simdgroup sg: tile rows
// sg*8 .. +8), online softmax per query row, O = diag(corr) O + P C. Writes the normalised O [n NH, LAT].
#if (LAT % 64) == 0 && (KR % 8) == 0
kernel void p_mla_attn(device const float *C [[buffer(0)]], device const float *R [[buffer(1)]],
                       device const float *Qb [[buffer(2)]], device float *Out [[buffer(3)]],
                       device const int *doc [[buffer(4)]], constant PArgs &a [[buffer(5)]],
                       uint tgi [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sS[AT * 16];               // S^T, then P^T: [tile row][query row]
    threadgroup float sD[16 * 8];                // the 8x8 diagonals of the rescale factors (2 row blocks)
    threadgroup float sM[16], sL[16];
    threadgroup int sLo[16], sHi[16];
    constexpr int OPB = LAT / 64;
    const float scale = rsqrt(float(QW));           // 1/sqrt(q/k head dim), as mla_prep's pre-scale
    const uint nrows = a.n * NH, r0 = tgi * 16;
    if (tid < 16) {
        uint r = r0 + tid;
        if (r < nrows) { uint i = r / NH; sLo[tid] = doc[i]; sHi[tid] = int(a.start + i); }
        else { sLo[tid] = 1 << 30; sHi[tid] = -1; }     // padding row: nothing to attend
        sM[tid] = NEG_INF; sL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo = sLo[0], hi = sHi[0];
    for (int c = 1; c < 16; c++) { lo = min(lo, sLo[c]); hi = max(hi, sHi[c]); }
    simdgroup_float8x8 o0[OPB], o1[OPB];
    for (int k = 0; k < OPB; k++) { o0[k] = simdgroup_float8x8(0.0f); o1[k] = simdgroup_float8x8(0.0f); }
    device const float *qrow = Qb + ulong(r0) * QLD;
    for (int t0 = lo; t0 <= hi; t0 += AT) {
        {   // 1. S^T rows sg*8 .. +8 for the 16 query rows
            simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f), s1 = simdgroup_float8x8(0.0f), A, B0, B1;
            device const float *crow = C + ulong(t0 + sg * 8) * LAT;
            for (int kb = 0; kb < LAT / 8; kb++) {
                simdgroup_load(A, crow + kb * 8, LAT);
                simdgroup_load(B0, qrow + kb * 8, QLD, ulong2(0, 0), true);
                simdgroup_load(B1, qrow + 8 * QLD + kb * 8, QLD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, A, B0, s0);
                simdgroup_multiply_accumulate(s1, A, B1, s1);
            }
            device const float *rrow = R + ulong(t0 + sg * 8) * KR;
            for (int kb = 0; kb < KR / 8; kb++) {
                simdgroup_load(A, rrow + kb * 8, KR);
                simdgroup_load(B0, qrow + LAT + kb * 8, QLD, ulong2(0, 0), true);
                simdgroup_load(B1, qrow + 8 * QLD + LAT + kb * 8, QLD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, A, B0, s0);
                simdgroup_multiply_accumulate(s1, A, B1, s1);
            }
            simdgroup_store(s0, sS + sg * 8 * 16, 16);
            simdgroup_store(s1, sS + sg * 8 * 16 + 8, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cc = 0; cc < 2; cc++) {        // 2. online softmax: simdgroup sg -> query rows 2 sg, 2 sg + 1
            uint c = sg * 2 + cc;
            int p0 = t0 + int(lane), p1 = p0 + 32;
            bool v0 = p0 >= sLo[c] && p0 <= sHi[c], v1 = p1 >= sLo[c] && p1 <= sHi[c];
            float x0 = v0 ? sS[lane * 16 + c] * scale : NEG_INF, x1 = v1 ? sS[(lane + 32) * 16 + c] * scale : NEG_INF;
            float mo = sM[c];
            float mn = max(mo, simd_max(max(x0, x1)));
            float e0 = v0 ? exp(x0 - mn) : 0.0f, e1 = v1 ? exp(x1 - mn) : 0.0f;
            sS[lane * 16 + c] = e0;
            sS[(lane + 32) * 16 + c] = e1;
            float corr = (mn > 0.5f * NEG_INF) ? exp(mo - mn) : 1.0f;
            float ps = simd_sum(e0 + e1);
            if (lane == 0) { sM[c] = mn; sL[c] = sL[c] * corr + ps; }
            if (lane < 8) sD[(c / 8) * 64 + (c % 8) * 8 + lane] = (lane == c % 8) ? corr : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // 3. O = diag(corr) O + P V, V = the latent rows of the tile
            simdgroup_float8x8 d0, d1, p0, p1, vb, tmp;
            simdgroup_load(d0, sD, 8);
            simdgroup_load(d1, sD + 64, 8);
            for (int k = 0; k < OPB; k++) {
                simdgroup_multiply(tmp, d0, o0[k]); o0[k] = tmp;
                simdgroup_multiply(tmp, d1, o1[k]); o1[k] = tmp;
            }
            for (int kk = 0; kk < AT / 8; kk++) {
                simdgroup_load(p0, sS + kk * 8 * 16, 16, ulong2(0, 0), true);
                simdgroup_load(p1, sS + kk * 8 * 16 + 8, 16, ulong2(0, 0), true);
                device const float *vrow = C + ulong(t0 + kk * 8) * LAT;
                for (int k = 0; k < OPB; k++) {
                    simdgroup_load(vb, vrow + (sg + 8 * k) * 8, LAT);
                    simdgroup_multiply_accumulate(o0[k], p0, vb, o0[k]);
                    simdgroup_multiply_accumulate(o1[k], p1, vb, o1[k]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // normalise and write the valid rows: stage each 8x8 block through threadgroup memory (sS is free now)
    for (int k = 0; k < OPB; k++) {
        simdgroup_store(o0[k], sS + sg * 128, 8);
        simdgroup_store(o1[k], sS + sg * 128 + 64, 8);
        for (uint e = lane; e < 128; e += 32) {
            uint rr = e / 8 % 8 + (e >= 64 ? 8 : 0), col = (sg + 8 * k) * 8 + e % 8;
            uint r = r0 + rr;
            if (r < nrows) Out[ulong(r) * LAT + col] = sS[sg * 128 + e] / sL[rr];
        }
    }
}
#endif

// ---- MoE, prefill. Router logits come from a split-K GEMM: a.ld2 slices of [n, E] at stride a.ld.
// p_moe_route: token i per simdgroup (8 per threadgroup): QB top-k (topk_select) and the softmax weights; counts per
// expert. p_moe_offsets then lays the (token, slot) pairs out by expert (p_moe_scatter) in tiles of 32 rows.
kernel void p_moe_route(device const float *rlp [[buffer(0)]], device float *rl [[buffer(1)]],
                        device const float *qb [[buffer(2)]], device int *sel [[buffer(3)]],
                        device float *selw [[buffer(4)]], device atomic_uint *cnt [[buffer(5)]],
                        constant PArgs &a [[buffer(6)]],
                        uint tgi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sidx[8][TOPK];
    threadgroup float swt[8][TOPK];
    uint i = tgi * 8 + sg;
    if (i >= a.n) return;
    device float *li = rl + ulong(i) * E;
    for (uint e = lane; e < E; e += 32) {
        float v = 0.0f;
        for (uint k = 0; k < a.ld2; k++) v += rlp[ulong(k) * a.ld + ulong(i) * E + e];
        li[e] = v;
    }
    simdgroup_barrier(mem_flags::mem_device);
    topk_select(li, qb, lane, sidx[sg], swt[sg]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < TOPK) {
        sel[ulong(i) * TOPK + lane] = int(sidx[sg][lane]);
        selw[ulong(i) * TOPK + lane] = swt[sg][lane];
        atomic_fetch_add_explicit(&cnt[sidx[sg][lane]], 1u, memory_order_relaxed);
    }
}

#define PMT 32                                                  // rows per grouped-GEMM tile
// One threadgroup of E rounded up to 32 threads (E <= 1024): exclusive prefix of the counts -> off[E + 1]; the tile
// list (expert, first row) tiles[2 k], tiles[2 k + 1]; the indirect dispatch sizes ind[0..2] (gate/up: tiles x
// col_gu) and ind[4..6] (down); counts and cursors reset for the next layer.
kernel void p_moe_offsets(device atomic_uint *cnt [[buffer(0)]], device uint *off [[buffer(1)]],
                          device uint *tiles [[buffer(2)]], device uint *ind [[buffer(3)]],
                          device atomic_uint *cur [[buffer(4)]], constant uint2 &cols [[buffer(5)]],
                          uint e [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint wsum[32], tsum[32];
    uint c = (e < E) ? atomic_load_explicit(&cnt[e], memory_order_relaxed) : 0u;
    uint nt = (c + PMT - 1) / PMT;
    uint ic = simd_prefix_exclusive_sum(c), it = simd_prefix_exclusive_sum(nt);
    if (lane == 31) { wsum[sg] = ic + c; tsum[sg] = it + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint oc = 0, ot = 0;
    for (uint g = 0; g < sg; g++) { oc += wsum[g]; ot += tsum[g]; }
    ic += oc; it += ot;
    if (e < E) {
        off[e] = ic;
        for (uint k = 0; k < nt; k++) { tiles[2 * (it + k)] = e; tiles[2 * (it + k) + 1] = ic + k * PMT; }
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&cur[e], 0u, memory_order_relaxed);
    }
    if (e == E - 1) {
        off[E] = ic + c;
        uint T = it + nt;
        ind[0] = T; ind[1] = cols.x; ind[2] = 1;
        ind[4] = T; ind[5] = cols.y; ind[6] = 1;
    }
}

kernel void p_moe_scatter(device const int *sel [[buffer(0)]], device const uint *off [[buffer(1)]],
                          device atomic_uint *cur [[buffer(2)]], device uint *perm [[buffer(3)]],
                          constant PArgs &a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n * TOPK) return;
    uint e = uint(sel[gid]);
    uint p = off[e] + atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
    perm[p] = gid;
}

// Grouped GEMM over the experts' tiles (indirect: grid x = tiles, y = column tiles). Tile k = rows [r0, min(r0 + 32,
// off[e + 1])) of expert e in the sorted order; sorted row p is pair perm[p] = token * TOPK + slot. 4 simdgroups,
// each 32 x 16 of a 32 x 64 output tile (GLU: 32 gate + 32 up columns -> 32 outputs).
//   GU (glu = 1): X row = Xd[token] (row stride ldx), W = expert e's [2 HID, DL] gate|up, Y[p, :] = silu(g) * u
//   DN (glu = 0): X row = Act[p] (HID), W = expert e's [DL, HID], Y[pair, :] = selw[pair] * acc (per-slot rows)
struct GGArgs { uint K, NW, ldx, ldy, glu, pad0, pad1, pad2; };   // NW: W rows per expert; N outputs = glu ? NW/2 : NW
template <typename F>
kernel void p_gemm_grouped(device const uchar *W [[buffer(0)]], device const uchar *S [[buffer(1)]],
                           device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                           device const uint *tiles [[buffer(4)]], device const uint *off [[buffer(5)]],
                           device const uint *perm [[buffer(6)]], device const float *selw [[buffer(7)]],
                           constant GGArgs &a [[buffer(8)]], device const State &st [[buffer(15)]],
                           uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[(PMT + PG_N) * PG_LD];
    threadgroup float *Xs = smem, *Ws = smem + PMT * PG_LD;
    const uint e = tiles[2 * tgp.x], p0 = tiles[2 * tgp.x + 1], pend = min(p0 + PMT, off[e + 1]);
    const bool glu = a.glu != 0;
    const uint nout = glu ? a.NW / 2 : a.NW, n0 = tgp.y * (glu ? PG_N / 2 : PG_N);
    // loader: X tile 32 x 32 (thread: row tid / 4, 8 k); W tile 64 x 32 (thread: rows tid / 4 and + 32, 8 k)
    const uint lr = tid / 4, lk = (tid % 4) * 8;
    const uint p = p0 + lr;
    const bool xok = p < pend;
    device const float *xr = X + (xok ? (glu ? ulong(perm[p] / TOPK) * a.ldx : ulong(p) * a.ldx) : 0ul);
    uint wr0, wr1; bool w0ok, w1ok;
    if (glu) { w0ok = w1ok = n0 + lr < nout; wr0 = n0 + lr; wr1 = nout + n0 + lr; }
    else { wr0 = n0 + lr; wr1 = n0 + lr + 32; w0ok = wr0 < nout; w1ok = wr1 < nout; }
    const ulong eb = ulong(e) * a.NW;
    device const uchar *wa_ = F::wrow(W, eb + (w0ok ? wr0 : 0u), a.K), *sa_ = F::srow(S, eb + (w0ok ? wr0 : 0u), a.K);
    device const uchar *wb_ = F::wrow(W, eb + (w1ok ? wr1 : 0u), a.K), *sb_ = F::srow(S, eb + (w1ok ? wr1 : 0u), a.K);
    const uint sn = sg * 16;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    float4 xa = 0.0f, xb = 0.0f, w00 = 0.0f, w01 = 0.0f, w10 = 0.0f, w11 = 0.0f;
    if (xok) { xa = *(device const float4 *)(xr + lk); xb = *(device const float4 *)(xr + lk + 4); }
    if (w0ok) F::load8(wa_, sa_, lk, w00, w01);
    if (w1ok) F::load8(wb_, sb_, lk, w10, w11);
    for (uint k0 = 0; k0 < a.K; k0 += PG_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(Xs + lr * PG_LD + lk) = xa; *(threadgroup float4 *)(Xs + lr * PG_LD + lk + 4) = xb;
        *(threadgroup float4 *)(Ws + lr * PG_LD + lk) = w00; *(threadgroup float4 *)(Ws + lr * PG_LD + lk + 4) = w01;
        *(threadgroup float4 *)(Ws + (lr + 32) * PG_LD + lk) = w10;
        *(threadgroup float4 *)(Ws + (lr + 32) * PG_LD + lk + 4) = w11;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kn = k0 + PG_K + lk;
        xa = 0.0f; xb = 0.0f; w00 = 0.0f; w01 = 0.0f; w10 = 0.0f; w11 = 0.0f;
        if (kn < a.K) {
            if (xok) { xa = *(device const float4 *)(xr + kn); xb = *(device const float4 *)(xr + kn + 4); }
            if (w0ok) F::load8(wa_, sa_, kn, w00, w01);
            if (w1ok) F::load8(wb_, sb_, kn, w10, w11);
        }
        for (uint kk = 0; kk < PG_K; kk += 8) {
            simdgroup_float8x8 A[4], B[2];
            for (int i = 0; i < 4; i++) simdgroup_load(A[i], Xs + (8 * i) * PG_LD + kk, PG_LD);
            for (int j = 0; j < 2; j++) simdgroup_load(B[j], Ws + (sn + 8 * j) * PG_LD + kk, PG_LD, ulong2(0, 0), true);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], B[j], acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = smem;                               // 32 x 64 staged
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], Cs + (8 * i) * PG_N + sn + 8 * j, PG_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (glu) {
        for (uint q = tid; q < PMT * 32; q += 128) {
            uint r = q / 32, c = q % 32, pp = p0 + r, n = n0 + c;
            if (pp < pend && n < nout) Y[ulong(pp) * a.ldy + n] = silu(Cs[r * PG_N + c]) * Cs[r * PG_N + 32 + c];
        }
    } else {
        for (uint q = tid; q < PMT * PG_N; q += 128) {
            uint r = q / PG_N, c = q % PG_N, pp = p0 + r, n = n0 + c;
            if (pp < pend && n < nout) { uint pr = perm[pp]; Y[ulong(pr) * a.ldy + n] = selw[pr] * Cs[r * PG_N + c]; }
        }
    }
}
#define PGG_INST(F, NAME) template [[host_name(NAME)]] kernel void p_gemm_grouped<F>(device const uchar*, \
    device const uchar*, device const float*, device float*, device const uint*, device const uint*, device const uint*, \
    device const float*, constant GGArgs&, device const State&, uint2, uint, uint);
PGG_INST(FmtF16, "p_gemm_grouped_f16") PGG_INST(FmtQ8, "p_gemm_grouped_q8") PGG_INST(FmtQ4, "p_gemm_grouped_q4")

// z[i] = [sum over slots of the experts' rows | silu(shared gate) * shared up] -> the [expert_up | fc3] GEMM input.
// P: the moe_in GEMM output [expert_down DL | fc1 SHH | fc2 SHH] (row stride a.ld); Dn: [n TOPK, DL].
kernel void p_moe_combine(device const float *P [[buffer(0)]], device const float *Dn [[buffer(1)]],
                          device float *Z [[buffer(2)]], constant PArgs &a [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    uint W_ = DL + SHH, i = gid / W_, d = gid % W_;
    if (i >= a.n) return;
    float v;
    if (d < DL) {
        v = 0.0f;
        for (int j = 0; j < TOPK; j++) v += Dn[(ulong(i) * TOPK + j) * DL + d];
    } else {
        uint c = d - DL;
        v = silu(P[ulong(i) * a.ld + DL + c]) * P[ulong(i) * a.ld + DL + SHH + c];
    }
    Z[ulong(i) * W_ + d] = v;
}

// ---- Teacher-forcing loss over the chunk (validation): logits come in vocabulary slices of a.ld columns
// ([n, a.ld] at L); running max / sum of exp per token, and the target's logit when it falls in this slice.
// a.ld2 = the slice's first row. Then p_nll_final writes nll[start + i + 1] = log sum exp - target.
kernel void p_nll_acc(device const float *L [[buffer(0)]], device float *mx [[buffer(1)]], device float *sm [[buffer(2)]],
                      device float *tg_ [[buffer(3)]], device const int *toks [[buffer(4)]],
                      constant PArgs &a [[buffer(5)]], constant uint &cols [[buffer(6)]],
                      uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float sh[32];
    device const float *l = L + ulong(i) * a.ld;
    float m = NEG_INF;
    FOR_UNIFORM(j, tid, cols, 256) m = max(m, l[j]);
    m = tg_allmax(m, sh, lane, sg, nsg);
    float s = 0.0f;
    FOR_UNIFORM(j, tid, cols, 256) s += exp(l[j] - m);
    s = tg_allsum(s, sh, lane, sg, nsg);
    if (tid == 0) {
        float m0 = (a.ld2 == 0) ? NEG_INF : mx[i], s0 = (a.ld2 == 0) ? 0.0f : sm[i];
        float mn = max(m0, m);
        sm[i] = s0 * exp(m0 - mn) + s * exp(m - mn);
        mx[i] = mn;
        int target = toks[a.start + i + 1];
        if (uint(target) >= a.ld2 && uint(target) < a.ld2 + cols) tg_[i] = l[uint(target) - a.ld2];
    }
}

kernel void p_nll_final(device const float *mx [[buffer(0)]], device const float *sm [[buffer(1)]],
                        device const float *tg_ [[buffer(2)]], device float *nll [[buffer(3)]],
                        constant PArgs &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    nll[a.start + i + 1] = mx[i] + log(sm[i]) - tg_[i];
}
