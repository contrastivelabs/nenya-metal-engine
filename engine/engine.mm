// Metal inference engine for the Nenya models (MoE, MLA, GDN-2, Engram, mHC, document masking) on Apple silicon.
// C API at the bottom; nenya_mac/engine.py drives it through ctypes.
//
// Build: ./build_wheel.sh (clang++ -O2 -std=c++17 -fobjc-arc -dynamiclib -framework Metal -framework Foundation)
//
// One decode step = one chain of dependent dispatches in a concurrent compute encoder, separated by
// buffer barriers (independent dispatches share a stage): the layers (encode_layers) read the token from
// toks[pos] on the GPU and advance pos; the head (encode_head) predicts toks[pos] and the sampler writes it.
// So oe_run() can queue any number of steps without returning to the CPU; prompt tokens run the layers only.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <chrono>
#include <stdexcept>
#include <deque>
#include <mach/mach_time.h>
#include <algorithm>

namespace {

enum Fmt { F32 = 0, F16 = 1, Q8 = 2, Q4 = 3 };

// Mirrors kernels.metal's State.
enum { MAX_STOP = 8 };
struct State {
    int pos, n_prompt, max_tok, doc_start;
    float temp; uint32_t seed; int top_k; float top_p, min_p; int mode, use_full, stopped, n_stop;
    int stop_ids[MAX_STOP];
    int last_tok, n_overflow, n_cand, n_kept;
};
enum HeadKind { HEAD_NONE = 0, HEAD_SAMPLE = 1, HEAD_LOGITS = 2, HEAD_NLL = 3 };
struct GemvArgs { uint32_t N, K, flags, pad; };
// prefill GEMM (kernels.metal gemm): Y[M, N] = X[M, K] . W[N, K]^T; modes 0 plain, 1 GELU, 2 GLU, 3 gated
struct GemmArgs { uint32_t M, N, K, ldx, ldy, mode, xz, wz, yz, bz, ldg, flags, kz, klen; };
struct PArgs { uint32_t start, n, ld, ld2; };
struct GGArgs { uint32_t K, NW, ldx, ldy, glu, pad0, pad1, pad2; };
enum GemmMode { GM_PLAIN = 0, GM_GELU = 1, GM_GLU = 2, GM_GATED = 3 };
struct BndArgs { uint32_t flags; float eng_eps; uint32_t pad0, pad1; };
struct EngArgs { int pad_id; int orders[4]; };

struct Mat { id<MTLBuffer> w = nil, s = nil; uint32_t N = 0, K = 0, E = 0; int fmt = 0; };

struct Block {
    bool mla = false, moe = false;
    // mHC
    id<MTLBuffer> theta_att, prm_att, theta_ffn, prm_ffn, n1, n2;
    Mat fold_att, fold_ffn;              // theta_next . W_out rows (folded boundary); w == nil if absent
    id<MTLBuffer> foldb_att, foldb_ffn;
    // GDN
    Mat gdn_in, gdn_out;
    id<MTLBuffer> cw, f1, g1, g1b, alog, dtb, onw, S, conv;
    // MLA
    Mat mla_in, mla_out;
    id<MTLBuffer> kvw, wku, wvu, outb, C, R;
    // FFN
    bool glu = false;                    // dense FFN is SwiGLU (ffd_gu = [fc1 | fc2], ffd_dn = fc3), else GELU fc1/fc2
    Mat router, moe_in, moe_out, gu, dn, fc1, fc2, ffd_gu, ffd_dn;
    id<MTLBuffer> qb, fc1b, fc2b;
};

struct Engram {
    int layer;
    id<MTLBuffer> tab, vkb, nh, nk, nv, cw, mult, mod, off, e, vk_out, ring;
    Mat vk;
};

std::string fmt_name(int f) { return f == F32 ? "f32" : f == F16 ? "f16" : f == Q8 ? "q8" : "q4"; }

struct Engine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    NSDictionary *cfg = nil;
    int D, NS, NH, GK, GV, MHD, LAT, KR, E, TOPK, DL, HID, SHH, DFF, V, VT, DMEM, DHE, ENG_K, NL;
    std::vector<int> eng_orders;
    int eng_pad = 0;
    int eng_maxo = 3;          // largest n-gram order = Engram conv dilation
    float eng_eps = 1e-7f;
    int nc_mla = 16;
    int max_ctx = 0, max_tok = 0;
    bool cache_half = false;
    bool emb_norm = false;          // RMSNorm on the looked-up embedding
    int doc_eot = -1;               // document masking: the token after this id starts a new document (-1: off)

    void *map = nullptr;
    size_t map_len = 0;
    size_t data_start = 0;
    NSDictionary *tensors = nil, *mats = nil;

    std::vector<Block> blocks;
    std::vector<Engram> engrams;
    std::map<int, int> eng_at;     // block index -> engrams[] index (memory fused in before that block)
    id<MTLBuffer> emb, final_norm, lookup, emb_norm_w;
    Mat head, head_f16;
    id<MTLBuffer> head16;
    bool head_rescore = false;
    uint32_t cap_tg = 2048;         // screened head: max candidate threadgroups re-scored per step (32k rows; more:
                                    // the exact full head instead)
    uint32_t scr_rows = 16;         // rows per screening threadgroup (8 simdgroups x SCR_NR)
    int n_scr = 0;
    id<MTLBuffer> cand, res, ind, nllb;

    std::map<std::string, id<MTLComputePipelineState>> pso;
    id<MTLBuffer> thA, thP;
    bool old_boundary = false;
    uint32_t fold_dbg = 0;
    bool use_fold_rows = true;
    int gdn_nt = 512;
    bool mla_mma = false;          // attention on the 8x8 matrix units (mla_attn_mma)
    int precise_fn = 3;            // see kernels.metal PRECISE_FN: precise exp/log in the GDN-2 decay only
    id<MTLBuffer> qT;
    // ---- batched prompt processing (prefill): every layer over a chunk of up to pchunk prompt tokens at once
    bool prefill_ok = false;              // the model's shapes fit the prefill kernels (else prompts run token by token)
    std::string prefill_why;              // why not
    int pchunk = 512;
    bool pbuf = false;                    // buffers allocated (on first use)
    uint32_t PW = 0;                      // widest projection output (row stride of pP)
    id<MTLBuffer> pX, pXin, pY, pP, pT, pG, pQ, pK, pV, pB, pW, pD, pOG, pO, pCtx, pQb, pOL, pRl, pSel, pSw,
        pCnt, pOff, pCur, pPerm, pTiles, pInd, pAct, pDn, pZ, pE, pC, pVG, pDocAll, pLog, pMx, pSm, pTg;
    std::vector<Mat> wkuT;                // per block (MLA): W_KU transposed per head, [NH * LAT, MHD] fp16
    std::vector<Mat> pf1, pg1, ptheta_att, ptheta_ffn;   // per block: GDN-2 low-rank f/g, mHC theta as matrices
    std::vector<id<MTLBuffer>> wkuT_keep;
    id<MTLBuffer> st, toks, xres, xin, xl, gates, ybuf, att_o, rlog, moein, sel, act, z, logits, part, Op, ML, qlat, qr, dummy;
    int n_part = 0;
    std::string err;
    id<MTLComputeCommandEncoder> enc = nil;
    // Orders consecutive command buffers: resources are hazard-untracked (cheaper), so without this the
    // next step's kernels could start before the previous command buffer's last kernels finish.
    id<MTLFence> fence = nil;
    void begin_enc(id<MTLComputeCommandEncoder> e) { enc = e; [enc waitForFence:fence]; }
    void end_enc() { [enc updateFence:fence]; [enc endEncoding]; }
    id<MTLCommandBuffer> prof_cb = nil;
    id<MTLCounterSampleBuffer> prof_sb = nil;
    std::vector<std::string> prof_labels;

    double last_gpu_busy = 0.0, last_gpu_span = 0.0;
    std::set<std::string> skips;     // OE_SKIP=cat1,cat2: drop these dispatch categories (timing ablation only)
    std::string cur_cat;
    void cat(const char *c) { cur_cat = c; }
    void dispatch(MTLSize grid, MTLSize tg) {
        if (!skips.empty() && skips.count(cur_cat)) return;
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

    ~Engine() {
        if (map) munmap(map, map_len);
    }

    id<MTLBuffer> buf(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:opt];
        memset(b.contents, 0, b.length);
        return b;
    }

    int ci(NSString *k) { return [cfg[k] intValue]; }

    id<MTLBuffer> T(const std::string &name) {
        NSDictionary *t = tensors[[NSString stringWithUTF8String:name.c_str()]];
        if (!t) throw std::runtime_error("missing tensor " + name);
        size_t off = data_start + [t[@"offset"] unsignedLongLongValue];
        size_t nb = [t[@"nbytes"] unsignedLongLongValue];
        size_t len = (nb + 16383) / 16384 * 16384;
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(char *)map + off length:len options:opt deallocator:nil];
        if (!b) {   // fall back to a copy
            b = [dev newBufferWithBytes:(char *)map + off length:len options:opt];
        }
        return b;
    }

    Mat M(const std::string &name) {
        NSDictionary *m = mats[[NSString stringWithUTF8String:name.c_str()]];
        if (!m) throw std::runtime_error("missing matrix " + name);
        Mat r;
        NSString *f = m[@"fmt"];
        r.fmt = [f isEqualToString:@"f32"] ? F32 : [f isEqualToString:@"f16"] ? F16 : [f isEqualToString:@"q8"] ? Q8 : Q4;
        r.N = [m[@"N"] unsignedIntValue];
        r.K = [m[@"K"] unsignedIntValue];
        r.E = [m[@"E"] unsignedIntValue];
        r.w = T(name + ".w");
        r.s = (r.fmt >= Q8) ? T(name + ".s") : r.w;
        return r;
    }

    bool load(const char *path, const char *kernel_path, int max_ctx_) {
        @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) dev = MTLCopyAllDevices().firstObject;     // e.g. over ssh
        if (!dev) { err = "no Metal device"; return false; }
        queue = [dev newCommandQueue];
        fence = [dev newFence];

        int fd = open(path, O_RDONLY);
        if (fd < 0) { err = std::string("cannot open ") + path; return false; }
        struct stat sb; fstat(fd, &sb);
        map_len = sb.st_size;
        map = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (map == MAP_FAILED) { map = nullptr; err = "mmap failed"; return false; }
        if (!getenv("OE_NO_PREFAULT")) {      // page the whole file in now, not during the first tokens
            madvise(map, map_len, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t o = 0; o < map_len; o += 16384) sink ^= ((volatile uint8_t *)map)[o];
            (void)sink;
        }
        if (memcmp(map, "OLMOEDGE", 8) != 0) { err = "bad magic"; return false; }
        uint64_t hlen; memcpy(&hlen, (char *)map + 8, 8);
        NSData *hd = [NSData dataWithBytesNoCopy:(char *)map + 16 length:hlen freeWhenDone:NO];
        NSError *e = nil;
        NSDictionary *hdr = [NSJSONSerialization JSONObjectWithData:hd options:0 error:&e];
        if (!hdr) { err = "bad header json"; return false; }
        cfg = hdr[@"config"]; tensors = hdr[@"tensors"]; mats = hdr[@"mats"];
        data_start = [hdr[@"data_start"] unsignedLongLongValue];

        D = ci(@"D"); NS = ci(@"NS"); NH = ci(@"NH"); GK = ci(@"GK"); GV = ci(@"GV"); MHD = ci(@"MHD");
        LAT = ci(@"LAT"); KR = ci(@"KR"); E = ci(@"E"); TOPK = ci(@"TOPK"); DL = ci(@"DL"); HID = ci(@"HID");
        SHH = ci(@"SHH"); DFF = ci(@"DFF"); V = ci(@"V"); VT = ci(@"VT"); DMEM = ci(@"DMEM"); DHE = ci(@"DHE");
        ENG_K = ci(@"ENG_K"); eng_pad = ci(@"eng_pad_id"); eng_eps = [cfg[@"eng_eps"] floatValue];
        emb_norm = [cfg[@"emb_norm"] boolValue];
        doc_eot = [cfg[@"doc_masking"] boolValue] ? [cfg[@"eos_id"] intValue] : -1;
        for (NSNumber *o in cfg[@"ENG_ORDERS"]) eng_orders.push_back(o.intValue);
        NSArray *bl = cfg[@"blocks"];
        NL = (int)bl.count;
        if (NS != 4) { err = "only n=4 mHC streams are supported"; return false; }
        if (D % 32 || D > 1024) { err = "emb_dim must be a multiple of 32 and <= 1024"; return false; }
        if (KR > 32 || LAT % 32) { err = "MLA: need kr_dim <= 32 and latent % 32 == 0"; return false; }
        if (GK % 32 || GV % 32 || GK > 128 || GV > 128) { err = "GDN head dims must be 32..128, multiples of 32"; return false; }
        if (eng_orders.size() > 4) { err = "at most 4 n-gram orders"; return false; }
        if (eng_orders.size() * ENG_K > 256) { err = "Engram: n-gram orders x heads must be <= 256"; return false; }
        if (NH * 32 > 1024) { err = "at most 32 attention heads"; return false; }
        if ([cfg[@"head_rescore"] boolValue] && cfg[@"head_group"] && D % [cfg[@"head_group"] intValue]) {
            err = "emb_dim must be a multiple of the screening head's quantisation group"; return false;
        }

        max_ctx = max_ctx_;
        nc_mla = std::min(128, std::max(16, max_ctx / 256));     // split-K chunks for MLA attention
        if (const char *n = getenv("OE_MLA_CHUNKS")) nc_mla = atoi(n);
        if (const char *g = getenv("OE_GDN_NT")) gdn_nt = atoi(g);
        max_tok = max_ctx + 1;

        // ---- kernels
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:kernel_path]
                                                  encoding:NSUTF8StringEncoding error:&e];
        if (!src) { err = std::string("cannot read ") + kernel_path; return false; }
        MTLCompileOptions *co = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        co.fastMathEnabled = getenv("OE_PRECISE_MATH") == nullptr;
#pragma clang diagnostic pop
        int maxo = 0; for (int o : eng_orders) maxo = std::max(maxo, o);
        eng_maxo = std::max(maxo, 1);
        co.preprocessorMacros = @{
            @"D": @(D), @"NS": @(NS), @"NH": @(NH), @"GK": @(GK), @"GV": @(GV), @"MHD": @(MHD), @"LAT": @(LAT),
            @"KR": @(KR), @"E": @(std::max(E, 1)), @"TOPK": @(std::max(TOPK, 1)), @"DL": @(std::max(DL, 32)),
            @"HID": @(std::max(HID, 32)), @"SHH": @(SHH), @"DFF": @(DFF), @"VOCAB": @(V), @"VT": @(VT),
            @"DMEM": @(std::max(DMEM, 1)), @"DHE": @(std::max(DHE, 1)), @"ENG_K": @(ENG_K),
            @"ENG_NO": @((int)std::max<size_t>(eng_orders.size(), 1)), @"ENG_MAXO": @(maxo),
            @"SINK_IT": @([cfg[@"sinkhorn_iters"] intValue]), @"NC_MLA": @(nc_mla),
            @"CACHE_T": cache_half ? @"half" : @"float", @"GDN_NT": @(gdn_nt),
            @"HEAD_G": @(cfg[@"head_group"] ? [cfg[@"head_group"] intValue] : 32),
            @"PRECISE_FN": @(getenv("OE_PRECISE_FN") ? atoi(getenv("OE_PRECISE_FN")) : precise_fn),
            @"EMB_NORM": @(emb_norm ? 1 : 0), @"DOC_EOT": @(doc_eot),
            @"SINK_MUL": @(getenv("OE_SINK_MUL") ? atof(getenv("OE_SINK_MUL")) : 60.0),
            // GDN-2 output gate: sigmoid (fla FusedRMSNormGated as trained) or silu (files from before the flag)
            @"GDN_GATE_SIGMOID": @([cfg[@"gdn_gate"] isEqualToString:@"sigmoid"] ? 1 : 0)};
        lib = [dev newLibraryWithSource:src options:co error:&e];
        if (!lib) { err = std::string("kernel compile failed: ") + e.description.UTF8String; return false; }
        for (NSString *n in lib.functionNames) {
            id<MTLFunction> f = [lib newFunctionWithName:n];
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
            if (!p) { err = std::string("pipeline ") + n.UTF8String + ": " + e.description.UTF8String; return false; }
            pso[n.UTF8String] = p;
        }
        // Threadgroup sizes this engine dispatches: a pipeline that cannot run them would silently do nothing.
        std::map<std::string, NSUInteger> need = {{"gdn_step", (NSUInteger)gdn_nt}, {"sample_final", 1024}, {"head_select", 1024},
                                                  {"p_mla_attn", 256}, {"gemm_q8", 256}, {"p_gemm_grouped_q8", 128},
                                                  {"nll_final", 1024},
                                                  {"boundary", (NSUInteger)D}, {"bnd_fold", (NSUInteger)D},
                                                  {"mla_attn", (NSUInteger)NH * 32}};
        for (auto &kv : pso) {
            NSUInteger want = need.count(kv.first) ? need[kv.first] : 256;
            if (kv.second.maxTotalThreadsPerThreadgroup < want) {
                err = "pipeline " + kv.first + " supports only " + std::to_string(kv.second.maxTotalThreadsPerThreadgroup) +
                      " threads per threadgroup, needs " + std::to_string(want);
                return false;
            }
        }

        // ---- weights
        emb = T("emb.w"); head = M("head"); final_norm = T("final_norm"); lookup = T("lookup");
        emb_norm_w = emb_norm ? T("emb_norm") : nil;
        head_rescore = [cfg[@"head_rescore"] boolValue];
        // exact fp16 head for re-scoring / full logits: the tied embedding, or the untied head's own table
        head16 = tensors[@"head16.w"] ? T("head16.w") : emb;
        head_f16.w = head16; head_f16.s = head16; head_f16.N = V; head_f16.K = D; head_f16.fmt = F16;
        blocks.resize(NL);
        for (int i = 0; i < NL; i++) {
            Block &b = blocks[i];
            std::string p = "b" + std::to_string(i) + ".";
            NSDictionary *bi = bl[i];
            b.mla = [bi[@"att"] isEqualToString:@"mla"];
            b.moe = [bi[@"ffn"] isEqualToString:@"moe"];
            b.theta_att = T(p + "att.theta.w"); b.prm_att = T(p + "att.prm");
            b.theta_ffn = T(p + "ffn.theta.w"); b.prm_ffn = T(p + "ffn.prm");
            b.n1 = T(p + "n1"); b.n2 = T(p + "n2");
            if (mats[[NSString stringWithUTF8String:(p + "att.fold").c_str()]]) { b.fold_att = M(p + "att.fold"); b.foldb_att = T(p + "att.foldb"); }
            if (mats[[NSString stringWithUTF8String:(p + "ffn.fold").c_str()]]) { b.fold_ffn = M(p + "ffn.fold"); b.foldb_ffn = T(p + "ffn.foldb"); }
            if (b.mla) {
                b.mla_in = M(p + "mla.in"); b.mla_out = M(p + "mla.out");
                b.kvw = T(p + "mla.kvw"); b.wku = T(p + "mla.wku.w"); b.wvu = T(p + "mla.wvu.w"); b.outb = T(p + "mla.outb");
                size_t es = cache_half ? 2 : 4;          // +64 rows: whole 64-row tiles never read past the end
                b.C = buf((size_t)(max_ctx + 64) * LAT * es); b.R = buf((size_t)(max_ctx + 64) * KR * es);
            } else {
                b.gdn_in = M(p + "gdn.in"); b.gdn_out = M(p + "gdn.out");
                b.cw = T(p + "gdn.cw"); b.f1 = T(p + "gdn.f1.w"); b.g1 = T(p + "gdn.g1.w"); b.g1b = T(p + "gdn.g1b");
                b.alog = T(p + "gdn.alog"); b.dtb = T(p + "gdn.dtb"); b.onw = T(p + "gdn.onw");
                b.S = buf((size_t)NH * GV * GK * 4);
                b.conv = buf((size_t)3 * (2 * NH * GK + NH * GV) * 4);
            }
            if (b.moe) {
                b.router = M(p + "moe.router"); b.qb = T(p + "moe.qb"); b.moe_in = M(p + "moe.in");
                b.gu = M(p + "moe.gu"); b.dn = M(p + "moe.dn"); b.moe_out = M(p + "moe.out");
            } else if ([bi[@"ffn"] isEqualToString:@"dense_glu"]) {
                b.glu = true; b.ffd_gu = M(p + "ffd.gu"); b.ffd_dn = M(p + "ffd.dn");
            } else {
                b.fc1 = M(p + "ffd.fc1"); b.fc1b = T(p + "ffd.fc1b"); b.fc2 = M(p + "ffd.fc2"); b.fc2b = T(p + "ffd.fc2b");
            }
        }
        for (NSNumber *l in cfg[@"eng_layers"]) {
            Engram g; g.layer = l.intValue;
            std::string p = "eng" + std::to_string(g.layer) + ".";
            g.tab = T(p + "tab.w"); g.vk = M(p + "vk"); g.vkb = T(p + "vkb");
            g.nh = T(p + "norm_h"); g.nk = T(p + "norm_k"); g.nv = T(p + "norm_v"); g.cw = T(p + "cw");
            g.mult = T(p + "mult"); g.mod = T(p + "mod"); g.off = T(p + "off");
            g.e = buf((size_t)DMEM * 4); g.vk_out = buf((size_t)(1 + NS) * D * 4); g.ring = buf((size_t)3 * eng_maxo * NS * D * 4);
            eng_at[g.layer] = (int)engrams.size();
            engrams.push_back(g);
        }

        // ---- activations
        st = buf(sizeof(State)); toks = buf((size_t)max_tok * 4); nllb = buf((size_t)max_tok * 4);
        xres = buf((size_t)NS * D * 4); xin = buf(D * 4); xl = buf(D * 4); gates = buf(64 * 4);
        size_t ymax = std::max({(size_t)3 * NH * GK + 2 * NH * GV + 2 * GV, (size_t)LAT + KR + NH * (MHD + KR) + D,
                                (size_t)DFF, (size_t)DL + 2 * SHH});
        ybuf = buf(ymax * 4);
        att_o = buf((size_t)std::max(NH * GV, D) * 4);
        rlog = buf((size_t)std::max(E, 1) * 4); moein = buf((size_t)(DL + 2 * SHH + 8) * 4);
        sel = buf(64 * 4); act = buf((size_t)std::max(TOPK * HID, 1) * 4); z = buf((size_t)(DL + SHH + 8) * 4);
        logits = buf((size_t)V * 4);
        n_part = (V + 7) / 8;
        part = buf((size_t)n_part * 8);
        n_scr = (V + scr_rows - 1) / scr_rows;
        cand = buf((size_t)(cap_tg + 1) * 4);
        ind = buf(32);           // indirect dispatch sizes set by head_select: [0..2] head_rescore, [4..6] head_full
        res = buf((size_t)cap_tg * scr_rows * 8);
        int nhp = (NH + 7) / 8 * 8;                  // heads padded to 8x8 tiles; rows NH..nhp stay zero
        Op = buf((size_t)nc_mla * nhp * std::max(LAT, 32) * 4); ML = buf((size_t)nc_mla * nhp * 8);
        qlat = buf((size_t)nhp * std::max(LAT, 32) * 4); qr = buf((size_t)nhp * std::max(KR, 8) * 4);
        qT = buf((size_t)(LAT + KR + 8) * nhp * 4);
        mla_mma = !cache_half && nhp == 16 && LAT % 64 == 0 && KR % 8 == 0 && pso.count("mla_attn_mma") &&
                  !getenv("OE_MLA_SCALAR");
        dummy = buf(4096);
        thA = buf((size_t)(NS * NS * (2 * NS + NS * NS) + NS * (NS + 1) / 2) * 4);
        thP = buf((size_t)(D / 8) * (NS * (2 * NS + NS * NS) + NS + 1) * 4);
        old_boundary = getenv("OE_OLD_BOUNDARY") != nullptr;
        use_fold_rows = getenv("OE_NO_FOLD_ROWS") == nullptr;
        // ---- prefill: support check and the extra matrix views it needs
        {
            std::string why;
            bool any_mla = false;
            for (auto &b : blocks) any_mla |= b.mla;
            if (any_mla && (LAT % 64 || KR % 8 || cache_half)) why = "MLA latent must be a multiple of 64, kr of 8, fp32 cache";
            if (E > 1024) why = "more than 1024 experts";
            if (GV > 1024 || GK % 32 || GV % 32) why = "GDN-2 head dims";
            if (getenv("OE_PREFILL") && atoi(getenv("OE_PREFILL")) == 0) why = "OE_PREFILL=0";
            prefill_ok = why.empty();
            prefill_why = why;
            if (const char *c = getenv("OE_PREFILL_CHUNK")) pchunk = std::max(1, atoi(c));
            wkuT.resize(NL); pf1.resize(NL); pg1.resize(NL); ptheta_att.resize(NL); ptheta_ffn.resize(NL);
            for (int i = 0; i < NL; i++) {
                Block &b = blocks[i];
                std::string p = "b" + std::to_string(i) + ".";
                ptheta_att[i] = M(p + "att.theta"); ptheta_ffn[i] = M(p + "ffn.theta");
                if (b.mla) {                      // W_KU [NH * MHD, LAT] -> per head [LAT, MHD] (rows h * LAT + j)
                    const uint16_t *src = (const uint16_t *)b.wku.contents;
                    id<MTLBuffer> t = buf((size_t)NH * LAT * MHD * 2);
                    uint16_t *dst = (uint16_t *)t.contents;
                    for (int h = 0; h < NH; h++)
                        for (int j = 0; j < LAT; j++)
                            for (int ii = 0; ii < MHD; ii++)
                                dst[((size_t)h * LAT + j) * MHD + ii] = src[((size_t)h * MHD + ii) * LAT + j];
                    Mat m; m.w = t; m.s = t; m.N = NH * LAT; m.K = MHD; m.fmt = F16;
                    wkuT[i] = m; wkuT_keep.push_back(t);
                } else {
                    pf1[i] = M(p + "gdn.f1"); pg1[i] = M(p + "gdn.g1");
                }
            }
        }
        if (const char *sk = getenv("OE_SKIP")) {
            std::string all(sk), item;
            for (char c : all + ",") { if (c == ',') { if (!item.empty()) skips.insert(item); item.clear(); } else item += c; }
        }
        reset();
        }
        return true;
    }

    State &S() { return *(State *)st.contents; }

    void reset() {
        State keep = S();                            // sampling settings and stop ids survive a reset
        memset(st.contents, 0, sizeof(State));
        State &s = S();
        s.temp = keep.temp; s.seed = keep.seed; s.top_k = keep.top_k; s.top_p = keep.top_p; s.min_p = keep.min_p;
        s.mode = keep.mode; s.use_full = keep.use_full; s.n_stop = keep.n_stop;
        memcpy(s.stop_ids, keep.stop_ids, sizeof(s.stop_ids));
        s.max_tok = max_tok;
        for (auto &b : blocks) {
            if (b.S) memset(b.S.contents, 0, b.S.length);
            if (b.conv) memset(b.conv.contents, 0, b.conv.length);
        }
        for (auto &g : engrams) memset(g.ring.contents, 0, g.ring.length);
        memset(gates.contents, 0, gates.length);
    }

    // ------------------------------------------------------------------ encoding helpers
    // Normal mode: a buffer barrier between dependent stages. Profile mode: every stage gets its own compute
    // encoder with GPU timestamps sampled at its start and end (Apple GPUs sample at encoder boundaries).
    void barrier(const std::string &label) {
        if (!prof_cb) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; return; }
        end_enc();
        prof_labels.push_back(label);
        begin_prof_encoder();
    }

    void begin_prof_encoder() {
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.dispatchType = MTLDispatchTypeConcurrent;
        size_t k = prof_labels.size();
        pd.sampleBufferAttachments[0].sampleBuffer = prof_sb;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * k;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * k + 1;
        begin_enc([prof_cb computeCommandEncoderWithDescriptor:pd]);
    }

    void gemv(const Mat &m, id<MTLBuffer> x, id<MTLBuffer> y,
              id<MTLBuffer> bias = nil, uint32_t flags = 0, const char *category = "gemv") {
        size_t xoff = 0, yoff = 0;
        cat(category);
        [enc setComputePipelineState:pso["gemv_" + fmt_name(m.fmt)]];
        [enc setBuffer:m.w offset:0 atIndex:0];
        [enc setBuffer:m.s offset:0 atIndex:1];
        [enc setBuffer:x offset:xoff atIndex:2];
        [enc setBuffer:y offset:yoff atIndex:3];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:4];
        GemvArgs a{m.N, m.K, flags | (bias ? 1u : 0u), 0};
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc setBuffer:st offset:0 atIndex:15];
        dispatch(MTLSizeMake((m.N + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
    }

    // Prefill GEMM: Y[M, n_out] = X[M, K] . W^T over the M rows of a chunk (X row stride ldx, Y row stride ldy, offsets
    // in floats). mode GM_GLU: W = [gate | up] with 2 * n_out rows. heads > 1: grid z over heads with the strides in hz
    // {xz, wz (W rows), yz, bz (bias / gate columns)}.
    void gemm(const Mat &m, id<MTLBuffer> X, size_t xoff, uint32_t ldx, id<MTLBuffer> Y, size_t yoff, uint32_t ldy,
              uint32_t M, uint32_t n_out, uint32_t mode = GM_PLAIN, id<MTLBuffer> bias = nil, id<MTLBuffer> G = nil,
              size_t goff = 0, uint32_t ldg = 0, uint32_t heads = 1, const uint32_t *hz = nullptr,
              const char *category = "pgemm", uint32_t kz = 0, uint32_t klen = 0, size_t wrow0 = 0) {
        cat(category);
        [enc setComputePipelineState:pso["gemm_" + fmt_name(m.fmt)]];
        size_t wb = m.fmt == F32 ? 4 * m.K : m.fmt == F16 ? 2 * m.K : m.fmt == Q8 ? m.K : m.K / 2;    // bytes per row
        size_t sb = m.fmt == Q8 ? (m.K / 32) * 2 : m.fmt == Q4 ? (m.K / 32) * 4 : 0;
        [enc setBuffer:m.w offset:wrow0 * wb atIndex:0];
        [enc setBuffer:m.s offset:(m.fmt >= Q8 ? wrow0 * sb : wrow0 * wb) atIndex:1];
        [enc setBuffer:X offset:xoff * 4 atIndex:2];
        [enc setBuffer:Y offset:yoff * 4 atIndex:3];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:4];
        GemmArgs a{M, n_out, m.K, ldx, ldy, mode, hz ? hz[0] : 0, hz ? hz[1] : 0, hz ? hz[2] : 0, hz ? hz[3] : 0, ldg,
                   bias ? 1u : 0u, kz, klen};
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc setBuffer:(G ? G : dummy) offset:goff * 4 atIndex:6];
        uint32_t tn = mode == GM_GLU ? 32 : 64;
        dispatch(MTLSizeMake((n_out + tn - 1) / tn, (M + 63) / 64, heads), MTLSizeMake(256, 1, 1));
    }

    // SwiGLU in-projection: m = [fc1 | fc2] (2 * n rows); y[r] = silu(fc1[r] . x) * (fc2[r] . x), r < n
    void gemv_glu(const Mat &m, id<MTLBuffer> x, id<MTLBuffer> y, const char *category) {
        cat(category);
        uint32_t n = m.N / 2;
        [enc setComputePipelineState:pso["gemv_glu_" + fmt_name(m.fmt)]];
        [enc setBuffer:m.w offset:0 atIndex:0];
        [enc setBuffer:m.s offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        GemvArgs a{n, m.K, 0u, 0};
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc setBuffer:st offset:0 atIndex:15];
        dispatch(MTLSizeMake((n + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void boundary_(uint32_t flags, id<MTLBuffer> theta, id<MTLBuffer> prm,
                  id<MTLBuffer> nw, const Engram *g) {
        cat("bnd");
        [enc setComputePipelineState:pso["boundary"]];
        [enc setBuffer:st offset:0 atIndex:0];
        [enc setBuffer:xres offset:0 atIndex:1];
        [enc setBuffer:xl offset:0 atIndex:2];
        [enc setBuffer:gates offset:0 atIndex:3];
        [enc setBuffer:(theta ? theta : dummy) offset:0 atIndex:4];
        [enc setBuffer:(prm ? prm : dummy) offset:0 atIndex:5];
        [enc setBuffer:nw offset:0 atIndex:6];
        [enc setBuffer:xin offset:0 atIndex:7];
        [enc setBuffer:(g ? g->vk_out : dummy) offset:0 atIndex:8];
        [enc setBuffer:(g ? g->nh : dummy) offset:0 atIndex:9];
        [enc setBuffer:(g ? g->nk : dummy) offset:0 atIndex:10];
        [enc setBuffer:(g ? g->nv : dummy) offset:0 atIndex:11];
        [enc setBuffer:(g ? g->cw : dummy) offset:0 atIndex:12];
        [enc setBuffer:(g ? g->ring : dummy) offset:0 atIndex:13];
        BndArgs a{flags, eng_eps, 0, 0};
        [enc setBytes:&a length:sizeof(a) atIndex:14];
        [enc setBuffer:toks offset:0 atIndex:16];
        dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(D, 1, 1));
    }

    // The sublayer's last GEMV: with fold, also the partials of the next boundary (theta_next).
    const Mat *cur_fold = nullptr;           // folded rows of the sublayer being encoded (nullptr: epilogue path)
    id<MTLBuffer> cur_foldb = nil;
    void out_gemv(const Mat &m, id<MTLBuffer> x, id<MTLBuffer> bias, id<MTLBuffer> theta_next, const char *category) {
        if (!theta_next) { gemv(m, x, xl, bias, 0, category); return; }
        if (cur_fold && cur_fold->w && use_fold_rows) {
            gemv(m, x, xl, bias, 0, category);
            gemv(*cur_fold, x, thP, cur_foldb, 0, "theta");
            return;
        }
        cat(category);
        [enc setComputePipelineState:pso["gemv_bnd_" + fmt_name(m.fmt)]];
        [enc setBuffer:m.w offset:0 atIndex:0]; [enc setBuffer:m.s offset:0 atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:xl offset:0 atIndex:3];
        [enc setBuffer:(bias ? bias : dummy) offset:0 atIndex:4];
        GemvArgs a{m.N, m.K, bias ? 1u : 0u, m.N / 8};      // pad = number of threadgroups (partials stride)
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc setBuffer:theta_next offset:0 atIndex:6]; [enc setBuffer:xres offset:0 atIndex:7];
        [enc setBuffer:thP offset:0 atIndex:8]; [enc setBuffer:st offset:0 atIndex:15];
        dispatch(MTLSizeMake(m.N / 8, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void theta_pre(id<MTLBuffer> theta) {
        cat("theta");
        [enc setComputePipelineState:pso["theta_pre"]];
        [enc setBuffer:theta offset:0 atIndex:0]; [enc setBuffer:xres offset:0 atIndex:1];
        [enc setBuffer:thA offset:0 atIndex:2];
        int items = NS * (2 * NS + NS * NS) + NS * (NS + 1) / 2;
        dispatch(MTLSizeMake((items + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void theta_full(id<MTLBuffer> theta) {
        cat("theta");
        [enc setComputePipelineState:pso["theta_full"]];
        [enc setBuffer:theta offset:0 atIndex:0]; [enc setBuffer:xres offset:0 atIndex:1];
        [enc setBuffer:thP offset:0 atIndex:2];
        int items = 2 * NS + NS * NS + 1;
        dispatch(MTLSizeMake((items + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void bnd_fold(bool fold, id<MTLBuffer> prm, id<MTLBuffer> nw) {
        cat("bnd");
        [enc setComputePipelineState:pso["bnd_fold"]];
        [enc setBuffer:xres offset:0 atIndex:0]; [enc setBuffer:xl offset:0 atIndex:1];
        [enc setBuffer:gates offset:0 atIndex:2]; [enc setBuffer:prm offset:0 atIndex:3];
        [enc setBuffer:nw offset:0 atIndex:4]; [enc setBuffer:xin offset:0 atIndex:5];
        [enc setBuffer:thA offset:0 atIndex:6]; [enc setBuffer:thP offset:0 atIndex:7];
        uint32_t mode = !fold ? 0u : (cur_fold && cur_fold->w && use_fold_rows) ? 2u : 1u;
        uint32_t fa[4] = {mode, (uint32_t)(D / 8), fold_dbg, 0};
        [enc setBytes:fa length:sizeof(fa) atIndex:8];
        dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(D, 1, 1));
    }

    void attention(Block &b, id<MTLBuffer> theta_next) {
        if (b.mla) {
            gemv(b.mla_in, xin, ybuf, nil, 0, "mla_in");
            barrier("mla.in");
            cat("mla_prep");
            [enc setComputePipelineState:pso["mla_prep"]];
            [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:ybuf offset:0 atIndex:1];
            [enc setBuffer:b.kvw offset:0 atIndex:2]; [enc setBuffer:b.wku offset:0 atIndex:3];
            [enc setBuffer:b.C offset:0 atIndex:4]; [enc setBuffer:b.R offset:0 atIndex:5];
            [enc setBuffer:qlat offset:0 atIndex:6]; [enc setBuffer:qr offset:0 atIndex:7];
            [enc setBuffer:qT offset:0 atIndex:8];
            dispatch(MTLSizeMake(NH, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("mla.prep");
            cat("mla_attn");
            [enc setComputePipelineState:pso[mla_mma ? "mla_attn_mma" : "mla_attn"]];
            [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:b.C offset:0 atIndex:1];
            [enc setBuffer:b.R offset:0 atIndex:2]; [enc setBuffer:(mla_mma ? qT : qlat) offset:0 atIndex:3];
            [enc setBuffer:qr offset:0 atIndex:4]; [enc setBuffer:Op offset:0 atIndex:5];
            [enc setBuffer:ML offset:0 atIndex:6];
            dispatch(MTLSizeMake(nc_mla, 1, 1), MTLSizeMake(mla_mma ? 256 : NH * 32, 1, 1));
            barrier("mla.attn");
            cat("mla_out");
            [enc setComputePipelineState:pso["mla_out"]];
            [enc setBuffer:Op offset:0 atIndex:0]; [enc setBuffer:ML offset:0 atIndex:1];
            [enc setBuffer:b.wvu offset:0 atIndex:2]; [enc setBuffer:ybuf offset:0 atIndex:3];
            [enc setBuffer:att_o offset:0 atIndex:4];
            dispatch(MTLSizeMake(NH, (MHD + 7) / 8, 1), MTLSizeMake(256, 1, 1));
            barrier("mla.out");
            out_gemv(b.mla_out, att_o, b.outb, theta_next, "mla_oproj");
            barrier("mla.o_proj");
        } else {
            gemv(b.gdn_in, xin, ybuf, nil, 0, "gdn_in");
            barrier("gdn.in");
            cat("gdn_step");
            [enc setComputePipelineState:pso["gdn_step"]];
            [enc setBuffer:ybuf offset:0 atIndex:0]; [enc setBuffer:b.conv offset:0 atIndex:1];
            [enc setBuffer:b.S offset:0 atIndex:2]; [enc setBuffer:b.f1 offset:0 atIndex:3];
            [enc setBuffer:b.g1 offset:0 atIndex:4]; [enc setBuffer:b.g1b offset:0 atIndex:5];
            [enc setBuffer:b.cw offset:0 atIndex:6]; [enc setBuffer:b.alog offset:0 atIndex:7];
            [enc setBuffer:b.dtb offset:0 atIndex:8]; [enc setBuffer:b.onw offset:0 atIndex:9];
            [enc setBuffer:att_o offset:0 atIndex:10]; [enc setBuffer:st offset:0 atIndex:11];
            dispatch(MTLSizeMake(NH, 1, 1), MTLSizeMake(gdn_nt, 1, 1));
            barrier("gdn.step");
            out_gemv(b.gdn_out, att_o, nil, theta_next, "gdn_out");
            barrier("gdn.o_proj");
        }
    }

    void ffn(Block &b, id<MTLBuffer> theta_next) {
        if (b.moe) {
            gemv(b.router, xin, rlog, nil, 0, "router");
            gemv(b.moe_in, xin, moein, nil, 0, "moe_in");
            barrier("moe.in");
            cat("moe_gu");
            [enc setComputePipelineState:pso["moe_gate_up_" + fmt_name(b.gu.fmt)]];
            [enc setBuffer:rlog offset:0 atIndex:0]; [enc setBuffer:b.qb offset:0 atIndex:1];
            [enc setBuffer:moein offset:0 atIndex:2]; [enc setBuffer:b.gu.w offset:0 atIndex:3];
            [enc setBuffer:b.gu.s offset:0 atIndex:4]; [enc setBuffer:act offset:0 atIndex:5];
            [enc setBuffer:sel offset:0 atIndex:6]; [enc setBuffer:st offset:0 atIndex:15];
            dispatch(MTLSizeMake((TOPK * HID + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("moe.gate_up");
            cat("moe_dn");
            [enc setComputePipelineState:pso["moe_down_" + fmt_name(b.dn.fmt)]];
            [enc setBuffer:sel offset:0 atIndex:0]; [enc setBuffer:act offset:0 atIndex:1];
            [enc setBuffer:b.dn.w offset:0 atIndex:2]; [enc setBuffer:b.dn.s offset:0 atIndex:3];
            [enc setBuffer:moein offset:0 atIndex:4]; [enc setBuffer:z offset:0 atIndex:5];
            [enc setBuffer:st offset:0 atIndex:15];
            int ntg = std::max((DL + 7) / 8, (SHH + 255) / 256);
            dispatch(MTLSizeMake(ntg, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("moe.down");
            out_gemv(b.moe_out, z, nil, theta_next, "moe_out");
            barrier("moe.out");
        } else if (b.glu) {
            gemv_glu(b.ffd_gu, xin, ybuf, "ffd");
            barrier("ffd.gate_up");
            out_gemv(b.ffd_dn, ybuf, nil, theta_next, "ffd");
            barrier("ffd.down");
        } else {
            gemv(b.fc1, xin, ybuf, b.fc1b, 2u, "ffd");
            barrier("ffd.fc1");
            out_gemv(b.fc2, ybuf, b.fc2b, theta_next, "ffd");
            barrier("ffd.fc2");
        }
    }

    // The layers for the token at toks[pos]; the final boundary kernel advances pos (and the document start).
    void encode_layers() {
        // 1. embedding + Engram hashing/gather (independent)
        cat("embed");
        [enc setComputePipelineState:pso["embed"]];
        [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:toks offset:0 atIndex:1];
        [enc setBuffer:emb offset:0 atIndex:2]; [enc setBuffer:xres offset:0 atIndex:3];
        [enc setBuffer:(emb_norm_w ? emb_norm_w : dummy) offset:0 atIndex:4];
        dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        for (auto &g : engrams) {
            cat("eng");
            [enc setComputePipelineState:pso["engram_gather"]];
            [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:toks offset:0 atIndex:1];
            [enc setBuffer:lookup offset:0 atIndex:2]; [enc setBuffer:g.mult offset:0 atIndex:3];
            [enc setBuffer:g.mod offset:0 atIndex:4]; [enc setBuffer:g.off offset:0 atIndex:5];
            [enc setBuffer:g.tab offset:0 atIndex:6]; [enc setBuffer:g.e offset:0 atIndex:7];
            EngArgs ea{eng_pad, {0, 0, 0, 0}};
            for (size_t i = 0; i < eng_orders.size(); i++) ea.orders[i] = eng_orders[i];
            [enc setBytes:&ea length:sizeof(ea) atIndex:8];
            dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        }
        barrier("embed");
        // 2. Engram value/key projections (need only the token) || block 0's pre-attention projection
        for (auto &g : engrams) gemv(g.vk, g.e, g.vk_out, g.vkb, 0, "eng");
        auto it0 = eng_at.find(0);                             // Engram memory fused in before block 0
        const Engram *g0 = it0 == eng_at.end() ? nullptr : &engrams[it0->second];
        if (g0) barrier("eng_vk");
        if (old_boundary) {
            boundary_(4u | (g0 ? 2u : 0u), blocks[0].theta_att, blocks[0].prm_att, blocks[0].n1, g0);
            barrier("eng_vk+bnd0");
        } else {
            if (g0) {
                boundary_(2u, nil, nil, blocks[0].n1, g0);
                barrier("bnd.engram");
            }
            theta_full(blocks[0].theta_att);
            barrier("eng_vk+theta0");
            bnd_fold(false, blocks[0].prm_att, blocks[0].n1);
            barrier("bnd.first");
        }

        for (int i = 0; i < NL; i++) {
            Block &b = blocks[i];
            bool last = i + 1 == NL;
            auto it = last ? eng_at.end() : eng_at.find(i + 1);
            const Engram *g = it == eng_at.end() ? nullptr : &engrams[it->second];
            if (old_boundary) {
                attention(b, nil);
                boundary_(1u | 4u, b.theta_ffn, b.prm_ffn, b.n2, nullptr);
                barrier("bnd.ffn");
                ffn(b, nil);
                if (last) boundary_(1u | 8u, nil, nil, final_norm, nullptr);
                else boundary_(1u | 4u | (g ? 2u : 0u), blocks[i + 1].theta_att, blocks[i + 1].prm_att, blocks[i + 1].n1, g);
                barrier(last ? "bnd.final" : (g ? "bnd.att+engram" : "bnd.att"));
                continue;
            }
            // attention sublayer; its boundary is folded (theta_pre runs alongside the first GEMV)
            cur_fold = &b.fold_att; cur_foldb = b.foldb_att;
            theta_pre(b.theta_ffn);
            attention(b, b.theta_ffn);
            bnd_fold(true, b.prm_ffn, b.n2);
            barrier("bnd.ffn");
            // FFN sublayer, then the boundary into block i + 1
            bool fold = !last && !g;
            cur_fold = &b.fold_ffn; cur_foldb = b.foldb_ffn;
            if (fold) theta_pre(blocks[i + 1].theta_att);
            ffn(b, fold ? blocks[i + 1].theta_att : nil);
            if (fold) {
                bnd_fold(true, blocks[i + 1].prm_att, blocks[i + 1].n1);
                barrier("bnd.att");
            } else if (last) {
                boundary_(1u | 8u, nil, nil, final_norm, nullptr);
                barrier("bnd.final");
            } else {                                          // post + Engram, then the direct projection
                boundary_(1u | 2u, nil, nil, blocks[i + 1].n1, g);
                barrier("bnd.engram");
                theta_full(blocks[i + 1].theta_att);
                barrier("theta_full");
                bnd_fold(false, blocks[i + 1].prm_att, blocks[i + 1].n1);
                barrier("bnd.att");
            }
        }
    }

    // The head on the current hidden state (xin, after the layers): predicts toks[pos].
    //   HEAD_SAMPLE: the sampler picks with the State's sampling settings and writes toks[pos] (generated positions)
    //   HEAD_LOGITS: exact logits of every row into `logits` (the fp16 table for screened heads), greedy pick
    //   HEAD_NLL:    as HEAD_LOGITS, then nll[pos] = -log p(toks[pos]) (teacher forcing, no host round trip)
    void encode_head(int kind) {
        if (kind == HEAD_NONE) return;
        const State &s = S();
        bool screened = kind == HEAD_SAMPLE && head_rescore && s.mode <= 2;
        const Mat &hf = head_rescore ? head_f16 : head;        // the exact head for the full path
        uint32_t n_full_tg = (hf.N + 7) / 8;
        cat("head");
        if (screened) {                                         // q4 screening + exact fp16 re-scoring
            [enc setComputePipelineState:pso["head_screen"]];
            [enc setBuffer:head.w offset:0 atIndex:0]; [enc setBuffer:head.s offset:0 atIndex:1];
            [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:part offset:0 atIndex:4];
            GemvArgs ha{head.N, head.K, 0u, 0};
            [enc setBytes:&ha length:sizeof(ha) atIndex:5];
            [enc setBuffer:st offset:0 atIndex:6];
            dispatch(MTLSizeMake(n_scr, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("head.screen");
            cat("head_sel");
            [enc setComputePipelineState:pso["head_select"]];
            uint32_t np_ = n_scr, cap = cap_tg, rows = scr_rows;
            [enc setBuffer:part offset:0 atIndex:0]; [enc setBytes:&np_ length:4 atIndex:1];
            [enc setBuffer:cand offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
            [enc setBytes:&cap length:4 atIndex:4];
            [enc setBuffer:ind offset:0 atIndex:5]; [enc setBytes:&rows length:4 atIndex:6];
            [enc setBytes:&n_full_tg length:4 atIndex:7];
            dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            barrier("head.select");
            cat("head_resc");
            bool run_it = skips.empty() || !skips.count(cur_cat);
            [enc setComputePipelineState:pso["head_rescore"]];
            [enc setBuffer:head16 offset:0 atIndex:0]; [enc setBuffer:xin offset:0 atIndex:1];
            [enc setBuffer:cand offset:0 atIndex:2]; [enc setBuffer:res offset:0 atIndex:3];
            [enc setBuffer:st offset:0 atIndex:4]; [enc setBytes:&rows length:4 atIndex:5];
            if (run_it)                                     // only as many threadgroups as candidate rows
                [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // overflow fallback: every row exactly (0 threadgroups unless the candidates overflowed)
            [enc setComputePipelineState:pso["head_full_" + fmt_name(hf.fmt)]];
            [enc setBuffer:hf.w offset:0 atIndex:0]; [enc setBuffer:hf.s offset:0 atIndex:1];
            [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:logits offset:0 atIndex:3];
            GemvArgs fa{hf.N, hf.K, 0u, 0};
            [enc setBytes:&fa length:sizeof(fa) atIndex:5];
            [enc setBuffer:st offset:0 atIndex:15];
            if (run_it)
                [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:16
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier("head.rescore");
        } else {                                                // every row exactly
            [enc setComputePipelineState:pso["head_full_" + fmt_name(hf.fmt)]];
            [enc setBuffer:hf.w offset:0 atIndex:0]; [enc setBuffer:hf.s offset:0 atIndex:1];
            [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:logits offset:0 atIndex:3];
            GemvArgs fa{hf.N, hf.K, 0u, 0};
            [enc setBytes:&fa length:sizeof(fa) atIndex:5];
            [enc setBuffer:st offset:0 atIndex:15];
            dispatch(MTLSizeMake(n_full_tg, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("head.full");
        }
        if (kind == HEAD_NLL) {
            cat("nll");
            [enc setComputePipelineState:pso["nll_final"]];
            [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:st offset:0 atIndex:1];
            [enc setBuffer:toks offset:0 atIndex:2]; [enc setBuffer:nllb offset:0 atIndex:3];
            dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            barrier("nll");
            return;
        }
        cat("sample");
        [enc setComputePipelineState:pso["sample_final"]];
        uint32_t kd = kind == HEAD_LOGITS ? 1u : 0u;
        [enc setBuffer:res offset:0 atIndex:0]; [enc setBuffer:cand offset:0 atIndex:1];
        [enc setBuffer:logits offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
        [enc setBuffer:toks offset:0 atIndex:4]; [enc setBytes:&kd length:4 atIndex:5];
        dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
        barrier("sample");
    }

    void encode_step(int head_kind) { encode_layers(); encode_head(head_kind); }

    // Runs n_steps decode steps (layers, then the head unless HEAD_NONE), steps_per_cb per command buffer, all
    // queued before waiting; with layers=false, one head only (n_steps ignored).
    int max_inflight = 3;   // command buffers queued ahead of the GPU: bounds the encoded-command memory
                            // (a 64-step buffer of the 32-layer model holds ~100 MB until it completes)
    bool run(int n_steps, int head_kind, int steps_per_cb, bool layers = true) {
        if (layers && S().pos + n_steps > max_ctx) { err = "context overflow"; return false; }
        if (!layers) n_steps = 1;
        if (steps_per_cb < 1) steps_per_cb = 1;
        std::deque<id<MTLCommandBuffer>> inflight;
        double busy = 0.0, t_first = -1.0, t_last = 0.0;
        auto retire = [&]() -> bool {
            id<MTLCommandBuffer> cb = inflight.front();
            inflight.pop_front();
            [cb waitUntilCompleted];
            if (cb.error) { err = cb.error.description.UTF8String; return false; }
            busy += cb.GPUEndTime - cb.GPUStartTime;
            if (t_first < 0) t_first = cb.GPUStartTime;
            t_last = cb.GPUEndTime;
            return true;
        };
        for (int done = 0; done < n_steps; done += steps_per_cb) {
            if (S().stopped && inflight.empty()) break;       // a stop id came back: queue nothing more
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                begin_enc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
                int n = std::min(steps_per_cb, n_steps - done);
                for (int k = 0; k < n; k++) {
                    if (layers) encode_layers();
                    encode_head(head_kind);
                }
                end_enc();
                enc = nil;
                [cb commit];
                inflight.push_back(cb);
            }
            if ((int)inflight.size() > max_inflight && !retire()) return false;
            if (S().stopped) {                               // retire what is queued; encode no more
                while (!inflight.empty()) if (!retire()) return false;
                break;
            }
        }
        while (!inflight.empty())
            if (!retire()) return false;
        last_gpu_busy = busy;
        last_gpu_span = t_last - t_first;
        return true;
    }

    // ================================================================================== batched prompt (prefill)
    // A chunk of n prompt tokens (positions start .. start + n - 1, already in toks[]) runs through every layer at
    // once: projections as GEMMs (kernels.metal gemm, matrix units), per-token kernels for the rest, the GDN-2
    // recurrence as one scan over the chunk, MLA as causal flash attention over the cache, the MoE grouped by
    // expert. The decode state (MLA cache, GDN-2 state and conv, Engram ring, pos, doc_start) is left exactly as
    // token-by-token decoding would leave it, and xin holds the last token's final hidden state for the head.
    static constexpr uint32_t THETA_SPLIT = 12, ROUTER_SPLIT = 4, NLL_SLICE = 8192;
    void prefill_alloc() {
        if (pbuf) return;
        size_t C = pchunk;
        PW = 0;
        for (auto &b : blocks) {
            if (b.mla) PW = std::max(PW, b.mla_in.N); else PW = std::max(PW, b.gdn_in.N);
            if (b.moe) PW = std::max(PW, b.moe_in.N);
            else if (b.glu) PW = std::max(PW, b.ffd_gu.N / 2);
            else PW = std::max(PW, b.fc1.N);
        }
        for (auto &g : engrams) PW = std::max(PW, g.vk.N);
        int NTHv = 2 * NS + NS * NS, KDv = NH * GK, VDv = NH * GV;
        pX = buf(C * NS * D * 4); pXin = buf(C * D * 4); pY = buf(C * D * 4); pP = buf(C * PW * 4);
        pT = buf(std::max((size_t)THETA_SPLIT * C * NTHv, (size_t)ROUTER_SPLIT * C * std::max(E, 1)) * 4);
        pG = buf(C * (NS + NS * NS) * 4);
        pQ = buf(C * KDv * 4); pK = buf(C * KDv * 4); pB = buf(C * KDv * 4); pD = buf(C * KDv * 4);
        pV = buf(C * VDv * 4); pW = buf(C * VDv * 4); pOG = buf(C * VDv * 4); pO = buf(C * VDv * 4);
        pCtx = buf(C * std::max(VDv, NH * MHD) * 4);
        pQb = buf((C * NH + 16) * (size_t)(LAT + KR) * 4); pOL = buf(C * NH * (size_t)std::max(LAT, 1) * 4);
        int Ev = std::max(E, 1), Kv = std::max(TOPK, 1);
        pRl = buf(C * Ev * 4); pSel = buf(C * Kv * 4); pSw = buf(C * Kv * 4);
        pCnt = buf(Ev * 4); pOff = buf((Ev + 1) * 4); pCur = buf(Ev * 4); pPerm = buf(C * Kv * 4);
        pTiles = buf((C * Kv / 32 + Ev + 2) * 2 * 4); pInd = buf(32);
        pAct = buf(C * Kv * (size_t)std::max(HID, 32) * 4); pDn = buf(C * Kv * (size_t)std::max(DL, 32) * 4);
        pZ = buf(C * (size_t)(std::max(DL, 32) + SHH) * 4);
        pE = buf(C * (size_t)std::max(DMEM, 1) * 4); pC = buf(C * NS * D * 4); pVG = buf(C * NS * D * 4);
        pDocAll = buf((size_t)max_tok * 4);
        pLog = buf(C * NLL_SLICE * 4); pMx = buf(C * 4); pSm = buf(C * 4); pTg = buf(C * 4);
        pbuf = true;
    }

    void pkern(const char *name, const char *category) {
        cat(category);
        [enc setComputePipelineState:pso[name]];
    }

    // theta GEMM (split K over THETA_SPLIT slices) on the stream, then the gates / read / norm for every token
    void p_pre(int i, bool att, const PArgs &pa) {
        const Block &b = blocks[i];
        const Mat &th = att ? ptheta_att[i] : ptheta_ffn[i];
        int NTHv = 2 * NS + NS * NS;
        uint32_t kz = (uint32_t)((NS * D + THETA_SPLIT - 1) / THETA_SPLIT + 31) / 32 * 32;
        uint32_t nsplit = (uint32_t)((NS * D + kz - 1) / kz);
        uint32_t hz[4] = {0, 0, (uint32_t)(pchunk * NTHv), 0};
        gemm(th, pX, 0, NS * D, pT, 0, NTHv, pa.n, NTHv, GM_PLAIN, nil, nil, 0, 0, nsplit, hz, "p_theta", kz, kz);
        barrier("p.theta");
        pkern("p_gates_read", "p_bnd");
        PArgs ga{pa.start, pa.n, (uint32_t)(pchunk * NTHv), nsplit};
        uint32_t i0 = 0;
        [enc setBuffer:pX offset:0 atIndex:0]; [enc setBuffer:pT offset:0 atIndex:1];
        [enc setBuffer:(att ? b.prm_att : b.prm_ffn) offset:0 atIndex:2];
        [enc setBuffer:(att ? b.n1 : b.n2) offset:0 atIndex:3];
        [enc setBuffer:pG offset:0 atIndex:4]; [enc setBuffer:pXin offset:0 atIndex:5];
        [enc setBytes:&ga length:sizeof(ga) atIndex:6]; [enc setBytes:&i0 length:4 atIndex:7];
        dispatch(MTLSizeMake(pa.n, 1, 1), MTLSizeMake(D, 1, 1));
        barrier("p.gates");
    }

    void p_post(const PArgs &pa) {
        pkern("p_post", "p_bnd");
        PArgs a{pa.start, pa.n, (uint32_t)D, 0};
        [enc setBuffer:pX offset:0 atIndex:0]; [enc setBuffer:pY offset:0 atIndex:1];
        [enc setBuffer:pG offset:0 atIndex:2]; [enc setBytes:&a length:sizeof(a) atIndex:3];
        dispatch(MTLSizeMake((pa.n * D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.post");
    }

    void p_engram(const Engram &g, const PArgs &pa) {
        size_t doff = (size_t)pa.start * 4;
        pkern("p_engram_gather", "p_eng");
        [enc setBuffer:toks offset:0 atIndex:0]; [enc setBuffer:lookup offset:0 atIndex:1];
        [enc setBuffer:g.mult offset:0 atIndex:2]; [enc setBuffer:g.mod offset:0 atIndex:3];
        [enc setBuffer:g.off offset:0 atIndex:4]; [enc setBuffer:g.tab offset:0 atIndex:5];
        [enc setBuffer:pE offset:0 atIndex:6];
        EngArgs ea{eng_pad, {0, 0, 0, 0}};
        for (size_t k = 0; k < eng_orders.size(); k++) ea.orders[k] = eng_orders[k];
        [enc setBytes:&ea length:sizeof(ea) atIndex:7];
        [enc setBuffer:pDocAll offset:doff atIndex:8]; [enc setBytes:&pa length:sizeof(pa) atIndex:9];
        dispatch(MTLSizeMake(pa.n, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.eng_gather");
        gemm(g.vk, pE, 0, DMEM, pP, 0, g.vk.N, pa.n, g.vk.N, GM_PLAIN, g.vkb, nil, 0, 0, 1, nullptr, "p_eng");
        barrier("p.eng_vk");
        pkern("p_engram_gate", "p_eng");
        [enc setBuffer:pP offset:0 atIndex:0]; [enc setBuffer:pX offset:0 atIndex:1];
        [enc setBuffer:g.nh offset:0 atIndex:2]; [enc setBuffer:g.nk offset:0 atIndex:3];
        [enc setBuffer:g.nv offset:0 atIndex:4]; [enc setBuffer:pC offset:0 atIndex:5];
        [enc setBuffer:pVG offset:0 atIndex:6]; [enc setBytes:&eng_eps length:4 atIndex:7];
        dispatch(MTLSizeMake(pa.n, 1, 1), MTLSizeMake(D, 1, 1));
        barrier("p.eng_gate");
        pkern("p_engram_conv", "p_eng");
        [enc setBuffer:pX offset:0 atIndex:0]; [enc setBuffer:pC offset:0 atIndex:1];
        [enc setBuffer:pVG offset:0 atIndex:2]; [enc setBuffer:g.cw offset:0 atIndex:3];
        [enc setBuffer:g.ring offset:0 atIndex:4]; [enc setBuffer:pDocAll offset:doff atIndex:5];
        [enc setBytes:&pa length:sizeof(pa) atIndex:6];
        dispatch(MTLSizeMake((pa.n * D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.eng_conv");
        pkern("p_engram_ring", "p_eng");
        [enc setBuffer:g.ring offset:0 atIndex:0]; [enc setBuffer:pC offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof(pa) atIndex:2];
        uint32_t nr = std::min<uint32_t>(pa.n, 3 * eng_maxo);
        dispatch(MTLSizeMake((nr * NS * D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.eng_ring");
    }

    void p_attention(int i, const PArgs &pa) {
        Block &b = blocks[i];
        size_t doff = (size_t)pa.start * 4;
        int KDv = NH * GK, VDv = NH * GV;
        if (b.mla) {
            uint32_t LD = b.mla_in.N, QW_ = MHD + KR, QLD_ = LAT + KR;
            gemm(b.mla_in, pXin, 0, D, pP, 0, LD, pa.n, LD, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_mla");
            barrier("p.mla_in");
            pkern("p_mla_prep", "p_mla");
            PArgs a{pa.start, pa.n, LD, 0};
            [enc setBuffer:pP offset:0 atIndex:0]; [enc setBuffer:b.kvw offset:0 atIndex:1];
            [enc setBuffer:b.C offset:0 atIndex:2]; [enc setBuffer:b.R offset:0 atIndex:3];
            [enc setBuffer:pQb offset:0 atIndex:4]; [enc setBytes:&a length:sizeof(a) atIndex:5];
            dispatch(MTLSizeMake(pa.n, 1, 1), MTLSizeMake(256, 1, 1));
            uint32_t hz[4] = {QW_, (uint32_t)LAT, QLD_, 0};             // absorb: q_lat[i, h] = W_KU_h^T q_nope[i, h]
            gemm(wkuT[i], pP, LAT + KR, LD, pQb, 0, NH * QLD_, pa.n, LAT, GM_PLAIN, nil, nil, 0, 0, NH, hz, "p_mla");
            barrier("p.mla_prep");
            pkern("p_mla_attn", "p_mla");
            [enc setBuffer:b.C offset:0 atIndex:0]; [enc setBuffer:b.R offset:0 atIndex:1];
            [enc setBuffer:pQb offset:0 atIndex:2]; [enc setBuffer:pOL offset:0 atIndex:3];
            [enc setBuffer:pDocAll offset:doff atIndex:4]; [enc setBytes:&pa length:sizeof(pa) atIndex:5];
            dispatch(MTLSizeMake((pa.n * NH + 15) / 16, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("p.mla_attn");
            uint32_t hz2[4] = {(uint32_t)LAT, (uint32_t)MHD, (uint32_t)MHD, (uint32_t)MHD};   // un-absorb W_VU + gate
            Mat wvu; wvu.w = b.wvu; wvu.s = b.wvu; wvu.N = NH * MHD; wvu.K = LAT; wvu.fmt = F16;
            gemm(wvu, pOL, 0, NH * LAT, pCtx, 0, NH * MHD, pa.n, MHD, GM_GATED, nil, pP, LAT + KR + NH * QW_, LD,
                 NH, hz2, "p_mla");
            barrier("p.mla_vu");
            gemm(b.mla_out, pCtx, 0, NH * MHD, pY, 0, D, pa.n, D, GM_PLAIN, b.outb, nil, 0, 0, 1, nullptr, "p_mla");
            barrier("p.mla_out");
            return;
        }
        uint32_t LD = b.gdn_in.N;
        gemm(b.gdn_in, pXin, 0, D, pP, 0, LD, pa.n, LD, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_gdn");
        barrier("p.gdn_in");
        gemm(pf1[i], pP, 3 * KDv + 2 * VDv, LD, pD, 0, KDv, pa.n, KDv, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_gdn");
        gemm(pg1[i], pP, 3 * KDv + 2 * VDv + GV, LD, pOG, 0, VDv, pa.n, VDv, GM_PLAIN, b.g1b, nil, 0, 0, 1, nullptr, "p_gdn");
        barrier("p.gdn_fg");
        pkern("p_gdn_prep", "p_gdn");
        PArgs a{pa.start, pa.n, LD, 0};
        [enc setBuffer:pP offset:0 atIndex:0]; [enc setBuffer:b.conv offset:0 atIndex:1];
        [enc setBuffer:b.cw offset:0 atIndex:2]; [enc setBuffer:b.alog offset:0 atIndex:3];
        [enc setBuffer:b.dtb offset:0 atIndex:4]; [enc setBuffer:pD offset:0 atIndex:5];
        [enc setBuffer:pOG offset:0 atIndex:6]; [enc setBuffer:pQ offset:0 atIndex:7];
        [enc setBuffer:pK offset:0 atIndex:8]; [enc setBuffer:pV offset:0 atIndex:9];
        [enc setBuffer:pB offset:0 atIndex:10]; [enc setBuffer:pW offset:0 atIndex:11];
        [enc setBuffer:pDocAll offset:doff atIndex:12]; [enc setBytes:&a length:sizeof(a) atIndex:13];
        dispatch(MTLSizeMake(pa.n, NH, 1), MTLSizeMake(128, 1, 1));
        barrier("p.gdn_prep");
        pkern("p_gdn_conv_state", "p_gdn");
        [enc setBuffer:b.conv offset:0 atIndex:0]; [enc setBuffer:pP offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        dispatch(MTLSizeMake((2 * KDv + VDv + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        pkern("p_gdn_scan", "p_gdn");
        [enc setBuffer:b.S offset:0 atIndex:0]; [enc setBuffer:pQ offset:0 atIndex:1];
        [enc setBuffer:pK offset:0 atIndex:2]; [enc setBuffer:pV offset:0 atIndex:3];
        [enc setBuffer:pB offset:0 atIndex:4]; [enc setBuffer:pW offset:0 atIndex:5];
        [enc setBuffer:pD offset:0 atIndex:6]; [enc setBuffer:pO offset:0 atIndex:7];
        [enc setBuffer:pDocAll offset:doff atIndex:8]; [enc setBytes:&pa length:sizeof(pa) atIndex:9];
        dispatch(MTLSizeMake(NH, GV / 32, 1), MTLSizeMake(256, 1, 1));
        barrier("p.gdn_scan");
        pkern("p_gdn_out", "p_gdn");
        [enc setBuffer:pO offset:0 atIndex:0]; [enc setBuffer:pOG offset:0 atIndex:1];
        [enc setBuffer:b.onw offset:0 atIndex:2]; [enc setBuffer:pCtx offset:0 atIndex:3];
        dispatch(MTLSizeMake(pa.n, NH, 1), MTLSizeMake(GV, 1, 1));
        barrier("p.gdn_norm");
        gemm(b.gdn_out, pCtx, 0, VDv, pY, 0, D, pa.n, D, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_gdn");
        barrier("p.gdn_out");
    }

    void p_ffn(int i, const PArgs &pa) {
        Block &b = blocks[i];
        if (!b.moe) {
            if (b.glu) {
                uint32_t H = b.ffd_gu.N / 2;
                gemm(b.ffd_gu, pXin, 0, D, pP, 0, H, pa.n, H, GM_GLU, nil, nil, 0, 0, 1, nullptr, "p_ffd");
                barrier("p.ffd_gu");
                gemm(b.ffd_dn, pP, 0, H, pY, 0, D, pa.n, D, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_ffd");
            } else {
                uint32_t H = b.fc1.N;
                gemm(b.fc1, pXin, 0, D, pP, 0, H, pa.n, H, GM_GELU, b.fc1b, nil, 0, 0, 1, nullptr, "p_ffd");
                barrier("p.ffd_fc1");
                gemm(b.fc2, pP, 0, H, pY, 0, D, pa.n, D, GM_PLAIN, b.fc2b, nil, 0, 0, 1, nullptr, "p_ffd");
            }
            barrier("p.ffd");
            return;
        }
        uint32_t LD = b.moe_in.N;
        uint32_t kz = (uint32_t)((D + ROUTER_SPLIT - 1) / ROUTER_SPLIT + 31) / 32 * 32;
        uint32_t nsplit = (uint32_t)((D + kz - 1) / kz);
        uint32_t hz[4] = {0, 0, (uint32_t)(pchunk * E), 0};
        gemm(b.router, pXin, 0, D, pT, 0, E, pa.n, E, GM_PLAIN, nil, nil, 0, 0, nsplit, hz, "p_moe", kz, kz);
        gemm(b.moe_in, pXin, 0, D, pP, 0, LD, pa.n, LD, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_moe");
        barrier("p.moe_in");
        pkern("p_moe_route", "p_moe");
        PArgs ra{pa.start, pa.n, (uint32_t)(pchunk * E), nsplit};
        [enc setBuffer:pT offset:0 atIndex:0]; [enc setBuffer:pRl offset:0 atIndex:1];
        [enc setBuffer:b.qb offset:0 atIndex:2]; [enc setBuffer:pSel offset:0 atIndex:3];
        [enc setBuffer:pSw offset:0 atIndex:4]; [enc setBuffer:pCnt offset:0 atIndex:5];
        [enc setBytes:&ra length:sizeof(ra) atIndex:6];
        dispatch(MTLSizeMake((pa.n + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.moe_route");
        pkern("p_moe_offsets", "p_moe");
        uint32_t cols[2] = {(uint32_t)((HID + 31) / 32), (uint32_t)((DL + 63) / 64)};
        [enc setBuffer:pCnt offset:0 atIndex:0]; [enc setBuffer:pOff offset:0 atIndex:1];
        [enc setBuffer:pTiles offset:0 atIndex:2]; [enc setBuffer:pInd offset:0 atIndex:3];
        [enc setBuffer:pCur offset:0 atIndex:4]; [enc setBytes:cols length:8 atIndex:5];
        dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake((E + 31) / 32 * 32, 1, 1));
        barrier("p.moe_off");
        pkern("p_moe_scatter", "p_moe");
        [enc setBuffer:pSel offset:0 atIndex:0]; [enc setBuffer:pOff offset:0 atIndex:1];
        [enc setBuffer:pCur offset:0 atIndex:2]; [enc setBuffer:pPerm offset:0 atIndex:3];
        [enc setBytes:&pa length:sizeof(pa) atIndex:4];
        dispatch(MTLSizeMake((pa.n * TOPK + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.moe_scatter");
        for (int pass = 0; pass < 2; pass++) {               // gate/up (GLU), then down
            const Mat &m = pass == 0 ? b.gu : b.dn;
            cat("p_moe");
            [enc setComputePipelineState:pso["p_gemm_grouped_" + fmt_name(m.fmt)]];
            [enc setBuffer:m.w offset:0 atIndex:0]; [enc setBuffer:m.s offset:0 atIndex:1];
            [enc setBuffer:(pass == 0 ? pP : pAct) offset:0 atIndex:2];
            [enc setBuffer:(pass == 0 ? pAct : pDn) offset:0 atIndex:3];
            [enc setBuffer:pTiles offset:0 atIndex:4]; [enc setBuffer:pOff offset:0 atIndex:5];
            [enc setBuffer:pPerm offset:0 atIndex:6]; [enc setBuffer:pSw offset:0 atIndex:7];
            GGArgs ga = pass == 0 ? GGArgs{(uint32_t)DL, (uint32_t)(2 * HID), LD, (uint32_t)HID, 1, 0, 0, 0}
                                  : GGArgs{(uint32_t)HID, (uint32_t)DL, (uint32_t)HID, (uint32_t)DL, 0, 0, 0, 0};
            [enc setBytes:&ga length:sizeof(ga) atIndex:8];
            [enc setBuffer:st offset:0 atIndex:15];
            if (skips.empty() || !skips.count(cur_cat))
                [enc dispatchThreadgroupsWithIndirectBuffer:pInd indirectBufferOffset:(pass == 0 ? 0 : 16)
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(pass == 0 ? "p.moe_gu" : "p.moe_dn");
        }
        pkern("p_moe_combine", "p_moe");
        PArgs ca{pa.start, pa.n, LD, 0};
        [enc setBuffer:pP offset:0 atIndex:0]; [enc setBuffer:pDn offset:0 atIndex:1];
        [enc setBuffer:pZ offset:0 atIndex:2]; [enc setBytes:&ca length:sizeof(ca) atIndex:3];
        dispatch(MTLSizeMake((pa.n * (DL + SHH) + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.moe_combine");
        gemm(b.moe_out, pZ, 0, DL + SHH, pY, 0, D, pa.n, D, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_moe");
        barrier("p.moe_out");
    }

    // The whole chunk. nll: also the teacher-forcing loss of every position (targets toks[start + 1 ..]).
    void encode_prefill_chunk(uint32_t start, uint32_t n, bool nll) {
        PArgs pa{start, n, 0, 0};
        pkern("p_embed", "p_embed");
        [enc setBuffer:toks offset:0 atIndex:0]; [enc setBuffer:emb offset:0 atIndex:1];
        [enc setBuffer:pX offset:0 atIndex:2]; [enc setBuffer:(emb_norm_w ? emb_norm_w : dummy) offset:0 atIndex:3];
        [enc setBytes:&pa length:sizeof(pa) atIndex:4];
        dispatch(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.embed");
        auto it0 = eng_at.find(0);
        if (it0 != eng_at.end()) p_engram(engrams[it0->second], pa);
        p_pre(0, true, pa);
        for (int i = 0; i < NL; i++) {
            p_attention(i, pa);
            p_post(pa);
            p_pre(i, false, pa);
            p_ffn(i, pa);
            p_post(pa);
            if (i + 1 < NL) {
                auto it = eng_at.find(i + 1);
                if (it != eng_at.end()) p_engram(engrams[it->second], pa);
                p_pre(i + 1, true, pa);
            }
        }
        // final norm: the last token into xin (for the head), or (nll) every token into pXin
        pkern("p_gates_read", "p_final");
        PArgs fa{start, n, 0, 0};
        uint32_t i0 = nll ? 0 : n - 1;
        [enc setBuffer:pX offset:0 atIndex:0]; [enc setBuffer:pT offset:0 atIndex:1];
        [enc setBuffer:dummy offset:0 atIndex:2]; [enc setBuffer:final_norm offset:0 atIndex:3];
        [enc setBuffer:pG offset:0 atIndex:4]; [enc setBuffer:(nll ? pXin : xin) offset:0 atIndex:5];
        [enc setBytes:&fa length:sizeof(fa) atIndex:6]; [enc setBytes:&i0 length:4 atIndex:7];
        dispatch(MTLSizeMake(nll ? n : 1, 1, 1), MTLSizeMake(D, 1, 1));
        barrier("p.final");
        if (!nll) return;
        const Mat &hm = head_rescore ? head_f16 : head;
        for (uint32_t v0 = 0; v0 < (uint32_t)V; v0 += NLL_SLICE) {
            uint32_t cols = std::min<uint32_t>(NLL_SLICE, V - v0);
            gemm(hm, pXin, 0, D, pLog, 0, NLL_SLICE, n, cols, GM_PLAIN, nil, nil, 0, 0, 1, nullptr, "p_nll", 0, 0, v0);
            barrier("p.nll_head");
            pkern("p_nll_acc", "p_nll");
            PArgs la{start, n, NLL_SLICE, v0};
            [enc setBuffer:pLog offset:0 atIndex:0]; [enc setBuffer:pMx offset:0 atIndex:1];
            [enc setBuffer:pSm offset:0 atIndex:2]; [enc setBuffer:pTg offset:0 atIndex:3];
            [enc setBuffer:toks offset:0 atIndex:4]; [enc setBytes:&la length:sizeof(la) atIndex:5];
            [enc setBytes:&cols length:4 atIndex:6];
            dispatch(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
            barrier("p.nll_acc");
        }
        pkern("p_nll_final", "p_nll");
        [enc setBuffer:pMx offset:0 atIndex:0]; [enc setBuffer:pSm offset:0 atIndex:1];
        [enc setBuffer:pTg offset:0 atIndex:2]; [enc setBuffer:nllb offset:0 atIndex:3];
        [enc setBytes:&pa length:sizeof(pa) atIndex:4];
        dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier("p.nll");
    }

    // Prefill the next n queued tokens (toks[pos .. pos + n)): chunks of pchunk, encoded back to back.
    bool prefill(int n, bool nll) {
        State &s = S();
        if (!prefill_ok) { err = "prefill unsupported: " + prefill_why; return false; }
        if (n <= 0) return true;
        if (s.pos + n > max_ctx) { err = "context overflow"; return false; }
        if (s.pos + n > s.n_prompt) { err = "prefill runs queued (fed) tokens only"; return false; }
        if (nll && s.pos + n >= s.n_prompt) { err = "prefill with nll needs the target after the last token"; return false; }
        prefill_alloc();
        // document start of every position (the prompt is known): the token after <|endoftext|> starts one
        int *doc = (int *)pDocAll.contents, *tk = (int *)toks.contents;
        int d = s.doc_start;
        for (int p = s.pos; p < s.pos + n; p++) {
            doc[p] = d;
            if (doc_eot >= 0 && tk[p] == doc_eot) d = p + 1;
        }
        int start = s.pos;
        std::deque<id<MTLCommandBuffer>> inflight;
        auto retire = [&]() -> bool {
            id<MTLCommandBuffer> cb = inflight.front();
            inflight.pop_front();
            [cb waitUntilCompleted];
            if (cb.error) { err = cb.error.description.UTF8String; return false; }
            return true;
        };
        for (int c0 = 0; c0 < n; c0 += pchunk) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                begin_enc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
                encode_prefill_chunk((uint32_t)(start + c0), (uint32_t)std::min(pchunk, n - c0), nll);
                end_enc();
                enc = nil;
                [cb commit];
                inflight.push_back(cb);
            }
            if ((int)inflight.size() > 2 && !retire()) return false;
        }
        while (!inflight.empty())
            if (!retire()) return false;
        s.pos = start + n;
        if (doc_eot >= 0) s.doc_start = d;
        return true;
    }

    // Microbenchmark: one real stage repeated n times in a warm command buffer (barrier between repeats).
    // Returns microseconds per repeat (GPU span / n). State buffers are mutated; timing only.
    int warm_steps = 64;
    // Wall-clock variant (matches how decode really runs): n_cb command buffers of n repeats each, all queued
    // before waiting. Returns microseconds per repeat. Call right after real decode steps (warm clock).
    double kbench_wall(const std::string &what, int n, int n_cb) {
        @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> last = nil;
        for (int c = 0; c < n_cb; c++) {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            begin_enc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
            for (int k = 0; k < n; k++) { stage_by_name(what); [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
            end_enc();
            [cb commit];
            last = cb;
        }
        enc = nil;
        [last waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / (n * n_cb);
        }
    }

    void stage_by_name(const std::string &what) {
        Block *gb = nullptr, *mb = nullptr, *moe = nullptr, *dense = nullptr;
        for (auto &b : blocks) {
            if (!b.mla && !gb) gb = &b;
            if (b.mla && !mb) mb = &b;
            if (b.moe && !moe) moe = &b;
            if (!b.moe && !dense) dense = &b;
        }
        
            if (what == "gdn_in") gemv(gb->gdn_in, xin, ybuf);
            else if (what == "gdn_step") {
                [enc setComputePipelineState:pso["gdn_step"]];
                [enc setBuffer:ybuf offset:0 atIndex:0]; [enc setBuffer:gb->conv offset:0 atIndex:1];
                [enc setBuffer:gb->S offset:0 atIndex:2]; [enc setBuffer:gb->f1 offset:0 atIndex:3];
                [enc setBuffer:gb->g1 offset:0 atIndex:4]; [enc setBuffer:gb->g1b offset:0 atIndex:5];
                [enc setBuffer:gb->cw offset:0 atIndex:6]; [enc setBuffer:gb->alog offset:0 atIndex:7];
                [enc setBuffer:gb->dtb offset:0 atIndex:8]; [enc setBuffer:gb->onw offset:0 atIndex:9];
                [enc setBuffer:att_o offset:0 atIndex:10]; [enc setBuffer:st offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(gdn_nt, 1, 1)];
            }
            else if (what == "gdn_out") gemv(gb->gdn_out, att_o, xl);
            else if (what == "gdn_out_bnd") out_gemv(gb->gdn_out, att_o, nil, gb->theta_ffn, "x");
            else if (what == "theta_pre") theta_pre(gb->theta_ffn);
            else if (what == "theta_full") theta_full(gb->theta_ffn);
            else if (what == "bnd_fold") bnd_fold(true, gb->prm_ffn, gb->n2);
            else if (what == "bnd_fold_noP") { fold_dbg = 1; bnd_fold(true, gb->prm_ffn, gb->n2); fold_dbg = 0; }
            else if (what == "bnd_fold_nomath") { fold_dbg = 2; bnd_fold(true, gb->prm_ffn, gb->n2); fold_dbg = 0; }
            else if (what == "bnd_fold_neither") { fold_dbg = 3; bnd_fold(true, gb->prm_ffn, gb->n2); fold_dbg = 0; }
            else if (what == "bnd_direct") bnd_fold(false, gb->prm_ffn, gb->n2);
            else if (what == "bnd_old") boundary_(1u | 4u, gb->theta_ffn, gb->prm_ffn, gb->n2, nullptr);
            else if (what == "router") gemv(moe->router, xin, rlog);
            else if (what == "moe_in") gemv(moe->moe_in, xin, moein);
            else if (what == "moe_in+router") { gemv(moe->router, xin, rlog); gemv(moe->moe_in, xin, moein); }
            else if (what == "moe_gu") {
                [enc setComputePipelineState:pso["moe_gate_up_" + fmt_name(moe->gu.fmt)]];
                [enc setBuffer:rlog offset:0 atIndex:0]; [enc setBuffer:moe->qb offset:0 atIndex:1];
                [enc setBuffer:moein offset:0 atIndex:2]; [enc setBuffer:moe->gu.w offset:0 atIndex:3];
                [enc setBuffer:moe->gu.s offset:0 atIndex:4]; [enc setBuffer:act offset:0 atIndex:5];
                [enc setBuffer:sel offset:0 atIndex:6]; [enc setBuffer:st offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake((TOPK * HID + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "moe_dn") {
                [enc setComputePipelineState:pso["moe_down_" + fmt_name(moe->dn.fmt)]];
                [enc setBuffer:sel offset:0 atIndex:0]; [enc setBuffer:act offset:0 atIndex:1];
                [enc setBuffer:moe->dn.w offset:0 atIndex:2]; [enc setBuffer:moe->dn.s offset:0 atIndex:3];
                [enc setBuffer:moein offset:0 atIndex:4]; [enc setBuffer:z offset:0 atIndex:5];
                [enc setBuffer:st offset:0 atIndex:15];
                int ntg = std::max((DL + 7) / 8, (SHH + 255) / 256);
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "moe_out") gemv(moe->moe_out, z, xl);
            else if (what == "mla_in") gemv(mb->mla_in, xin, ybuf);
            else if (what == "mla_oproj") gemv(mb->mla_out, att_o, xl, mb->outb);
            else if (what == "head") {                     // every row exactly (the full path)
                const Mat &hf = head_rescore ? head_f16 : head;
                [enc setComputePipelineState:pso["head_full_" + fmt_name(hf.fmt)]];
                [enc setBuffer:hf.w offset:0 atIndex:0]; [enc setBuffer:hf.s offset:0 atIndex:1];
                [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:logits offset:0 atIndex:3];
                GemvArgs ha{hf.N, hf.K, 0u, 0};
                [enc setBytes:&ha length:sizeof(ha) atIndex:5];
                [enc setBuffer:st offset:0 atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake((hf.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "head_screen") {
                [enc setComputePipelineState:pso["head_screen"]];
                [enc setBuffer:head.w offset:0 atIndex:0]; [enc setBuffer:head.s offset:0 atIndex:1];
                [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:part offset:0 atIndex:4];
                GemvArgs ha{head.N, head.K, 0u, 0};
                [enc setBytes:&ha length:sizeof(ha) atIndex:5];
                [enc setBuffer:st offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_scr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "head_select") {
                [enc setComputePipelineState:pso["head_select"]];
                uint32_t np_ = n_scr, cap = cap_tg;
                [enc setBuffer:part offset:0 atIndex:0]; [enc setBytes:&np_ length:4 atIndex:1];
                [enc setBuffer:cand offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
                [enc setBytes:&cap length:4 atIndex:4];
                uint32_t rows = scr_rows;
                [enc setBuffer:ind offset:0 atIndex:5]; [enc setBytes:&rows length:4 atIndex:6];
                uint32_t nf = (head_f16.N + 7) / 8;
                [enc setBytes:&nf length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            else if (what == "head_rescore") {
                [enc setComputePipelineState:pso["head_rescore"]];
                uint32_t rpt = scr_rows;
                [enc setBuffer:head16 offset:0 atIndex:0]; [enc setBuffer:xin offset:0 atIndex:1];
                [enc setBuffer:cand offset:0 atIndex:2]; [enc setBuffer:res offset:0 atIndex:3];
                [enc setBuffer:st offset:0 atIndex:4]; [enc setBytes:&rpt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cap_tg * scr_rows / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "mla_prep") {
                [enc setComputePipelineState:pso["mla_prep"]];
                [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:ybuf offset:0 atIndex:1];
                [enc setBuffer:mb->kvw offset:0 atIndex:2]; [enc setBuffer:mb->wku offset:0 atIndex:3];
                [enc setBuffer:mb->C offset:0 atIndex:4]; [enc setBuffer:mb->R offset:0 atIndex:5];
                [enc setBuffer:qlat offset:0 atIndex:6]; [enc setBuffer:qr offset:0 atIndex:7];
                [enc setBuffer:qT offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "mla_attn") {
                [enc setComputePipelineState:pso[mla_mma ? "mla_attn_mma" : "mla_attn"]];
                [enc setBuffer:st offset:0 atIndex:0]; [enc setBuffer:mb->C offset:0 atIndex:1];
                [enc setBuffer:mb->R offset:0 atIndex:2]; [enc setBuffer:(mla_mma ? qT : qlat) offset:0 atIndex:3];
                [enc setBuffer:qr offset:0 atIndex:4]; [enc setBuffer:Op offset:0 atIndex:5];
                [enc setBuffer:ML offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nc_mla, 1, 1) threadsPerThreadgroup:MTLSizeMake(mla_mma ? 256 : NH * 32, 1, 1)];
            }
            else if (what == "mla_out") {
                [enc setComputePipelineState:pso["mla_out"]];
                [enc setBuffer:Op offset:0 atIndex:0]; [enc setBuffer:ML offset:0 atIndex:1];
                [enc setBuffer:mb->wvu offset:0 atIndex:2]; [enc setBuffer:ybuf offset:0 atIndex:3];
                [enc setBuffer:att_o offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(NH, (MHD + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else if (what == "nop") { }
            else if (what == "step") encode_step(HEAD_SAMPLE);
            else if (what == "layers") encode_layers();
            else if (what == "sample") {
                [enc setComputePipelineState:pso["sample_final"]];
                uint32_t kd = 0;
                [enc setBuffer:res offset:0 atIndex:0]; [enc setBuffer:cand offset:0 atIndex:1];
                [enc setBuffer:logits offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
                [enc setBuffer:toks offset:0 atIndex:4]; [enc setBytes:&kd length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
            else throw std::runtime_error("kbench: unknown stage " + what);

    }

    double kbench(const std::string &what, int n) {
        @autoreleasepool {
        Block *gb = nullptr, *mb = nullptr, *moe = nullptr, *dense = nullptr;
        for (auto &b : blocks) {
            if (!b.mla && !gb) gb = &b;
            if (b.mla && !mb) mb = &b;
            if (b.moe && !moe) moe = &b;
            if (!b.moe && !dense) dense = &b;
        }
        auto stage = [&]() { stage_by_name(what); };
        // warm-up encoder (~30 ms of real steps: clock up), then the measured encoder, in ONE command
        // buffer, timed with GPU counters sampled at the measured encoder's boundaries.
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in dev.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = 4;
        NSError *e = nil;
        id<MTLCounterSampleBuffer> sb = [dev newCounterSampleBufferWithDescriptor:d error:&e];
        MTLTimestamp c0, g0, c1, g1;
        [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        begin_enc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
        for (int k = 0; k < warm_steps; k++) encode_step(HEAD_SAMPLE);
        end_enc();
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.dispatchType = MTLDispatchTypeConcurrent;
        pd.sampleBufferAttachments[0].sampleBuffer = sb;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
        begin_enc([cb computeCommandEncoderWithDescriptor:pd]);
        for (int k = 0; k < n; k++) { stage(); [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        end_enc();
        enc = nil;
        [cb commit];
        [cb waitUntilCompleted];
        [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
        double ns_per_tick = (double)(c1 - c0) / (double)(g1 - g0);
        NSData *data = [sb resolveCounterRange:NSMakeRange(0, 2)];
        const MTLCounterResultTimestamp *r = (const MTLCounterResultTimestamp *)data.bytes;
        return (double)(r[1].timestamp - r[0].timestamp) * ns_per_tick / 1e3 / n;
        }
    }

    // One decode step with per-stage GPU timestamps. Returns (label, microseconds) per stage, in order.
    bool profile(std::vector<std::pair<std::string, double>> &out) {
        @autoreleasepool {
        if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) { err = "no stage-boundary counters"; return false; }
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in dev.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        if (!ts) { err = "no timestamp counter set"; return false; }
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = 1024;
        NSError *e = nil;
        prof_sb = [dev newCounterSampleBufferWithDescriptor:d error:&e];
        if (!prof_sb) { err = "counter sample buffer failed"; return false; }
        prof_labels.clear();
        MTLTimestamp c0, g0, c1, g1;
        [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
        prof_cb = [queue commandBuffer];
        begin_prof_encoder();
        encode_step(HEAD_SAMPLE);
        end_enc();
        enc = nil;
        [prof_cb commit];
        [prof_cb waitUntilCompleted];
        [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
        double ns_per_gpu = (double)(c1 - c0) / (double)(g1 - g0);
        NSData *data = [prof_sb resolveCounterRange:NSMakeRange(0, 2 * prof_labels.size())];
        const MTLCounterResultTimestamp *r = (const MTLCounterResultTimestamp *)data.bytes;
        out.clear();
        for (size_t k = 0; k < prof_labels.size(); k++)
            out.push_back({prof_labels[k], (double)(r[2 * k + 1].timestamp - r[2 * k].timestamp) * ns_per_gpu / 1e3});
        prof_cb = nil; prof_sb = nil;
        }
        return true;
    }
};

}  // namespace

extern "C" {

// 1 if a Metal device is available (MTLCreateSystemDefaultDevice, or any device when that returns nil over ssh)
int oe_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) d = MTLCopyAllDevices().firstObject;
        return d != nil;
    }
}

void *oe_create(const char *weights, const char *kernels, int max_ctx, int cache_half, char *err, int errlen) {
    Engine *e = new Engine();
    e->cache_half = cache_half != 0;
    bool ok = false;
    try { ok = e->load(weights, kernels, max_ctx); } catch (std::exception &ex) { e->err = ex.what(); }
    if (!ok) {
        if (err && errlen > 0) { strncpy(err, e->err.c_str(), errlen - 1); err[errlen - 1] = 0; }
        delete e;
        return nullptr;
    }
    return e;
}

void oe_destroy(void *h) { delete (Engine *)h; }

void oe_reset(void *h) { ((Engine *)h)->reset(); }

// Write n fixed tokens at positions [at, at + n) (the host tracks the sequence length); they are never
// overwritten by the sampler. Returns at + n (the new number of fixed tokens), or -1 on overflow.
int oe_append(void *h, const int *toks, int n, int at) {
    Engine *e = (Engine *)h;
    State &s = e->S();
    if (at < 0 || at + n > e->max_tok) return -1;
    memcpy((int *)e->toks.contents + at, toks, sizeof(int) * n);
    s.n_prompt = at + n;
    return s.n_prompt;
}

// Sampling settings for the following steps (transformers' order: temperature, top-k, top-p, min-p).
// temperature <= 0: greedy. Returns the sampler mode (0 greedy, 1 temperature only, 2 truncated, 3 full head).
int oe_sampling(void *h, float temp, int top_k, float top_p, float min_p, unsigned seed) {
    Engine *e = (Engine *)h;
    State &s = e->S();
    s.temp = temp; s.seed = seed;
    s.top_k = std::max(top_k, 0); s.top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    s.min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 0.0f;
    if (temp <= 0.0f) s.mode = 0;
    else if (s.top_k == 0 && s.top_p >= 1.0f && s.min_p == 0.0f) s.mode = 1;
    else if (s.top_k == 0 && s.top_p < 1.0f) s.mode = 3;           // top-p over the whole vocabulary: full head
    else s.mode = 2;
    s.use_full = e->head_rescore ? 0 : 1;
    return s.mode;
}

// Stop ids (at most 8; a sampled one ends generation on the GPU) and clear the stopped flag.
int oe_set_stop(void *h, const int *ids, int n) {
    Engine *e = (Engine *)h;
    State &s = e->S();
    if (n > MAX_STOP) return -1;
    s.n_stop = n;
    for (int i = 0; i < n; i++) s.stop_ids[i] = ids[i];
    s.stopped = 0;
    return 0;
}

// n_steps decode steps: the layers on toks[pos], pos += 1, then the head (head_kind 0 none: prompt tokens,
// 1 sample, 2 exact logits). Returns the new pos, or -1 (oe_error).
int oe_run(void *h, int n_steps, int head_kind, int steps_per_cb) {
    Engine *e = (Engine *)h;
    if (!e->run(n_steps, head_kind, steps_per_cb)) return -1;
    return e->S().pos;
}

// The head alone on the current hidden state (after the last processed token): predicts toks[pos].
int oe_head(void *h, int head_kind) {
    Engine *e = (Engine *)h;
    if (!e->run(1, head_kind, 1, false)) return -1;
    return e->S().pos;
}

// [pos, n_prompt, doc_start, stopped, last_tok, n_overflow, n_cand, n_kept, mode, use_full]
void oe_state(void *h, int *out) {
    State &s = ((Engine *)h)->S();
    int v[10] = {s.pos, s.n_prompt, s.doc_start, s.stopped, s.last_tok, s.n_overflow, s.n_cand, s.n_kept, s.mode, s.use_full};
    memcpy(out, v, sizeof(v));
}

int oe_pos(void *h) { return ((Engine *)h)->S().pos; }
int oe_n_prompt(void *h) { return ((Engine *)h)->S().n_prompt; }
int oe_vocab(void *h) { return ((Engine *)h)->V; }
int oe_vocab_text(void *h) { return ((Engine *)h)->VT; }
int oe_max_ctx(void *h) { return ((Engine *)h)->max_ctx; }

void oe_read_tokens(void *h, int *out, int start, int n) {
    Engine *e = (Engine *)h;
    memcpy(out, (int *)e->toks.contents + start, sizeof(int) * n);
}

// nll[start .. start + n) written by HEAD_NLL steps (nll[p] = -log p(toks[p] | toks[< p]))
void oe_read_nll(void *h, float *out, int start, int n) {
    Engine *e = (Engine *)h;
    memcpy(out, (float *)e->nllb.contents + start, sizeof(float) * n);
}

void oe_read_logits(void *h, float *out) {
    Engine *e = (Engine *)h;
    memcpy(out, e->logits.contents, sizeof(float) * e->V);
}

// Profile one decode step: writes up to cap "label\tmicroseconds\n" lines into buf. Returns #stages or -1.
int oe_profile(void *h, char *buf, int cap) {
    Engine *e = (Engine *)h;
    std::vector<std::pair<std::string, double>> out;
    if (!e->profile(out)) return -1;
    std::string s;
    for (auto &p : out) s += p.first + "\t" + std::to_string(p.second) + "\n";
    strncpy(buf, s.c_str(), cap - 1); buf[cap - 1] = 0;
    return (int)out.size();
}

// CPU microseconds to encode one decode step (encoded into a throwaway command buffer, never committed).
double oe_encode_us(void *h, int n) {
    Engine *e = (Engine *)h;
    @autoreleasepool {
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    e->enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < n; k++) e->encode_step(HEAD_SAMPLE);
    auto t1 = std::chrono::steady_clock::now();
    [e->enc endEncoding];
    e->enc = nil;
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
    }
}

double oe_kbench_wall(void *h, const char *what, int n, int n_cb) {
    Engine *e = (Engine *)h;
    try { return e->kbench_wall(what, n, n_cb); } catch (std::exception &ex) { e->err = ex.what(); return -1.0; }
}

// Debug: copy up to n floats of an internal buffer: what = "S" / "conv" (GDN-2 block idx), "C" / "R" (MLA block idx),
// "ring" (Engram idx), "xin". Returns the number copied.
int oe_debug_state(void *h, const char *what, int idx, float *out, int n) {
    Engine *e = (Engine *)h;
    std::string w(what);
    id<MTLBuffer> b = nil;
    if (w == "xin") b = e->xin;
    else if (w == "ring") b = e->engrams.at(idx).ring;
    else {
        Block &bl = e->blocks.at(idx);
        b = w == "S" ? bl.S : w == "conv" ? bl.conv : w == "C" ? bl.C : w == "R" ? bl.R : nil;
    }
    if (!b) return 0;
    size_t m = std::min<size_t>((size_t)n, b.length / 4);
    memcpy(out, b.contents, m * 4);
    return (int)m;
}

// Batched prompt processing: the next n queued tokens (toks[pos .. pos + n), n <= n_prompt - pos) through every
// layer in chunks; flags 1: also nll[p] for every position (teacher forcing; needs the token after the last one).
// Returns the new pos, or -1 (oe_error).
int oe_prefill(void *h, int n, int flags) {
    Engine *e = (Engine *)h;
    bool ok = false;
    try { ok = e->prefill(n, (flags & 1) != 0); } catch (std::exception &ex) { e->err = ex.what(); }
    return ok ? e->S().pos : -1;
}
int oe_prefill_supported(void *h) { return ((Engine *)h)->prefill_ok ? 1 : 0; }
int oe_prefill_chunk(void *h, int chunk) {
    Engine *e = (Engine *)h;
    if (chunk > 0 && !e->pbuf) e->pchunk = chunk;
    return e->pchunk;
}

// Debug / unit test of the prefill GEMM on a matrix of the weight file: Y[M, n_out] = X[M, K] . W^T (mode as
// GemmMode; GM_GLU: n_out = W rows / 2). Runs `reps` times; returns microseconds per run (GPU time), -1 on error.
double oe_debug_gemm(void *h, const char *mat, const float *X, int M, float *Y, int mode, int reps) {
    Engine *e = (Engine *)h;
    @autoreleasepool {
    try {
        Mat m = e->M(mat);
        uint32_t n_out = mode == GM_GLU ? m.N / 2 : m.N;
        id<MTLBuffer> xb = [e->dev newBufferWithBytes:X length:(size_t)M * m.K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [e->dev newBufferWithLength:(size_t)M * n_out * 4 options:MTLResourceStorageModeShared];
        double best = 1e30;
        for (int r = 0; r < std::max(reps, 1); r++) {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            e->enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            e->gemm(m, xb, 0, m.K, yb, 0, n_out, (uint32_t)M, n_out, (uint32_t)mode);
            [e->enc endEncoding];
            e->enc = nil;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { e->err = cb.error.description.UTF8String; return -1.0; }
            best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        memcpy(Y, yb.contents, (size_t)M * n_out * 4);
        return best;
    } catch (std::exception &ex) { e->err = ex.what(); return -1.0; }
    }
}

double oe_kbench(void *h, const char *what, int n) {
    Engine *e = (Engine *)h;
    try { return e->kbench(what, n); } catch (std::exception &ex) { e->err = ex.what(); return -1.0; }
}

// GPU time of the last oe_run: busy = sum of command-buffer execution times, span = first start to last end.
double oe_gpu_busy(void *h) { return ((Engine *)h)->last_gpu_busy; }
double oe_gpu_span(void *h) { return ((Engine *)h)->last_gpu_span; }

// Timing ablation: comma-separated dispatch categories to drop (empty string: none).
void oe_set_skip(void *h, const char *cats) {
    Engine *e = (Engine *)h;
    e->skips.clear();
    std::string all(cats ? cats : ""), item;
    for (char c : all + ",") { if (c == ',') { if (!item.empty()) e->skips.insert(item); item.clear(); } else item += c; }
}

const char *oe_error(void *h) { return ((Engine *)h)->err.c_str(); }

}  // extern "C"
