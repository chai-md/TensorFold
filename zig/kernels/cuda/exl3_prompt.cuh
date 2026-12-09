// Common EXL3 prompt helpers, after @BobClawblaw (#976) and MiaAI-Lab (Apache-2.0, patches 0004 and 0009).
#pragma once
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
namespace tf_exl3_prompt {
using namespace tf_exl3;
// One mcg tile of K2 half-bits a value (8: 4 bits, 6: 3 bits) from shared memory into this lane's B fragments.
template <int K2>
__device__ __forceinline__ void decode_tile_p(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t w[lane_words<K2>()];
    int word, offset;
    lane_start<K2>(lane, word, offset);
    for (int i = 0; i < lane_words<K2>(); ++i) w[i] = tile[(word + i) % tile_words<K2>()];
    decode_lane<K2, CB_MCG>(w, lane, b0, b1);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    tf_common::cp16z(dst, src, valid);
}
using tf_common::cp_commit;
using tf_common::cp_wait;
using qmm_frag::ldmatrix4;
}
namespace tf_exl3_prompt {

constexpr int TPM = 64, TNW = 8, TMT = 16 / TNW, TNB = TPM / 8, TT = TNW * 32, TPH = TPM / 2;
constexpr int TBK = 32, TKT = TBK / 16, TSTAGES = 3, TXS = TBK + 8;
template <int K2>
constexpr int twords() { return 16 * TKT * tile_words<K2>(); }   // a stage's weight words: 16 tiles by TKT
constexpr int GU_ES = 128 + 4, DN_ES = 256 + 4;                        // the epilogue sums' row strides (floats)
template <int XR, int K2>
constexpr int tstage_halves() { return XR * TXS + 2 * twords<K2>(); }
template <int K2>
constexpr int tsmem_bytes() {
    const int gu = TSTAGES * tstage_halves<2 * TPM, K2>() * 2;   // gate and up rows apart (no shared rotation)
    const int ep = 2 * TPH * GU_ES * 4, dn = TPH * DN_ES * 4;
    return gu > ep ? (gu > dn ? gu : dn) : (ep > dn ? ep : dn);
}

// Which (matrix, weight tile) warp-tile q (0..15) of column block cb is.
template <int MATS>
__device__ __forceinline__ void ttile(int q, int cb, int& mat, int& nt) {
    mat = MATS == 2 ? q >> 3 : 0;
    nt = MATS == 2 ? cb * 8 + (q & 7) : cb * 16 + q;
}

// Main loop: acc[i][nb] = warp tile i x members nb * 8 .. + 7 over K; XR rows a stage (TPM if X0 == X1, else 2 TPM).
template <int MATS, int XR, int K2>
__device__ __forceinline__ void tmain(const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ tp0,
        const uint64_t* __restrict__ tp1, const int* rows_sh, int cnt, int e, int K, int NTILES, int cb, int xdiv,
        half* stage, float (&acc)[TMT][TNB][4]) {
    constexpr int SH = tstage_halves<XR, K2>();
    constexpr int TW = tile_words<K2>(), PIECES = TW / 4;   // a tile's 32-bit words and 16-byte pieces
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt_unused;
    ttile<MATS>(warp * TMT, cb, mat, nt_unused);
    const int chunks = K / TBK;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(tp1[e]);
    const int nblocks = (cnt + 15) >> 4;   // 16-member blocks in use
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk % TSTAGES) * SH;
        const int k0 = chunk * TBK;
        for (int idx = threadIdx.x; idx < XR * (TBK / 8); idx += TT) {
            const int m = idx / (TPM * (TBK / 8)), rem = idx % (TPM * (TBK / 8)), i = rem / (TBK / 8), j = rem % (TBK / 8);
            if (i >= nblocks * 16) continue;   // a 16-member block without a member: never read
            const int r = rows_sh[i];
            const half* src = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + k0 + j * 8;
            cp_async16(dst + ((size_t)m * TPM + i) * TXS + j * 8, src, r >= 0);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (size_t)XR * TXS);
        for (int idx = threadIdx.x; idx < 16 * TKT * PIECES; idx += TT) {   // 16-byte pieces of the tiles' words
            const int q = idx / (TKT * PIECES), kk = (idx / PIECES) % TKT, part = idx % PIECES;
            int wm, nt;
            ttile<MATS>(q, cb, wm, nt);
            const uint32_t* src = (wm ? T1 : T0) + (((size_t)chunk * TKT + kk) * NTILES + nt) * TW + part * 4;
            cp_async16(wdst + ((size_t)q * TKT + kk) * TW + part * 4, src, true);
        }
    };
#pragma unroll
    for (int c = 0; c < TSTAGES - 1; ++c) {
        if (c < chunks) load(c);
        cp_commit();
    }
    for (int c = 0; c < chunks; ++c) {
        cp_wait<TSTAGES - 2>();
        __syncthreads();
        if (c + TSTAGES - 1 < chunks) load(c + TSTAGES - 1);
        cp_commit();
        const half* base = stage + (size_t)(c % TSTAGES) * SH;
        const half* xs = base + (size_t)(XR == TPM ? 0 : mat) * TPM * TXS;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (size_t)XR * TXS);
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            uint32_t a[TMT][4];
#pragma unroll
            for (int i = 0; i < TMT; ++i) {
                uint32_t b0[2], b1[2];
                decode_tile_p<K2>(ws + ((size_t)(warp * TMT + i) * TKT + kk) * TW, lane, b0, b1);
                a[i][0] = b0[0]; a[i][1] = b1[0]; a[i][2] = b0[1]; a[i][3] = b1[1];
            }
#pragma unroll
            for (int jb = 0; jb < TPM / 16; ++jb) {
                if (jb < nblocks) {
                    uint32_t r[4];
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    ldmatrix4(r, xs + (size_t)row * TXS + kk * 16 + ((lane >> 3) & 1) * 8);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < TMT; ++i) {
                        mma16816(acc[i][2 * jb], a[i], bl);
                        mma16816(acc[i][2 * jb + 1], a[i], bh);
                    }
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();   // the stages become the epilogue's sums
}

// acc (members TPH * hf .. + TPH - 1) -> E[member - TPH * hf][col] fp32, row stride ES; col0: first tile's column.
__device__ __forceinline__ void tspill(float* E, int ES, int col0, const float (&acc)[TMT][TNB][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
            E[(size_t)tok * ES + col] = acc[i][nb][0];
            E[(size_t)(tok + 1) * ES + col] = acc[i][nb][1];
            E[(size_t)tok * ES + col + 8] = acc[i][nb][2];
            E[(size_t)(tok + 1) * ES + col + 8] = acc[i][nb][3];
        }
}

template <int XR, int K2>
__device__ __forceinline__ void tgateup(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd,
        int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][TNB][4];
    tmain<2, XR, K2>(Xg, Xu, Tg, Tu, rows_sh, cnt, e, K, N >> 4, cb, xdiv, reinterpret_cast<half*>(smem_raw), acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    ttile<2>(warp * TMT, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
    const int n = cb * 128 + 4 * lane;
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();   // the first half's rows are read
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = Eg[(size_t)i * GU_ES + 4 * lane + j];
                uv[j] = Eg[(size_t)(TPH + i) * GU_ES + 4 * lane + j];
            }
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]);
                float uu = uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]);
                if (act_mode == 0) { gg = bf16r(gg); uu = bf16r(uu); }
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = gg / (1.f + expf(-gg));
                if (act_mode == 0) act = bf16r(act);
                act *= uu;
                if (act_mode == 0) act = bf16r(act);
                v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
            }
            fwht128(v, lane);
            half* o = xd + (size_t)p * N + n;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
        }
    }
}

// The main loop (exl3p, ported from 1.3.5 / K12, patches/aevonix/0073): the same items, blocks, B fragments and fp32
// chains as the baseline loop above (each output one chain of mma.m16n8k16 over the ascending k tiles from zero), fed
// differently:
//  - compiled for the item's NBA 8-member column blocks (1..8): one basic block a k tile, no predicate, no mma on a
//    column block without a member and no member-row load nobody reads;
//  - two decoded A fragment sets: the next k tile's trellis decode issues among the current k tile's mma, across the
//    stage barrier too (stage c + 1 is waited for at the top of stage c, so PS stages hold PS - 2 in flight);
//  - each thread's cp.async source and destination worked out once an item, not once a stage;
//  - the mcg mask in a register (mcg2), and 4-bit tiles decoded from the lane's word and its neighbour's in fewer steps
//    (decode_a8: decode_lane<8>'s states, so its values).
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm2(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void cp16s(uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
// decode2<CB_MCG>(s0, s1) with each (x & 0x8FFF8FFF) ^ 0x3B603B60 one LOP3 on a mask register the compiler keeps (for
// the C++ and/xor it re-creates an immediate before every LOP3); the same bits.
__device__ __forceinline__ uint32_t mcg2(uint32_t s0, uint32_t s1) {
    const uint32_t m = 0x8FFF8FFFu;
    uint32_t x0, x1;
    asm("lop3.b32 %0, %1, %2, 0x3B603B60, 0x6a;\n" : "=r"(x0) : "r"(s0 * 0xCBAC1FEDu), "r"(m));
    asm("lop3.b32 %0, %1, %2, 0x3B603B60, 0x6a;\n" : "=r"(x1) : "r"(s1 * 0xCBAC1FEDu), "r"(m));
    const uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&r);
}
// A 4-bit tile's A fragment for this lane from its word w and the word of lane - 1, p: lane_states<8>'s eight states
// (s0 = p:w bits 43..28, s1 = 39..24, s2 = 35..20, s3 = w 31..16, s4 = 27..12, s5 = 23..8, s6 = 19..4, s7 = 15..0) in
// fewer shifts, in decode_tile_p's A order {b0[0], b1[0], b0[1], b1[1]}.
__device__ __forceinline__ void decode_a8(uint32_t w, uint32_t p, uint32_t (&a)[4]) {
    const uint32_t s = __funnelshift_r(w, p, 20), t = w >> 4;
    a[0] = mcg2(__byte_perm(s, 0u, 0x4421), (s >> 4) & 0xffffu);
    a[1] = mcg2(__byte_perm(t, 0u, 0x4421), __byte_perm(w, 0u, 0x4421));
    a[2] = mcg2(s & 0xffffu, w >> 16);
    a[3] = mcg2(__byte_perm(t, 0u, 0x4410), w & 0xffffu);
}
// Any width's tile from the lane's words: decode_lane<K2, CB_MCG>'s values, in A order.
template <int K2>
__device__ __forceinline__ void decode_ag(const uint32_t (&w)[lane_words<K2>()], int lane, uint32_t (&a)[4]) {
    uint32_t s[8];
    lane_states<K2>(w, lane, s);
    a[0] = mcg2(s[0], s[1]);
    a[1] = mcg2(s[4], s[5]);
    a[2] = mcg2(s[2], s[3]);
    a[3] = mcg2(s[6], s[7]);
}

// fwht128 with each cross-lane butterfly one FFMA, fmaf(s, v, o), s = +1 in the lower lane (o + v) and -1 in the upper
// (o - v): s v is exact, so the FFMA rounds o + v or o - v once, as the add does (fwht128 compiles to an FSEL of -v
// and an FADD; after the Python recipe's K12). The same butterflies in the same order, the same bits.
__device__ __forceinline__ void fwht128f(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float sg = (lane & m) ? -1.f : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = fmaf(sg, v[j], o);
        }
    }
}

// This thread's cp.async pieces of a stage, fixed for an item: member-row pieces (rows past the item's NBA blocks are
// not loaded, rows past its count are zeros) and trellis word pieces.
template <int MATS, int XR, int K2, int NBA>
struct TLoads {
    static constexpr int TW = tile_words<K2>(), PIECES = TW / 4;
    static constexpr int XPIECES = XR * (TBK / 8), XPT = (XPIECES + TT - 1) / TT;
    static constexpr int WPIECES = 16 * TKT * PIECES, WPT = (WPIECES + TT - 1) / TT;
    const half* xs[XPT];
    uint32_t xd[XPT];
    int xn[XPT];
    bool xon[XPT];
    const uint32_t* ws[WPT];
    uint32_t wd[WPT];
    bool won[WPT];
    size_t wstep;
    __device__ __forceinline__ void init(const half* X0, const half* X1, const uint32_t* T0, const uint32_t* T1, const int* rows_sh,
            int K, int NTILES, int cb, int xdiv, uint32_t sbase) {
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int idx = (int)threadIdx.x + j * TT;
            const int m = idx / (TPM * (TBK / 8)), rem = idx % (TPM * (TBK / 8)), i = rem / (TBK / 8), part = rem % (TBK / 8);
            const bool in = idx < XPIECES;
            const int r = in ? rows_sh[i] : -1;
            xs[j] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + part * 8;
            xn[j] = r >= 0 ? 16 : 0;
            xon[j] = in && i < NBA * 8;
            xd[j] = sbase + (uint32_t)(((m * TPM + i) * TXS + part * 8) * 2);
        }
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int idx = (int)threadIdx.x + j * TT;
            won[j] = idx < WPIECES;
            const int q = won[j] ? idx / (TKT * PIECES) : 0, kk = (idx / PIECES) % TKT, part = idx % PIECES;
            int wm, nt;
            ttile<MATS>(q, cb, wm, nt);
            ws[j] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
            wd[j] = sbase + (uint32_t)(XR * TXS * 2 + ((q * TKT + kk) * TW + part * 4) * 4);
        }
        wstep = (size_t)TKT * NTILES * TW;
    }
    __device__ __forceinline__ void issue(int c, uint32_t off) const {
#pragma unroll
        for (int j = 0; j < XPT; ++j)
            if (xon[j]) cp16s(xd[j] + off, xs[j] + (size_t)c * TBK, xn[j]);
#pragma unroll
        for (int j = 0; j < WPT; ++j)
            if (won[j]) cp16s(wd[j] + off, ws[j] + (size_t)c * wstep, 16);
    }
};

// Main loop (exl3p): acc[i][nb] = warp tile i x members nb * 8 .. + 7 over K, nb < NBA; XR rows a stage (TPM if X0 == X1,
// else 2 TPM); PS stages (4 fit tsmem_bytes at XR = TPM, 3 at 2 TPM).
template <int MATS, int XR, int K2, int NBA, int PS>
__device__ __forceinline__ void tmain_exl3p(const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ tp0,
        const uint64_t* __restrict__ tp1, const int* rows_sh, int e, int K, int NTILES, int cb, int xdiv, unsigned char* smem,
        float (&acc)[TMT][NBA][4]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    constexpr int SB = tstage_halves<XR, K2>() * 2, TB = TW * 4;   // a stage's bytes, a tile's bytes
    static_assert(PS >= 3 && PS * SB <= tsmem_bytes<K2>(), "a stage of lookahead in the kernel's shared buffer");
    static_assert(TKT % 2 == 0, "two A fragment sets: an even number of k tiles a stage");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt_unused;
    ttile<MATS>(warp * TMT, cb, mat, nt_unused);
    const int chunks = K / TBK;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(tp1[e]);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < NBA; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;
    TLoads<MATS, XR, K2, NBA> ld;
    ld.init(X0, X1, T0, T1, rows_sh, K, NTILES, cb, xdiv, sbase);
#pragma unroll
    for (int s = 0; s < PS - 1; ++s) {
        if (s < chunks) ld.issue(s, (uint32_t)(s * SB));
        cp_commit();
    }
    // ldmatrix rows (members) and columns (k) of this lane; this warp's first tile; the lane's words in a tile
    const uint32_t xlane = (uint32_t)((((XR == TPM ? 0 : mat * TPM) + (lane & 7) + ((lane >> 4) & 1) * 8) * TXS + ((lane >> 3) & 1) * 8) * 2);
    const uint32_t wwarp = (uint32_t)(XR * TXS * 2 + warp * TMT * TKT * TB);
    uint32_t wo[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int i = 0; i < LW; ++i) wo[i] = (uint32_t)(((word + i) % TW) * 4);
    }
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        uint32_t w[LW];
#pragma unroll
        for (int i = 0; i < LW; ++i) w[i] = lds32(tile + wo[i]);
        if constexpr (K2 == 8) decode_a8(w[1], w[0], a);   // lane_start<8>: the words of lane - 1 and lane
        else decode_ag<K2>(w, lane, a);
    };
    cp_wait<PS - 2>();
    __syncthreads();   // stage 0
    uint32_t A[2][TMT][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i) decode(sbase + wwarp + (uint32_t)(i * TKT * TB), A[0][i]);
    uint32_t sc = sbase, sn = sbase + SB;   // this stage's and the next stage's buffers
    uint32_t fill = (uint32_t)((PS - 1) * SB);   // the buffer the next load goes to (an offset)
    for (int c = 0; c < chunks; ++c) {
        cp_wait<PS - 3>();   // stage c + 1 landed: its first k tile decodes in this stage
        __syncthreads();     // and every warp is past stage c - 1, whose buffer the load below takes
        if (c + PS - 1 < chunks) ld.issue(c + PS - 1, fill);
        cp_commit();
        fill = fill + SB == (uint32_t)(PS * SB) ? 0u : fill + SB;
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            const uint32_t src = kk + 1 < TKT ? sc + (uint32_t)((kk + 1) * TB) : sn;   // the next k tile's words
#pragma unroll
            for (int i = 0; i < TMT; ++i) decode(src + wwarp + (uint32_t)(i * TKT * TB), A[nxt][i]);
            const uint32_t xk = sc + xlane + (uint32_t)(kk * 32);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * TXS * 2);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm4(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < TMT; ++i) {
                        mma16816(acc[i][2 * jp], A[cur][i], bl);
                        mma16816(acc[i][2 * jp + 1], A[cur][i], bh);
                    }
                } else {
                    uint32_t r[2];
                    ldsm2(r, xa);
#pragma unroll
                    for (int i = 0; i < TMT; ++i) mma16816(acc[i][2 * jp], A[cur][i], r);
                }
            }
        }
        sc = sn;
        sn = sn + SB == sbase + (uint32_t)(PS * SB) ? sbase : sn + SB;
    }
    cp_wait<0>();
    __syncthreads();   // the stages become the epilogue's sums
}

// acc (members TPH * hf .. + TPH - 1 of the NBA blocks) -> E[member - TPH * hf][col] fp32, row stride ES; col0: first
// tile's column. Blocks past NBA hold no member and are not written (the epilogue reads members below the count).
template <int NBA>
__device__ __forceinline__ void tspill_exl3p(float* E, int ES, int col0, const float (&acc)[TMT][NBA][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            if (nb < NBA) {
                const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
                E[(size_t)tok * ES + col] = acc[i][nb][0];
                E[(size_t)(tok + 1) * ES + col] = acc[i][nb][1];
                E[(size_t)tok * ES + col + 8] = acc[i][nb][2];
                E[(size_t)(tok + 1) * ES + col + 8] = acc[i][nb][3];
            }
        }
}

// The item's 8-member column blocks: the main loop and epilogue compiled for each count (an item has 1 to TPM members).
#define TF_EXL3_PROMPT_NBA(cnt, CALL)            \
    switch (((cnt) + 7) >> 3) {                  \
        case 1: CALL(1); break;                  \
        case 2: CALL(2); break;                  \
        case 3: CALL(3); break;                  \
        case 4: CALL(4); break;                  \
        case 5: CALL(5); break;                  \
        case 6: CALL(6); break;                  \
        case 7: CALL(7); break;                  \
        default: CALL(8); break;                 \
    }

template <int XR, int K2, int NBA>
__device__ __forceinline__ void tgateup_n(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, const int* rows_sh, int cb, int e,
        int cnt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][NBA][4];
    tmain_exl3p<2, XR, K2, NBA, XR == TPM ? 4 : 3>(Xg, Xu, Tg, Tu, rows_sh, e, K, N >> 4, cb, xdiv, smem_raw, acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    ttile<2>(warp * TMT, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
    const int n = cb * 128 + 4 * lane;
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();   // the first half's rows are read
        tspill_exl3p<NBA>(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = Eg[(size_t)i * GU_ES + 4 * lane + j];
                uv[j] = Eg[(size_t)(TPH + i) * GU_ES + 4 * lane + j];
            }
            fwht128f(gv, lane);
            fwht128f(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]);
                float uu = uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]);
                if (act_mode == 0) { gg = bf16r(gg); uu = bf16r(uu); }
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = gg / (1.f + expf(-gg));
                if (act_mode == 0) act = bf16r(act);
                act *= uu;
                if (act_mode == 0) act = bf16r(act);
                v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
            }
            fwht128f(v, lane);
            // the lane's 4 halves in one 8-byte store (xd rows and n are 8-byte aligned: Kernels.run checks xd)
            const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
            const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o01);
            packed.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = packed;
        }
    }
}

template <int XR, int K2>
__device__ __forceinline__ void tgateup_exl3p(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd,
        int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
#define TF_EXL3_PROMPT_GU(NBA) \
    tgateup_n<XR, K2, NBA>(Xg, Xu, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh, cb, e, cnt)
    TF_EXL3_PROMPT_NBA(cnt, TF_EXL3_PROMPT_GU)
#undef TF_EXL3_PROMPT_GU
}

// ---------------------------------------------------------------------------------------------------------------
// exl3p_v2 (gated by TF_GLM_EXL3P_V2=1, default 0):
//  - 128-member items (TPM2 = 128), 16 warps (512 threads), 1 weight tile a warp (TMT2 = 1): halves redundant
//    weight reads & trellis decodes on experts with >64 pairs (and across paired 4096-row chunks) while keeping
//    identical 16-warp/SM occupancy and <=128 regs/thread;
//  - 64-byte XOR-swizzled activation SMEM rows (TXS2 = 32 halves, zero padding, zero ldmatrix bank conflicts),
//    fitting PS2 = 4 pipeline stages for both XR = 128 (48 KiB) and XR = 256 (80 KiB) in dynamic shared memory;
//  - coalesced (kk, q, part) weight cp.async loads: contiguous 512-2048 B global bursts instead of NTILES*TW jumps;
//  - loop-invariant vectorized uint2 scale preloads and float4 SMEM epilogue loads.
// Every output element executes the exact same ascending-K mma.m16n8k16 chain, fwht128f, and SwiGLU ops as exl3p.
constexpr int TPM2 = 128, TNW2 = 16, TT2 = TNW2 * 32, TPH2 = 32;
constexpr int TXS2 = TBK;   // 32 halves = 64 bytes (4 x 16-byte XOR-swizzled chunks, zero bank conflicts)
constexpr int PS2 = 4;

template <int XR, int K2>
constexpr int tstage_bytes_v2() {
    return XR * TXS2 * 2 + 16 * TKT * tile_words<K2>() * 4;
}

template <int XR, int K2>
constexpr int tsmem_bytes_v2() {
    const int pipe = PS2 * tstage_bytes_v2<XR, K2>();
    const int ep = 2 * TPH2 * GU_ES * 4;
    const int dn = TPH2 * DN_ES * 4;
    return pipe > ep ? (pipe > dn ? pipe : dn) : (ep > dn ? ep : dn);
}

// Coalesced (kk, q, part) weight loads and XOR-swizzled 64-byte activation loads for 512-thread CTAs.
template <int MATS, int XR, int K2, int NBA>
struct TLoads2 {
    static constexpr int TW = tile_words<K2>(), PIECES = TW / 4;
    static constexpr int XPIECES = XR * (TBK / 8), XPT = (XPIECES + TT2 - 1) / TT2;
    static constexpr int WPIECES = 16 * TKT * PIECES;
    static_assert(WPIECES <= TT2, "512 threads cover one stage's weight pieces in one cp.async");
    const half* xs[XPT];
    uint32_t xd[XPT];
    int xn[XPT];
    bool xon[XPT];
    const uint32_t* ws;
    uint32_t wd;
    bool won;
    size_t wstep;
    __device__ __forceinline__ void init(const half* X0, const half* X1, const uint32_t* T0, const uint32_t* T1, const int* rows_sh,
            int K, int NTILES, int cb, int xdiv, uint32_t sbase) {
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int idx = (int)threadIdx.x + j * TT2;
            const int m = idx / (TPM2 * (TBK / 8)), rem = idx % (TPM2 * (TBK / 8)), i = rem / (TBK / 8), part = rem % (TBK / 8);
            const bool in = idx < XPIECES;
            const int r = in ? rows_sh[i] : -1;
            xs[j] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + part * 8;
            xn[j] = r >= 0 ? 16 : 0;
            xon[j] = in && i < NBA * 8;
            const int spart = part ^ ((i >> 1) & 3);
            xd[j] = sbase + (uint32_t)((m * TPM2 + i) * (TXS2 * 2) + spart * 16);
        }
        const int idx = (int)threadIdx.x;
        won = idx < WPIECES;
        const int kk = won ? idx / (16 * PIECES) : 0;
        const int wrem = won ? idx % (16 * PIECES) : 0;
        const int q = wrem / PIECES, part = wrem % PIECES;
        int wm, nt;
        ttile<MATS>(q, cb, wm, nt);
        ws = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
        wd = sbase + (uint32_t)(XR * TXS2 * 2 + ((kk * 16 + q) * TW + part * 4) * 4);
        wstep = (size_t)TKT * NTILES * TW;
    }
    __device__ __forceinline__ void issue(int c, uint32_t off) const {
#pragma unroll
        for (int j = 0; j < XPT; ++j)
            if (xon[j]) cp16s(xd[j] + off, xs[j] + (size_t)c * TBK, xn[j]);
        if (won) cp16s(wd + off, ws + (size_t)c * wstep, 16);
    }
};

template <int MATS, int XR, int K2, int NBA>
__device__ __forceinline__ void tmain_exl3p2(const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ tp0,
        const uint64_t* __restrict__ tp1, const int* rows_sh, int e, int K, int NTILES, int cb, int xdiv, unsigned char* smem,
        float (&acc)[NBA][4]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    constexpr int SB = tstage_bytes_v2<XR, K2>(), TB = TW * 4;
    static_assert(TKT == 2, "two A fragment sets for two k tiles a stage");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt_unused;
    ttile<MATS>(warp, cb, mat, nt_unused);
    const int chunks = K / TBK;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(tp1[e]);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
#pragma unroll
    for (int j = 0; j < NBA; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
    TLoads2<MATS, XR, K2, NBA> ld;
    ld.init(X0, X1, T0, T1, rows_sh, K, NTILES, cb, xdiv, sbase);
#pragma unroll
    for (int s = 0; s < PS2 - 1; ++s) {
        if (s < chunks) ld.issue(s, (uint32_t)(s * SB));
        cp_commit();
    }
    // XOR-swizzled ldmatrix offsets for kk = 0 and kk = 1 (jp * 16 is a multiple of 8, so swizzle is jp-invariant).
    const int lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int sw = (lrow >> 1) & 3;
    const int ch0 = ((lane >> 3) & 1) ^ sw;
    const int ch1 = ch0 ^ 2;
    const uint32_t xbase = (uint32_t)(((XR == TPM2 ? 0 : mat * TPM2) + lrow) * (TXS2 * 2));
    const uint32_t xlane0 = xbase + (uint32_t)(ch0 * 16);
    const uint32_t xlane1 = xbase + (uint32_t)(ch1 * 16);
    const uint32_t wwarp0 = (uint32_t)(XR * TXS2 * 2 + warp * TB);
    const uint32_t wwarp1 = (uint32_t)(XR * TXS2 * 2 + (16 + warp) * TB);
    uint32_t wo[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int i = 0; i < LW; ++i) wo[i] = (uint32_t)(((word + i) % TW) * 4);
    }
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        uint32_t w[LW];
#pragma unroll
        for (int i = 0; i < LW; ++i) w[i] = lds32(tile + wo[i]);
        if constexpr (K2 == 8) decode_a8(w[1], w[0], a);
        else decode_ag<K2>(w, lane, a);
    };
    cp_wait<PS2 - 2>();
    __syncthreads();   // stage 0
    uint32_t A[2][4];
    decode(sbase + wwarp0, A[0]);
    uint32_t sc = sbase, sn = sbase + SB;
    uint32_t fill = (uint32_t)((PS2 - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_wait<PS2 - 3>();   // stage c + 1 landed (2 stages remain in flight)
        __syncthreads();
        if (c + PS2 - 1 < chunks) ld.issue(c + PS2 - 1, fill);
        cp_commit();
        fill = fill + SB == (uint32_t)(PS2 * SB) ? 0u : fill + SB;
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            decode((kk == 0 ? sc + wwarp1 : sn + wwarp0), A[nxt]);
            const uint32_t xk = sc + (kk == 0 ? xlane0 : xlane1);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * TXS2 * 2);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm4(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
                    mma16816(acc[2 * jp], A[cur], bl);
                    mma16816(acc[2 * jp + 1], A[cur], bh);
                } else {
                    uint32_t r[2];
                    ldsm2(r, xa);
                    mma16816(acc[2 * jp], A[cur], r);
                }
            }
        }
        sc = sn;
        sn = sn + SB == sbase + (uint32_t)(PS2 * SB) ? sbase : sn + SB;
    }
    cp_wait<0>();
    __syncthreads();
}

template <int NBA>
__device__ __forceinline__ void tspill_exl3p2(float* E, int ES, int col0, const float (&acc)[NBA][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int q = 0; q < TPH2 / 8; ++q) {
        const int nb = hf * (TPH2 / 8) + q;
        if (nb < NBA) {
            const int tok = q * 8 + 2 * t, col = col0 + g;
            E[(size_t)tok * ES + col] = acc[nb][0];
            E[(size_t)(tok + 1) * ES + col] = acc[nb][1];
            E[(size_t)tok * ES + col + 8] = acc[nb][2];
            E[(size_t)(tok + 1) * ES + col + 8] = acc[nb][3];
        }
    }
}

__device__ __forceinline__ void load_half4_f32(const half* p, float (&out)[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const half2 h0 = *reinterpret_cast<const half2*>(&v.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&v.y);
    out[0] = __low2float(h0);
    out[1] = __high2float(h0);
    out[2] = __low2float(h1);
    out[3] = __high2float(h1);
}

// Exact NBA for 1..64 members (1..8), 16-member ldsm4-only buckets for 65..128 (10, 12, 14, 16).
#define TF_EXL3_PROMPT_NBA2(cnt, CALL)           \
    switch (((cnt) + 7) >> 3) {                  \
        case 1: CALL(1); break;                  \
        case 2: CALL(2); break;                  \
        case 3: CALL(3); break;                  \
        case 4: CALL(4); break;                  \
        case 5: CALL(5); break;                  \
        case 6: CALL(6); break;                  \
        case 7: CALL(7); break;                  \
        case 8: CALL(8); break;                  \
        case 9:                                  \
        case 10: CALL(10); break;                \
        case 11:                                 \
        case 12: CALL(12); break;                \
        case 13:                                 \
        case 14: CALL(14); break;                \
        default: CALL(16); break;                \
    }

template <int XR, int K2, int NBA>
__device__ __forceinline__ void tgateup_v2_n(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, const int* rows_sh, int cb, int e,
        int cnt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[NBA][4];
    tmain_exl3p2<2, XR, K2, NBA>(Xg, Xu, Tg, Tu, rows_sh, e, K, N >> 4, cb, xdiv, smem_raw, acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    ttile<2>(warp, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
    const int n = cb * 128 + 4 * lane;
    float sg[4], su[4], sd[4];
    load_half4_f32(svh_g + (size_t)e * N + n, sg);
    load_half4_f32(svh_u + (size_t)e * N + n, su);
    load_half4_f32(suh_d + (size_t)e * N + n, sd);
    for (int hf = 0; hf < 4 && hf * TPH2 < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill_exl3p2<NBA>(Eg + (size_t)mat * TPH2 * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < TPH2 && hf * TPH2 + i < cnt; i += TNW2) {
            const int p = rows_sh[hf * TPH2 + i];
            const float4 gf = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 uf = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH2 + i) * GU_ES + 4 * lane);
            float gv[4] = {gf.x, gf.y, gf.z, gf.w};
            float uv[4] = {uf.x, uf.y, uf.z, uf.w};
            fwht128f(gv, lane);
            fwht128f(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = gv[j] * HAD_SCALE * sg[j];
                float uu = uv[j] * HAD_SCALE * su[j];
                if (act_mode == 0) { gg = bf16r(gg); uu = bf16r(uu); }
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = gg / (1.f + expf(-gg));
                if (act_mode == 0) act = bf16r(act);
                act *= uu;
                if (act_mode == 0) act = bf16r(act);
                v[j] = act * sd[j];
            }
            fwht128f(v, lane);
            const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
            const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o01);
            packed.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = packed;
        }
    }
}

template <int XR, int K2>
__device__ __forceinline__ void tgateup_exl3p2(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd,
        int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM2) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
#define TF_EXL3_PROMPT_GU2(NBA) \
    tgateup_v2_n<XR, K2, NBA>(Xg, Xu, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh, cb, e, cnt)
    TF_EXL3_PROMPT_NBA2(cnt, TF_EXL3_PROMPT_GU2)
#undef TF_EXL3_PROMPT_GU2
}

template <int K2, bool SHX>
__device__ __forceinline__ void prompt_gu_v2(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM2];
    if constexpr (SHX) {
        tgateup_exl3p2<TPM2, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
    } else {
        tgateup_exl3p2<2 * TPM2, K2>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh);
    }
}

template <int K2, int NBA>
__device__ __forceinline__ void prompt_down_v2_n(const half* __restrict__ Xd, const uint64_t* __restrict__ Td, const half* __restrict__ svh_d,
        float* __restrict__ y, float* __restrict__ y2, int split_p, int K, int D, int slots, int yrow, unsigned char* smem_raw,
        const int* rows_sh, int cb, int e, int cnt, int warp, int lane) {
    float acc[NBA][4];
    tmain_exl3p2<1, TPM2, K2, NBA>(Xd, Xd, Td, Td, rows_sh, e, K, D >> 4, cb, 1, smem_raw, acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    float sd0[4], sd1[4];
    const int n0 = cb * 256 + 4 * lane;
    load_half4_f32(svh_d + (size_t)e * D + n0, sd0);
    load_half4_f32(svh_d + (size_t)e * D + n0 + 128, sd1);
    for (int hf = 0; hf < 4 && hf * TPH2 < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill_exl3p2<NBA>(Ed, DN_ES, warp * 16, acc, hf);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < TPH2 && hf * TPH2 + i < cnt; i += TNW2) {
            const int p = rows_sh[hf * TPH2 + i];
            const bool second = (y2 != nullptr) && (p >= split_p);
            float* y_dst = second ? y2 : y;
            const int lp = second ? (p - split_p) : p;
            const size_t at = (yrow == 0 || yrow == slots) ? (size_t)lp : (size_t)(lp / slots) * yrow + (lp % slots);
            {
                const float4 vf = *reinterpret_cast<const float4*>(Ed + (size_t)i * DN_ES + 4 * lane);
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128f(v, lane);
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * sd0[j];
                *reinterpret_cast<float4*>(y_dst + at * D + n0) = make_float4(o[0], o[1], o[2], o[3]);
            }
            {
                const float4 vf = *reinterpret_cast<const float4*>(Ed + (size_t)i * DN_ES + 128 + 4 * lane);
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128f(v, lane);
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * sd1[j];
                *reinterpret_cast<float4*>(y_dst + at * D + n0 + 128) = make_float4(o[0], o[1], o[2], o[3]);
            }
        }
    }
}

template <int K2>
__device__ __forceinline__ void prompt_down_v2(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, float* __restrict__ y2, int split_p, int K, int D, int skip, int slots, int yrow) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM2];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM2) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#define TF_EXL3_PROMPT_DN2(NBA) \
    prompt_down_v2_n<K2, NBA>(Xd, Td, svh_d, y, y2, split_p, K, D, slots, yrow, smem_raw, rows_sh, cb, e, cnt, warp, lane)
    TF_EXL3_PROMPT_NBA2(cnt, TF_EXL3_PROMPT_DN2)
#undef TF_EXL3_PROMPT_DN2
}

// ---------------------------------------------------------------------------------------------------------------
// exl3p_w80 (gated by TF_GLM_EXL3P_W80=1, default 0):
//  - 80-member items (TPM80 = 80, NBA up to 10) at 8 warps / 256 threads (__launch_bounds__(256, 2)):
//    keeps 2 CTA/SM occupancy on GB10 (<=128 regs/thread, 0 spills, SMEM <= baseline 43,008 B) while eliminating
//    weight re-reads on experts with 65..80 pairs;
//  - 64-byte XOR-swizzled activation SMEM rows (TXS80 = 32 halves, zero padding, zero ldmatrix bank conflicts):
//    PS = 4 stages for XR = 80 (36,864 B at K2=8) and PS = 3 stages for XR = 160 (43,008 B at K2=8, exact baseline);
//  - coalesced (kk, q, part) weight cp.async loads, loop-invariant uint2 scale preloads, float4 SMEM epilogue loads.
// Every output element executes the exact same ascending-K mma.m16n8k16 chain, fwht128f, and SwiGLU ops as exl3p.
constexpr int TPM80 = 80, TPH80 = 32, TXS80 = TBK;

template <int XR, int K2>
constexpr int tstage_bytes_w80() {
    return XR * TXS80 * 2 + 16 * TKT * tile_words<K2>() * 4;
}

template <int XR, int K2, bool IS_DOWN>
constexpr int tsmem_bytes_w80() {
    constexpr int PS = (XR == TPM80) ? 4 : 3;
    const int pipe = PS * tstage_bytes_w80<XR, K2>();
    const int ep = IS_DOWN ? (TPH80 * DN_ES * 4) : (2 * TPH80 * GU_ES * 4);
    return pipe > ep ? pipe : ep;
}

template <int MATS, int XR, int K2, int NBA, int PS>
__device__ __forceinline__ void tmain_exl3p_w80(const half* __restrict__ X0, const half* __restrict__ X1,
        const uint64_t* __restrict__ tp0, const uint64_t* __restrict__ tp1, const int* rows_sh, int e, int K, int NTILES,
        int cb, int xdiv, unsigned char* smem, float (&acc)[TMT][NBA][4]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), PIECES = TW / 4;
    constexpr int SB = tstage_bytes_w80<XR, K2>(), TB = TW * 4;
    constexpr int XPIECES = XR * (TBK / 8), XPT = (XPIECES + TT - 1) / TT;
    constexpr int WPIECES = 16 * TKT * PIECES;
    static_assert(WPIECES <= TT, "256 threads cover one stage's weight pieces in one cp.async");
    static_assert(PS >= 3 && TKT == 2, "lookahead pipeline with two A fragment sets");

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int mat, nt_unused;
    ttile<MATS>(warp * TMT, cb, mat, nt_unused);
    const int chunks = K / TBK;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(tp1[e]);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);

#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < NBA; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const half* xs[XPT];
    uint32_t xd[XR == TPM80 ? 1 : XPT];
    int xn[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) {
        const int idx = tid + j * TT;
        const int m = idx / (TPM80 * (TBK / 8));
        const int rem = idx % (TPM80 * (TBK / 8));
        const int i = rem / (TBK / 8), part = rem % (TBK / 8);
        const bool in = idx < XPIECES && i < NBA * 8;
        const int r = in ? rows_sh[i] : -1;
        xs[j] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + part * 8;
        xn[j] = in ? (r >= 0 ? 16 : 0) : -1;
        if constexpr (XR != TPM80) {
            const int spart = part ^ ((i >> 1) & 3);
            xd[j] = sbase + (uint32_t)((m * TPM80 + i) * (TXS80 * 2) + spart * 16);
        } else if (j == 0) {
            const int spart = part ^ ((i >> 1) & 3);
            xd[0] = sbase + (uint32_t)(i * (TXS80 * 2) + spart * 16);
        }
    }

    const bool won = tid < WPIECES;
    const int wkk = won ? tid / (16 * PIECES) : 0;
    const int wrem = won ? tid % (16 * PIECES) : 0;
    const int wq = wrem / PIECES, wpart = wrem % PIECES;
    int wm, wnt;
    ttile<MATS>(wq, cb, wm, wnt);
    const uint32_t* ws = (wm ? T1 : T0) + ((size_t)wkk * NTILES + wnt) * TW + wpart * 4;
    const uint32_t wd = sbase + (uint32_t)(XR * TXS80 * 2 + ((wkk * 16 + wq) * TW + wpart * 4) * 4);
    const size_t wstep = (size_t)TKT * NTILES * TW;

    auto issue = [&](int c, uint32_t off) {
#pragma unroll
        for (int j = 0; j < XPT; ++j)
            if (xn[j] >= 0) {
                const uint32_t dst = (XR == TPM80) ? (xd[0] + (uint32_t)(j * 4096) + off) : (xd[j] + off);
                cp16s(dst, xs[j] + (size_t)c * TBK, xn[j]);
            }
        if (won) cp16s(wd + off, ws + (size_t)c * wstep, 16);
    };

#pragma unroll
    for (int s = 0; s < PS - 1; ++s) {
        if (s < chunks) issue(s, (uint32_t)(s * SB));
        cp_commit();
    }

    const int lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int sw = (lrow >> 1) & 3;
    const int ch0 = ((lane >> 3) & 1) ^ sw;
    const int ch1 = ch0 ^ 2;
    const uint32_t xbase = (uint32_t)(((XR == TPM80 ? 0 : mat * TPM80) + lrow) * (TXS80 * 2));
    const uint32_t xlane0 = xbase + (uint32_t)(ch0 * 16);
    const uint32_t xlane1 = xbase + (uint32_t)(ch1 * 16);
    const uint32_t wwarp0 = (uint32_t)(XR * TXS80 * 2 + (warp * TMT) * TB);
    const uint32_t wwarp1 = (uint32_t)(XR * TXS80 * 2 + (16 + warp * TMT) * TB);

    uint32_t wo[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int i = 0; i < LW; ++i) wo[i] = (uint32_t)(((word + i) % TW) * 4);
    }
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        uint32_t w[LW];
#pragma unroll
        for (int i = 0; i < LW; ++i) w[i] = lds32(tile + wo[i]);
        if constexpr (K2 == 8) decode_a8(w[1], w[0], a);
        else decode_ag<K2>(w, lane, a);
    };

    cp_wait<PS - 2>();
    __syncthreads();
    uint32_t A[2][TMT][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i) decode(sbase + wwarp0 + (uint32_t)(i * TB), A[0][i]);
    uint32_t sc = sbase, sn = sbase + SB;
    uint32_t fill = (uint32_t)((PS - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_wait<PS - 3>();
        __syncthreads();
        if (c + PS - 1 < chunks) issue(c + PS - 1, fill);
        cp_commit();
        fill = fill + SB == (uint32_t)(PS * SB) ? 0u : fill + SB;
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            const uint32_t src = kk == 0 ? sc + wwarp1 : sn + wwarp0;
#pragma unroll
            for (int i = 0; i < TMT; ++i) decode(src + (uint32_t)(i * TB), A[nxt][i]);
            const uint32_t xk = sc + (kk == 0 ? xlane0 : xlane1);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * TXS80 * 2);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm4(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < TMT; ++i) {
                        mma16816(acc[i][2 * jp], A[cur][i], bl);
                        mma16816(acc[i][2 * jp + 1], A[cur][i], bh);
                    }
                } else {
                    uint32_t r[2];
                    ldsm2(r, xa);
#pragma unroll
                    for (int i = 0; i < TMT; ++i) mma16816(acc[i][2 * jp], A[cur][i], r);
                }
            }
        }
        sc = sn;
        sn = sn + SB == sbase + (uint32_t)(PS * SB) ? sbase : sn + SB;
    }
    cp_wait<0>();
    __syncthreads();
}

template <int NBA>
__device__ __forceinline__ void tspill_exl3p_w80(float* E, int ES, int col0, const float (&acc)[TMT][NBA][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < TPH80 / 8; ++q) {
            const int nb = hf * (TPH80 / 8) + q;
            if (nb < NBA) {
                const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
                E[(size_t)tok * ES + col] = acc[i][nb][0];
                E[(size_t)(tok + 1) * ES + col] = acc[i][nb][1];
                E[(size_t)tok * ES + col + 8] = acc[i][nb][2];
                E[(size_t)(tok + 1) * ES + col + 8] = acc[i][nb][3];
            }
        }
}

#define TF_EXL3_PROMPT_NBA80(cnt, CALL)          \
    switch (((cnt) + 7) >> 3) {                  \
        case 1: CALL(1); break;                  \
        case 2: CALL(2); break;                  \
        case 3: CALL(3); break;                  \
        case 4: CALL(4); break;                  \
        case 5: CALL(5); break;                  \
        case 6: CALL(6); break;                  \
        case 7: CALL(7); break;                  \
        case 8: CALL(8); break;                  \
        case 9: CALL(9); break;                  \
        default: CALL(10); break;                \
    }

template <int XR, int K2, int NBA>
__device__ __forceinline__ void tgateup_w80_n(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int xdiv,
        float limit, int act_mode, unsigned char* smem_raw, const int* rows_sh, int cb, int e, int cnt) {
    constexpr int PS = (XR == TPM80) ? 4 : 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][NBA][4];
    tmain_exl3p_w80<2, XR, K2, NBA, PS>(Xg, Xu, Tg, Tu, rows_sh, e, K, N >> 4, cb, xdiv, smem_raw, acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    ttile<2>(warp * TMT, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
    const int n = cb * 128 + 4 * lane;
    float sg[4], su[4], sd[4];
    load_half4_f32(svh_g + (size_t)e * N + n, sg);
    load_half4_f32(svh_u + (size_t)e * N + n, su);
    load_half4_f32(suh_d + (size_t)e * N + n, sd);
    for (int hf = 0; hf < 3 && hf * TPH80 < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill_exl3p_w80<NBA>(Eg + (size_t)mat * TPH80 * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < TPH80 && hf * TPH80 + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH80 + i];
            const float4 gf = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 uf = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH80 + i) * GU_ES + 4 * lane);
            float gv[4] = {gf.x, gf.y, gf.z, gf.w};
            float uv[4] = {uf.x, uf.y, uf.z, uf.w};
            fwht128f(gv, lane);
            fwht128f(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = gv[j] * HAD_SCALE * sg[j];
                float uu = uv[j] * HAD_SCALE * su[j];
                if (act_mode == 0) { gg = bf16r(gg); uu = bf16r(uu); }
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = gg / (1.f + expf(-gg));
                if (act_mode == 0) act = bf16r(act);
                act *= uu;
                if (act_mode == 0) act = bf16r(act);
                v[j] = act * sd[j];
            }
            fwht128f(v, lane);
            const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
            const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o01);
            packed.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = packed;
        }
    }
}

template <int K2, bool SHX>
__device__ __forceinline__ void prompt_gu_w80(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int xdiv,
        float limit, int act_mode, int skip) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM80];
    if (threadIdx.x < TPM80) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    constexpr int XR = SHX ? TPM80 : 2 * TPM80;
    const int xd_div = SHX ? xdiv : 1;
#define TF_EXL3_PROMPT_GU80(NBA) \
    tgateup_w80_n<XR, K2, NBA>(Xg, Xu, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, xd_div, limit, act_mode, smem_raw, rows_sh, cb, e, cnt)
    TF_EXL3_PROMPT_NBA80(cnt, TF_EXL3_PROMPT_GU80)
#undef TF_EXL3_PROMPT_GU80
}

template <int K2, int NBA>
__device__ __forceinline__ void prompt_down_w80_n(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int slots, int yrow,
        unsigned char* smem_raw, const int* rows_sh, int cb, int e, int cnt, int warp, int lane) {
    float acc[TMT][NBA][4];
    tmain_exl3p_w80<1, TPM80, K2, NBA, 4>(Xd, Xd, Td, Td, rows_sh, e, K, D >> 4, cb, 1, smem_raw, acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    float sd0[4], sd1[4];
    const int n0 = cb * 256 + 4 * lane;
    load_half4_f32(svh_d + (size_t)e * D + n0, sd0);
    load_half4_f32(svh_d + (size_t)e * D + n0 + 128, sd1);
    for (int hf = 0; hf < 3 && hf * TPH80 < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill_exl3p_w80<NBA>(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < TPH80 && hf * TPH80 + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH80 + i];
            const size_t at = (yrow == 0 || yrow == slots) ? (size_t)p : (size_t)(p / slots) * yrow + (p % slots);
            {
                const float4 vf = *reinterpret_cast<const float4*>(Ed + (size_t)i * DN_ES + 4 * lane);
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128f(v, lane);
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * sd0[j];
                *reinterpret_cast<float4*>(y + at * D + n0) = make_float4(o[0], o[1], o[2], o[3]);
            }
            {
                const float4 vf = *reinterpret_cast<const float4*>(Ed + (size_t)i * DN_ES + 128 + 4 * lane);
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128f(v, lane);
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * sd1[j];
                *reinterpret_cast<float4*>(y + at * D + n0 + 128) = make_float4(o[0], o[1], o[2], o[3]);
            }
        }
    }
}

template <int K2>
__device__ __forceinline__ void prompt_down_w80(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, float* __restrict__ y, int K, int D, int skip, int slots, int yrow) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM80];
    if (threadIdx.x < TPM80) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#define TF_EXL3_PROMPT_DN80(NBA) \
    prompt_down_w80_n<K2, NBA>(Xd, Td, svh_d, y, K, D, slots, yrow, smem_raw, rows_sh, cb, e, cnt, warp, lane)
    TF_EXL3_PROMPT_NBA80(cnt, TF_EXL3_PROMPT_DN80)
#undef TF_EXL3_PROMPT_DN80
}

// ---------------------------------------------------------------------------------------------------------------
// exl3p_w128 (gated by TF_GLM_EXL3P_W128=1, default 0):
//  - 128-member items (TPM128 = 128, NBA up to 16) at 8 warps / 256 threads (__launch_bounds__(256, 2)):
//    each warp owns 1 weight tile (TMT = 1 -> <=64 acc regs, <=128 regs/thread, 0 spills, 2 CTA/SM on GB10);
//  - gateup runs gate (pass 0) then up (pass 1) sequentially in one CTA, staging exact bf16 silu(gate) in xd
//    (32 KiB/CTA, thread-local L1/L2 hit; bit-exact for act_mode == 0) so BOTH shx=true and shx=false hold
//    only 128 activation rows/stage and achieve PS=4 (40 KiB SMEM -> 82 KiB for 2 CTA/SM <= 100 KiB);
//  - down runs BN=128 (grid.x = D/128, TMT=1, PS=4, 40 KiB SMEM -> 2 CTA/SM) with single/paired y/y2 scatter
//    and st.global.cs streaming stores so 268 MB/layer write-only ey does not thrash L2;
//  - deep cp.async pipeline (cp_wait<PS-2> = cp_wait<2>: 3 full stages in flight, no pipeline drain),
//    and PDL weight-first prologue on down;
//  - optional fused on-the-fly rot_in (TF_GLM_EXL3P_FUSED_ROT=1) for shx=false skips rot_in and 268 MB/layer xg/xu.
// Every output element executes the exact same ascending-K mma.m16n8k16 chain, fwht128f, and SwiGLU ops as baseline.
constexpr int TPM128 = 128, TPH128 = 32, TXS128 = TBK, PS128 = 4;

// Streaming L2 eviction policy (evict_first, fraction 1.0) for read-once expert weights.
__device__ __forceinline__ uint64_t l2_evict_first_w128() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

// Unconditional 16-byte global->shared async copy (L1-bypass + L2 evict_first) for streaming weights.
// Workaround for CUDA 13.0 ptxas sm_121 bug: when any uniform register (`sbase`, `wbase`, `fill`, `wfill`)
// folds into the shared address operand of `cp.async ... L2::cache_hint`, ptxas mis-encodes the instruction as
// `LDGSTS.E.BYPASS.128 [R+UR0+imm], desc[UR1][...]` (odd descriptor -> CUDA_ERROR_ILLEGAL_INSTRUCTION 715).
// Materializing `dst` through an identity `prmt.b32 %0, %1, 0, 0x3210` prevents UR address-mode folding into
// LDGSTS, guaranteeing valid `LDGSTS.E.BYPASS.128 [Rd], desc[UR_even][Rsrc.64]` with 0 extra live registers.
__device__ __forceinline__ void cp16_w(uint32_t dst, const void* src, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint32_t d;
    asm volatile("prmt.b32 %0, %1, 0, 0x3210;\n" : "=r"(d) : "r"(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
#endif
}

__device__ __forceinline__ void stg_cs_f4(float* dst, float v0, float v1, float v2, float v3) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
}

__device__ __forceinline__ void load_bf16_4_f32(const __nv_bfloat16* p, float (&out)[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = __bfloat162float(b[j]);
}

__device__ __forceinline__ uint2 pack_bf16_4(float v0, float v1, float v2, float v3) {
    __nv_bfloat16 b[4];
    b[0] = __float2bfloat16_rn(v0);
    b[1] = __float2bfloat16_rn(v1);
    b[2] = __float2bfloat16_rn(v2);
    b[3] = __float2bfloat16_rn(v3);
    return *reinterpret_cast<const uint2*>(b);
}

template <int K2>
constexpr int tstage_bytes_w128() {
    return TPM128 * TXS128 * 2 + 8 * TKT * tile_words<K2>() * 4;
}

template <int K2>
constexpr int tsmem_bytes_w128() {
    const int pipe = PS128 * tstage_bytes_w128<K2>();
    const int ep = TPH128 * GU_ES * 4;
    return pipe > ep ? pipe : ep;
}

template <int K2, int NBA, bool PDL_WFIRST = false>
__device__ __forceinline__ void tmain_w128(const half* __restrict__ X, const uint64_t* __restrict__ tp,
        const int* rows_sh, int e, int K, int NTILES, int cb, int xdiv, unsigned char* smem, float (&acc)[NBA][4]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), PIECES = TW / 4;
    constexpr int SB = tstage_bytes_w128<K2>(), TB = TW * 4;
    constexpr int WPIECES = 8 * TKT * PIECES;
    static_assert(WPIECES <= TT && TKT == 2 && PS128 == 4, "256 threads, 8 tiles x 2 k-tiles, 4 stages");

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int chunks = K / TBK;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(tp[e]);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);

#pragma unroll
    for (int j = 0; j < NBA; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;

    const int i0 = tid >> 2, part = tid & 3;
    const int spart = part ^ ((i0 >> 1) & 3);
    const uint32_t xd0 = sbase + (uint32_t)(i0 * (TXS128 * 2) + spart * 16);
    const half* xs[2];
    int xn[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = i0 + j * 64;
        const bool in = i < NBA * 8;
        const int r = in ? rows_sh[i] : -1;
        xs[j] = X + (size_t)(r < 0 ? 0 : (r / xdiv)) * K + part * 8;
        xn[j] = in ? (r >= 0 ? 16 : 0) : -1;
    }

    const bool won = tid < WPIECES;
    const int wkk = won ? tid / (8 * PIECES) : 0;
    const int wrem = won ? tid % (8 * PIECES) : 0;
    const int wq = wrem / PIECES, wpart = wrem % PIECES;
    const int wnt = cb * 8 + wq;
    const uint32_t* ws = T + ((size_t)wkk * NTILES + wnt) * TW + wpart * 4;
    const uint32_t wd = sbase + (uint32_t)(TPM128 * TXS128 * 2 + ((wkk * 8 + wq) * TW + wpart * 4) * 4);
    const size_t wstep = (size_t)TKT * NTILES * TW;
    const uint64_t wpol = l2_evict_first_w128();

    auto issue_x = [&](int c, uint32_t off) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (xn[j] >= 0) cp16s(xd0 + (uint32_t)(j * 4096) + off, xs[j] + (size_t)c * TBK, xn[j]);
    };

    if constexpr (PDL_WFIRST) {
#pragma unroll
        for (int s = 0; s < PS128 - 1; ++s)
            if (s < chunks && won) cp16_w(wd + (uint32_t)(s * SB), ws + (size_t)s * wstep, wpol);
        qmm_frag::grid_wait();
        qmm_frag::grid_launch();
#pragma unroll
        for (int s = 0; s < PS128 - 1; ++s) {
            if (s < chunks) issue_x(s, (uint32_t)(s * SB));
            cp_commit();
        }
    } else {
#pragma unroll
        for (int s = 0; s < PS128 - 1; ++s) {
            if (s < chunks) {
                issue_x(s, (uint32_t)(s * SB));
                if (won) cp16_w(wd + (uint32_t)(s * SB), ws + (size_t)s * wstep, wpol);
            }
            cp_commit();
        }
    }

    const int lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int sw = (lrow >> 1) & 3;
    const int ch0 = ((lane >> 3) & 1) ^ sw;
    const int ch1 = ch0 ^ 2;
    const uint32_t xbase = (uint32_t)(lrow * (TXS128 * 2));
    const uint32_t xlane0 = xbase + (uint32_t)(ch0 * 16);
    const uint32_t xlane1 = xbase + (uint32_t)(ch1 * 16);
    const uint32_t wwarp0 = (uint32_t)(TPM128 * TXS128 * 2 + warp * TB);
    const uint32_t wwarp1 = (uint32_t)(TPM128 * TXS128 * 2 + (8 + warp) * TB);

    uint32_t wo[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int i = 0; i < LW; ++i) wo[i] = (uint32_t)(((word + i) % TW) * 4);
    }
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        uint32_t w[LW];
#pragma unroll
        for (int i = 0; i < LW; ++i) w[i] = lds32(tile + wo[i]);
        if constexpr (K2 == 8) decode_a8(w[1], w[0], a);
        else decode_ag<K2>(w, lane, a);
    };

    uint32_t sc = sbase;
    uint32_t fill = (uint32_t)((PS128 - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_wait<PS128 - 2>();   // stage c landed; stages c + 1 and c + 2 stay in flight
        __syncthreads();
        if (c + PS128 - 1 < chunks) {
            issue_x(c + PS128 - 1, fill);
            if (won) cp16_w(wd + fill, ws + (size_t)(c + PS128 - 1) * wstep, wpol);
        }
        cp_commit();
        fill = fill + SB == (uint32_t)(PS128 * SB) ? 0u : fill + SB;
        uint32_t A[2][4];
        decode(sc + wwarp0, A[0]);
#pragma unroll
        for (int kk = 0; kk < TKT; ++kk) {
            if (kk == 0) decode(sc + wwarp1, A[1]);
            const uint32_t xk = sc + (kk == 0 ? xlane0 : xlane1);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * TXS128 * 2);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm4(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
                    mma16816(acc[2 * jp], A[kk], bl);
                    mma16816(acc[2 * jp + 1], A[kk], bh);
                } else {
                    uint32_t r[2];
                    ldsm2(r, xa);
                    mma16816(acc[2 * jp], A[kk], r);
                }
            }
        }
        sc = sc + SB == sbase + (uint32_t)(PS128 * SB) ? sbase : sc + SB;
    }
    cp_wait<0>();
    __syncthreads();
}

// On-the-fly bf16 input rotation (fwht128f) fused into w128 main loop for shx=false:
// SMEM layout = 32 KiB rotated activation block (4 x 32-K XOR-swizzled sub-chunks) + 4 x WSB weight stages
// (identical byte footprint to tsmem_bytes_w128<K2>(): 40,960 B at K2=8 -> 2 CTA/SM).
template <int K2, int NBA>
__device__ __forceinline__ void tmain_w128_rot(const __nv_bfloat16* __restrict__ xa, const __nv_bfloat16* __restrict__ xb,
        int x_stride, int split_p, int slots, const half* __restrict__ suh, const uint64_t* __restrict__ tp,
        const int* rows_sh, int e, int K, int NTILES, int cb, unsigned char* smem, float (&acc)[NBA][4]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), PIECES = TW / 4;
    constexpr int WSB = 8 * TKT * TW * 4, TB = TW * 4;
    constexpr int XBYTES = 4 * TPM128 * TXS128 * 2;   // 32,768 B
    constexpr int WPIECES = 8 * TKT * PIECES;
    static_assert(XBYTES + PS128 * WSB == PS128 * tstage_bytes_w128<K2>(), "same SMEM footprint as tmain_w128");

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int chunks = K / TBK, k128_blocks = K >> 7;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(tp[e]);
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
    const uint32_t wbase = sbase + (uint32_t)XBYTES;

#pragma unroll
    for (int j = 0; j < NBA; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;

    const bool won = tid < WPIECES;
    const int wkk = won ? tid / (8 * PIECES) : 0;
    const int wrem = won ? tid % (8 * PIECES) : 0;
    const int wq = wrem / PIECES, wpart = wrem % PIECES;
    const int wnt = cb * 8 + wq;
    const uint32_t* ws = T + ((size_t)wkk * NTILES + wnt) * TW + wpart * 4;
    const uint32_t wd = wbase + (uint32_t)(((wkk * 8 + wq) * TW + wpart * 4) * 4);
    const size_t wstep = (size_t)TKT * NTILES * TW;
    const uint64_t wpol = l2_evict_first_w128();

    // Issue 3 weight stages ahead so DRAM streams while k128=0 rotates.
#pragma unroll
    for (int s = 0; s < PS128 - 1; ++s) {
        if (s < chunks && won) cp16_w(wd + (uint32_t)(s * WSB), ws + (size_t)s * wstep, wpol);
        cp_commit();
    }

    const int lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int sw = (lrow >> 1) & 3;
    const int ch0 = ((lane >> 3) & 1) ^ sw;
    const int ch1 = ch0 ^ 2;
    const uint32_t xbase = (uint32_t)(lrow * (TXS128 * 2));
    const uint32_t xlane0 = xbase + (uint32_t)(ch0 * 16);
    const uint32_t xlane1 = xbase + (uint32_t)(ch1 * 16);
    const uint32_t wwarp0 = (uint32_t)(warp * TB);
    const uint32_t wwarp1 = (uint32_t)((8 + warp) * TB);

    uint32_t wo[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int i = 0; i < LW; ++i) wo[i] = (uint32_t)(((word + i) % TW) * 4);
    }
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        uint32_t w[LW];
#pragma unroll
        for (int i = 0; i < LW; ++i) w[i] = lds32(tile + wo[i]);
        if constexpr (K2 == 8) decode_a8(w[1], w[0], a);
        else decode_ag<K2>(w, lane, a);
    };

    uint32_t wcur = wbase;
    uint32_t wfill = (uint32_t)((PS128 - 1) * WSB);
    for (int b = 0; b < k128_blocks; ++b) {
        if (b > 0) __syncthreads();
        const int k0 = b * 128 + 4 * lane;
        const int rsub = lane >> 3, rpart = (lane >> 1) & 3, rhalf = lane & 1;
        float sf[4];
        load_half4_f32(suh + (size_t)e * K + k0, sf);
#pragma unroll 1
        for (int i = warp; i < NBA * 8; i += TNW) {
            const int p = rows_sh[i];
            uint2 packed = {0u, 0u};
            if (p >= 0) {
                const bool second = (xb != nullptr) && (p >= split_p);
                const int lp = second ? (p - split_p) : p;
                const int row = lp / slots;
                const __nv_bfloat16* xr = (second ? xb : xa) + (size_t)row * x_stride + k0;
                float v[4];
                load_bf16_4_f32(xr, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sf[j];
                fwht128f(v, lane);
                const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                packed.x = *reinterpret_cast<const uint32_t*>(&o01);
                packed.y = *reinterpret_cast<const uint32_t*>(&o23);
            }
            const int spart = rpart ^ ((i >> 1) & 3);
            const uint32_t xdst = (uint32_t)(rsub * 8192 + i * 64 + spart * 16 + rhalf * 8);
            *reinterpret_cast<uint2*>(smem + xdst) = packed;
        }
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int c = b * 4 + sub;
            cp_wait<PS128 - 2>();
            __syncthreads();
            if (c + PS128 - 1 < chunks && won) cp16_w(wd + wfill, ws + (size_t)(c + PS128 - 1) * wstep, wpol);
            cp_commit();
            wfill = wfill + WSB == (uint32_t)(PS128 * WSB) ? 0u : wfill + WSB;
            uint32_t A[2][4];
            decode(wcur + wwarp0, A[0]);
            const uint32_t xsub = sbase + (uint32_t)(sub * 8192);
#pragma unroll
            for (int kk = 0; kk < TKT; ++kk) {
                if (kk == 0) decode(wcur + wwarp1, A[1]);
                const uint32_t xk = xsub + (kk == 0 ? xlane0 : xlane1);
#pragma unroll
                for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                    const uint32_t xa_s = xk + (uint32_t)(jp * 16 * TXS128 * 2);
                    if (2 * jp + 1 < NBA) {
                        uint32_t r[4];
                        ldsm4(r, xa_s);
                        const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
                        mma16816(acc[2 * jp], A[kk], bl);
                        mma16816(acc[2 * jp + 1], A[kk], bh);
                    } else {
                        uint32_t r[2];
                        ldsm2(r, xa_s);
                        mma16816(acc[2 * jp], A[kk], r);
                    }
                }
            }
            wcur = wcur + WSB == wbase + (uint32_t)(PS128 * WSB) ? wbase : wcur + WSB;
        }
    }
    cp_wait<0>();
    __syncthreads();
}

template <int K2, int NBA, bool FUSED_ROT>
__device__ __forceinline__ void tgateup_w128_n(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const __nv_bfloat16* __restrict__ xa, const __nv_bfloat16* __restrict__ xb, int x_stride, int split_p, int slots,
        const half* __restrict__ suh_g, const half* __restrict__ suh_u, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
        const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int xdiv, float limit,
        unsigned char* smem_raw, const int* rows_sh, int cb, int e, int cnt) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = cb * 128 + 4 * lane;
    float* E = reinterpret_cast<float*>(smem_raw);
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) __syncthreads();
        float acc[NBA][4];
        if constexpr (FUSED_ROT) {
            tmain_w128_rot<K2, NBA>(xa, xb, x_stride, split_p, slots, pass == 0 ? suh_g : suh_u,
                pass == 0 ? Tg : Tu, rows_sh, e, K, N >> 4, cb, smem_raw, acc);
        } else {
            tmain_w128<K2, NBA, false>(pass == 0 ? Xg : Xu, pass == 0 ? Tg : Tu, rows_sh, e, K, N >> 4, cb, xdiv,
                smem_raw, acc);
        }
        float s_out[4], sd[4];
        load_half4_f32((pass == 0 ? svh_g : svh_u) + (size_t)e * N + n, s_out);
        if (pass == 1) load_half4_f32(suh_d + (size_t)e * N + n, sd);
        for (int hf = 0; hf < 4 && hf * TPH128 < cnt; ++hf) {
            if (hf) __syncthreads();
            tspill_exl3p2<NBA>(E, GU_ES, warp * 16, acc, hf);
            __syncthreads();
#pragma unroll 1
            for (int i = warp; i < TPH128 && hf * TPH128 + i < cnt; i += TNW) {
                const int p = rows_sh[hf * TPH128 + i];
                const float4 vf = *reinterpret_cast<const float4*>(E + (size_t)i * GU_ES + 4 * lane);
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128f(v, lane);
                if (pass == 0) {
                    float a[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float gg = bf16r(v[j] * HAD_SCALE * s_out[j]);
                        if (limit > 0) gg = upTo(gg, limit);
                        a[j] = gg / (1.f + expf(-gg));
                    }
                    *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = pack_bf16_4(a[0], a[1], a[2], a[3]);
                } else {
                    float act[4];
                    load_bf16_4_f32(reinterpret_cast<const __nv_bfloat16*>(xd + (size_t)p * N + n), act);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float uu = bf16r(v[j] * HAD_SCALE * s_out[j]);
                        if (limit > 0) uu = within(uu, limit);
                        v[j] = bf16r(act[j] * uu) * sd[j];
                    }
                    fwht128f(v, lane);
                    const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                    const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&o01);
                    packed.y = *reinterpret_cast<const uint32_t*>(&o23);
                    *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = packed;
                }
            }
        }
    }
}

template <int K2, bool CHECK_K2 = false>
__device__ __forceinline__ void prompt_gu_w128(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int xdiv,
        float limit, int act_mode, int skip, const int* __restrict__ k2 = nullptr) {
    (void)act_mode;
    qmm_frag::grid_wait();
    qmm_frag::grid_launch();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    if constexpr (CHECK_K2) {
        if (k2[e] != K2) return;
    }
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM128];
    if (threadIdx.x < TPM128) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
#define TF_EXL3_PROMPT_GU128(NBA) \
    tgateup_w128_n<K2, NBA, false>(Xg, Xu, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, smem_raw, rows_sh, cb, e, cnt)
    TF_EXL3_PROMPT_NBA2(cnt, TF_EXL3_PROMPT_GU128)
#undef TF_EXL3_PROMPT_GU128
}

template <int K2, bool CHECK_K2 = false>
__device__ __forceinline__ void prompt_gu_w128_rot(const __nv_bfloat16* __restrict__ xa, const __nv_bfloat16* __restrict__ xb,
        int x_stride, int split_p, int slots, const half* __restrict__ suh_g, const half* __restrict__ suh_u,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items,
        const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_g,
        const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N,
        float limit, int act_mode, int skip, const int* __restrict__ k2 = nullptr) {
    (void)act_mode;
    qmm_frag::grid_wait();
    qmm_frag::grid_launch();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    if constexpr (CHECK_K2) {
        if (k2[e] != K2) return;
    }
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM128];
    if (threadIdx.x < TPM128) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
#define TF_EXL3_PROMPT_GU128R(NBA) \
    tgateup_w128_n<K2, NBA, true>(nullptr, nullptr, xa, xb, x_stride, split_p, slots, suh_g, suh_u, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, 1, limit, smem_raw, rows_sh, cb, e, cnt)
    TF_EXL3_PROMPT_NBA2(cnt, TF_EXL3_PROMPT_GU128R)
#undef TF_EXL3_PROMPT_GU128R
}

template <int K2, int NBA>
__device__ __forceinline__ void prompt_down_w128_n(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const half* __restrict__ svh_d, float* __restrict__ y, float* __restrict__ y2, int split_p, int K, int D,
        int slots, int yrow, unsigned char* smem_raw, const int* rows_sh, int cb, int e, int cnt, int warp, int lane) {
    float acc[NBA][4];
    tmain_w128<K2, NBA, true>(Xd, Td, rows_sh, e, K, D >> 4, cb, 1, smem_raw, acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    float sd[4];
    const int n = cb * 128 + 4 * lane;
    load_half4_f32(svh_d + (size_t)e * D + n, sd);
    for (int hf = 0; hf < 4 && hf * TPH128 < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill_exl3p2<NBA>(Ed, GU_ES, warp * 16, acc, hf);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < TPH128 && hf * TPH128 + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH128 + i];
            const bool second = (y2 != nullptr) && (p >= split_p);
            float* y_dst = second ? y2 : y;
            const int lp = second ? (p - split_p) : p;
            const size_t at = (yrow == 0 || yrow == slots) ? (size_t)lp : (size_t)(lp / slots) * yrow + (lp % slots);
            const float4 vf = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {vf.x, vf.y, vf.z, vf.w};
            fwht128f(v, lane);
            stg_cs_f4(y_dst + at * D + n, v[0] * HAD_SCALE * sd[0], v[1] * HAD_SCALE * sd[1],
                v[2] * HAD_SCALE * sd[2], v[3] * HAD_SCALE * sd[3]);
        }
    }
}

template <int K2>
__device__ __forceinline__ void prompt_down_w128(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, float* __restrict__ y, float* __restrict__ y2, int split_p, int K, int D,
        int skip, int slots, int yrow) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM128];
    if (threadIdx.x < TPM128) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#define TF_EXL3_PROMPT_DN128(NBA) \
    prompt_down_w128_n<K2, NBA>(Xd, Td, svh_d, y, y2, split_p, K, D, slots, yrow, smem_raw, rows_sh, cb, e, cnt, warp, lane)
    TF_EXL3_PROMPT_NBA2(cnt, TF_EXL3_PROMPT_DN128)
#undef TF_EXL3_PROMPT_DN128
}

}  // namespace tf_exl3_prompt
