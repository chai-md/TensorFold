// GLM dense linears, ours: one tensor-core kernel for any row count, 64-groups then K slices in order; row-stable bits.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"

namespace {

using namespace qmm_frag;

// 16 codes from a packed chunk (ops.cu's layout), stored + 2^(BITS-1)
template <int BITS>
__device__ __forceinline__ void codes16(const uint32_t* __restrict__ p, int (&q)[16]) {
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 8] >> (4 * (i % 8))) & 15u) - 8;
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 4] >> (8 * (i % 4))) & 255u) - 128;
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) q[i] = (int)((p[i / 5] >> (6 * (i % 5))) & 63u) - 32;
        q[15] = (int)((p[0] >> 30) | ((p[1] >> 30) << 2) | ((p[2] >> 30) << 4)) - 32;
    }
}

template <int BITS>
__device__ __forceinline__ void pack16(const int (&q)[16], uint32_t* __restrict__ out) {
    constexpr int half = 1 << (BITS - 1);
    uint32_t w[BITS / 2];
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) w[i] = 0u;
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 8] |= (uint32_t)(q[i] + half) << (4 * (i % 8));
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 4] |= (uint32_t)(q[i] + half) << (8 * (i % 4));
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) w[i / 5] |= (uint32_t)(q[i] + half) << (6 * (i % 5));
        const uint32_t last = (uint32_t)(q[15] + half);
#pragma unroll
        for (int j = 0; j < 3; ++j) w[j] |= ((last >> (2 * j)) & 3u) << 30;
    }
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) out[i] = w[i];
}

// input of value v (0..15) of lane ``lane``'s chunk within its group of 64
__device__ __forceinline__ int frag_k(int lane, int v) {
    const int t = lane & 3, kt = v >> 2, j = v & 3;
    return kt * 16 + 2 * t + (j & 1) + (j >> 1) * 8;
}

// the B-fragment bf16 pairs of a chunk: pairs 2 kt and 2 kt + 1 are step kt's b0 and b1
template <int BITS>
__device__ __forceinline__ void bpairs(const uint32_t* __restrict__ p, uint32_t (&b)[8]) {
    if constexpr (BITS == 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = p[i];
    } else {
        int q[16];
        codes16<BITS>(p, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 h = __floats2bfloat162_rn((float)q[2 * i], (float)q[2 * i + 1]);   // exact integers
            b[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
}

template <int BITS, int BM, int WM, int STAGES>
struct Tile {
    static constexpr int WN = 4, BN = 64, NT = 2, MT = BM / WM / 16, THREADS = WM * WN * 32;
    static constexpr int WPC = BITS / 2;
    static constexpr int ROW = 128, CHUNKS = 8;               // a row's 64 inputs: 128 bytes, 8 chunks of 16
    static constexpr int X = BM * ROW;
    static constexpr int W = 8 * 32 * WPC * 4;                // 8 column tiles' chunks
    static constexpr int S = 8 * 8 * 2;                       // their scales (fp16)
    static constexpr int STAGE = X + W + S;
    static constexpr int SMEM = STAGES * STAGE;
};

// ROWS_FIRST: row blocks fastest, so the blocks reading one weight tile run together and share it in L2 (prompts)
template <int BITS, int BM, int WM, int STAGES, bool ROWS_FIRST = false>
__device__ __forceinline__ void mm_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK) {
    using T = Tile<BITS, BM, WM, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K >> 6, per = KG / SK, N8 = N >> 3;
    const int n0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * T::BN, m0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * BM;
    const int slice = blockIdx.z, g0 = slice * per;
    const int t0 = n0 >> 3;                                   // the block's first column tile
    auto stage = [&](int st) { return buf + st * T::STAGE; };
    auto loadX = [&](int st, int g) {
        unsigned char* p = stage(st);
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + (long long)row * ldx + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadW = [&](int st, int g) {
        unsigned char* pw = stage(st) + T::X;
        constexpr int PER_TILE = 32 * T::WPC * 4 / 16;        // 16-byte pieces of one column tile's chunks
        for (int c = tid; c < 8 * PER_TILE; c += T::THREADS) {
            const int tt = c / PER_TILE, off = c % PER_TILE;
            if (t0 + tt >= N8) continue;
            const long long src = ((long long)(t0 + tt) * KG + g) * 32 * T::WPC * 4 + off * 16;
            cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) + src);
        }
        if constexpr (BITS != 16) {
            unsigned char* ps = pw + T::W;
            for (int tt = tid; tt < 8; tt += T::THREADS) {
                if (t0 + tt >= N8) continue;
                cp16(ps + tt * 16, s + ((long long)(t0 + tt) * KG + g) * 8);
            }
        }
    };
    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    // dependent launch: first stages' weights stream in early; inputs and outputs only after griddepcontrol.wait
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < per) loadW(st, g0 + st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < per) loadX(st, g0 + st);
        commit();
    }
    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) {
            loadX(next % STAGES, g0 + next);
            loadW(next % STAGES, g0 + next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __half* ps = reinterpret_cast<const __half*>(p + T::X + T::W);
        uint32_t b[T::NT][8];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) bpairs<BITS>(pw + ((wn * T::NT + j) * 32 + lane) * T::WPC, b[j]);
        float d[T::MT][T::NT][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    if (kt == 0) mma0(d[i][j], a[i], b[j][0], b[j][1]);
                    else mma(d[i][j], a[i], b[j][2 * kt], b[j][2 * kt + 1]);
                }
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            float s0 = 1.0f, s1 = 1.0f;
            if constexpr (BITS != 16) {
                const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * T::NT + j) * 8 + (lane & 3) * 2);
                s0 = __low2float(h);
                s1 = __high2float(h);
            }
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + (wn * T::NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (SK > 1) {
                    float* dst = part + ((long long)slice * M + row) * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else if (f32) {
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

}  // namespace

// The K slices' partials added in slice order, then rounded once.
extern "C" __global__ void glm_mm_reduce(const float* __restrict__ part, void* __restrict__ out, long long total, int SK, int f32) {
    glm_pdl::enter();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int sl = 1; sl < SK; ++sl) acc = acc + part[sl * total + i];
    if (f32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

// one instance a (bits, row bucket): (16, 1 warp row), (32, 1), (64, 2), (128, 2); three stages
// Packed prompts, two stages (37-41 KB by width, so two blocks fit an SM: 96 slots on a GB10's 48 SMs against the
// three-stage kernel's 48). Each output's K groups keep their order, so the sums are the three-stage kernels' bit for
// bit; a 768-row piece is 384 blocks, four waves at two blocks an SM.
#define GLM_MM_PROMPT2(B)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) glm_mm##B##_128s2(const __nv_bfloat16* __restrict__ x,        \
        long long ldx, const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out,          \
        float* __restrict__ part, int f32, int M, int N, int K, int SK) {                                              \
        mm_kernel<B, 128, 2, 2, true>(x, ldx, w, s, out, part, f32, M, N, K, SK);                                     \
    }
GLM_MM_PROMPT2(4)
GLM_MM_PROMPT2(6)
GLM_MM_PROMPT2(8)

namespace {

// Bit-exact BF16x2 subtraction: exact for all small signed integers decoded from 4-, 6-, and 8-bit codes.
__device__ __forceinline__ uint32_t sub_bf16x2(uint32_t t, uint32_t s) {
    uint32_t r;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(s));
#else
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(s ^ 0x80008000u));
#endif
    return r;
}

__device__ __forceinline__ void cp16_smem(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp16z_smem(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}

// Bit-exact on-demand decode of step kt's two BF16x2 B fragments (b0, b1) from packed tile words w[WPC]:
//  - BITS=4: u in 0..15  -> bf16(128 + u) - bf16(136) = bf16(u - 8)
//  - BITS=6: u in 0..63  -> bf16(128 + u) - bf16(160) = bf16(u - 32)
//  - BITS=8: u in 0..255 -> bf16(128 + (u & 127)) - bf16(u & 128 ? 128 : 256) = bf16(u - 128)
// Verified bit-identical to __floats2bfloat162_rn((float)q0, (float)q1) for every code value, with zero I2F/F2F.
template <int BITS>
__device__ __forceinline__ void bpairs_kt(const uint32_t (&w)[BITS / 2], int kt, uint32_t& b0, uint32_t& b1) {
    if constexpr (BITS == 8) {
        const uint32_t v = w[kt];
        const uint32_t u0 = __byte_perm(v, 0u, 0x4140);
        const uint32_t u1 = __byte_perm(v, 0u, 0x4342);
        b0 = sub_bf16x2((u0 & 0x007F007Fu) | 0x43004300u, (u0 & 0x00800080u) ^ 0x43804380u);
        b1 = sub_bf16x2((u1 & 0x007F007Fu) | 0x43004300u, (u1 & 0x00800080u) ^ 0x43804380u);
    } else if constexpr (BITS == 4) {
        const uint32_t v = w[kt >> 1] >> ((kt & 1) * 16);
        const uint32_t t0 = ((v & 0x000Fu) | ((v & 0x00F0u) << 12)) | 0x43004300u;
        const uint32_t t1 = (((v >> 8) & 0x000Fu) | ((v & 0xF000u) << 4)) | 0x43004300u;
        b0 = sub_bf16x2(t0, 0x43084308u);
        b1 = sub_bf16x2(t1, 0x43084308u);
    } else {
        auto code6 = [&](int i) -> uint32_t {
            if (i < 15) return (w[i / 5] >> (6 * (i % 5))) & 63u;
            return (w[0] >> 30) | ((w[1] >> 30) << 2) | ((w[2] >> 30) << 4);
        };
        const uint32_t c0 = code6(4 * kt + 0), c1 = code6(4 * kt + 1);
        const uint32_t c2 = code6(4 * kt + 2), c3 = code6(4 * kt + 3);
        b0 = sub_bf16x2((c0 | (c1 << 16)) | 0x43004300u, 0x43204320u);
        b1 = sub_bf16x2((c2 | (c3 << 16)) | 0x43004300u, 0x43204320u);
    }
}

// V2 packed prompt kernel (gated by TF_GLM_MM_S2_V2=1, default 0):
//  - bit-exact BF16x2 decode via sub.rn.bf16x2 (eliminates 32 I2FP + 16 F2FP per K-group);
//  - on-demand per-kt decode from vectorized LDS.128/LDS.64 words (interleaves decode with HMMA, lowers reg pressure);
//  - precomputed cp.async and ldmatrix addresses outside the K-group loop.
// Same K-group order, mma0/mma, and __fmaf_rn(d, s, acc) as mm_kernel: bit-for-bit identical output.
template <int BITS, int BM, int WM, int STAGES, bool ROWS_FIRST = true>
__device__ __forceinline__ void mm_kernel_v2(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK) {
    using T = Tile<BITS, BM, WM, STAGES>;
    static_assert(BITS == 4 || BITS == 6 || BITS == 8, "packed widths only");
    static_assert(BM == 128 && WM == 2 && T::THREADS == 256, "128-row 256-thread prompt tile");
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K >> 6, per = KG / SK, N8 = N >> 3;
    const int n0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * T::BN, m0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * BM;
    const int slice = blockIdx.z, g0 = slice * per;
    const int t0 = n0 >> 3;
    const uint32_t sbase = smem(buf);

    // Precompute W and S cp.async sources/destinations (no global read until loadW).
    constexpr int PER_TILE = 32 * T::WPC * 4 / 16;
    static_assert(8 * PER_TILE <= T::THREADS, "one weight cp.async per thread");
    const int w_tt = tid / PER_TILE, w_off = tid % PER_TILE;
    const bool w_on = (tid < 8 * PER_TILE) && (t0 + w_tt < N8);
    const unsigned char* w_src = reinterpret_cast<const unsigned char*>(w) +
        (((long long)(t0 + (w_on ? w_tt : 0)) * KG + g0) * 32 * T::WPC * 4 + w_off * 16);
    const uint32_t w_dst = sbase + (uint32_t)(T::X + tid * 16);
    const long long w_step = (long long)32 * T::WPC * 4;

    const bool s_on = (tid < 8) && (t0 + tid < N8);
    const __half* s_src = s + ((long long)(t0 + (s_on ? tid : 0)) * KG + g0) * 8;
    const uint32_t s_dst = sbase + (uint32_t)(T::X + T::W + tid * 16);

    // Precompute X cp.async sources/destinations (pure address arithmetic; global loads happen only after grid_wait).
    constexpr int XPT = BM * T::CHUNKS / T::THREADS;   // 4
    const __nv_bfloat16* x_src[XPT];
    uint32_t x_dst[XPT];
    int x_ok[XPT];
#pragma unroll
    for (int k = 0; k < XPT; ++k) {
        const int c = tid + k * T::THREADS;
        const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
        const int row = min(m0 + r, M - 1);
        x_src[k] = x + (long long)row * ldx + (long long)g0 * 64 + ch * 8;
        x_dst[k] = sbase + (uint32_t)(r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
        x_ok[k] = (m0 + r < M) ? 16 : 0;
    }

    // Precompute swizzled ldmatrix4 offsets for kt = 0..3 (i * 16 is a multiple of CHUNKS = 8, so swizzle is i-invariant).
    const int r_ld = wm * (BM / WM) + (lane & 7) + ((lane >> 3) & 1) * 8;
    uint32_t x_ld[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int ch = kt * 2 + (lane >> 4);
        x_ld[kt] = (uint32_t)(r_ld * T::ROW + swz<T::CHUNKS>(r_ld, ch) * 16);
    }

    auto loadW = [&](int st, int it) {
        const uint32_t off = (uint32_t)(st * T::STAGE);
        if (w_on) cp16_smem(w_dst + off, w_src + (long long)it * w_step);
        if (s_on) cp16_smem(s_dst + off, s_src + (long long)it * 8);
    };
    auto loadX = [&](int st, int it) {
        const uint32_t off = (uint32_t)(st * T::STAGE);
#pragma unroll
        for (int k = 0; k < XPT; ++k) cp16z_smem(x_dst[k] + off, x_src[k] + (long long)it * 64, x_ok[k]);
    };

    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // dependent launch: first stages' weights stream in early; inputs and outputs only after griddepcontrol.wait
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < per) loadW(st, st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < per) loadX(st, st);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) {
            loadX(next % STAGES, next);
            loadW(next % STAGES, next);
        }
        commit();
        const int cur_st = it % STAGES;
        const uint32_t p_smem = sbase + (uint32_t)(cur_st * T::STAGE);
        const unsigned char* p = buf + cur_st * T::STAGE;
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __half* ps = reinterpret_cast<const __half*>(p + T::X + T::W);

        // Vectorized load of this lane's packed weight words (LDS.128 for 8-bit, LDS.64 for 4-bit, 3x LDS.32 for 6-bit).
        uint32_t ww[T::NT][T::WPC];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const uint32_t* wptr = pw + ((wn * T::NT + j) * 32 + lane) * T::WPC;
            if constexpr (BITS == 8) {
                const uint4 v = *reinterpret_cast<const uint4*>(wptr);
                ww[j][0] = v.x; ww[j][1] = v.y; ww[j][2] = v.z; ww[j][3] = v.w;
            } else if constexpr (BITS == 4) {
                const uint2 v = *reinterpret_cast<const uint2*>(wptr);
                ww[j][0] = v.x; ww[j][1] = v.y;
            } else {
                ww[j][0] = wptr[0]; ww[j][1] = wptr[1]; ww[j][2] = wptr[2];
            }
        }

        float d[T::MT][T::NT][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
                ldmatrix4(a[i], p_smem + x_ld[kt] + (uint32_t)(i * 16 * T::ROW));
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                uint32_t b0, b1;
                bpairs_kt<BITS>(ww[j], kt, b0, b1);
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    if (kt == 0) mma0(d[i][j], a[i], b0, b1);
                    else mma(d[i][j], a[i], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * T::NT + j) * 8 + (lane & 3) * 2);
            const float s0 = __low2float(h);
            const float s1 = __high2float(h);
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + (wn * T::NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (SK > 1) {
                    float* dst = part + ((long long)slice * M + row) * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else if (f32) {
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

template <int BITS, int BM, int WM, int STAGES, bool ROWS_FIRST = true, bool V2 = true>
__device__ __forceinline__ void mm_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK, int /*v2_tag*/) {
    mm_kernel_v2<BITS, BM, WM, STAGES, ROWS_FIRST>(x, ldx, w, s, out, part, f32, M, N, K, SK);
}

// 64x128 3-stage packed prompt kernel (gated by TF_GLM_MM_64X128=1, default 0):
//  - BM=64, BN=128, WM=2, WN=4, STAGES=3, ROWS_FIRST=true, 256 threads (__launch_bounds__(256, 2)):
//    halves X reads (cols 64 -> 32, XPT 4 -> 2), doubles HMMA/ldmatrix density (MT=2, NT=4 -> 4 HMMA/ldmatrix),
//    upgrades pipeline from 2 to 3 stages while keeping 2 CTA/SM (37/43/49 KiB SMEM, 122-126 regs, 0 spills),
//    doubles L2 weight sharing across row blocks and halves tail padding rows;
//  - bit-exact: identical SK=1 ascending K-group order, bpairs_kt (sub.rn.bf16x2), mma0/mma, and __fmaf_rn(d, s, acc).
template <int BITS, int BM, int BN, int WM, int WN, int STAGES, bool ROWS_FIRST = true>
__device__ __forceinline__ void mm_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK) {
    static_assert(BITS == 4 || BITS == 6 || BITS == 8, "packed widths only");
    static_assert(BM == 64 && BN == 128 && WM == 2 && WN == 4 && STAGES == 3, "64x128 3-stage 256-thread tile");
    constexpr int NTILES = BN / 8;
    constexpr int MT = BM / WM / 16;
    constexpr int NT = BN / WN / 8;
    constexpr int THREADS = WM * WN * 32;
    constexpr int WPC = BITS / 2;
    constexpr int ROW = 128, CHUNKS = 8;
    constexpr int X = BM * ROW;
    constexpr int W = NTILES * 32 * WPC * 4;
    constexpr int S = NTILES * 8 * 2;
    constexpr int STAGE = X + W + S;
    constexpr int PER_TILE = 32 * WPC * 4 / 16;
    constexpr int WPIECES = NTILES * PER_TILE;
    constexpr int WPT = (WPIECES + THREADS - 1) / THREADS;
    constexpr int XPT = (BM * CHUNKS) / THREADS;   // 2
    constexpr uint32_t RING = (uint32_t)(STAGES * STAGE);

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K >> 6, per = KG / SK, N8 = N >> 3;
    const int n0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * BN;
    const int m0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * BM;
    const int slice = blockIdx.z, g0 = slice * per;
    const int t0 = n0 >> 3;
    const uint32_t sbase = smem(buf);

    const unsigned char* w_src[WPT];
    uint32_t w_dst[WPT];
    bool w_on[WPT];
#pragma unroll
    for (int k = 0; k < WPT; ++k) {
        const int c = tid + k * THREADS;
        const int tt = c / PER_TILE, off = c % PER_TILE;
        w_on[k] = (c < WPIECES) && (t0 + tt < N8);
        w_src[k] = reinterpret_cast<const unsigned char*>(w) +
            (((long long)(t0 + (w_on[k] ? tt : 0)) * KG + g0) * 32 * WPC * 4 + off * 16);
        w_dst[k] = sbase + (uint32_t)(X + c * 16);
    }
    const long long w_step = (long long)32 * WPC * 4;

    const bool s_on = (tid < NTILES) && (t0 + tid < N8);
    const __half* s_src = s + ((long long)(t0 + (s_on ? tid : 0)) * KG + g0) * 8;
    const uint32_t s_dst = sbase + (uint32_t)(X + W + tid * 16);

    const __nv_bfloat16* x_src[XPT];
    uint32_t x_dst[XPT];
    int x_ok[XPT];
#pragma unroll
    for (int k = 0; k < XPT; ++k) {
        const int c = tid + k * THREADS;
        const int r = c / CHUNKS, ch = c % CHUNKS;
        const int row = min(m0 + r, M - 1);
        x_src[k] = x + (long long)row * ldx + (long long)g0 * 64 + ch * 8;
        x_dst[k] = sbase + (uint32_t)(r * ROW + swz<CHUNKS>(r, ch) * 16);
        x_ok[k] = (m0 + r < M) ? 16 : 0;
    }

    const int r_ld = wm * (BM / WM) + (lane & 7) + ((lane >> 3) & 1) * 8;
    uint32_t x_ld[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int ch = kt * 2 + (lane >> 4);
        x_ld[kt] = (uint32_t)(r_ld * ROW + swz<CHUNKS>(r_ld, ch) * 16);
    }

    auto loadW = [&](uint32_t off, int it) {
#pragma unroll
        for (int k = 0; k < WPT; ++k)
            if (w_on[k]) cp16_smem(w_dst[k] + off, w_src[k] + (long long)it * w_step);
        if (s_on) cp16_smem(s_dst + off, s_src + (long long)it * 8);
    };
    auto loadX = [&](uint32_t off, int it) {
#pragma unroll
        for (int k = 0; k < XPT; ++k) cp16z_smem(x_dst[k] + off, x_src[k] + (long long)it * 64, x_ok[k]);
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // dependent launch: first stages' weights stream in early; inputs and outputs only after griddepcontrol.wait
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < per) loadW((uint32_t)(st * STAGE), st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < per) loadX((uint32_t)(st * STAGE), st);
        commit();
    }

    uint32_t cur_off = 0u;
    uint32_t fill_off = (uint32_t)((STAGES - 1) * STAGE);
    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) {
            loadX(fill_off, next);
            loadW(fill_off, next);
        }
        commit();
        fill_off = (fill_off + STAGE == RING) ? 0u : fill_off + STAGE;
        const uint32_t p_smem = sbase + cur_off;
        const unsigned char* p = buf + cur_off;
        cur_off = (cur_off + STAGE == RING) ? 0u : cur_off + STAGE;
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + X);
        const __half* ps = reinterpret_cast<const __half*>(p + X + W);

        uint32_t ww[NT][WPC];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint32_t* wptr = pw + ((wn * NT + j) * 32 + lane) * WPC;
            if constexpr (BITS == 8) {
                const uint4 v = *reinterpret_cast<const uint4*>(wptr);
                ww[j][0] = v.x; ww[j][1] = v.y; ww[j][2] = v.z; ww[j][3] = v.w;
            } else if constexpr (BITS == 4) {
                const uint2 v = *reinterpret_cast<const uint2*>(wptr);
                ww[j][0] = v.x; ww[j][1] = v.y;
            } else {
                ww[j][0] = wptr[0]; ww[j][1] = wptr[1]; ww[j][2] = wptr[2];
            }
        }

        float d[MT][NT][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix4(a[i], p_smem + x_ld[kt] + (uint32_t)(i * 16 * ROW));
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint32_t b0, b1;
                bpairs_kt<BITS>(ww[j], kt, b0, b1);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (kt == 0) mma0(d[i][j], a[i], b0, b1);
                    else mma(d[i][j], a[i], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * NT + j) * 8 + (lane & 3) * 2);
            const float s0 = __low2float(h);
            const float s1 = __high2float(h);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + (wn * NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (SK > 1) {
                    float* dst = part + ((long long)slice * M + row) * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else if (f32) {
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * N + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

}  // namespace

#define GLM_MM_PROMPT2_V2(B)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256, 2) glm_mm##B##_128s2_v2(const __nv_bfloat16* __restrict__ x,     \
        long long ldx, const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out,          \
        float* __restrict__ part, int f32, int M, int N, int K, int SK) {                                              \
        mm_kernel<B, 128, 2, 2, true, true>(x, ldx, w, s, out, part, f32, M, N, K, SK, 0);                            \
    }
GLM_MM_PROMPT2_V2(4)
GLM_MM_PROMPT2_V2(6)
GLM_MM_PROMPT2_V2(8)

#define GLM_MM_PROMPT_64X128(B)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 2) glm_mm##B##_64x128s3(const __nv_bfloat16* __restrict__ x,     \
        long long ldx, const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out,          \
        float* __restrict__ part, int f32, int M, int N, int K, int SK) {                                              \
        mm_kernel<B, 64, 128, 2, 4, 3, true>(x, ldx, w, s, out, part, f32, M, N, K, SK);                               \
    }
GLM_MM_PROMPT_64X128(4)
GLM_MM_PROMPT_64X128(6)
GLM_MM_PROMPT_64X128(8)

#define GLM_MM_ALL(B)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_16(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 16, 1, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_32(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 32, 1, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_64(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 64, 2, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_128(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 128, 2, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
// prompts: 128-row blocks, row blocks fastest (one slice: a prompt's rows fill the GPU)
extern "C" __global__ void __launch_bounds__(256) glm_mm16_rows(const __nv_bfloat16* __restrict__ x, long long ldx,
    const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
    int f32, int M, int N, int K, int SK) { mm_kernel<16, 128, 2, 3, true>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
GLM_MM_ALL(4)
GLM_MM_ALL(6)
GLM_MM_ALL(8)
GLM_MM_ALL(16)

// -- tiling at load: ops.cu's packed rows and fp16 scales [N][K / 64] -> the tiled chunks and scales ---------------
template <int BITS>
__device__ __forceinline__ void tile_packed(const uint32_t* __restrict__ src, const __half* __restrict__ ss,
                                            uint32_t* __restrict__ dst, __half* __restrict__ ds, int N, int K) {
    constexpr int WPC = BITS / 2;
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // a destination chunk: (tile, group, lane)
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
    const uint32_t* row = src + (long long)n * (K >> 4) * WPC;
    int q[16];
#pragma unroll
    for (int v = 0; v < 16; ++v) {
        const int k = g * 64 + frag_k(lane, v);
        int sq[16];
        codes16<BITS>(row + (long long)(k >> 4) * WPC, sq);
        q[v] = sq[k & 15];
    }
    pack16<BITS>(q, dst + c * WPC);
    if (lane < 8) ds[(tg * 8) + lane] = ss[(long long)(tt * 8 + lane) * KG + g];
}

extern "C" __global__ void glm_mm_tile4(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<4>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile6(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<6>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile8(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<8>(src, ss, dst, ds, N, K);
}

// bf16 rows [N][K] -> the tiled chunks (16 bf16 a chunk, in pair order)
extern "C" __global__ void glm_mm_tile16(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N, int K) {
    glm_pdl::enter_weights();
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
#pragma unroll
    for (int v = 0; v < 16; ++v) dst[c * 16 + v] = src[(long long)n * K + g * 64 + frag_k(lane, v)];
}
