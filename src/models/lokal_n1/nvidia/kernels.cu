// lokal-n1 kernels, one source for CUDA (NVRTC) and, later, HIP (hipRTC).
//
// Conventions
// - Activations are f32 in memory. Where the reference rounds to bf16, the
//   kernels round too (`rbf`), so f32 buffers hold bf16 values there.
// - Weights stay in the file's formats:
//     4-bit: two codes per byte, low nibble first, value = (code - 8) * scale
//     3-bit: little-endian bit stream, 8 codes in 3 bytes, value = (code - 4) * scale
//     2-bit: four codes per byte, low bits first,          value = (code - 2) * scale
//   one bf16 scale per `group` values of a row.
// - A "unit" is 8 consecutive codes of a row (bits bytes long).
// - WARP is the hardware warp / wavefront width (32 on NVIDIA, 64 on AMD).

#ifndef WARP
#define WARP 32
#endif
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define SHFL_XOR(v, m) __shfl_xor((v), (m))
#else
#define SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#endif

typedef unsigned short bf16;
typedef unsigned char u8;

#define H 2304
#define NH 24
#define NKV 8
#define HD 128
#define DREL 16
#define REL 1024
#define WIN 1024
#define EPS 1e-6f

__device__ __forceinline__ float bf(bf16 v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ bf16 tobf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf(tobf(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float sval(bf16 v) { return bf(v); }
__device__ __forceinline__ float sval(float v) { return v; }
__constant__ float FP4[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__device__ __forceinline__ float e4m3(unsigned b) {
    unsigned e = (b >> 3) & 15u, m = b & 7u;
    float v = e ? ldexpf(1.f + m * 0.125f, (int)e - 7) : ldexpf(m * 0.125f, -6);
    return (b & 128u) ? -v : v;
}

// K order within 16 values for `bits` (see decode32): column c of a fragment-ordered row holds value perm_src(c);
// value o sits in column perm_dst(o).
__device__ __forceinline__ int perm_src(int bits, int c) {
    int q = c >> 1, wh = c & 1;
    if (bits == 2) return wh ? q + 8 : q;
    int a = q < 4 ? q : q + 4;
    return wh ? a + 4 : a;
}
__device__ __forceinline__ int perm_dst(int bits, int o) {
    if (bits == 2) return 2 * (o & 7) + (o >> 3);
    int q = o < 8 ? (o & 3) : 4 + ((o - 8) & 3);
    int wh = o < 8 ? (o >> 2) : ((o - 8) >> 2);
    return 2 * q + wh;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = WARP / 2; m > 0; m >>= 1) v += SHFL_XOR(v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = WARP / 2; m > 0; m >>= 1) v = fmaxf(v, SHFL_XOR(v, m));
    return v;
}
// Sum over the block (blockDim.x a multiple of WARP, at most 1024). `red` holds >= 32 floats.
__device__ float block_sum(float v, float* red) {
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += red[i];
    return t;
}

// ---------------------------------------------------------------------------
// Dequantizing dot products. `xs` is the input vector (f32), `row` the row's
// codes, `srow` its scales. One warp computes one row.

template <int BITS>
__device__ __forceinline__ float unit_dot(const u8* row, int u, const float* xs, float s) {
    const float* x = xs + u * 8;
    float acc = 0.f;
    if (BITS == 4) {
        unsigned w = *(const unsigned*)(row + u * 4);
#pragma unroll
        for (int i = 0; i < 8; i++) acc += (float)((int)((w >> (4 * i)) & 15u) - 8) * x[i];
    } else if (BITS == 3) {
        const u8* p = row + u * 3;
        unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16);
#pragma unroll
        for (int i = 0; i < 8; i++) acc += (float)((int)((w >> (3 * i)) & 7u) - 4) * x[i];
    } else {
        const u8* p = row + u * 2;
        unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8);
#pragma unroll
        for (int i = 0; i < 8; i++) acc += (float)((int)((w >> (2 * i)) & 3u) - 2) * x[i];
    }
    return acc * s;
}

template <int BITS>
__device__ __forceinline__ float row_dot(const u8* row, const bf16* srow, int group, const float* xs, int K) {
    int lane = threadIdx.x % WARP;
    int units = K / 8, upg = group / 8;
    float acc = 0.f;
    for (int u = lane; u < units; u += WARP) acc += unit_dot<BITS>(row, u, xs, bf(srow[u / upg]));
    return warp_sum(acc);
}

__device__ __forceinline__ float row_dot_bits(int bits, const u8* row, const bf16* srow, int group, const float* xs, int K) {
    if (bits == 3) return row_dot<3>(row, srow, group, xs, K);
    if (bits == 2) return row_dot<2>(row, srow, group, xs, K);
    return row_dot<4>(row, srow, group, xs, K);
}

// ---------------------------------------------------------------------------
// Token table: gather, expand (4-bit, group 16), RMS norm with weight. grid T.
// Programmatic dependent launch (sm_90+): wait for the kernel before this one to finish (its writes are then
// visible), then let the next one start launching. No-op when launched without the attribute.
// ---------------------------------------------------------------------------
// K/V caches of the full-attention layers at 8 or 4 bits (kvb; 16 = bf16 rows as before). A row (one position,
// one kv head) is rotated by R = diag(sign) * Hadamard / sqrt(HD) first, then stored as one f32 scale (absmax /
// 127 or / 7) followed by the codes (int8, or int4 + 8 with two per byte, dim 2j in the low nibble). Queries are
// rotated the same way (q . k is unchanged); the attention output is rotated back (kv_unrot) before its gate.
__device__ __forceinline__ int kv_rb(int kvb) { return kvb == 4 ? 4 + HD / 2 : kvb == 8 ? 4 + HD : 2 * HD; }
__device__ __forceinline__ float hsign(int d) {
    unsigned x = (unsigned)d * 0x9E3779B1u;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13;
    return (x & 1u) ? -1.f : 1.f;
}
// Hadamard transform of the HD values held one per thread (threads 0..HD-1 of the block, all must call), s: HD
// floats of shared memory. inv = 0: R^T x (rotate), 1: R y (rotate back).
__device__ float hrot(float v, int d, float* s, int inv) {
    s[d] = inv ? v : v * hsign(d);
    __syncthreads();
#pragma unroll
    for (int len = 1; len < HD; len <<= 1) {
        float a = s[d], b = s[d ^ len];
        __syncthreads();
        s[d] = (d & len) ? b - a : a + b;
        __syncthreads();
    }
    float r = s[d] * rsqrtf((float)HD);
    __syncthreads();
    return inv ? r * hsign(d) : r;
}
__device__ float block_max(float v, float* red) {
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}
// Value v of dim d into cache row `row` (blockDim.x == HD, every thread calls).
__device__ void kv_put(u8* row, float v, int d, int kvb, float* s, float* red) {
    if (kvb == 16) { ((bf16*)row)[d] = tobf(v); return; }
    float y = hrot(v, d, s, 0);
    float qm = kvb == 4 ? 7.f : 127.f;
    float sc = block_max(fabsf(y), red) / qm;
    int c = sc > 0.f ? max(-(int)qm, min((int)qm, __float2int_rn(y / sc))) : 0;
    if (d == 0) *(float*)row = sc;
    if (kvb == 8) {
        ((signed char*)(row + 4))[d] = (signed char)c;
    } else {
        int o = SHFL_XOR(c, 1);
        if (!(d & 1)) row[4 + d / 2] = (u8)((c + 8) | ((o + 8) << 4));
    }
}
// Dims 4 lane .. 4 lane + 3 of a row.
__device__ __forceinline__ void kv_get4(const u8* row, int lane, int kvb, float* o) {
    if (kvb == 16) {
        uint2 k2 = *(const uint2*)(row + lane * 8);
        o[0] = __uint_as_float(k2.x << 16); o[1] = __uint_as_float(k2.x & 0xffff0000u);
        o[2] = __uint_as_float(k2.y << 16); o[3] = __uint_as_float(k2.y & 0xffff0000u);
    } else if (kvb == 8) {
        float sc = *(const float*)row;
        int w = *(const int*)(row + 4 + lane * 4);
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = (float)(signed char)(w >> (8 * i)) * sc;
    } else {
        float sc = *(const float*)row;
        unsigned w = *(const unsigned short*)(row + 4 + lane * 2);
#pragma unroll
        for (int i = 0; i < 4; i++) o[i] = (float)((int)((w >> (4 * i)) & 15u) - 8) * sc;
    }
}
// Dims 8 d8 .. 8 d8 + 7 of a row as 8 bf16 (a uint4).
__device__ __forceinline__ uint4 kv_get8(const u8* row, int d8, int kvb) {
    if (kvb == 16) return *(const uint4*)(row + d8 * 16);
    float sc = *(const float*)row, o[8];
    if (kvb == 8) {
        int w0 = *(const int*)(row + 4 + d8 * 8), w1 = *(const int*)(row + 8 + d8 * 8);
#pragma unroll
        for (int i = 0; i < 4; i++) { o[i] = (float)(signed char)(w0 >> (8 * i)) * sc; o[4 + i] = (float)(signed char)(w1 >> (8 * i)) * sc; }
    } else {
        unsigned w = *(const unsigned*)(row + 4 + d8 * 4);
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] = (float)((int)((w >> (4 * i)) & 15u) - 8) * sc;
    }
    uint4 r;
    unsigned* rw = (unsigned*)&r;
#pragma unroll
    for (int i = 0; i < 4; i++) rw[i] = (unsigned)tobf(o[2 * i]) | ((unsigned)tobf(o[2 * i + 1]) << 16);
    return r;
}

__device__ __forceinline__ void pdl_start() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// out: the stack's first block state, bf16.
extern "C" __global__ void embed(const int* ids, const u8* codes, const bf16* scale, const bf16* norm_w, bf16* out) { pdl_start();
    __shared__ float red[32];
    int t = blockIdx.x;
    long id = ids[t];
    const u8* c = codes + id * (H / 2);
    const bf16* s = scale + id * (H / 16);
    float v[H / 256 + 1];
    int n = 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        int code = (c[i / 2] >> ((i & 1) * 4)) & 15;
        float x = rbf((float)(code - 8) * bf(s[i / 16]));
        v[n++] = x;
        ss += x * x;
    }
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / H + EPS);
    n = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[(long)t * H + i] = tobf(v[n++] * r * bf(norm_w[i]));
}
// y = x widened to f32 (a bf16 block state read by an f32 kernel). grid ceil(n / 256), block 256.
extern "C" __global__ void widen(const bf16* x, float* y, long n) { pdl_start();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf(x[i]);
}
// A residual-stream value: bf16 (block states) or f32 (the attention residual), by flag.
__device__ __forceinline__ float sv(const void* p, bool f32, long i) {
    return f32 ? ((const float*)p)[i] : bf(((const bf16*)p)[i]);
}
__device__ __forceinline__ void sv_put(void* p, bool b16, long i, float v) {
    if (b16) ((bf16*)p)[i] = tobf(v); else ((float*)p)[i] = v;
}

// RMS norm with optional weight, output rounded to bf16. grid T.
extern "C" __global__ void rms_w(const float* x, const bf16* w, float* out, int C) { pdl_start();
    __shared__ float red[32];
    const float* xr = x + (long)blockIdx.x * C;
    float ss = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / C + EPS);
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        out[(long)blockIdx.x * C + i] = rbf(xr[i] * r * (w ? bf(w[i]) : 1.f));
}

// Block attention residual. States s_0..s_{n-1} ([T, H] each), queries q ([m, H] f32).
// out[j] ([T, H], j < m) = sum_i softmax_i(rms(s_i) . q_j / sqrt(H)) rms(s_i).
// With nw != 0 (m == 1): out = bf16(rms(out) * nw). grid T, block 768 (3 channels per thread).
// Loops run to the fixed maxima (6 states, 4 queries) so every array stays in registers.
template <int NQ>
__device__ __forceinline__ void mix_body(const void* s0, const void* s1, const void* s2, const void* s3,
                                         const void* s4, const void* s5, int n, const float* q, int m, float* out,
                                         int T, const bf16* nw, bf16* outh, int lastf) {
    const int PER = 3, NT = 768, NS = 6, NA = NS + NS * NQ;
    __shared__ float part[NT / 32][NA];
    __shared__ float tot[NA];
    __shared__ float red[32];
    const void* st[NS] = {s0, s1, s2, s3, s4, s5};
    int t = blockIdx.x, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    float v[NS][PER];
    float qv[NQ][PER];
#pragma unroll
    for (int j = 0; j < NQ; j++)
#pragma unroll
        for (int k = 0; k < PER; k++) qv[j][k] = j < m ? q[j * H + threadIdx.x + k * NT] : 0.f;
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NS; i++) {
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < PER; k++) {
            float x = i < n ? sv(st[i], i == lastf, (long)t * H + threadIdx.x + k * NT) : 0.f;
            v[i][k] = x;
            ss += x * x;
        }
        acc[i] = ss;
#pragma unroll
        for (int j = 0; j < NQ; j++) {
            float d = 0.f;
#pragma unroll
            for (int k = 0; k < PER; k++) d += v[i][k] * qv[j][k];
            acc[NS + i * NQ + j] = d;
        }
    }
#pragma unroll
    for (int a = 0; a < NA; a++) {
        float x = warp_sum(acc[a]);
        if (lane == 0) part[w][a] = x;
    }
    __syncthreads();
    if (threadIdx.x < NA) {
        float x = 0.f;
        for (int i = 0; i < NT / WARP; i++) x += part[i][threadIdx.x];
        tot[threadIdx.x] = x;
    }
    __syncthreads();
    float rinv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) rinv[i] = rsqrtf(tot[i] / H + EPS);
#pragma unroll
    for (int j = 0; j < NQ; j++) {
        if (j >= m) break;
        float lg[NS], mx = -1e30f;
#pragma unroll
        for (int i = 0; i < NS; i++) {
            lg[i] = i < n ? tot[NS + i * NQ + j] * rinv[i] * rsqrtf((float)H) : -1e30f;
            mx = fmaxf(mx, lg[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < NS; i++) { lg[i] = i < n ? __expf(lg[i] - mx) : 0.f; den += lg[i]; }
        float o[PER], ss = 0.f;
#pragma unroll
        for (int k = 0; k < PER; k++) {
            o[k] = 0.f;
#pragma unroll
            for (int i = 0; i < NS; i++) o[k] += lg[i] / den * v[i][k] * rinv[i];
            ss += o[k] * o[k];
        }
        float r = 1.f;
        if (nw) r = rsqrtf(block_sum(ss, red) / H + EPS);
#pragma unroll
        for (int k = 0; k < PER; k++) {
            int c = threadIdx.x + k * NT;
            float ov = nw ? rbf(o[k] * r * bf(nw[c])) : o[k];
            out[((long)j * T + t) * H + c] = ov;
            if (outh) outh[((long)j * T + t) * H + c] = tobf(ov);
        }
    }
}

// Variants by the number of queries, so only the needed reductions run.
// States are bf16 (the block stack) except state lastf (f32; -1: none).
extern "C" __global__ void mix(const void* s0, const void* s1, const void* s2, const void* s3,
                               const void* s4, const void* s5, int n, const float* q, int m, float* out, int T,
                               const bf16* nw, bf16* outh, int lastf) { pdl_start();
    if (m == 1) mix_body<1>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
    else if (m == 3) mix_body<3>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
    else mix_body<4>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
}

// mix with one warp per token (no block barriers): pass 1 the norms and the query dots, then per output a pass over
// the states again (mostly from L2; one sweep for all outputs was slower: registers), with nw first its norm. Each lane takes 8 adjacent channels
// per step. Same formulas as mix_body; the sums run in another order. grid ceil(T / 8), block 256.
__device__ __forceinline__ void ld8(const void* p, bool f32, long i, float x[8]) {
    if (f32) {
        float4 a = *(const float4*)((const float*)p + i), b = *(const float4*)((const float*)p + i + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else {
        uint4 u = *(const uint4*)((const bf16*)p + i);
        unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; e++) { x[2 * e] = __uint_as_float(w[e] << 16); x[2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u); }
    }
}
template <int NQ>
__device__ __forceinline__ void mixw_body(const void* s0, const void* s1, const void* s2, const void* s3,
                                          const void* s4, const void* s5, int n, const float* q, int m, float* out,
                                          int T, const bf16* nw, bf16* outh, int lastf) {
    const int NS = 6, NA = NS + NS * NQ;
    const void* st[NS] = {s0, s1, s2, s3, s4, s5};
    const int lane = threadIdx.x % WARP, t = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (t >= T) return;
    const long row = (long)t * H;
    float acc[NA];
#pragma unroll
    for (int a = 0; a < NA; a++) acc[a] = 0.f;
    for (int c = lane * 8; c < H; c += WARP * 8) {
        float qv[NQ][8];
#pragma unroll
        for (int j = 0; j < NQ; j++) {
            if (j < m) ld8(q + j * H, true, c, qv[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; e++) qv[j][e] = 0.f;
            }
        }
#pragma unroll
        for (int i = 0; i < NS; i++) {
            if (i >= n) break;
            float x[8];
            ld8(st[i], i == lastf, row + c, x);
#pragma unroll
            for (int e = 0; e < 8; e++) {
                acc[i] += x[e] * x[e];
#pragma unroll
                for (int j = 0; j < NQ; j++) acc[NS + i * NQ + j] += x[e] * qv[j][e];
            }
        }
    }
#pragma unroll
    for (int a = 0; a < NA; a++) acc[a] = warp_sum(acc[a]);
    float rinv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) rinv[i] = rsqrtf(acc[i] / H + EPS);
#pragma unroll
    for (int j = 0; j < NQ; j++) {
        if (j >= m) break;
        float lg[NS], mx = -1e30f;
#pragma unroll
        for (int i = 0; i < NS; i++) {
            lg[i] = i < n ? acc[NS + i * NQ + j] * rinv[i] * rsqrtf((float)H) : -1e30f;
            mx = fmaxf(mx, lg[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < NS; i++) { lg[i] = i < n ? __expf(lg[i] - mx) : 0.f; den += lg[i]; }
        float* orow = out + ((long)j * T + t) * H;
        bf16* hrow = outh ? outh + ((long)j * T + t) * H : nullptr;
        float r = 1.f;
        for (int pass = nw ? 0 : 1; pass < 2; pass++) {
            float ss = 0.f;
            for (int c = lane * 8; c < H; c += WARP * 8) {
                float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < NS; i++) {
                    if (i >= n) break;
                    float x[8];
                    ld8(st[i], i == lastf, row + c, x);
#pragma unroll
                    for (int e = 0; e < 8; e++) o[e] += lg[i] / den * x[e] * rinv[i];
                }
                if (pass == 0) {
#pragma unroll
                    for (int e = 0; e < 8; e++) ss += o[e] * o[e];
                    continue;
                }
                float ov[8];
#pragma unroll
                for (int e = 0; e < 8; e++) ov[e] = nw ? rbf(o[e] * r * bf(nw[c + e])) : o[e];
                *(float4*)(orow + c) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                *(float4*)(orow + c + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
                if (hrow) {
                    uint4 u;
                    u.x = (unsigned)tobf(ov[0]) | ((unsigned)tobf(ov[1]) << 16); u.y = (unsigned)tobf(ov[2]) | ((unsigned)tobf(ov[3]) << 16);
                    u.z = (unsigned)tobf(ov[4]) | ((unsigned)tobf(ov[5]) << 16); u.w = (unsigned)tobf(ov[6]) | ((unsigned)tobf(ov[7]) << 16);
                    *(uint4*)(hrow + c) = u;
                }
            }
            if (pass == 0) r = rsqrtf(warp_sum(ss) / H + EPS);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) mix_w(const void* s0, const void* s1, const void* s2, const void* s3,
                                 const void* s4, const void* s5, int n, const float* q, int m, float* out, int T,
                                 const bf16* nw, bf16* outh, int lastf) { pdl_start();
    if (m == 1) mixw_body<1>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
    else if (m == 3) mixw_body<3>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
    else mixw_body<4>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw, outh, lastf);
}

// Message controllers (loop passes 2 and 3): each mixes a pass message m into a stream h:
// z = bf16([rms(h), rms(m)] @ down^T) (64), out = (1 - tanh(z . f_i)) h_i + tanh(z . g_i) m_i.
// Up to 3 controllers per launch (blockIdx.y). Two kernels: gate_z then gate_out.
struct Gates {
    const float* h[3];
    const float* m[3];
    const bf16* down[3];
    const bf16* fw[3];
    const bf16* gw[3];
    float* out[3];
    float* z;  // [3][T][64]
};

// grid (64 / (block/WARP), n gates, T), block 256.
extern "C" __global__ void gate_z(Gates G, int T) { pdl_start();
    __shared__ float red[32];
    __shared__ float cat[2 * H];
    int gi = blockIdx.y, t = blockIdx.z;
    const float* hr = G.h[gi] + (long)t * H;
    const float* mr = G.m[gi] + (long)t * H;
    float sh = 0.f, sm = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { sh += hr[i] * hr[i]; sm += mr[i] * mr[i]; }
    sh = block_sum(sh, red);
    sm = block_sum(sm, red);
    float rh = rsqrtf(sh / H + EPS), rm = rsqrtf(sm / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) { cat[i] = rbf(hr[i] * rh); cat[H + i] = rbf(mr[i] * rm); }
    __syncthreads();
    int lane = threadIdx.x % WARP;
    int k = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (k >= 64) return;
    const bf16* d = G.down[gi] + (long)k * 2 * H;
    float acc = 0.f;
    for (int i = lane; i < 2 * H; i += WARP) acc += cat[i] * bf(d[i]);
    acc = warp_sum(acc);
    if (lane == 0) G.z[((long)gi * T + t) * 64 + k] = rbf(acc);
}

// One warp per channel. grid (H / (block/WARP), n gates, T), block 256.
extern "C" __global__ void gate_out(Gates G, int T) { pdl_start();
    int gi = blockIdx.y, t = blockIdx.z, lane = threadIdx.x % WARP;
    int i = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (i >= H) return;
    const float* z = G.z + ((long)gi * T + t) * 64;
    float f = 0.f, g = 0.f;
    for (int k = lane; k < 64; k += WARP) {
        f += z[k] * bf(G.fw[gi][i * 64 + k]);
        g += z[k] * bf(G.gw[gi][i * 64 + k]);
    }
    f = warp_sum(f);
    g = warp_sum(g);
    if (lane == 0) {
        long o = (long)t * H + i;
        G.out[gi][o] = (1.f - tanhf(f)) * G.h[gi][o] + tanhf(g) * G.m[gi][o];
    }
}

// Prompt reading: the second step for 8 tokens per block, so each weight row is read once per 8 tokens.
// gate_out8: grid (H / (block/WARP), n, ceil(T / 8)), block 256.
extern "C" __global__ void gate_out8(Gates G, int T) { pdl_start();
    int gi = blockIdx.y, t0 = blockIdx.z * 8, nt = min(8, T - t0), lane = threadIdx.x % WARP;
    int i = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (i >= H) return;
    float f0 = bf(G.fw[gi][i * 64 + lane]), f1 = bf(G.fw[gi][i * 64 + lane + 32]);
    float g0 = bf(G.gw[gi][i * 64 + lane]), g1 = bf(G.gw[gi][i * 64 + lane + 32]);
    for (int tt = 0; tt < nt; tt++) {
        const float* z = G.z + ((long)gi * T + t0 + tt) * 64;
        float z0 = z[lane], z1 = z[lane + 32];
        float f = 0.f, g = 0.f;
        f += z0 * f0; f += z1 * f1;
        g += z0 * g0; g += z1 * g1;
        f = warp_sum(f);
        g = warp_sum(g);
        if (lane == 0) {
            long o = (long)(t0 + tt) * H + i;
            G.out[gi][o] = (1.f - tanhf(f)) * G.h[gi][o] + tanhf(g) * G.m[gi][o];
        }
    }
}

// gate_out8 with 32 channels x 8 tokens per block: the sums as gate_out8, then h / m / out read and written
// along the channels. grid (H / 32, n gates, ceil(T / 8)), block 256.
extern "C" __global__ void gate_out32(Gates G, int T) { pdl_start();
    __shared__ float zs[8][64];
    __shared__ float fs[8][32], gs[8][32];
    int gi = blockIdx.y, t0 = blockIdx.z * 8, nt = min(8, T - t0), c0 = blockIdx.x * 32;
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    for (int e = threadIdx.x; e < 8 * 64; e += blockDim.x) {
        int tt = e / 64;
        zs[tt][e % 64] = tt < nt ? G.z[((long)gi * T + t0 + tt) * 64 + e % 64] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int c = w * 4 + j, i = c0 + c;
        float f0 = bf(G.fw[gi][i * 64 + lane]), f1 = bf(G.fw[gi][i * 64 + lane + 32]);
        float g0 = bf(G.gw[gi][i * 64 + lane]), g1 = bf(G.gw[gi][i * 64 + lane + 32]);
#pragma unroll
        for (int tt = 0; tt < 8; tt++) {
            float z0 = zs[tt][lane], z1 = zs[tt][lane + 32];
            float f = 0.f, g = 0.f;
            f += z0 * f0; f += z1 * f1;
            g += z0 * g0; g += z1 * g1;
            f = warp_sum(f);
            g = warp_sum(g);
            if (lane == 0) { fs[tt][c] = f; gs[tt][c] = g; }
        }
    }
    __syncthreads();
    int tt = threadIdx.x / 32, c = threadIdx.x % 32;
    if (tt < nt) {
        long o = (long)(t0 + tt) * H + c0 + c;
        G.out[gi][o] = (1.f - tanhf(fs[tt][c])) * G.h[gi][o] + tanhf(gs[tt][c]) * G.m[gi][o];
    }
}

// Few tokens: gate_out with 32 channels x 8 tokens per block and one output per thread, the channels' f / g rows
// (bf16 pairs, rows padded against bank conflicts) and the tokens' z in shared memory.
// grid (H / 32, n gates, ceil(T / 8)), block 256.
extern "C" __global__ void gate_outb(Gates G, int T) { pdl_start();
    __shared__ float zs[8][64];
    __shared__ unsigned fw[32][33], gw[32][33];
    int gi = blockIdx.y, t0 = blockIdx.z * 8, nt = min(8, T - t0), c0 = blockIdx.x * 32;
    for (int e = threadIdx.x; e < 8 * 64; e += blockDim.x) {
        int tt = e / 64;
        zs[tt][e % 64] = tt < nt ? G.z[((long)gi * T + t0 + tt) * 64 + e % 64] : 0.f;
    }
    const unsigned* F = (const unsigned*)(G.fw[gi] + (long)c0 * 64);
    const unsigned* Gw = (const unsigned*)(G.gw[gi] + (long)c0 * 64);
    for (int e = threadIdx.x; e < 32 * 32; e += blockDim.x) {
        fw[e / 32][e % 32] = F[e];
        gw[e / 32][e % 32] = Gw[e];
    }
    __syncthreads();
    int tt = threadIdx.x / 32, c = threadIdx.x % 32;
    if (tt >= nt) return;
    float f = 0.f, g = 0.f;
#pragma unroll 8
    for (int k2 = 0; k2 < 32; k2++) {
        unsigned a = fw[c][k2], b = gw[c][k2];
        float z0 = zs[tt][2 * k2], z1 = zs[tt][2 * k2 + 1];
        f += z0 * __uint_as_float(a << 16) + z1 * __uint_as_float(a & 0xffff0000u);
        g += z0 * __uint_as_float(b << 16) + z1 * __uint_as_float(b & 0xffff0000u);
    }
    long o = (long)(t0 + tt) * H + c0 + c;
    G.out[gi][o] = (1.f - tanhf(f)) * G.h[gi][o] + tanhf(g) * G.m[gi][o];
}

// Up to 3 RMS norms with weights (output bf16). grid (T, n), block 768.
struct Norms {
    const float* x[3];
    const bf16* w[3];
    float* out[3];
    bf16* outh[3];  // row-major bf16 copies (Humming's inputs), or 0
};
// rms3 that also writes bf16 copies in the 4-bit fragment order (for the few-token matrices). outh[j] may be 0.
struct NormsP {
    const float* x[3];
    const bf16* w[3];
    float* out[3];
    bf16* outh[3];
};
extern "C" __global__ void rms3p(NormsP N) { pdl_start();
    __shared__ float red[32];
    int j = blockIdx.y;
    const float* xr = N.x[j] + (long)blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = rbf(xr[i] * r * bf(N.w[j][i]));
        N.out[j][(long)blockIdx.x * H + i] = v;
        if (N.outh[j]) N.outh[j][(long)blockIdx.x * H + (i & ~15) + perm_dst(4, i & 15)] = tobf(v);
    }
}

extern "C" __global__ void rms3(Norms N) { pdl_start();
    __shared__ float red[32];
    int j = blockIdx.y;
    const float* xr = N.x[j] + (long)blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / H + EPS);
    bf16* oh = N.outh[j];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = rbf(xr[i] * r * bf(N.w[j][i]));
        N.out[j][(long)blockIdx.x * H + i] = v;
        if (oh) oh[(long)blockIdx.x * H + i] = tobf(v);
    }
}

__device__ __forceinline__ unsigned pack2(float a, float b) { return (unsigned)tobf(a) | ((unsigned)tobf(b) << 16); }

// y[t, n] = x[t, :] . W[n, :] for a 4-bit matrix (group 16 or 32), up to 8 tokens per weight read.
// grid (ceil(N / (block/WARP)), ceil(T / 8)), block 256, shared 8 * K * 2 bytes.
// mode 0: y rounded to bf16; 1: f32; 2: f32 then softcap(cap).
__device__ __forceinline__ void q4_rows(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K,
                                        int group, float* y, int ldy, int mode, float cap, int T, int rblock,
                                        bf16* xs16, int rpw) {
    int t0 = blockIdx.y * 8;
    int nt = min(8, T - t0);
    if (T == 1) {
        // one token: x goes to shared memory once per block as bf16 (its values are bf16 already), in 16-byte
        // units u stored at u ^ ((u >> 2) & 7) so that the lanes' reads don't conflict. rpw (1, 2 or 4) rows
        // per warp share each read of x; 32 codes per 16-byte load. Blocks cover rpw * (block/WARP) rows.
        unsigned* xs = (unsigned*)xs16;
        for (int u = threadIdx.x; u < K / 8; u += blockDim.x) {
            const float4* xp = (const float4*)(x + u * 8);
            float4 a = xp[0], b = xp[1];
            *(uint4*)(xs + (u ^ ((u >> 2) & 7)) * 4) = make_uint4(pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w));
        }
        __syncthreads();
        const int R = 4;
        int r0 = (rblock * (blockDim.x / WARP) + threadIdx.x / WARP) * rpw;
        if (r0 >= N) return;
        int lane = threadIdx.x % WARP;
        int nr = min(rpw, N - r0);
        float acc[R] = {0.f, 0.f, 0.f, 0.f};
        for (int c = lane; c < K / 32; c += WARP) {
            float4 xv[8];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int u = c * 4 + q;
                uint4 v = *(const uint4*)(xs + (u ^ ((u >> 2) & 7)) * 4);
                xv[2 * q] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                        __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
                xv[2 * q + 1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                            __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
            }
#pragma unroll
            for (int j = 0; j < R; j++) {
                if (j >= nr) break;
                long r = r0 + j;
                uint4 w = ((const uint4*)(codes + r * (K / 2)))[c];
                unsigned ws[4] = {w.x, w.y, w.z, w.w};
                float a0 = 0.f, a1 = 0.f;
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    unsigned wq = ws[q / 2] >> ((q % 2) * 16);
                    float d = (float)((int)(wq & 15u) - 8) * xv[q].x + (float)((int)((wq >> 4) & 15u) - 8) * xv[q].y +
                              (float)((int)((wq >> 8) & 15u) - 8) * xv[q].z + (float)((int)((wq >> 12) & 15u) - 8) * xv[q].w;
                    if (q < 4) a0 += d; else a1 += d;
                }
                const bf16* srow = scale + r * (K / group);
                if (group == 32) acc[j] += (a0 + a1) * bf(srow[c]);
                else acc[j] += a0 * bf(srow[2 * c]) + a1 * bf(srow[2 * c + 1]);
            }
        }
#pragma unroll
        for (int j = 0; j < R; j++) {
            float a = warp_sum(acc[j]);
            if (lane == 0 && j < nr) {
                if (mode == 0) a = rbf(a);
                else if (mode == 2) a = tanhf(a / cap) * cap;
                y[r0 + j] = a;
            }
        }
        return;
    }
    for (int i = threadIdx.x; i < nt * K; i += blockDim.x) {
        int tt = i / K, k = i - tt * K;
        xs16[i] = tobf(x[(long)(t0 + tt) * ldx + k]);
    }
    __syncthreads();
    int r = rblock * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (r >= N) return;
    int lane = threadIdx.x % WARP;
    const uint4* row = (const uint4*)(codes + (long)r * (K / 2));
    const bf16* srow = scale + (long)r * (K / group);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    int chunks = K / 32;  // 16 bytes = 32 codes each
    for (int c = lane; c < chunks; c += WARP) {
        uint4 w = row[c];
        unsigned ws[4] = {w.x, w.y, w.z, w.w};
        float v[32];
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < 8; i++) v[q * 8 + i] = (float)((int)((ws[q] >> (4 * i)) & 15u) - 8);
        if (group == 32) {
            float sc = bf(srow[c]);
#pragma unroll
            for (int i = 0; i < 32; i++) v[i] *= sc;
        } else {
            float s0 = bf(srow[2 * c]), s1 = bf(srow[2 * c + 1]);
#pragma unroll
            for (int i = 0; i < 16; i++) { v[i] *= s0; v[16 + i] *= s1; }
        }
        for (int tt = 0; tt < nt; tt++) {
            const bf16* xr = xs16 + tt * K + c * 32;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) a += v[i] * bf(xr[i]);
            acc[tt] += a;
        }
    }
    for (int tt = 0; tt < nt; tt++) {
        float d = warp_sum(acc[tt]);
        if (lane == 0) {
            if (mode == 0) d = rbf(d);
            else if (mode == 2) d = tanhf(d / cap) * cap;
            y[(long)(t0 + tt) * ldy + r] = d;
        }
    }
}

extern "C" __global__ void q4mv(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K, int group,
                                float* y, int ldy, int mode, float cap, int T, int rpw) { pdl_start();
    extern __shared__ bf16 xs16[];
    q4_rows(x, ldx, codes, scale, N, K, group, y, ldy, mode, cap, T, blockIdx.x, xs16, rpw);
}

// Several 4-bit matrices (K = H, group 32) with their own inputs in one launch, outputs bf16.
struct Seg {
    const u8* codes;
    const bf16* scale;
    const float* x;
    float* y;
    int n;
    int blocks;
};
struct Segs {
    Seg s[8];
    int count;
};
// grid (sum of blocks, ceil(T / 8)), block 256, shared 8 * H * 2 bytes.
extern "C" __global__ void q4seg(Segs S, int T, int rpw) { pdl_start();
    extern __shared__ bf16 xs16[];
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    q4_rows(g.x, H, g.codes, g.scale, g.n, H, 32, g.y, g.n, 0, 0.f, T, b, xs16, rpw);
}

// Same with a bf16 matrix (attention sinks). mode 0 only.
extern "C" __global__ void bmv(const float* x, int ldx, const bf16* w, int N, int K, float* y, int ldy) { pdl_start();
    int t = blockIdx.y;
    int r = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (r >= N) return;
    int lane = threadIdx.x % WARP;
    float acc = 0.f;
    for (int i = lane; i < K; i += WARP) acc += x[(long)t * ldx + i] * bf(w[(long)r * K + i]);
    acc = warp_sum(acc);
    if (lane == 0) y[(long)t * ldy + r] = rbf(acc);
}

// q and r of one token: scale, L2 clip per head, log scaling on full-attention layers, bf16.
// grid T, block NH * WARP (one warp per head).
extern "C" __global__ void qr_prep(const float* qraw, const float* rraw, const bf16* q_scale, const bf16* r_scale,
                                   int full, const int* posp, float qclip, float rclip, float log_alpha, float log_floor,
                                   float* q, float* r) { pdl_start();
    int t = blockIdx.x, h = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int pos0 = *posp;
    float ls = 1.f;
    if (full) ls = 1.f + log_alpha * logf(fmaxf((float)(pos0 + t + 1) / log_floor, 1.f));
    const int QP = HD / WARP > 0 ? HD / WARP : 1;
    float qv[HD / 32];
    float ss = 0.f;
    int nq = 0;
    for (int d = lane; d < HD; d += WARP) {
        float v = qraw[(long)t * NH * HD + h * HD + d] * bf(q_scale[h * HD + d]);
        qv[nq++] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    float f = fminf(qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls;
    nq = 0;
    for (int d = lane; d < HD; d += WARP) q[(long)t * NH * HD + h * HD + d] = rbf(qv[nq++] * f);
    float rv = 0.f;
    if (lane < DREL) rv = rraw[(long)t * NH * DREL + h * DREL + lane] * bf(r_scale[h * DREL + lane]);
    float rs = warp_sum(rv * rv);
    float g = fminf(rclip / (sqrtf(rs) + 1e-6f), 1.f) * ls;
    if (lane < DREL) r[(long)t * NH * DREL + h * DREL + lane] = rbf(rv * g);
    (void)QP;
}

// Short causal convolution over tokens, kernel 4, one thread per channel, tokens in order.
// Static taps w[c*4 + j] (j = 0 oldest) or, when dyn != 0, taps static_w[lag*C + c] + dyn[t*NKV*4 + (c/HD)*4 + lag]
// (lag 0 = current token). state[3*C] holds the 3 previous inputs (oldest first) and is updated.
// out = (conv + x) / sqrt(norm); out_mode 0: f32, 1: rounded to bf16.
// With add != 0: out = add + bf16(conv) (out_mode 1: then rounded to bf16).
// With wt != 0, x is y8 [T, 8, C] and the input is bf16(sum_k y8[t, k] * wt[t, k]) (the experts' weighted sum).
// fmt: bit 1 add is bf16, bit 2 out is bf16 (block states), else f32.
extern "C" __global__ void sconv(const float* x, const bf16* w, const float* dyn, float* state, void* out,
                                 int T, int C, int out_mode, const void* add, const float* wt, int fmt) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float p0 = state[c], p1 = state[C + c], p2 = state[2 * C + c];
    float norm = dyn ? rsqrtf(9.f) : rsqrtf(5.f);
    for (int t = 0; t < T; t++) {
        float xc;
        if (wt) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) acc += x[((long)t * 8 + k) * C + c] * wt[t * 8 + k];
            xc = rbf(acc);
        } else {
            xc = x[(long)t * C + c];
        }
        float y;
        if (dyn) {
            const float* d = dyn + (long)t * NKV * 4 + (c / HD) * 4;
            y = xc * (bf(w[c]) + d[0]) + p2 * (bf(w[C + c]) + d[1]) + p1 * (bf(w[2 * C + c]) + d[2]) +
                p0 * (bf(w[3 * C + c]) + d[3]);
        } else {
            y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
        }
        float o = (y + xc) * norm;
        if (add) o = sv(add, !(fmt & 1), (long)t * C + c) + rbf(o);
        sv_put(out, fmt & 2, (long)t * C + c, out_mode ? rbf(o) : o);
        p0 = p1; p1 = p2; p2 = xc;
    }
    state[c] = p0; state[C + c] = p1; state[2 * C + c] = p2;
}

// Attention inputs of T tokens in one launch, block HD threads:
//  blocks 0..NH-1: q and r of head h (scale, L2 clip, log scaling on full layers, bf16);
//  blocks NH..NH+2*NKV-1: k or v of kv head h: short convolution over the tokens (static taps cw[c*4+j],
//  or static_w[lag*C+c] + dyn when dyn != 0), then k L2-clipped / v RMS-normed per token, bf16 into the cache.
struct AttnPrep {
    const float* qraw; const float* rraw; const bf16* q_scale; const bf16* r_scale;
    const float* kraw; const float* vraw; const bf16* kw; const bf16* vw; const float* kdyn; const float* vdyn;
    float* ck; float* cv; u8* kc; u8* vc; float* q; float* r; const int* posp;
    int ring; int full; int kvb; float qclip; float rclip; float log_alpha; float log_floor;
};
extern "C" __global__ void attn_prep(AttnPrep A, int T) { pdl_start();
    __shared__ float red[32];
    __shared__ float hs[HD];
    int b = blockIdx.x, d = threadIdx.x;
    int pos0 = *A.posp;
    int kvb = A.full ? A.kvb : 16;
    if (b < NH) {
        int h = b;
        for (int t = 0; t < T; t++) {
            float ls = 1.f;
            if (A.full) ls = 1.f + A.log_alpha * logf(fmaxf((float)(pos0 + t + 1) / A.log_floor, 1.f));
            float v = A.qraw[(long)t * NH * HD + h * HD + d] * bf(A.q_scale[h * HD + d]);
            float ss = block_sum(v * v, red);
            float qq = rbf(v * fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls);
            A.q[(long)t * NH * HD + h * HD + d] = kvb < 16 ? rbf(hrot(qq, d, hs, 0)) : qq;
            float rv = d < DREL ? A.rraw[(long)t * NH * DREL + h * DREL + d] * bf(A.r_scale[h * DREL + d]) : 0.f;
            float rs = block_sum(rv * rv, red);
            if (d < DREL) A.r[(long)t * NH * DREL + h * DREL + d] = rbf(rv * fminf(A.rclip / (sqrtf(rs) + 1e-6f), 1.f) * ls);
        }
        return;
    }
    int isv = (b - NH) / NKV, h = (b - NH) % NKV;
    int c = h * HD + d;
    const int C = NKV * HD;
    const float* x = isv ? A.vraw : A.kraw;
    const bf16* w = isv ? A.vw : A.kw;
    const float* dyn = isv ? A.vdyn : A.kdyn;
    float* st = isv ? A.cv : A.ck;
    u8* cache = isv ? A.vc : A.kc;
    float p0 = st[c], p1 = st[C + c], p2 = st[2 * C + c];
    float norm = dyn ? rsqrtf(9.f) : rsqrtf(5.f);
    for (int t = 0; t < T; t++) {
        float xc = x[(long)t * C + c];
        float y;
        if (dyn) {
            const float* dd = dyn + (long)t * NKV * 4 + h * 4;
            y = xc * (bf(w[c]) + dd[0]) + p2 * (bf(w[C + c]) + dd[1]) + p1 * (bf(w[2 * C + c]) + dd[2]) +
                p0 * (bf(w[3 * C + c]) + dd[3]);
        } else {
            y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
        }
        float o = (y + xc) * norm;
        float ss = block_sum(o * o, red);
        float f = isv ? rsqrtf(ss / HD + EPS) : fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f);
        long slot = (long)((pos0 + t) % A.ring);
        kv_put(cache + (slot * NKV + h) * kv_rb(kvb), o * f, d, kvb, hs, red);
        p0 = p1; p1 = p2; p2 = xc;
    }
    st[c] = p0; st[C + c] = p1; st[2 * C + c] = p2;
}

// Writing for several conversations at once (one token per row): attn_prep for row t = blockIdx.y of the
// conversation in cache slot slots[t] at position posb[t]; its k/v caches at A.kc / A.vc + slots[t] * kvs and
// its convolution states at A.ck / A.cv + slots[t] * sts. grid (NH + 2 * NKV, rows), block HD.
// seg != 0: a conversation may have several rows (a prompt read along with the replies): seg[0..nseg] are offsets
// into the row list seg[nseg + 1..], one segment per conversation with its rows in position order; the k/v blocks
// (blockIdx.y = segment) run the convolution over their segment's rows in order. grid (NH + 2 * NKV, max(T, nseg)).
__device__ __forceinline__ void kv_conv_row(const AttnPrep& A, int isv, int h, int d, int c, int t, int pos,
                                            float* p, float* red, float* hs, u8* cache, int kvb) {
    const int C = NKV * HD;
    const float* x = isv ? A.vraw : A.kraw;
    const bf16* w = isv ? A.vw : A.kw;
    const float* dyn = isv ? A.vdyn : A.kdyn;
    float xc = x[(long)t * C + c];
    float y;
    if (dyn) {
        const float* dd = dyn + (long)t * NKV * 4 + h * 4;
        y = xc * (bf(w[c]) + dd[0]) + p[2] * (bf(w[C + c]) + dd[1]) + p[1] * (bf(w[2 * C + c]) + dd[2]) +
            p[0] * (bf(w[3 * C + c]) + dd[3]);
    } else {
        y = p[0] * bf(w[c * 4]) + p[1] * bf(w[c * 4 + 1]) + p[2] * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
    }
    float o = (y + xc) * (dyn ? rsqrtf(9.f) : rsqrtf(5.f));
    float ss = block_sum(o * o, red);
    float f = isv ? rsqrtf(ss / HD + EPS) : fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f);
    kv_put(cache + ((long)(pos % A.ring) * NKV + h) * kv_rb(kvb), o * f, d, kvb, hs, red);
    p[0] = p[1]; p[1] = p[2]; p[2] = xc;
}
// hist != 0 (speculative verify, seg != 0): per segment the 3 state rows before the step then each row's input,
// rows [t * 11, t * 11 + 11) of NKV * HD values, k at hist, v at hist + hstride (conv_commit keeps the accepted state).
extern "C" __global__ void attn_prep_b(AttnPrep A, const int* slots, const int* posb, long kvs, int sts,
                                       const int* seg, int nseg, int T, float* hist, long hstride) { pdl_start();
    __shared__ float red[32];
    __shared__ float hs[HD];
    int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    int kvb = A.full ? A.kvb : 16;
    if (b < NH) {
        if (seg && t >= T) return;
        int pos = posb[t];
        int h = b;
        float ls = 1.f;
        if (A.full) ls = 1.f + A.log_alpha * logf(fmaxf((float)(pos + 1) / A.log_floor, 1.f));
        float v = A.qraw[(long)t * NH * HD + h * HD + d] * bf(A.q_scale[h * HD + d]);
        float ss = block_sum(v * v, red);
        float qq = rbf(v * fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls);
        A.q[(long)t * NH * HD + h * HD + d] = kvb < 16 ? rbf(hrot(qq, d, hs, 0)) : qq;
        float rv = d < DREL ? A.rraw[(long)t * NH * DREL + h * DREL + d] * bf(A.r_scale[h * DREL + d]) : 0.f;
        float rs = block_sum(rv * rv, red);
        if (d < DREL) A.r[(long)t * NH * DREL + h * DREL + d] = rbf(rv * fminf(A.rclip / (sqrtf(rs) + 1e-6f), 1.f) * ls);
        return;
    }
    int isv = (b - NH) / NKV, h = (b - NH) % NKV;
    int c = h * HD + d;
    const int C = NKV * HD;
    int r0 = t, r1 = t + 1;
    const int* rl = nullptr;
    if (seg) {
        if (t >= nseg) return;
        r0 = seg[t]; r1 = seg[t + 1]; rl = seg + nseg + 1;
    }
    long sl = slots[rl ? rl[r0] : t];
    float* st = (isv ? A.cv : A.ck) + sl * sts;
    u8* cache = (isv ? A.vc : A.kc) + sl * kvs;
    float p[3] = {st[c], st[C + c], st[2 * C + c]};
    float* hr = hist ? hist + isv * hstride + (long)t * 11 * C : nullptr;
    if (hr) { hr[c] = p[0]; hr[C + c] = p[1]; hr[2 * C + c] = p[2]; }
    for (int i = r0; i < r1; i++) {
        int row = rl ? rl[i] : i;
        kv_conv_row(A, isv, h, d, c, row, posb[row], p, red, hs, cache, kvb);
        if (hr) hr[(long)(3 + i - r0) * C + c] = p[2];
    }
    st[c] = p[0]; st[C + c] = p[1]; st[2 * C + c] = p[2];
}

// sconv (static taps) for several conversations at once: row t's state at state + slots[t] * sts.
// grid (ceil(C/128), rows), block 128. seg != 0 (as attn_prep_b): blockIdx.y is a segment, its rows in order;
// grid (ceil(C/128), nseg).
extern "C" __global__ void sconv_b(const float* x, const bf16* w, float* state, const int* slots, int sts, void* out,
                                   int C, int out_mode, const void* add, const float* wt, int fmt,
                                   const int* seg, int nseg, float* hist) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    int r0 = t, r1 = t + 1;
    const int* rl = nullptr;
    if (seg) {
        if (t >= nseg) return;
        r0 = seg[t]; r1 = seg[t + 1]; rl = seg + nseg + 1;
    }
    float* st = state + (long)slots[rl ? rl[r0] : t] * sts;
    float p0 = st[c], p1 = st[C + c], p2 = st[2 * C + c];
    float* hr = hist ? hist + (long)t * 11 * C : nullptr;
    if (hr) { hr[c] = p0; hr[C + c] = p1; hr[2 * C + c] = p2; }
    for (int i = r0; i < r1; i++) {
        int row = rl ? rl[i] : i;
        float xc;
        if (wt) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) acc += x[((long)row * 8 + k) * C + c] * wt[row * 8 + k];
            xc = rbf(acc);
        } else {
            xc = x[(long)row * C + c];
        }
        float y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
        float o = (y + xc) * rsqrtf(5.f);
        if (add) o = sv(add, !(fmt & 1), (long)row * C + c) + rbf(o);
        sv_put(out, fmt & 2, (long)row * C + c, out_mode ? rbf(o) : o);
        p0 = p1; p1 = p2; p2 = xc;
        if (hr) hr[(long)(3 + i - r0) * C + c] = xc;
    }
    st[c] = p0; st[C + c] = p1; st[2 * C + c] = p2;
}

// ---------------------------------------------------------------------------
// Prompt reading: short convolutions with the tokens in parallel. Each output reads its 3 previous inputs
// (from the state before the chunk for the first tokens); the state is updated afterwards by conv_state.

// A dense output read as f32 (row width w) or, when h != 0, as bf16 rows of ld values (Humming's output, a
// column slice of a wider matrix).
__device__ __forceinline__ float apv(const float* f, const bf16* h, int ld, int w, long t, int i) {
    return h ? bf(h[t * ld + i]) : f[t * w + i];
}
// prev_in over such an output
__device__ __forceinline__ float prev_in_h(const float* x, const bf16* xh, int ld, const float* st, int t, int j, int c, int C) {
    int u = t - j;
    return u >= 0 ? apv(x, xh, ld, C, u, c) : st[(3 + u) * C + c];
}
// the output gate of row t at oi = t * NH * HD + i, f32 or a bf16 slice (gh, ld gld)
__device__ __forceinline__ float gate_at(const float* g, const bf16* gh, int gld, long t, long oi) {
    return gh ? bf(gh[t * gld + (oi - t * (long)(NH * HD))]) : g[oi];
}
__device__ __forceinline__ float prev_in(const float* x, const float* st, int t, int j, int c, int C) {
    // input of token t - j (j = 1..3); negative tokens come from the state (oldest first)
    int u = t - j;
    return u >= 0 ? x[(long)u * C + c] : st[(3 + u) * C + c];
}

// out[t, c] like sconv (static taps or dyn), out_mode / add as in sconv. grid (ceil(C/128), T), block 128.
// x as a bf16 slice of rows of ld values when xh != 0 (Humming's output).
extern "C" __global__ void sconv_par(const float* x, const bf16* w, const float* dyn, const float* state, void* out,
                                     int T, int C, int out_mode, const void* add, const bf16* xh, int ld, int fmt) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float xc = apv(x, xh, ld, C, t, c);
    float p2 = prev_in_h(x, xh, ld, state, t, 1, c, C), p1 = prev_in_h(x, xh, ld, state, t, 2, c, C), p0 = prev_in_h(x, xh, ld, state, t, 3, c, C);
    float y;
    if (dyn) {
        const float* d = dyn + (long)t * NKV * 4 + (c / HD) * 4;
        y = xc * (bf(w[c]) + d[0]) + p2 * (bf(w[C + c]) + d[1]) + p1 * (bf(w[2 * C + c]) + d[2]) + p0 * (bf(w[3 * C + c]) + d[3]);
    } else {
        y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
    }
    float o = (y + xc) * (dyn ? rsqrtf(9.f) : rsqrtf(5.f));
    if (add) o = sv(add, !(fmt & 1), (long)t * C + c) + rbf(o);
    sv_put(out, fmt & 2, (long)t * C + c, out_mode ? rbf(o) : o);
}

// sconv_par (static taps) whose input is the experts' weighted sum, made here: x[t] = bf16(sum_k yh[8t + k] wt[8t + k])
// (moe_sum_h's sums in its order) from bf16 rows yh [8T, C]; each thread a channel and 32 tokens (3 before them again).
// grid (ceil(C/128), ceil(T/32)), block 128.
__device__ __forceinline__ float wsum_in(const bf16* yh, const float* wt, int t, int c, int C) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) acc += bf(yh[((long)t * 8 + k) * C + c]) * wt[t * 8 + k];
    return rbf(acc);
}
extern "C" __global__ void sconv_ws(const bf16* yh, const float* wt, const bf16* w, const float* state, void* out,
                                    int T, int C, int out_mode, const void* add, int fmt) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * 32;
    if (c >= C) return;
    float pv[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        int u = t0 - 3 + j;
        pv[j] = u >= 0 ? wsum_in(yh, wt, u, c, C) : state[(3 + u) * C + c];
    }
    float p0 = pv[0], p1 = pv[1], p2 = pv[2];
    float w0 = bf(w[c * 4]), w1 = bf(w[c * 4 + 1]), w2 = bf(w[c * 4 + 2]), w3 = bf(w[c * 4 + 3]);
    for (int t = t0; t < min(t0 + 32, T); t++) {
        float xc = wsum_in(yh, wt, t, c, C);
        float y = p0 * w0 + p1 * w1 + p2 * w2 + xc * w3;
        float o = (y + xc) * rsqrtf(5.f);
        if (add) o = sv(add, !(fmt & 1), (long)t * C + c) + rbf(o);
        sv_put(out, fmt & 2, (long)t * C + c, out_mode ? rbf(o) : o);
        p0 = p1; p1 = p2; p2 = xc;
    }
}
// conv_state for sconv_ws's input. grid ceil(C/128), block 128.
extern "C" __global__ void conv_state_ws(const bf16* yh, const float* wt, float* state, int T, int C) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; j++) {
        int u = T - (3 - j);
        v[j] = u >= 0 ? wsum_in(yh, wt, u, c, C) : state[(3 + u) * C + c];
    }
    for (int j = 0; j < 3; j++) state[j * C + c] = v[j];
}

// state <- the last 3 inputs of [state, x_0..x_{T-1}]. grid ceil(C/128), block 128.
extern "C" __global__ void conv_state(const float* x, float* state, int T, int C) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; j++) v[j] = prev_in(x, state, T, 3 - j, c, C);
    for (int j = 0; j < 3; j++) state[j * C + c] = v[j];
}

// conv_state over a bf16 slice (Humming's output) when xh != 0. grid (ceil(C/128)), block 128.
extern "C" __global__ void conv_state_h(const float* x, const bf16* xh, int ld, float* state, int T, int C) { pdl_start();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; j++) v[j] = prev_in_h(x, xh, ld, state, T, 3 - j, c, C);
    for (int j = 0; j < 3; j++) state[j * C + c] = v[j];
}

// Attention inputs with the tokens in parallel (see attn_prep). grid (NH + 2 * NKV, T), block HD.
// The k/v convolution states are updated afterwards by conv_state.
struct AttnPrepP {
    const float* qraw; const float* rraw; const bf16* q_scale; const bf16* r_scale;
    const float* kraw; const float* vraw; const bf16* kw; const bf16* vw; const float* kdyn; const float* vdyn;
    float* ck; float* cv; u8* kc; u8* vc; float* q; float* r; const int* posp;
    int ring; int full; int kvb; float qclip; float rclip; float log_alpha; float log_floor;
    // q, r, k, v as bf16 slices of Humming's outputs (0: the f32 buffers above), with their row lengths
    const bf16* qh; const bf16* rh; const bf16* kh; const bf16* vh; int ldq; int ldr; int ldk; int ldv;
};
extern "C" __global__ void attn_prep_par(AttnPrepP A, int T) { pdl_start();
    __shared__ float red[32];
    __shared__ float hs[HD];
    int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    int pos0 = *A.posp;
    int kvb = A.full ? A.kvb : 16;
    if (b < NH) {
        int h = b;
        float ls = 1.f;
        if (A.full) ls = 1.f + A.log_alpha * logf(fmaxf((float)(pos0 + t + 1) / A.log_floor, 1.f));
        float v = apv(A.qraw, A.qh, A.ldq, NH * HD, t, h * HD + d) * bf(A.q_scale[h * HD + d]);
        float ss = block_sum(v * v, red);
        float qq = rbf(v * fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls);
        A.q[(long)t * NH * HD + h * HD + d] = kvb < 16 ? rbf(hrot(qq, d, hs, 0)) : qq;
        float rv = d < DREL ? apv(A.rraw, A.rh, A.ldr, NH * DREL, t, h * DREL + d) * bf(A.r_scale[h * DREL + d]) : 0.f;
        float rs = block_sum(rv * rv, red);
        if (d < DREL) A.r[(long)t * NH * DREL + h * DREL + d] = rbf(rv * fminf(A.rclip / (sqrtf(rs) + 1e-6f), 1.f) * ls);
        return;
    }
    int isv = (b - NH) / NKV, h = (b - NH) % NKV;
    int c = h * HD + d;
    const int C = NKV * HD;
    const float* x = isv ? A.vraw : A.kraw;
    const bf16* xh = isv ? A.vh : A.kh;
    int xld = isv ? A.ldv : A.ldk;
    const bf16* w = isv ? A.vw : A.kw;
    const float* dyn = isv ? A.vdyn : A.kdyn;
    const float* st = isv ? A.cv : A.ck;
    float xc = apv(x, xh, xld, C, t, c);
    float p2 = prev_in_h(x, xh, xld, st, t, 1, c, C), p1 = prev_in_h(x, xh, xld, st, t, 2, c, C), p0 = prev_in_h(x, xh, xld, st, t, 3, c, C);
    float y;
    if (dyn) {
        const float* dd = dyn + (long)t * NKV * 4 + h * 4;
        y = xc * (bf(w[c]) + dd[0]) + p2 * (bf(w[C + c]) + dd[1]) + p1 * (bf(w[2 * C + c]) + dd[2]) + p0 * (bf(w[3 * C + c]) + dd[3]);
    } else {
        y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
    }
    float o = (y + xc) * (dyn ? rsqrtf(9.f) : rsqrtf(5.f));
    float ss = block_sum(o * o, red);
    float f = isv ? rsqrtf(ss / HD + EPS) : fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f);
    long slot = (long)((pos0 + t) % A.ring);
    kv_put((isv ? A.vc : A.kc) + (slot * NKV + h) * kv_rb(kvb), o * f, d, kvb, hs, red);
}

// After the k/v convolutions: k L2-clipped per head, v RMS-normed per head, both bf16 into the cache.
// slot(pos) = pos % ring. grid (T, 2 * NKV), block WARP.
extern "C" __global__ void kv_store(const float* k, const float* v, bf16* kc, bf16* vc, const int* posp, int ring, float qclip) { pdl_start();
    int pos0 = *posp;
    int t = blockIdx.x, h = blockIdx.y % NKV, isv = blockIdx.y / NKV, lane = threadIdx.x;
    const float* src = (isv ? v : k) + (long)t * NKV * HD + h * HD;
    float vals[HD / 32];
    float ss = 0.f;
    int n = 0;
    for (int d = lane; d < HD; d += WARP) { vals[n] = src[d]; ss += vals[n] * vals[n]; n++; }
    ss = warp_sum(ss);
    float f = isv ? rsqrtf(ss / HD + EPS) : fminf(qclip / (sqrtf(ss) + 1e-6f), 1.f);
    long slot = (long)((pos0 + t) % ring);
    bf16* dst = (isv ? vc : kc) + (slot * NKV + h) * HD;
    n = 0;
    for (int d = lane; d < HD; d += WARP) dst[d] = tobf(vals[n++] * f);
}

// Attention of token t, head h over the cached keys of positions [lo, pos]: learned relative bias
// (distance < REL), per-token sink logit bf16(hq . sink_w[h]), online softmax per warp, warps merged at the end.
// output = bf16(bf16(o) * sigmoid(gate)). grid (NH, T), block up to 1024 (warps split the keys).
__device__ __forceinline__ void attend_one(const float* q, const float* r, const bf16* proj, const float* hq,
                                           const bf16* sink_w, const float* gatev, const u8* kc, const u8* vc,
                                           int pos, int ring, int sliding, float* out, int t, bf16* outh, int kvb) {
    const int DPL = HD / WARP;  // dims per lane
    __shared__ float bias[REL];
    __shared__ float rs[DREL];
    __shared__ float wm[32], wd[32];
    __shared__ float wo[32][HD];
    __shared__ float red[32];
    int h = blockIdx.x, lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    int kvh = h / (NH / NKV);
    if (threadIdx.x < DREL) rs[threadIdx.x] = r[(long)t * NH * DREL + h * DREL + threadIdx.x];
    __syncthreads();
    int lo = sliding ? max(0, pos - (WIN - 1)) : 0;
    int nd = min(REL, pos - lo + 1);  // distances that occur
    for (int dist = threadIdx.x; dist < nd; dist += blockDim.x) {
        float b = 0.f;
#pragma unroll
        for (int j = 0; j < DREL; j++) b += rs[j] * bf(proj[j * REL + dist]);
        bias[dist] = rbf(b);
    }
    float qv[DPL];
#pragma unroll
    for (int i = 0; i < DPL; i++) qv[i] = q[(long)t * NH * HD + h * HD + lane * DPL + i];
    float sd = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sd += hq[(long)t * H + i] * bf(sink_w[(long)h * H + i]);
    float sk = rbf(block_sum(sd, red));  // also syncs the bias table
    const float scale = rsqrtf((float)HD);
    float m = -1e30f, den = 0.f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; i++) acc[i] = 0.f;
    static_assert(DPL == 4, "kv_get4 reads 4 dims per lane");
    const int rb = kv_rb(kvb);
    for (int p = lo + w; p <= pos; p += nw) {
        long row = ((long)(p % ring) * NKV + kvh) * rb;
        float kv[DPL], vv[DPL];
        kv_get4(kc + row, lane, kvb, kv);
        kv_get4(vc + row, lane, kvb, vv);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; i++) d += qv[i] * kv[i];
        d = warp_sum(d) * scale;
        int dist = pos - p;
        if (dist < REL) d += bias[dist];
        float nm = fmaxf(m, d);
        float c = __expf(m - nm), e = __expf(d - nm);
        den = den * c + e;
#pragma unroll
        for (int i = 0; i < DPL; i++) acc[i] = acc[i] * c + e * vv[i];
        m = nm;
    }
    if (lane == 0) { wm[w] = m; wd[w] = den; }
#pragma unroll
    for (int i = 0; i < DPL; i++) wo[w][lane * DPL + i] = acc[i];
    __syncthreads();
    float M = sk;
    for (int i = 0; i < nw; i++) M = fmaxf(M, wm[i]);
    float D = __expf(sk - M);
    for (int i = 0; i < nw; i++) D += wd[i] * __expf(wm[i] - M);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        float o = 0.f;
        for (int j = 0; j < nw; j++) o += wo[j][i] * __expf(wm[j] - M);
        long oi = (long)t * NH * HD + h * HD + i;
        // rotated caches: the raw output, rotated back and gated by kv_unrot
        float v = kvb < 16 ? o / D : rbf(rbf(o / D) * sigm(gatev[oi]));
        out[oi] = v;
        if (outh && kvb == 16) {
            int c = h * HD + i;
            outh[(long)t * NH * HD + (c & ~15) + perm_dst(4, c & 15)] = tobf(v);
        }
    }
}

// outh as attend_b writes it (bf16, columns permuted for the few-token matrices) from out. grid (NH, T), block HD.
extern "C" __global__ void att_h(const float* out, bf16* outh) { pdl_start();
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, c = h * HD + d;
    outh[(long)t * NH * HD + (c & ~15) + perm_dst(4, c & 15)] = tobf(out[(long)t * NH * HD + c]);
}

// After attention over rotated caches: out = bf16(bf16(R o) * sigmoid(gate)) (and outh as attend writes it).
// grid (NH, T), block HD.
extern "C" __global__ void kv_unrot(float* out, const float* gatev, bf16* outh, const bf16* gh, int gld) { pdl_start();
    __shared__ float hs[HD];
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    long oi = (long)t * NH * HD + h * HD + d;
    float x = hrot(out[oi], d, hs, 1);
    float v = rbf(rbf(x) * sigm(gate_at(gatev, gh, gld, t, oi)));
    out[oi] = v;
    if (outh) {
        int c = h * HD + d;
        outh[(long)t * NH * HD + (c & ~15) + perm_dst(4, c & 15)] = tobf(v);
    }
}


extern "C" __global__ void attend(const float* q, const float* r, const bf16* proj, const float* hq, const bf16* sink_w,
                                  const float* gatev, const u8* kc, const u8* vc, const int* posp, int ring,
                                  int sliding, float* out, int kvb) { pdl_start();
    int t = blockIdx.y;
    attend_one(q, r, proj, hq, sink_w, gatev, kc, vc, *posp + t, ring, sliding, out, t, (bf16*)0, kvb);
}

// Writing for several conversations at once: row t is one token of the conversation in cache slot slots[t]
// (its caches at kc / vc + slots[t] * kvs), at position posb[t]. grid (NH, rows), block up to 1024.
// attend_b with the GQA_G query heads of one key/value head in one block: their keys and values are read once.
// grid (NKV, rows), block 256. Same results as attend_one for each head.
#define GQA_G (NH / NKV)

// The far keys of full-attention rows, split over gridDim.z blocks (flash-decoding): rows come in groups of R of one
// conversation (slots[g R], rows at posb[g R] + j), and keys [0, posb[g R] - REL] are more than REL - 1 behind every
// row of the group: no position bias and visible to all of them, so a block reads each key once for the R rows.
// Writes per split z, row t and query head h: the unnormalized output, its max and its sum at
// part[((z * rows + t) * NH + h) * (HD + 2)] (rows = gridDim.y * R); attend_g adds them in.
// grid (NKV, rows / R, splits), block 256 (8 warps: warp w takes row w % R and every (8 / R)-th 4-key chunk).
extern "C" __global__ void __launch_bounds__(256) attend_far(const float* q, const u8* kc0, const u8* vc0, const int* slots,
                                                             const int* posb, long kvs, int ring, int R, float* part,
                                                             int kvb) { pdl_start();
    const int G = GQA_G, DPL = HD / WARP, NW = 8, U = 4;
    __shared__ float wm[NW][G], wd[NW][G];
    __shared__ float wo[NW][G][HD];
    int kvh = blockIdx.x, z = blockIdx.z, ns = gridDim.z, rows = gridDim.y * R;
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    int t0 = blockIdx.y * R, t = t0 + w % R, sub = w / R, nsub = NW / R;
    int h0 = kvh * G;
    long off = (long)slots[t0] * kvs;
    const u8* kc = kc0 + off;
    const u8* vc = vc0 + off;
    const int rb = kv_rb(kvb);
    int fe = posb[t0] - REL + 1;
    int per = max(256, (fe + ns - 1) / ns);
    int a = z * per, b = min(fe, a + per);
    float qv[G][DPL];
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < DPL; i++) qv[g][i] = q[(long)t * NH * HD + (h0 + g) * HD + lane * DPL + i];
    const float scale = rsqrtf((float)HD);
    float m[G], den[G], acc[G][DPL];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -1e30f;
        den[g] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; i++) acc[g][i] = 0.f;
    }
    for (int p0 = a + sub * U; p0 < b; p0 += nsub * U) {
        float kv[U][4], vv[U][4];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int p = min(p0 + u, b - 1);
            long row = ((long)(p % ring) * NKV + kvh) * rb;
            kv_get4(kc + row, lane, kvb, kv[u]);
            kv_get4(vc + row, lane, kvb, vv[u]);
        }
        float d[U][G];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                d[u][g] = 0.f;
#pragma unroll
                for (int i = 0; i < DPL; i++) d[u][g] += qv[g][i] * kv[u][i];
            }
#pragma unroll
        for (int s = WARP / 2; s > 0; s >>= 1)
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int g = 0; g < G; g++) d[u][g] += SHFL_XOR(d[u][g], s);
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (p0 + u >= b) break;
#pragma unroll
            for (int g = 0; g < G; g++) {
                float x = d[u][g] * scale;
                float nm = fmaxf(m[g], x);
                float c = __expf(m[g] - nm), e = __expf(x - nm);
                den[g] = den[g] * c + e;
#pragma unroll
                for (int i = 0; i < DPL; i++) acc[g][i] = acc[g][i] * c + e * vv[u][i];
                m[g] = nm;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
        if (lane == 0) { wm[w][g] = m[g]; wd[w][g] = den[g]; }
#pragma unroll
        for (int i = 0; i < DPL; i++) wo[w][g][lane * DPL + i] = acc[g][i];
    }
    __syncthreads();
    // the warps of each row combined
    for (int e = threadIdx.x; e < R * G * HD; e += blockDim.x) {
        int j = e / (G * HD), g = (e / HD) % G, i = e % HD;
        float M = -1e30f;
        for (int s = 0; s < nsub; s++) M = fmaxf(M, wm[j + s * R][g]);
        float D = 0.f, o = 0.f;
        for (int s = 0; s < nsub; s++) {
            float c = __expf(wm[j + s * R][g] - M);
            D += wd[j + s * R][g] * c;
            o += wo[j + s * R][g][i] * c;
        }
        float* pp = part + (((long)z * rows + t0 + j) * NH + h0 + g) * (HD + 2);
        pp[i] = o;
        if (i == 0) { pp[HD] = M; pp[HD + 1] = D; }
    }
}

// far: the splits of attend_far (nfar of them; null: none), for full-attention rows in groups of R; the row then
// reads only the keys from posb[first row of its group] - REL + 1 on.
extern "C" __global__ void __launch_bounds__(256) attend_g(const float* q, const float* r, const bf16* proj,
                                                           const float* hq, const bf16* sink_w, const float* gatev,
                                                           const u8* kc0, const u8* vc0, const int* slots,
                                                           const int* posb, long kvs, int ring, int sliding, float* out,
                                                           bf16* outh, int kvb, const float* far, int R, int nfar) { pdl_start();
    const int G = GQA_G, DPL = HD / WARP, NW = 8;
    __shared__ float bias[G][REL];
    __shared__ float rs[G][DREL];
    __shared__ float wm[NW][G], wd[NW][G];
    __shared__ float wo[NW][G][HD];
    __shared__ float sks[G];
    int kvh = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    int h0 = kvh * G;
    long off = (long)slots[t] * kvs;
    const u8* kc = kc0 + off;
    const u8* vc = vc0 + off;
    const int rb = kv_rb(kvb);
    int pos = posb[t];
    if (threadIdx.x < G * DREL) rs[threadIdx.x / DREL][threadIdx.x % DREL] = r[(long)t * NH * DREL + h0 * DREL + threadIdx.x];
    // sink logits: warp g < G sums its head's row
    if (w < G) {
        float sd = 0.f;
        for (int i = lane; i < H; i += WARP) sd += hq[(long)t * H + i] * bf(sink_w[(long)(h0 + w) * H + i]);
        sd = warp_sum(sd);
        if (lane == 0) sks[w] = rbf(sd);
    }
    __syncthreads();
    int lo = sliding ? max(0, pos - (WIN - 1)) : 0;
    if (far && !sliding) lo = max(lo, posb[t - t % R] - REL + 1);
    int nd = min(REL, pos - lo + 1);
    for (int dist = threadIdx.x; dist < nd; dist += blockDim.x) {
        float b[G] = {};
#pragma unroll
        for (int j = 0; j < DREL; j++) {
            float pv = bf(proj[j * REL + dist]);
#pragma unroll
            for (int g = 0; g < G; g++) b[g] += rs[g][j] * pv;
        }
#pragma unroll
        for (int g = 0; g < G; g++) bias[g][dist] = rbf(b[g]);
    }
    float qv[G][DPL];
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < DPL; i++) qv[g][i] = q[(long)t * NH * HD + (h0 + g) * HD + lane * DPL + i];
    __syncthreads();
    const float scale = rsqrtf((float)HD);
    float m[G], den[G], acc[G][DPL];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -1e30f;
        den[g] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; i++) acc[g][i] = 0.f;
    }
    // each warp takes 4 keys at a time (their loads in flight together), warps interleaved by 4-key chunks
    const int U = 4;
    for (int p0 = lo + w * U; p0 <= pos; p0 += NW * U) {
        float kv[U][4], vv[U][4];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int p = min(p0 + u, pos);
            long row = ((long)(p % ring) * NKV + kvh) * rb;
            kv_get4(kc + row, lane, kvb, kv[u]);
            kv_get4(vc + row, lane, kvb, vv[u]);
        }
        float d[U][G];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                d[u][g] = 0.f;
#pragma unroll
                for (int i = 0; i < DPL; i++) d[u][g] += qv[g][i] * kv[u][i];
            }
#pragma unroll
        for (int s = WARP / 2; s > 0; s >>= 1)
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int g = 0; g < G; g++) d[u][g] += SHFL_XOR(d[u][g], s);
#pragma unroll
        for (int u = 0; u < U; u++) {
            int p = p0 + u;
            int dist = pos - p;
#pragma unroll
            for (int g = 0; g < G; g++) {
                if (p > pos) break;
                float x = d[u][g] * scale;
                if (dist < REL) x += bias[g][dist];
                float nm = fmaxf(m[g], x);
                float c = __expf(m[g] - nm), e = __expf(x - nm);
                den[g] = den[g] * c + e;
#pragma unroll
                for (int i = 0; i < DPL; i++) acc[g][i] = acc[g][i] * c + e * vv[u][i];
                m[g] = nm;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
        if (lane == 0) { wm[w][g] = m[g]; wd[w][g] = den[g]; }
#pragma unroll
        for (int i = 0; i < DPL; i++) wo[w][g][lane * DPL + i] = acc[g][i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G * HD; e += blockDim.x) {
        int g = e / HD, i = e % HD, h = h0 + g;
        float M = sks[g];
        for (int j = 0; j < NW; j++) M = fmaxf(M, wm[j][g]);
        const float* fp = far && !sliding ? far + ((long)t * NH + h) * (HD + 2) : nullptr;
        const long fstride = (long)gridDim.y * NH * (HD + 2);
        if (fp)
            for (int s = 0; s < nfar; s++) M = fmaxf(M, fp[s * fstride + HD]);
        float D = __expf(sks[g] - M), o = 0.f;
        for (int j = 0; j < NW; j++) {
            float c = __expf(wm[j][g] - M);
            D += wd[j][g] * c;
            o += wo[j][g][i] * c;
        }
        if (fp)
            for (int s = 0; s < nfar; s++) {
                const float* f = fp + s * fstride;
                float c = __expf(f[HD] - M);
                D += f[HD + 1] * c;
                o += f[i] * c;
            }
        long oi = (long)t * NH * HD + h * HD + i;
        float v = kvb < 16 ? o / D : rbf(rbf(o / D) * sigm(gatev[oi]));
        out[oi] = v;
        if (outh && kvb == 16) {
            int c = h * HD + i;
            outh[(long)t * NH * HD + (c & ~15) + perm_dst(4, c & 15)] = tobf(v);
        }
    }
}

extern "C" __global__ void attend_b(const float* q, const float* r, const bf16* proj, const float* hq, const bf16* sink_w,
                                    const float* gatev, const u8* kc, const u8* vc, const int* slots,
                                    const int* posb, long kvs, int ring, int sliding, float* out, bf16* outh, int kvb) { pdl_start();
    int t = blockIdx.y;
    long off = (long)slots[t] * kvs;
    attend_one(q, r, proj, hq, sink_w, gatev, kc + off, vc + off, posb[t], ring, sliding, out, t, outh, kvb);
}

// Prompt reading: attention of 16 tokens of one query head per block, so each key and value is read once per
// 16 tokens (and once per query head). Keys in tiles of 64 in shared memory (K transposed so that lane = key reads
// without bank conflicts); online softmax per query row; same arithmetic as `attend` (relative bias, sink,
// output gate). grid (NH, ceil(T / 16)), block 256, dynamic shared memory 36 KB.
#define QT 16
#define KT 64
extern "C" __global__ void attend_tile(const float* q, const float* r, const bf16* proj, const float* hq,
                                       const bf16* sink_w, const float* gatev, const u8* kc, const u8* vc,
                                       const int* posp, int ring, int sliding, float* out, int T, int kvb) { pdl_start();
    extern __shared__ unsigned char smraw[];
    bf16* KsT = (bf16*)smraw;                // [HD][KT]
    bf16* Vs = KsT + KT * HD;                // [KT][HD]
    const int GQ = NH / NKV;                 // query heads per kv head
    const int ROWS = QT;                     // one query head
    bf16* Qs = Vs + KT * HD;                 // [ROWS][HD]
    int qh = blockIdx.x, kvh = qh / GQ, t0 = blockIdx.y * QT;
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    int pos0 = *posp;
    for (int i = threadIdx.x; i < ROWS * HD; i += blockDim.x) {
        int row = i / HD, d = i % HD, tk = t0 + row;
        Qs[i] = tk < T ? tobf(q[(long)tk * NH * HD + qh * HD + d]) : (bf16)0;
    }
    const int RPW = (ROWS + 7) / 8;          // rows per warp with 8 warps
    float m[RPW], den[RPW], acc[RPW][4], sk[RPW], rr[RPW][DREL];
    int tok[RPW], head[RPW];
    bool live[RPW];
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        int row = w + j * nw;
        live[j] = row < ROWS && t0 + row < T;
        tok[j] = t0 + row;
        head[j] = qh;
        m[j] = -1e30f; den[j] = 0.f; sk[j] = 0.f;
#pragma unroll
        for (int d = 0; d < 4; d++) acc[j][d] = 0.f;
        if (live[j]) {
#pragma unroll
            for (int d = 0; d < DREL; d++) rr[j][d] = r[(long)tok[j] * NH * DREL + head[j] * DREL + d];
            float sd = 0.f;
            for (int i = lane; i < H; i += WARP) sd += hq[(long)tok[j] * H + i] * bf(sink_w[(long)head[j] * H + i]);
            sk[j] = rbf(warp_sum(sd));
        }
    }
    int last = min(T, t0 + QT) - 1;
    int klo = sliding ? max(0, pos0 + t0 - (WIN - 1)) : 0;
    int khi = pos0 + last;
    const float scale = rsqrtf((float)HD);
    for (int k0 = klo; k0 <= khi; k0 += KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < KT * HD / 8; i += blockDim.x) {
            int kk = i / (HD / 8), d8 = i % (HD / 8);
            int p = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (p <= khi) {
                long row = ((long)(p % ring) * NKV + kvh) * kv_rb(kvb);
                kv = kv_get8(kc + row, d8, kvb);
                vv = kv_get8(vc + row, d8, kvb);
            }
            *(uint4*)(Vs + kk * HD + d8 * 8) = vv;
            unsigned kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int e = 0; e < 8; e++) KsT[(d8 * 8 + e) * KT + kk] = (bf16)(kw[e / 2] >> ((e % 2) * 16));
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < RPW; j++) {
            if (!live[j]) continue;
            int pos = pos0 + tok[j];
            const bf16* qr = Qs + (w + j * nw) * HD;
            float sc[2];
#pragma unroll
            for (int h2 = 0; h2 < 2; h2++) {
                int kk = lane + h2 * WARP, p = k0 + kk;
                int dist = pos - p;
                bool ok = p <= khi && dist >= 0 && (!sliding || dist < WIN);
                float d = -1e30f;
                if (ok) {
                    float dd = 0.f;
#pragma unroll 8
                    for (int i = 0; i < HD; i++) dd += bf(qr[i]) * bf(KsT[i * KT + kk]);
                    d = dd * scale;
                    if (dist < REL) {
                        float b = 0.f;
#pragma unroll
                        for (int e = 0; e < DREL; e++) b += rr[j][e] * bf(proj[e * REL + dist]);
                        d += rbf(b);
                    }
                }
                sc[h2] = d;
            }
            float tmax = warp_max(fmaxf(sc[0], sc[1]));
            if (tmax <= -1e29f) continue;
            float nm = fmaxf(m[j], tmax);
            float c = __expf(m[j] - nm);
            float p0 = sc[0] > -1e29f ? __expf(sc[0] - nm) : 0.f;
            float p1 = sc[1] > -1e29f ? __expf(sc[1] - nm) : 0.f;
            den[j] = den[j] * c + warp_sum(p0 + p1);
#pragma unroll
            for (int d = 0; d < 4; d++) acc[j][d] *= c;
            for (int kk = 0; kk < KT; kk++) {
                float pk = __shfl_sync(0xffffffffu, kk < WARP ? p0 : p1, kk % WARP);
                const bf16* vr = Vs + kk * HD + lane * 4;
#pragma unroll
                for (int d = 0; d < 4; d++) acc[j][d] += pk * bf(vr[d]);
            }
            m[j] = nm;
        }
    }
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        if (!live[j]) continue;
        float M = fmaxf(sk[j], m[j]);
        float D = __expf(sk[j] - M) + den[j] * __expf(m[j] - M);
        float f = __expf(m[j] - M) / D;
#pragma unroll
        for (int d = 0; d < 4; d++) {
            long oi = (long)tok[j] * NH * HD + head[j] * HD + lane * 4 + d;
            out[oi] = kvb < 16 ? acc[j][d] * f : rbf(rbf(acc[j][d] * f) * sigm(gatev[oi]));
        }
    }
}

// o * sigmoid(gate), rounded to bf16 (in place on o). n elements.
extern "C" __global__ void gate_mul(float* o, const float* g, int n) { pdl_start();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = rbf(o[i] * sigm(g[i]));
}

// out = a + b, optionally rounded to bf16. n elements.
extern "C" __global__ void add(const float* a, const float* b, float* out, int n, int round) { pdl_start();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = a[i] + b[i]; out[i] = round ? rbf(v) : v; }
}

// ---------------------------------------------------------------------------
// Experts of one layer. The kept experts are numbered 0..n-1: the first np are 3-bit, the rest 2-bit.

// Router scores sigmoid(x . router[e]) (router f32). grid (n, T), block 256.
extern "C" __global__ void router(const float* x, const float* rw, int n, float* scores) { pdl_start();
    __shared__ float red[32];
    int e = blockIdx.x, t = blockIdx.y;
    float d = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) d += x[(long)t * H + i] * rw[(long)e * H + i];
    d = block_sum(d, red);
    if (threadIdx.x == 0) scores[(long)t * n + e] = sigm(d);
}

// Few tokens: router scores with 8 experts (a warp each) x 4 tokens per block, so each router row is read once per
// 4 tokens; x in shared memory (f32). grid (ceil(n / 8), ceil(T / 4)), block 256.
extern "C" __global__ void router_b(const float* x, const float* rw, int n, float* scores, int T) { pdl_start();
    __shared__ __align__(16) float xs[4][H];
    int t0 = blockIdx.y * 4, nt = min(4, T - t0);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        int tt = i / (H / 4), c = i - tt * (H / 4);
        ((float4*)xs[tt])[c] = tt < nt ? ((const float4*)(x + (long)(t0 + tt) * H))[c] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    int e = blockIdx.x * 8 + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    if (e >= n) return;
    const float4* w4 = (const float4*)(rw + (long)e * H);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = lane; c < H / 4; c += WARP) {
        float4 w = w4[c];
#pragma unroll
        for (int tt = 0; tt < 4; tt++) {
            float4 v = ((const float4*)xs[tt])[c];
            acc[tt] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    }
#pragma unroll
    for (int tt = 0; tt < 4; tt++) {
        float d = warp_sum(acc[tt]);
        if (lane == 0 && tt < nt) scores[(long)(t0 + tt) * n + e] = sigm(d);
    }
}

// Top 8 of scores + bias; weights = scores / sum * route_scale. grid T, block WARP.
__device__ __forceinline__ void topk_one(const float* s, const float* bias, int n, float route_scale, int* idx, float* wt,
                                         int t, int lane);
extern "C" __global__ void topk(const float* scores, const float* bias, int n, float route_scale, int* idx, float* wt) { pdl_start();
    topk_one(scores + (long)blockIdx.x * n, bias, n, route_scale, idx, wt, blockIdx.x, threadIdx.x);
}
__device__ __forceinline__ void topk_one(const float* s, const float* bias, int n, float route_scale, int* idx, float* wt,
                                         int t, int lane) {
    // n <= 128: each lane holds 4 candidates (e = lane + 32 j) in registers
    float v[4], sc[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int e = lane + j * WARP;
        sc[j] = e < n ? s[e] : 0.f;
        v[j] = e < n ? sc[j] + bias[e] : -1e30f;
    }
    float sel[8];
    int ids[8];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float best = -1e30f, bs = 0.f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int e = lane + j * WARP;
            if (v[j] > best || (v[j] == best && e < bi)) { best = v[j]; bi = e; bs = sc[j]; }
        }
        for (int m = WARP / 2; m > 0; m >>= 1) {
            float ob = SHFL_XOR(best, m), os = SHFL_XOR(bs, m);
            int oi = SHFL_XOR(bi, m);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; bs = os; }
        }
        if (bi % WARP == lane) v[bi / WARP] = -1e30f;
        ids[k] = bi;
        sel[k] = bs;
        sum += bs;
    }
    if (lane < 8) {
        idx[t * 8 + lane] = ids[lane];
        wt[t * 8 + lane] = sel[lane] / (sum + 1e-20f) * route_scale;
    }
}

struct Part {
    const u8* w13;      // [n, 2I, K bytes]
    const bf16* s13;
    const u8* w2;
    const bf16* s2;
};

// One group of 64 codes (3-bit: 24 bytes, 2-bit: 16 bytes) times 64 inputs (f32, global/L1).
template <int BITS>
__device__ __forceinline__ float group_dot(const u8* row, int g, float s, const float* x) {
    const float4* x4 = (const float4*)(x + g * 64);
    float acc = 0.f;
    if (BITS == 3) {
        // 24 bytes = 6 words = 8 units of 3 bytes (8 codes each); units 4j..4j+3 come from words 3j..3j+2
        const uint2* p = (const uint2*)(row + g * 24);
        uint2 a = p[0], b = p[1], c = p[2];
        unsigned w[6] = {a.x, a.y, b.x, b.y, c.x, c.y};
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned w0 = w[3 * j], w1 = w[3 * j + 1], w2 = w[3 * j + 2];
            unsigned u[4] = {w0 & 0xffffffu, (w0 >> 24) | ((w1 & 0xffffu) << 8), (w1 >> 16) | ((w2 & 0xffu) << 16), w2 >> 8};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float4 x0 = x4[(j * 4 + k) * 2], x1 = x4[(j * 4 + k) * 2 + 1];
                unsigned v = u[k];
                acc += (float)((int)(v & 7u) - 4) * x0.x + (float)((int)((v >> 3) & 7u) - 4) * x0.y +
                       (float)((int)((v >> 6) & 7u) - 4) * x0.z + (float)((int)((v >> 9) & 7u) - 4) * x0.w +
                       (float)((int)((v >> 12) & 7u) - 4) * x1.x + (float)((int)((v >> 15) & 7u) - 4) * x1.y +
                       (float)((int)((v >> 18) & 7u) - 4) * x1.z + (float)((int)((v >> 21) & 7u) - 4) * x1.w;
            }
        }
    } else {
        uint4 wv = *(const uint4*)(row + g * 16);
        unsigned ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 16; q++) {
            float4 xv = x4[q];
            unsigned wq = ws[q / 4] >> ((q % 4) * 8);
            acc += (float)((int)(wq & 3u) - 2) * xv.x + (float)((int)((wq >> 2) & 3u) - 2) * xv.y +
                   (float)((int)((wq >> 4) & 3u) - 2) * xv.z + (float)((int)((wq >> 6) & 3u) - 2) * xv.w;
        }
    }
    return acc * s;
}

template <int BITS>
__device__ __forceinline__ float erow_dot(const u8* row, const bf16* srow, const float* x, int K) {
    int lane = threadIdx.x % WARP;
    float acc = 0.f;
    for (int g = lane; g < K / 64; g += WARP) acc += group_dot<BITS>(row, g, bf(srow[g]), x);
    return warp_sum(acc);
}

// One group of 64 codes times 64 inputs already in registers (x[16] float4).
template <int BITS>
__device__ __forceinline__ float group_dot_r(const u8* row, int g, float s, const float4* xv) {
    float acc = 0.f;
    if (BITS == 3) {
        const uint2* p = (const uint2*)(row + g * 24);
        uint2 a = p[0], b = p[1], c = p[2];
        unsigned w[6] = {a.x, a.y, b.x, b.y, c.x, c.y};
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned w0 = w[3 * j], w1 = w[3 * j + 1], w2 = w[3 * j + 2];
            unsigned u[4] = {w0 & 0xffffffu, (w0 >> 24) | ((w1 & 0xffffu) << 8), (w1 >> 16) | ((w2 & 0xffu) << 16), w2 >> 8};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float4 x0 = xv[(j * 4 + k) * 2], x1 = xv[(j * 4 + k) * 2 + 1];
                unsigned v = u[k];
                acc += (float)((int)(v & 7u) - 4) * x0.x + (float)((int)((v >> 3) & 7u) - 4) * x0.y +
                       (float)((int)((v >> 6) & 7u) - 4) * x0.z + (float)((int)((v >> 9) & 7u) - 4) * x0.w +
                       (float)((int)((v >> 12) & 7u) - 4) * x1.x + (float)((int)((v >> 15) & 7u) - 4) * x1.y +
                       (float)((int)((v >> 18) & 7u) - 4) * x1.z + (float)((int)((v >> 21) & 7u) - 4) * x1.w;
            }
        }
    } else {
        uint4 wv = *(const uint4*)(row + g * 16);
        unsigned ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 16; q++) {
            unsigned wq = ws[q / 4] >> ((q % 4) * 8);
            acc += (float)((int)(wq & 3u) - 2) * xv[q].x + (float)((int)((wq >> 2) & 3u) - 2) * xv[q].y +
                   (float)((int)((wq >> 4) & 3u) - 2) * xv[q].z + (float)((int)((wq >> 6) & 3u) - 2) * xv[q].w;
        }
    }
    return acc * s;
}

// R rows (row pointers rows[j], scale rows srows[j]) of one expert times x (K values), sharing each x load.
template <int BITS, int R>
__device__ __forceinline__ void erows_dot(const u8* const* rows, const bf16* const* srows, const float* x, int K, float* out) {
    int lane = threadIdx.x % WARP;
    float acc[R];
#pragma unroll
    for (int j = 0; j < R; j++) acc[j] = 0.f;
    for (int g = lane; g < K / 64; g += WARP) {
        float4 xv[16];
        const float4* x4 = (const float4*)(x + g * 64);
#pragma unroll
        for (int q = 0; q < 16; q++) xv[q] = x4[q];
#pragma unroll
        for (int j = 0; j < R; j++) acc[j] += group_dot_r<BITS>(rows[j], g, bf(srows[j][g]), xv);
    }
#pragma unroll
    for (int j = 0; j < R; j++) out[j] = warp_sum(acc[j]);
}

// Gate/up rows of the 8 chosen experts and the softcapped SwiGLU: a[t, k, i] (bf16 values).
// A warp computes 2 outputs (their 2 gate and 2 up rows). grid (I / (2 * block/WARP), 8, T).
extern "C" __global__ void moe_up(const float* x, const int* idx, int np, Part P, Part E, int I, float gcap, float ucap,
                                  float* a) { pdl_start();
    int k = blockIdx.y, t = blockIdx.z;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 2;
    if (row >= I) return;
    int e = idx[t * 8 + k];
    bool p = e < np;
    if (!p && E.w13 == nullptr) return;  // p3lb: the other experts are low-rank (lb_* kernels)
    int le = p ? e : e - np;
    const u8* w13 = p ? P.w13 : E.w13;
    const bf16* s13 = p ? P.s13 : E.s13;
    const float* xr = x + (long)t * H;
    long rb = (long)H / 8 * (p ? 3 : 2), sb = H / 64;
    const u8* base = w13 + (long)le * 2 * I * rb;
    const bf16* sbase = s13 + (long)le * 2 * I * sb;
    const u8* rows[4] = {base + (long)row * rb, base + (long)(row + 1) * rb, base + (long)(row + I) * rb, base + (long)(row + 1 + I) * rb};
    const bf16* srows[4] = {sbase + (long)row * sb, sbase + (long)(row + 1) * sb, sbase + (long)(row + I) * sb, sbase + (long)(row + 1 + I) * sb};
    float d[4];
    if (p) erows_dot<3, 4>(rows, srows, xr, H, d);
    else erows_dot<2, 4>(rows, srows, xr, H, d);
    if (threadIdx.x % WARP == 0) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float g = rbf(d[j]), u = rbf(d[2 + j]);
            float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
            a[((long)t * 8 + k) * I + row + j] = rbf(v);
        }
    }
}

// Down rows of each chosen expert, unweighted: y8[t, k, row] = bf16(a[t, k] . w2_e[row]); the weighted sum happens
// in the next convolution (sconv with y8 != 0). A warp computes 8 rows. grid (H / (8 * block/WARP), 8, T).
extern "C" __global__ void moe_down8(const float* a, const int* idx, int np, Part P, Part E, int I, float* y8) { pdl_start();
    int k = blockIdx.y, t = blockIdx.z;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 8;
    if (row >= H) return;
    int e = idx[t * 8 + k];
    bool p = e < np;
    if (!p && E.w2 == nullptr) return;  // p3lb: the other experts are low-rank (lb_* kernels)
    int le = p ? e : e - np;
    const u8* w2 = p ? P.w2 : E.w2;
    const bf16* s2 = p ? P.s2 : E.s2;
    long rb = (long)I / 8 * (p ? 3 : 2), sb = I / 64;
    const u8* rows[8];
    const bf16* srows[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        rows[j] = w2 + ((long)le * H + row + j) * rb;
        srows[j] = s2 + ((long)le * H + row + j) * sb;
    }
    const float* ar = a + ((long)t * 8 + k) * I;
    float d[8];
    if (p) erows_dot<3, 8>(rows, srows, ar, I, d);
    else erows_dot<2, 8>(rows, srows, ar, I, d);
    if (threadIdx.x % WARP == 0)
#pragma unroll
        for (int j = 0; j < 8; j++) y8[((long)t * 8 + k) * H + row + j] = rbf(d[j]);
}

// Down rows of the 8 chosen experts, weighted and summed: out[t] (bf16 values). grid (H / (block/WARP), T).
extern "C" __global__ void moe_down(const float* a, const int* idx, const float* wt, int np, Part P, Part E, int I,
                                    float* out) { pdl_start();
    int t = blockIdx.y;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= H) return;
    float acc = 0.f;
    for (int k = 0; k < 8; k++) {
        int e = idx[t * 8 + k];
        bool p = e < np;
        int le = p ? e : e - np;
        const Part& Q = p ? P : E;
        long rb = (long)I / 8 * (p ? 3 : 2), sb = I / 64;
        const u8* rowp = Q.w2 + ((long)le * H + row) * rb;
        const bf16* srow = Q.s2 + ((long)le * H + row) * sb;
        const float* ar = a + ((long)t * 8 + k) * I;
        float y = p ? erow_dot<3>(rowp, srow, ar, I) : erow_dot<2>(rowp, srow, ar, I);
        acc += rbf(y) * wt[t * 8 + k];
    }
    if (threadIdx.x % WARP == 0) out[(long)t * H + row] = rbf(acc);
}

// ---------------------------------------------------------------------------
// Experts for many tokens (prompt reading): the (token, slot) pairs are grouped by expert so each
// expert's weights are read once per 8 of its tokens.

// moe_sort for a prompt over many blocks: moe_hist counts each expert's pairs into cnt [n] (zeroed before), then
// moe_scatter makes offs from cnt (in every block; block 0 writes it) and puts each pair in its expert's range: a
// block reserves places per expert (cur [n], zeroed before) and ranks its pairs by shared atomics. Within an expert
// the order is not fixed (every pair's rows are computed alone). grid ceil(8T / 1024), block 1024. n <= 128.
extern "C" __global__ void moe_hist(const int* idx, int n, int T, int* cnt) { pdl_start();
    __shared__ int c[128];
    for (int e = threadIdx.x; e < n; e += blockDim.x) c[e] = 0;
    __syncthreads();
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < T * 8) atomicAdd(&c[idx[p]], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < n; e += blockDim.x) if (c[e]) atomicAdd(&cnt[e], c[e]);
}
extern "C" __global__ void moe_scatter(const int* idx, int n, int T, const int* cnt, int* cur, int* offs, int* pairs) { pdl_start();
    __shared__ int base[129], c[128], r0[128];
    if (threadIdx.x < 32) {
        int lane = threadIdx.x, v[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { int e = lane * 4 + j; v[j] = e < n ? cnt[e] : 0; s += v[j]; }
        int inc = s;
        for (int o = 1; o < 32; o <<= 1) { int u = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += u; }
        int acc = inc - s;
#pragma unroll
        for (int j = 0; j < 4; j++) { int e = lane * 4 + j; if (e < n) base[e] = acc; acc += v[j]; }
        if (lane == 31) base[n] = inc;
    }
    for (int e = threadIdx.x; e < n; e += blockDim.x) c[e] = 0;
    __syncthreads();
    if (blockIdx.x == 0) for (int e = threadIdx.x; e <= n; e += blockDim.x) offs[e] = base[e];
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int e = p < T * 8 ? idx[p] : -1, r = 0;
    if (e >= 0) r = atomicAdd(&c[e], 1);
    __syncthreads();
    for (int x = threadIdx.x; x < n; x += blockDim.x) if (c[x]) r0[x] = atomicAdd(&cur[x], c[x]);
    __syncthreads();
    if (e >= 0) pairs[base[e] + r0[e] + r] = p;
}
// Groups the pairs: offs[e]..offs[e+1] index into pairs (= t * 8 + k). grid 1, block 1024. n <= 128.
extern "C" __global__ void moe_sort(const int* idx, int n, int T, int* offs, int* pairs) { pdl_start();
    __shared__ int cnt[129];
    __shared__ int pos[129];
    for (int e = threadIdx.x; e <= n; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < T * 8; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int a = 0;
        for (int e = 0; e < n; e++) { offs[e] = a; pos[e] = a; a += cnt[e]; }
        offs[n] = a;
    }
    __syncthreads();
    // stable order, a block-wide tile of pairs at a time: a pair's place is its expert's position, plus the
    // same-expert pairs of earlier warps in the tile, plus those of earlier lanes in its warp.
    __shared__ int cw[32][129];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32, nw = blockDim.x / 32;
    for (int i = threadIdx.x; i < 32 * 129; i += blockDim.x) cw[i / 129][i % 129] = 0;
    __syncthreads();
    for (int p0 = 0; p0 < T * 8; p0 += blockDim.x) {
        int p = p0 + threadIdx.x;
        int e = p < T * 8 ? idx[p] : n;  // n: no pair
        unsigned peers = __match_any_sync(0xffffffffu, e);
        int rank = __popc(peers & ((1u << lane) - 1u));
        if (rank == 0) cw[w][e] = __popc(peers);
        __syncthreads();
        if (e < n) {
            int base = pos[e];
            for (int v = 0; v < w; v++) base += cw[v][e];
            pairs[base + rank] = p;
        }
        __syncthreads();
        for (int x = threadIdx.x; x < n; x += blockDim.x) {
            int t = 0;
            for (int v = 0; v < nw; v++) { t += cw[v][x]; cw[v][x] = 0; }
            pos[x] += t;
        }
        if (threadIdx.x < nw) cw[threadIdx.x][n] = 0;
        __syncthreads();
    }
}

template <int BITS>
__device__ __forceinline__ void unit_vals(const u8* row, int u, float s, float* v) {
    if (BITS == 3) {
        const u8* p = row + u * 3;
        unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = (float)((int)((w >> (3 * i)) & 7u) - 4) * s;
    } else {
        const u8* p = row + u * 2;
        unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8);
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = (float)((int)((w >> (2 * i)) & 3u) - 2) * s;
    }
}

// Up to 8 rows x of length K (bf16 in shared memory, stride K) times one quantized row: acc[j].
template <int BITS>
__device__ __forceinline__ void rows_dot(const u8* row, const bf16* srow, const bf16* xs, int K, int nx, float* acc) {
    int lane = threadIdx.x % WARP;
    for (int u = lane; u < K / 8; u += WARP) {
        float v[8];
        unit_vals<BITS>(row, u, bf(srow[u / 8]), v);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            const bf16* xr = xs + j * K + u * 8;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) a += v[i] * bf(xr[i]);
            acc[j] += a;
        }
    }
}

// grid (I / (block/WARP), n experts), block 256. a[pair, i] as in moe_up.
extern "C" __global__ void moe_up_g(const float* x, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                    float gcap, float ucap, float* a) { pdl_start();
    __shared__ bf16 xs[8 * H];
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np;
    int bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        for (int i = threadIdx.x; i < nx * H; i += blockDim.x) {
            int j = i / H, k = i - j * H;
            xs[i] = tobf(x[(long)(pairs[b + c0 + j] / 8) * H + k]);
        }
        __syncthreads();
        if (row >= I) continue;
        float g[8], u[8];
        for (int j = 0; j < 8; j++) { g[j] = 0.f; u[j] = 0.f; }
        if (bits == 3) {
            rows_dot<3>(base + (long)row * rb, sbase + (long)row * sb, xs, H, nx, g);
            rows_dot<3>(base + (long)(row + I) * rb, sbase + (long)(row + I) * sb, xs, H, nx, u);
        } else {
            rows_dot<2>(base + (long)row * rb, sbase + (long)row * sb, xs, H, nx, g);
            rows_dot<2>(base + (long)(row + I) * rb, sbase + (long)(row + I) * sb, xs, H, nx, u);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            float gg = rbf(warp_sum(g[j])), uu = rbf(warp_sum(u[j]));
            if (threadIdx.x % WARP == 0) {
                float v = (tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(uu / ucap) * ucap);
                a[(long)pairs[b + c0 + j] * I + row] = rbf(v);
            }
        }
    }
}

// grid (H / (block/WARP), n experts), block 256. ypair[pair, row] = bf16(a[pair] . w2_e[row]).
extern "C" __global__ void moe_down_g(const float* a, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                      float* ypair) { pdl_start();
    __shared__ bf16 as[8 * 1152];
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np;
    int bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const u8* rowp = Q.w2 + ((long)le * H + row) * rb;
    const bf16* srow = Q.s2 + ((long)le * H + row) * sb;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        for (int i = threadIdx.x; i < nx * I; i += blockDim.x) {
            int j = i / I, k = i - j * I;
            as[i] = tobf(a[(long)pairs[b + c0 + j] * I + k]);
        }
        __syncthreads();
        if (row >= H) continue;
        float acc[8];
        for (int j = 0; j < 8; j++) acc[j] = 0.f;
        if (bits == 3) rows_dot<3>(rowp, srow, as, I, nx, acc);
        else rows_dot<2>(rowp, srow, as, I, nx, acc);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            float y = rbf(warp_sum(acc[j]));
            if (threadIdx.x % WARP == 0) ypair[(long)pairs[b + c0 + j] * H + row] = y;
        }
    }
}

// Writing several replies at once: each expert's few tokens (rows of `pairs`, grouped by moe_sort), with the
// expert's weights read once for all of them. NT tokens at a time share each weight load (from L1); x rows from
// global memory.
template <int BITS, int R, int NT>
__device__ __forceinline__ void erows_dot_nt(const u8* const* rows, const bf16* const* srows, const float* const* xs,
                                             int nt, int K, float (*out)[R]) {
    int lane = threadIdx.x % WARP;
    float acc[NT][R];
#pragma unroll
    for (int c = 0; c < NT; c++)
#pragma unroll
        for (int j = 0; j < R; j++) acc[c][j] = 0.f;
    for (int g = lane; g < K / 64; g += WARP) {
        float sc[R];
#pragma unroll
        for (int j = 0; j < R; j++) sc[j] = bf(srows[j][g]);
#pragma unroll
        for (int c = 0; c < NT; c++) {
            if (c < nt) {
                float4 xv[16];
                const float4* x4 = (const float4*)(xs[c] + g * 64);
#pragma unroll
                for (int q = 0; q < 16; q++) xv[q] = x4[q];
#pragma unroll
                for (int j = 0; j < R; j++) acc[c][j] += group_dot_r<BITS>(rows[j], g, sc[j], xv);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NT; c++)
#pragma unroll
        for (int j = 0; j < R; j++) out[c][j] = c < nt ? warp_sum(acc[c][j]) : 0.f;
}

// Gate/up of expert blockIdx.y for its tokens; a warp computes 2 outputs (4 rows). a[pair, i] as in moe_up_g.
// grid (I / (2 * block/WARP), n experts), block 256.
extern "C" __global__ void moe_up_d(const float* x, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                    float gcap, float ucap, float* a) { pdl_start();
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 2;
    if (cnt == 0 || row >= I) return;
    bool p = e < np;
    int le = p ? e : e - np;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * (p ? 3 : 2), sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    const u8* rows[4] = {base + (long)row * rb, base + (long)(row + 1) * rb, base + (long)(row + I) * rb, base + (long)(row + 1 + I) * rb};
    const bf16* srows[4] = {sbase + (long)row * sb, sbase + (long)(row + 1) * sb, sbase + (long)(row + I) * sb, sbase + (long)(row + 1 + I) * sb};
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        int nt = min(4, cnt - c0);
        const float* xs[4];
#pragma unroll
        for (int c = 0; c < 4; c++) xs[c] = x + (long)(pairs[b + c0 + min(c, nt - 1)] / 8) * H;
        float d[4][4];
        if (p) erows_dot_nt<3, 4, 4>(rows, srows, xs, nt, H, d);
        else erows_dot_nt<2, 4, 4>(rows, srows, xs, nt, H, d);
        if (threadIdx.x % WARP == 0) {
            for (int c = 0; c < nt; c++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    float g = rbf(d[c][j]), u = rbf(d[c][2 + j]);
                    float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
                    a[(long)pairs[b + c0 + c] * I + row + j] = rbf(v);
                }
            }
        }
    }
}

// Down rows of expert blockIdx.y for its tokens; a warp computes 8 rows. ypair[pair, row] as in moe_down_g.
// grid (H / (8 * block/WARP), n experts), block 256.
extern "C" __global__ void moe_down_d(const float* a, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                      float* ypair) { pdl_start();
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 8;
    if (cnt == 0 || row >= H) return;
    bool p = e < np;
    int le = p ? e : e - np;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * (p ? 3 : 2), sb = I / 64;
    const u8* rows[8];
    const bf16* srows[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        rows[j] = Q.w2 + ((long)le * H + row + j) * rb;
        srows[j] = Q.s2 + ((long)le * H + row + j) * sb;
    }
    for (int c0 = 0; c0 < cnt; c0 += 2) {
        int nt = min(2, cnt - c0);
        const float* xs[2];
#pragma unroll
        for (int c = 0; c < 2; c++) xs[c] = a + (long)pairs[b + c0 + min(c, nt - 1)] * I;
        float d[2][8];
        if (p) erows_dot_nt<3, 8, 2>(rows, srows, xs, nt, I, d);
        else erows_dot_nt<2, 8, 2>(rows, srows, xs, nt, I, d);
        if (threadIdx.x % WARP == 0)
            for (int c = 0; c < nt; c++)
#pragma unroll
                for (int j = 0; j < 8; j++) ypair[(long)pairs[b + c0 + c] * H + row + j] = rbf(d[c][j]);
    }
}

// out[t, i] = bf16(sum_k ypair[t*8+k, i] * wt[t*8+k]) in slot order. grid (ceil(H/256), T), block 256.
extern "C" __global__ void moe_sum(const float* ypair, const float* wt, float* out) { pdl_start();
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.f;
    for (int k = 0; k < 8; k++) acc += ypair[((long)t * 8 + k) * H + i] * wt[t * 8 + k];
    out[(long)t * H + i] = rbf(acc);
}

// ---------------------------------------------------------------------------
// Experts of p4lb checkpoints. P: NVFP4 as Inkling 2 stores them (two 4-bit E2M1 values per byte, low nibble
// first, one E4M3 scale per 16 values, one factor per expert; w13 rows alternate gate and up). LB: binary
// low-rank, W = sum_p diag(h_p) U_p diag(l_p) V_p^T diag(g_p) over two paths p of rank r, with U, V in {-1, +1}
// stored as bit rows (bit i of byte j = column 8j + i, 1 = +1): v [n, 2r, K / 8], u [n, N, 2r / 8], path p =
// rank columns [p r, (p + 1) r); h [n, 2, N], g [n, 2, K], l [n, 2, r] (bf16); w13 rows: gate rows, then up rows.
// The pairs come grouped by expert (moe_sort): P experts first (ids < np), then LB.
struct P4 {
    const u8* w13;      // [n, 2I, H / 2]
    const u8* s13;      // [n, 2I, H / 16]
    const float* f13;   // [n]
    const u8* w2;       // [n, H, I / 2]
    const u8* s2;
    const float* f2;
};
struct Lb {
    const u8* u13; const u8* v13; const bf16* h13; const bf16* g13; const bf16* l13;
    const u8* u2; const u8* v2; const bf16* h2; const bf16* g2; const bf16* l2;
    // g13 / g2 for the first products' weights (lb_gfold): per 32 values, lane t's 4 words (pairs 4k + t, 4k + t + 16), negated
    const unsigned* g13p; const unsigned* g2p;
    long long r13, r2;
};

// Up to 8 bf16 rows xs (stride K, shared memory) times one NVFP4 row: acc[j].
__device__ __forceinline__ void p4_rows_dot(const u8* row, const u8* srow, float f, const bf16* xs, int K, int nx, float* acc) {
    int lane = threadIdx.x % WARP;
    for (int u = lane; u < K / 8; u += WARP) {
        unsigned w = *(const unsigned*)(row + u * 4);
        float s = e4m3(srow[u / 2]) * f, v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = FP4[(w >> (4 * i)) & 15u] * s;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            const bf16* xr = xs + j * K + u * 8;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) a += v[i] * bf(xr[i]);
            acc[j] += a;
        }
    }
}

// Up to 8 bf16 rows xs (stride K) times one bit row with column scales cs (K values): acc[j].
__device__ __forceinline__ void sign_rows_dot(const u8* row, const bf16* cs, const bf16* xs, int K, int nx, float* acc) {
    int lane = threadIdx.x % WARP;
    for (int u = lane; u < K / 8; u += WARP) {
        unsigned b = row[u];
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = ((b >> i) & 1u ? 1.f : -1.f) * bf(cs[u * 8 + i]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            const bf16* xr = xs + j * K + u * 8;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) a += v[i] * bf(xr[i]);
            acc[j] += a;
        }
    }
}

// Up to 8 bf16 rows ts (stride 2r) times one bit row of 2r signs, the two paths' sums apart: a0[j], a1[j].
__device__ __forceinline__ void sign_rows_dot2(const u8* row, const bf16* ts, int r, int nx, float* a0, float* a1) {
    int lane = threadIdx.x % WARP;
    for (int u = lane; u < 2 * r / 8; u += WARP) {
        unsigned b = row[u];
        bool first = u * 8 < r;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            const bf16* tr = ts + j * 2 * r + u * 8;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) a += (b >> i) & 1u ? bf(tr[i]) : -bf(tr[i]);
            if (first) a0[j] += a; else a1[j] += a;
        }
    }
}

// Loads up to 8 rows of `in` (row of pair q: q / 8 when per_token, else q) as bf16 into xs (stride K).
__device__ __forceinline__ void load_rows(const float* in, const int* pairs, int b, int c0, int nx, int K, bool per_token, bf16* xs) {
    for (int i = threadIdx.x; i < nx * K; i += blockDim.x) {
        int j = i / K, k = i - j * K;
        int q = pairs[b + c0 + j];
        xs[i] = tobf(in[(long)(per_token ? q / 8 : q) * K + k]);
    }
}

// P experts' gate/up and SwiGLU: a[pair, i]. grid (I / (block/WARP), n experts), block 256.
extern "C" __global__ void p4_up_g(const float* x, const int* offs, const int* pairs, int np, P4 P, int I, float gcap,
                                   float ucap, float* a) { pdl_start();
    __shared__ bf16 xs[8 * H];
    int e = blockIdx.y;
    if (e >= np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    long rb = H / 2, sb = H / 16;
    const u8* base = P.w13 + (long)e * 2 * I * rb;
    const u8* sbase = P.s13 + (long)e * 2 * I * sb;
    float f = P.f13[e];
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        load_rows(x, pairs, b, c0, nx, H, true, xs);
        __syncthreads();
        if (row >= I) continue;
        float g[8], u[8];
        for (int j = 0; j < 8; j++) { g[j] = 0.f; u[j] = 0.f; }
        p4_rows_dot(base + (long)(2 * row) * rb, sbase + (long)(2 * row) * sb, f, xs, H, nx, g);
        p4_rows_dot(base + (long)(2 * row + 1) * rb, sbase + (long)(2 * row + 1) * sb, f, xs, H, nx, u);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            float gg = rbf(warp_sum(g[j])), uu = rbf(warp_sum(u[j]));
            if (threadIdx.x % WARP == 0) {
                float v = (tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(uu / ucap) * ucap);
                a[(long)pairs[b + c0 + j] * I + row] = rbf(v);
            }
        }
    }
}

// P experts' down rows, unweighted: ypair[pair, row]. grid (H / (block/WARP), n experts), block 256.
extern "C" __global__ void p4_down_g(const float* a, const int* offs, const int* pairs, int np, P4 P, int I,
                                     float* ypair) { pdl_start();
    __shared__ bf16 as[8 * H];
    int e = blockIdx.y;
    if (e >= np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    long rb = I / 2, sb = I / 16;
    const u8* rowp = P.w2 + ((long)e * H + row) * rb;
    const u8* srow = P.s2 + ((long)e * H + row) * sb;
    float f = P.f2[e];
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        load_rows(a, pairs, b, c0, nx, I, false, as);
        __syncthreads();
        if (row >= H) continue;
        float acc[8];
        for (int j = 0; j < 8; j++) acc[j] = 0.f;
        p4_rows_dot(rowp, srow, f, as, I, nx, acc);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= nx) break;
            float y = rbf(warp_sum(acc[j]));
            if (threadIdx.x % WARP == 0) ypair[(long)pairs[b + c0 + j] * H + row] = y;
        }
    }
}

// LB experts, first product: t[pair, j] = l_p[j - p r] * (V[j] . (g_p * in)), p = j / r, j < 2r. in = x (row
// pair / 8, K = H) for w13 (which = 0), a (row pair, K = I) for w2 (which = 1). grid (2 rmax / (block/WARP), n),
// block 256.
extern "C" __global__ void lb_v_g(const float* in, const int* offs, const int* pairs, int np, Lb B, int which, int I,
                                  float* t, int ldt) { pdl_start();
    extern __shared__ bf16 xs[];  // 8 rows of K: 16 K bytes at launch
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int le = e - np, K = which ? I : H;
    int r = (int)(which ? B.r2 : B.r13);
    const u8* V = which ? B.v2 : B.v13;
    const bf16* G = which ? B.g2 : B.g13;
    const bf16* L = which ? B.l2 : B.l13;
    int j = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int p = j < r ? 0 : 1;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        load_rows(in, pairs, b, c0, nx, K, which == 0, xs);
        __syncthreads();
        if (j >= 2 * r) continue;
        float acc[8];
        for (int q = 0; q < 8; q++) acc[q] = 0.f;
        sign_rows_dot(V + ((long)le * 2 * r + j) * (K / 8), G + ((long)le * 2 + p) * K, xs, K, nx, acc);
        float ls = bf(L[((long)le * 2 + p) * r + j - p * r]);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= nx) break;
            float v = warp_sum(acc[q]) * ls;
            if (threadIdx.x % WARP == 0) t[(long)pairs[b + c0 + q] * ldt + j] = rbf(v);
        }
    }
}

// LB experts, second product of w13 and SwiGLU: gate row i and up row i + I, each sum_p h_p * (U_p . t_p);
// a[pair, i]. grid (I / (block/WARP), n), block 256.
extern "C" __global__ void lb_u13_g(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B, int I,
                                    float gcap, float ucap, float* a) { pdl_start();
    extern __shared__ bf16 ts[];  // 8 rows of 2r: 32 r bytes at launch
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int le = e - np, r = (int)B.r13, n = 2 * I;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const u8* U = B.u13 + (long)le * n * (2 * r / 8);
    const bf16* hh = B.h13 + (long)le * 2 * n;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        for (int i = threadIdx.x; i < nx * 2 * r; i += blockDim.x) {
            int j = i / (2 * r), k = i - j * 2 * r;
            ts[i] = tobf(t[(long)pairs[b + c0 + j] * ldt + k]);
        }
        __syncthreads();
        if (row >= I) continue;
        float g0[8], g1[8], u0[8], u1[8];
        for (int q = 0; q < 8; q++) { g0[q] = 0.f; g1[q] = 0.f; u0[q] = 0.f; u1[q] = 0.f; }
        sign_rows_dot2(U + (long)row * (2 * r / 8), ts, r, nx, g0, g1);
        sign_rows_dot2(U + (long)(row + I) * (2 * r / 8), ts, r, nx, u0, u1);
        float hg0 = bf(hh[row]), hg1 = bf(hh[n + row]), hu0 = bf(hh[row + I]), hu1 = bf(hh[n + row + I]);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= nx) break;
            float gg = rbf(hg0 * warp_sum(g0[q]) + hg1 * warp_sum(g1[q]));
            float uu = rbf(hu0 * warp_sum(u0[q]) + hu1 * warp_sum(u1[q]));
            if (threadIdx.x % WARP == 0) {
                float v = (tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(uu / ucap) * ucap);
                a[(long)pairs[b + c0 + q] * I + row] = rbf(v);
            }
        }
    }
}

// One or two tokens (writing one reply): each of the 8 chosen experts of token t straight from idx, x and the
// pair's rows from global memory (L1), a warp per output row. grid (rows / (block/WARP), 8, T), block 256.

// One NVFP4 row times x (K values, f32, global): the warp's sum.
__device__ __forceinline__ float p4_row(const u8* row, const u8* srow, float f, const float* x, int K) {
    int lane = threadIdx.x % WARP;
    float acc = 0.f;
    for (int u = lane; u < K / 8; u += WARP) {
        unsigned w = *(const unsigned*)(row + u * 4);
        float s = e4m3(srow[u / 2]) * f;
        float4 x0 = *(const float4*)(x + u * 8), x1 = *(const float4*)(x + u * 8 + 4);
        acc += s * (FP4[w & 15u] * x0.x + FP4[(w >> 4) & 15u] * x0.y + FP4[(w >> 8) & 15u] * x0.z + FP4[(w >> 12) & 15u] * x0.w +
                    FP4[(w >> 16) & 15u] * x1.x + FP4[(w >> 20) & 15u] * x1.y + FP4[(w >> 24) & 15u] * x1.z + FP4[w >> 28] * x1.w);
    }
    return warp_sum(acc);
}

extern "C" __global__ void p4_up8(const float* x, const int* idx, int np, P4 P, int I, float gcap, float ucap, float* a) { pdl_start();
    int k = blockIdx.y, t = blockIdx.z;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int e = idx[t * 8 + k];
    if (e >= np || row >= I) return;
    long rb = H / 2, sb = H / 16;
    const u8* base = P.w13 + (long)e * 2 * I * rb;
    const u8* sbase = P.s13 + (long)e * 2 * I * sb;
    const float* xr = x + (long)t * H;
    float f = P.f13[e];
    float g = rbf(p4_row(base + (long)(2 * row) * rb, sbase + (long)(2 * row) * sb, f, xr, H));
    float u = rbf(p4_row(base + (long)(2 * row + 1) * rb, sbase + (long)(2 * row + 1) * sb, f, xr, H));
    if (threadIdx.x % WARP == 0) a[((long)t * 8 + k) * I + row] = rbf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
}

extern "C" __global__ void p4_down8(const float* a, const int* idx, int np, P4 P, int I, float* y8) { pdl_start();
    int k = blockIdx.y, t = blockIdx.z;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int e = idx[t * 8 + k];
    if (e >= np || row >= H) return;
    long rb = I / 2, sb = I / 16;
    float y = p4_row(P.w2 + ((long)e * H + row) * rb, P.s2 + ((long)e * H + row) * sb, P.f2[e], a + ((long)t * 8 + k) * I, I);
    if (threadIdx.x % WARP == 0) y8[((long)t * 8 + k) * H + row] = rbf(y);
}

// LB first product for one (token, slot): t[pair, j], as lb_v_g. grid (2 rmax / (block/WARP), 8, T).
extern "C" __global__ void lb_v8(const float* in, const int* idx, int np, Lb B, int which, int I, float* t, int ldt) { pdl_start();
    int k = blockIdx.y, tk = blockIdx.z;
    int j = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int e = idx[tk * 8 + k];
    int r = (int)(which ? B.r2 : B.r13);
    if (e < np || j >= 2 * r) return;
    int le = e - np, K = which ? I : H, p = j < r ? 0 : 1, lane = threadIdx.x % WARP;
    const u8* row = (which ? B.v2 : B.v13) + ((long)le * 2 * r + j) * (K / 8);
    const bf16* cs = (which ? B.g2 : B.g13) + ((long)le * 2 + p) * K;
    const float* x = in + (long)(which ? tk * 8 + k : tk) * K;
    float acc = 0.f;
    for (int u = lane; u < K / 8; u += WARP) {
        unsigned b = row[u];
        float4 x0 = *(const float4*)(x + u * 8), x1 = *(const float4*)(x + u * 8 + 4);
        uint4 c4 = *(const uint4*)(cs + u * 8);
        float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        unsigned cw[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float c = bf((bf16)((cw[i / 2] >> (16 * (i % 2))) & 0xffffu)) * xs[i];
            acc += (b >> i) & 1u ? c : -c;
        }
    }
    acc = warp_sum(acc) * bf((which ? B.l2 : B.l13)[((long)le * 2 + p) * r + j - p * r]);
    if (lane == 0) t[((long)tk * 8 + k) * ldt + j] = rbf(acc);
}

// Two paths' sums of one bit row of 2r signs times t (f32, global).
__device__ __forceinline__ void sign_row2(const u8* row, const float* t, int r, float* s0, float* s1) {
    int lane = threadIdx.x % WARP;
    float a0 = 0.f, a1 = 0.f;
    for (int u = lane; u < 2 * r / 8; u += WARP) {
        unsigned b = row[u];
        float4 t0 = *(const float4*)(t + u * 8), t1 = *(const float4*)(t + u * 8 + 4);
        float ts[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w}, a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) a += (b >> i) & 1u ? ts[i] : -ts[i];
        if (u * 8 < r) a0 += a; else a1 += a;
    }
    *s0 = warp_sum(a0);
    *s1 = warp_sum(a1);
}

extern "C" __global__ void lb_u13_8(const float* t, int ldt, const int* idx, int np, Lb B, int I, float gcap, float ucap,
                                    float* a) { pdl_start();
    int k = blockIdx.y, tk = blockIdx.z;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int e = idx[tk * 8 + k];
    if (e < np || row >= I) return;
    int le = e - np, r = (int)B.r13, n = 2 * I;
    const u8* U = B.u13 + (long)le * n * (2 * r / 8);
    const bf16* hh = B.h13 + (long)le * 2 * n;
    const float* tr = t + ((long)tk * 8 + k) * ldt;
    float g0, g1, u0, u1;
    sign_row2(U + (long)row * (2 * r / 8), tr, r, &g0, &g1);
    sign_row2(U + (long)(row + I) * (2 * r / 8), tr, r, &u0, &u1);
    float g = rbf(bf(hh[row]) * g0 + bf(hh[n + row]) * g1), u = rbf(bf(hh[row + I]) * u0 + bf(hh[n + row + I]) * u1);
    if (threadIdx.x % WARP == 0) a[((long)tk * 8 + k) * I + row] = rbf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
}

extern "C" __global__ void lb_u2_8(const float* t, int ldt, const int* idx, int np, Lb B, float* y8) { pdl_start();
    int k = blockIdx.y, tk = blockIdx.z;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int e = idx[tk * 8 + k];
    if (e < np || row >= H) return;
    int le = e - np, r = (int)B.r2;
    const bf16* hh = B.h2 + (long)le * 2 * H;
    float s0, s1;
    sign_row2(B.u2 + ((long)le * H + row) * (2 * r / 8), t + ((long)tk * 8 + k) * ldt, r, &s0, &s1);
    if (threadIdx.x % WARP == 0) y8[((long)tk * 8 + k) * H + row] = rbf(bf(hh[row]) * s0 + bf(hh[H + row]) * s1);
}

// LB experts, second product of w2, unweighted: ypair[pair, row] = sum_p h_p * (U_p . t_p). grid (H / (block/WARP),
// n), block 256.
extern "C" __global__ void lb_u2_g(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                   float* ypair) { pdl_start();
    extern __shared__ bf16 ts[];  // 8 rows of 2r: 32 r bytes at launch
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int le = e - np, r = (int)B.r2;
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const u8* U = B.u2 + ((long)le * H + row) * (2 * r / 8);
    const bf16* hh = B.h2 + (long)le * 2 * H;
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int nx = min(8, cnt - c0);
        __syncthreads();
        for (int i = threadIdx.x; i < nx * 2 * r; i += blockDim.x) {
            int j = i / (2 * r), k = i - j * 2 * r;
            ts[i] = tobf(t[(long)pairs[b + c0 + j] * ldt + k]);
        }
        __syncthreads();
        if (row >= H) continue;
        float a0[8], a1[8];
        for (int q = 0; q < 8; q++) { a0[q] = 0.f; a1[q] = 0.f; }
        sign_rows_dot2(U, ts, r, nx, a0, a1);
        float h0 = bf(hh[row]), h1 = bf(hh[H + row]);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            if (q >= nx) break;
            float y = rbf(h0 * warp_sum(a0[q]) + h1 * warp_sum(a1[q]));
            if (threadIdx.x % WARP == 0) ypair[(long)pairs[b + c0 + q] * H + row] = y;
        }
    }
}

// ---------------------------------------------------------------------------
// Prompt reading on tensor cores: Y[tok, n] = sum_k X[tok, k] W[n, k] with W in 2/3/4 bits.
// A block computes 64 tokens x 64 rows with 4 warps (16 rows each), K in steps of 64. The codes are
// expanded to small integers (code - offset, exact in bf16), multiplied on tensor cores (bf16 in, f32 out)
// one quantization group at a time, and each group's sum is scaled by its f32 scale: the same arithmetic
// as the vector kernels up to the order of additions.

#define TM 64
#define TN 64
#define TK 64
#define LDS (TK + 8)

__device__ __forceinline__ void mma16816(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


// 32 codes of a row from k = kofs, as bf16 integers (code - offset), into dst[0..31].
__device__ __forceinline__ void expand32(int bits, const u8* row, int kofs, bf16* dst) {
    unsigned* d32 = (unsigned*)dst;
    if (bits == 4) {
        uint4 w = *(const uint4*)(row + kofs / 2);
        unsigned ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            unsigned b = ws[i / 4] >> ((i % 4) * 8);
            d32[i] = pack2((float)((int)(b & 15u) - 8), (float)((int)((b >> 4) & 15u) - 8));
        }
    } else if (bits == 3) {
        const unsigned* p = (const unsigned*)(row + kofs * 3 / 8);
        unsigned w0 = p[0], w1 = p[1], w2 = p[2];
        unsigned u[4] = {w0 & 0xffffffu, (w0 >> 24) | ((w1 & 0xffffu) << 8), (w1 >> 16) | ((w2 & 0xffu) << 16), w2 >> 8};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                d32[j * 4 + i] = pack2((float)((int)((u[j] >> (6 * i)) & 7u) - 4), (float)((int)((u[j] >> (6 * i + 3)) & 7u) - 4));
    } else {
        uint2 w = *(const uint2*)(row + kofs / 4);
        unsigned ws[2] = {w.x, w.y};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            unsigned b = ws[i / 8] >> ((i % 8) * 4);
            d32[i] = pack2((float)((int)(b & 3u) - 2), (float)((int)((b >> 2) & 3u) - 2));
        }
    }
}

// The raw words holding 32 codes from k = kofs (4 bits: 4 words, 3 bits: 3, 2 bits: 2), and their expansion.
__device__ __forceinline__ uint4 load_raw32(int bits, const u8* row, int kofs) {
    if (bits == 4 || bits == 5) return *(const uint4*)(row + kofs / 2);
    if (bits == 1) return make_uint4(*(const unsigned*)(row + kofs / 8), 0u, 0u, 0u);
    if (bits == 3) {
        const unsigned* p = (const unsigned*)(row + kofs * 3 / 8);
        return make_uint4(p[0], p[1], p[2], 0u);
    }
    uint2 w = *(const uint2*)(row + kofs / 4);
    return make_uint4(w.x, w.y, 0u, 0u);
}
// v - off for two bf16 values (exact here: small integers). negoff holds -off twice.
__device__ __forceinline__ unsigned bf2_sub(unsigned v, unsigned negoff) {
    unsigned d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(v), "r"(0x3f803f80u), "r"(negoff));
    return d;
}
// Two f32 -> two bf16 (round to nearest even, as tobf), a in the low half.
__device__ __forceinline__ unsigned pack2h(float a, float b) {
    unsigned d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b), "f"(a));
    return d;
}

// The tiles hold K in a permuted order within each group of 8 (4-bit, 3-bit) or 16 (2-bit) values, the same for
// weights and inputs, so that a pair of codes becomes a bf16 pair with a few integer operations: a code c is
// placed in a bf16 mantissa (0x4300 | c = 128 + c) and 128 + offset is subtracted. Column pair q of a group
// holds values (q, q + 4) of 8, or (q, q + 8) of 16.
__device__ __forceinline__ void decode32(int bits, uint4 raw, bf16* dst) {
    unsigned* d32 = (unsigned*)dst;
    if (bits == 5) {        // NVFP4: E2M1 values (the scales come per group of 16)
        unsigned ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int p = 0; p < 4; p++) d32[j * 4 + p] = pack2h(FP4[(ws[j] >> (4 * p)) & 15u], FP4[(ws[j] >> (4 * p + 16)) & 15u]);
        return;
    }
    if (bits == 1) {        // signs: bit i of byte j is value 8j + i, 1 = +1
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned b = raw.x >> (8 * j);
#pragma unroll
            for (int p = 0; p < 4; p++) d32[j * 4 + p] = ((b >> p) & 1u ? 0x3f80u : 0xbf80u) | ((b >> (p + 4)) & 1u ? 0x3f800000u : 0xbf800000u);
        }
        return;
    }
    if (bits == 4) {
        unsigned ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int p = 0; p < 4; p++)
                d32[j * 4 + p] = bf2_sub(((ws[j] >> (4 * p)) & 0x000F000Fu) | 0x43004300u, 0xC308C308u);
    } else if (bits == 3) {
        unsigned w0 = raw.x, w1 = raw.y, w2 = raw.z;
        unsigned u[4] = {w0 & 0xffffffu, (w0 >> 24) | ((w1 & 0xffffu) << 8), (w1 >> 16) | ((w2 & 0xffu) << 16), w2 >> 8};
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned v = u[k] >> (3 * i);
                d32[k * 4 + i] = bf2_sub((v & 7u) | ((v << 4) & 0x70000u) | 0x43004300u, 0xC304C304u);
            }
    } else {
        unsigned ws[2] = {raw.x, raw.y};
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p = 0; p < 8; p++)
                d32[j * 8 + p] = bf2_sub(((ws[j] >> (2 * p)) & 0x00030003u) | 0x43004300u, 0xC302C302u);
    }
}

// 32 inputs in the same permuted order as decode32 for `bits`.
__device__ __forceinline__ void pack_x32(int bits, const float4* xn, unsigned* xd) {
    const float* x = (const float*)xn;
    if (bits == 2) {
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p = 0; p < 8; p++) xd[j * 8 + p] = pack2h(x[16 * j + p], x[16 * j + p + 8]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int p = 0; p < 4; p++) xd[j * 4 + p] = pack2h(x[8 * j + p], x[8 * j + p + 4]);
    }
}

// The shared tile loop over 16 * MT tokens (MT = 4: TM) and TN weight rows. xrow(i) gives the f32 input row of
// tile row i (0 = masked), wrow(j) the code row and srow(j) the scale row of tile row j. acc[mt][nt][4]
// accumulates the warp's (16 * MT) x 16 result.
// BITS / GROUP > 0: the bits and group known at compile time (the loops unroll); 0: the runtime values.
template <int MT, int BITS = 0, int GROUP = 0, typename XR, typename WR, typename SR>
__device__ __forceinline__ void tile_gemm(int bits_rt, int group_rt, int K, XR xrow, WR wrow, SR srow, bf16 (*Xs)[LDS],
                                          bf16 (*Ws)[LDS], float (*Ss)[4], float acc[MT][2][4]) {
    const int bits = BITS ? BITS : bits_rt, group = GROUP ? GROUP : group_rt;
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    int r = tid / 2, half = tid % 2;
    const bool xrows = r < 16 * MT;
    const float* xr = xrows ? xrow(r) : (const float*)0;
    const u8* wr = wrow(r);
    auto sr = srow(r);
    int gpk = TK / group;  // groups per K step (1, 2 or 4)
    // The next step's inputs, weight words and scales are loaded into registers while this step computes.
    float4 xn[8];
    uint4 wn = make_uint4(0u, 0u, 0u, 0u);
    float sn[4] = {0.f, 0.f, 0.f, 0.f};
    auto fetch = [&](int k0) {
        if (xr) {
            const float4* x4 = (const float4*)(xr + k0 + half * 32);
#pragma unroll
            for (int i = 0; i < 8; i++) xn[i] = x4[i];
        }
        if (wr) {
            wn = load_raw32(bits, wr, k0 + half * 32);
            if (half == 0)
#pragma unroll
                for (int g = 0; g < 4; g++) if (g < gpk) sn[g] = sval(sr[k0 / group + g]);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
        if (xrows) {
            uint4* dst = (uint4*)&Xs[r][half * 32];
            if (xr) {
                __align__(16) unsigned xd[16];
                pack_x32(bits, xn, xd);
#pragma unroll
                for (int i = 0; i < 4; i++) dst[i] = ((const uint4*)xd)[i];
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) dst[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (wr) {
            // decoded in registers, stored as 4 x 16 bytes (rows are 16-byte aligned: LDS * 2 = 144)
            __align__(16) unsigned wd[16];
            decode32(bits, wn, (bf16*)wd);
            uint4* dst = (uint4*)&Ws[r][half * 32];
#pragma unroll
            for (int i = 0; i < 4; i++) dst[i] = ((const uint4*)wd)[i];
            if (half == 0)
                for (int g = 0; g < gpk; g++) Ss[r][g] = sn[g];
        } else {
            uint4* dst = (uint4*)&Ws[r][half * 32];
#pragma unroll
            for (int i = 0; i < 4; i++) dst[i] = make_uint4(0u, 0u, 0u, 0u);
            if (half == 0)
                for (int g = 0; g < gpk; g++) Ss[r][g] = 0.f;
        }
        if (k0 + TK < K) fetch(k0 + TK);
        __syncthreads();
        const int ks_per_g = group / 16;
#pragma unroll
        for (int g = 0; g < gpk; g++) {
            float part[MT][2][4];
#pragma unroll
            for (int a = 0; a < MT; a++)
#pragma unroll
                for (int b = 0; b < 2; b++)
#pragma unroll
                    for (int c = 0; c < 4; c++) part[a][b][c] = 0.f;
#pragma unroll
            for (int ks = g * ks_per_g; ks < (g + 1) * ks_per_g; ks++) {
                int kc = ks * 16 + (lane % 4) * 2;
                unsigned b0[2], b1[2];
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    int n = w * 16 + nt * 8 + lane / 4;
                    b0[nt] = *(const unsigned*)&Ws[n][kc];
                    b1[nt] = *(const unsigned*)&Ws[n][kc + 8];
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int m = mt * 16 + lane / 4;
                    unsigned a0 = *(const unsigned*)&Xs[m][kc];
                    unsigned a1 = *(const unsigned*)&Xs[m + 8][kc];
                    unsigned a2 = *(const unsigned*)&Xs[m][kc + 8];
                    unsigned a3 = *(const unsigned*)&Xs[m + 8][kc + 8];
#pragma unroll
                    for (int nt = 0; nt < 2; nt++) mma16816(part[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                int n0 = w * 16 + nt * 8 + (lane % 4) * 2;
                float sa = Ss[n0][g], sb = Ss[n0 + 1][g];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    acc[mt][nt][0] += part[mt][nt][0] * sa;
                    acc[mt][nt][1] += part[mt][nt][1] * sb;
                    acc[mt][nt][2] += part[mt][nt][2] * sa;
                    acc[mt][nt][3] += part[mt][nt][3] * sb;
                }
            }
        }
        __syncthreads();
    }
}

// The warp's results into a [16 * MT][TN] f32 tile in shared memory.
template <int MT, int LD = TN + 4>
__device__ __forceinline__ void store_tile(float acc[MT][2][4], float (*Cs)[LD]) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            int m = mt * 16 + lane / 4, n = w * 16 + nt * 8 + (lane % 4) * 2;
            Cs[m][n] = acc[mt][nt][0];
            Cs[m][n + 1] = acc[mt][nt][1];
            Cs[m + 8][n] = acc[mt][nt][2];
            Cs[m + 8][n + 1] = acc[mt][nt][3];
        }
}

// The result tile reuses the input tiles' space (they are dead by then): ~20 KB per block.
union __align__(16) GemmSmem {
    struct {
        bf16 Xs[TM][LDS];
        bf16 Ws[TN][LDS];
        float Ss[TN][4];
    } in;
    float Cs[TM][TN + 4];
};

// Dense 4-bit matrices of several segments (as q4seg: K = H, group 32, bf16 outputs), T tokens.
// grid (sum over segments of ceil(n / TN), ceil(T / TM)), block 128.
extern "C" __global__ void __launch_bounds__(128, 3) q4seg_mma(Segs S, int T) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm<4>(
        4, 32, H,
        [&](int r) -> const float* { return t0 + r < T ? g.x + (long)(t0 + r) * H : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < g.n ? g.codes + (long)(n0 + r) * (H / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return g.scale + (long)(n0 + r) * (H / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile<4>(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < g.n) g.y[(long)(t0 + m) * g.n + n0 + n] = rbf(Cs[m][n]);
    }
}

// One dense 4-bit matrix with any K (multiple of 64) and group 32: y = bf16(x W^T). grid (ceil(N/TN), ceil(T/TM)).
extern "C" __global__ void __launch_bounds__(128, 3) q4mm(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K, float* y,
                                int ldy, int T) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int n0 = blockIdx.x * TN, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm<4>(
        4, 32, K,
        [&](int r) -> const float* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < N ? codes + (long)(n0 + r) * (K / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return scale + (long)(n0 + r) * (K / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile<4>(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < N) y[(long)(t0 + m) * ldy + n0 + n] = rbf(Cs[m][n]);
    }
}

// Experts grouped (pairs sorted by expert, see moe_sort). Up: 32 gate rows and the matching 32 up rows per block,
// then the softcapped SwiGLU. grid (I / 32, n experts), block 128; token tiles looped inside.
extern "C" __global__ void __launch_bounds__(128, 3) moe_up_mma(const float* x, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                      float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 32;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        tile_gemm<4>(
            bits, 64, H,
            [&](int r) -> const float* { return c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * sb; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * 32; q += blockDim.x) {
            int m = q / 32, j = q % 32;
            if (c0 + m < cnt) {
                float g = rbf(Cs[m][j]), u = rbf(Cs[m][32 + j]);
                float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
                a[(long)pairs[b + c0 + m] * I + r0 + j] = rbf(v);
            }
        }
        __syncthreads();
    }
}

// Down: ypair[pair, row] = bf16(a[pair] . w2_e[row]). grid (H / TN, n experts), block 128.
extern "C" __global__ void __launch_bounds__(128, 3) moe_down_mma(const float* a, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                        float* ypair) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * TN;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        tile_gemm<4>(
            bits, 64, I,
            [&](int r) -> const float* { return c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * TN; q += blockDim.x) {
            int m = q / TN, n = q % TN;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + n] = rbf(Cs[m][n]);
        }
        __syncthreads();
    }
}

// Writing several replies at once: each expert has only a few of the step's tokens, so the tiles hold 16 tokens
// (less shared memory, more blocks per SM). Same results layout as moe_up_mma / moe_down_mma.
union __align__(16) GemmSmem16 {
    struct {
        bf16 Xs[16][LDS];
        bf16 Ws[TN][LDS];
        float Ss[TN][4];
    } in;
    float Cs[16][TN + 4];
};

extern "C" __global__ void __launch_bounds__(128, 6) moe_up_mma16(const float* x, const int* offs, const int* pairs, int np, Part P,
                                        Part E, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem16 sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 32;
    for (int c0 = 0; c0 < cnt; c0 += 16) {
        float acc[1][2][4] = {};
        tile_gemm<1>(
            bits, 64, H,
            [&](int r) -> const float* { return c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * sb; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<1>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * 32; q += blockDim.x) {
            int m = q / 32, j = q % 32;
            if (c0 + m < cnt) {
                float g = rbf(Cs[m][j]), u = rbf(Cs[m][32 + j]);
                float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
                a[(long)pairs[b + c0 + m] * I + r0 + j] = rbf(v);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) moe_down_mma16(const float* a, const int* offs, const int* pairs, int np, Part P,
                                          Part E, int I, float* ypair) { pdl_start();
    __shared__ GemmSmem16 sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * TN;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    for (int c0 = 0; c0 < cnt; c0 += 16) {
        float acc[1][2][4] = {};
        tile_gemm<1>(
            bits, 64, I,
            [&](int r) -> const float* { return c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<1>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * TN; q += blockDim.x) {
            int m = q / TN, n = q % TN;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + n] = rbf(Cs[m][n]);
        }
        __syncthreads();
    }
}

// Dense 4-bit matrices for a few tokens (writing several replies): segments as in q4seg, all with the same K and
// inputs x[t * K]; 16-token tiles and K split in gridDim.z parts so that enough blocks run. Partial sums go to
// part[(z * T + t) * ntot + row], rows of the segments one after another; seg_reduce adds them up. With one
// part (gridDim.z == 1) the results go straight to y: mode 0 rounded to bf16, 2 softcapped f32 (as q4mv).
// grid (sum over segments of ceil(n / TN), ceil(T / 16), splits), block 128.
extern "C" __global__ void __launch_bounds__(128, 6) q4s_mma16(Segs S, int T, int K, float* part, int ntot, int mode,
                                                                float cap) { pdl_start();
    __shared__ GemmSmem16 sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int b = blockIdx.x, i = 0, off = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; off += S.s[i].n; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN, t0 = blockIdx.y * 16;
    int ks = K / gridDim.z, k0 = blockIdx.z * ks;
    float acc[1][2][4] = {};
    tile_gemm<1>(
        4, 32, ks,
        [&](int r) -> const float* { return t0 + r < T ? g.x + (long)(t0 + r) * K + k0 : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < g.n ? g.codes + (long)(n0 + r) * (K / 2) + k0 / 2 : (const u8*)0; },
        [&](int r) -> const bf16* { return g.scale + (long)(n0 + r) * (K / 32) + k0 / 32; }, sm.in.Xs, sm.in.Ws,
        sm.in.Ss, acc);
    store_tile<1>(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < g.n) {
            if (gridDim.z > 1) part[((long)blockIdx.z * T + t0 + m) * ntot + off + n0 + n] = Cs[m][n];
            else g.y[(long)(t0 + m) * g.n + n0 + n] = mode == 2 ? tanhf(Cs[m][n] / cap) * cap : rbf(Cs[m][n]);
        }
    }
}

// y = bf16(sum of the parts) for q4s_mma16. grid (ceil(ntot / 256), T), block 256.
extern "C" __global__ void seg_reduce(Segs S, int T, const float* part, int ntot, int splits) { pdl_start();
    int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= ntot) return;
    float v = 0.f;
    for (int z = 0; z < splits; z++) v += part[((long)z * T + t) * ntot + j];
    int i = 0, r = j;
    while (i < S.count - 1 && r >= S.s[i].n) { r -= S.s[i].n; i++; }
    S.s[i].y[(long)t * S.s[i].n + r] = rbf(v);
}

// ---------------------------------------------------------------------------
// Matrices for a few tokens (writing several replies): C[16 tokens][64 weight rows] with the weights streamed
// through a 4-stage cp.async pipeline (raw codes and f32 inputs in shared memory) and decoded straight into the
// tensor-core fragments. Same K order trick as decode32: a fragment pair holds values (q, q + 8) of 16 (2-bit)
// or (q, q + 4) of 8 (3-, 4-bit).

#ifndef FS
#define FS 3      // pipeline stages
#endif
#ifndef KSTEP
#define KSTEP 128 // values of K per row and stage
#endif
#ifndef DENSE_NTT
#define DENSE_NTT 1  // 8-row tiles per warp of the few-token dense matrices (1: 8 warps per block)
#endif
#ifndef DENSE_KH
#define DENSE_KH 1  // warp groups per block of the few-token dense matrices (q4s_few*)
#endif
#ifndef MOE_KH
#define MOE_KH 1    // ... and of the few-token experts
#endif
#ifndef FEWB
#define FEWB 2    // blocks per SM the few-token kernels are built for
#endif
#define WP (KSTEP / 2 + 16)      // bytes per weight row and stage (4-bit uses KSTEP / 2; padded against bank conflicts)
#define XP (KSTEP + 4)           // floats per input row and stage
#define XHP (KSTEP + 8)          // bf16 per input row and stage when the inputs are bf16
// floats per stage for the inputs: 16 bf16 rows (XS_H), 16 f32 rows (XS_F), 32 bf16 rows (XS_H2)
#define XS_H (16 * XHP / 2)
#define XS_F (16 * XP)
#define XS_H2 (32 * XHP / 2)

// x [T, H] (f32) -> bf16 copies in fragment order for 3-bit (x8) and 2-bit (x16) experts. grid (H / 256, T).
// x [T, H] (f32) -> bf16 in the 4-bit fragment order. grid (H / 256, T).
extern "C" __global__ void to_perm4(const float* x, bf16* xh) { pdl_start();
    int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= H) return;
    xh[(long)t * H + j] = tobf(x[(long)t * H + (j & ~15) + perm_src(4, j & 15)]);
}

extern "C" __global__ void to_perm(const float* x, bf16* x8, bf16* x16) { pdl_start();
    int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= H) return;
    const float* xr = x + (long)t * H + (j & ~15);
    x8[(long)t * H + j] = tobf(xr[perm_src(3, j & 15)]);
    x16[(long)t * H + j] = tobf(xr[perm_src(2, j & 15)]);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    unsigned s;
    asm("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(s) : "l"(p));
    return s;
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(FS - 2)); }

// KS values of K per row and stage, F stages (few_gemm reads them from here).
template <int XS, int KS = KSTEP, int F = FS>
struct __align__(16) FewSmemT {
    static constexpr int KS_ = KS, F_ = F, WP_ = KS / 2 + 16, XP_ = KS + 4, XHP_ = KS + 8;
    union {
        struct {
            unsigned char w[F][64][WP_];
            float x[F][XS];               // the inputs: XS_H, XS_F or XS_H2 floats (at KSTEP)
            bf16 s[F][64][KS / 16];       // the stage's scales of each row (KS / GROUP used)
        } in;
        float Cs[32][TN + 4];
    };
};
// In dynamic shared memory, as small as the kernel's inputs allow (sizes: few_smem_size).
#define FEW_SMEM(XS)                                         \
    extern __shared__ __align__(16) unsigned char few_dsm[]; \
    FewSmemT<XS>& sm = *reinterpret_cast<FewSmemT<XS>*>(few_dsm)
// The expert gate/up kernel's: longer stages (MOE_UP_KS values; more contiguous bytes per weight row).
#ifndef MOE_UP_KS
#define MOE_UP_KS 256
#endif
#ifndef MOE_UP_FS
#define MOE_UP_FS 2
#endif
typedef FewSmemT<16 * (MOE_UP_KS + 8) / 2, MOE_UP_KS, MOE_UP_FS> MoeUpSmem;
// The dense matrices' (q4s_few*): DENSE_KS values per stage, DENSE_FS stages.
#ifndef DENSE_KS
#define DENSE_KS 256
#endif
#ifndef DENSE_FS
#define DENSE_FS 3
#endif
typedef FewSmemT<16 * (DENSE_KS + 8) / 2, DENSE_KS, DENSE_FS> DenseSmemH;
typedef FewSmemT<16 * (DENSE_KS + 4), DENSE_KS, DENSE_FS> DenseSmemF;
typedef FewSmemT<32 * (DENSE_KS + 8) / 2, DENSE_KS, DENSE_FS> DenseSmemH2;
// The expert down kernel's (K = 1152: stages of 128, 384 or 1152 values).
#ifndef MOE_DOWN_KS
#define MOE_DOWN_KS 128
#endif
#ifndef MOE_DOWN_FS
#define MOE_DOWN_FS 4
#endif
typedef FewSmemT<16 * (MOE_DOWN_KS + 8) / 2, MOE_DOWN_KS, MOE_DOWN_FS> MoeDownSmem;
#define FEW_SMEM_T(T)                                         \
    extern __shared__ __align__(16) unsigned char few_dsm[]; \
    T& sm = *reinterpret_cast<T*>(few_dsm)
extern "C" __global__ void few_smem_size(int* out) {
    pdl_start();
    out[0] = (int)sizeof(DenseSmemH);
    out[1] = (int)sizeof(DenseSmemF);
    out[2] = (int)sizeof(DenseSmemH2);
    out[3] = (int)sizeof(MoeUpSmem);
    out[4] = (int)sizeof(MoeDownSmem);
}
// The same with bf16 inputs (16 rows of XHP bf16 per stage): less shared memory, more blocks per SM.
struct __align__(16) FewSmemH {
    union {
        struct {
            unsigned char w[FS][64][WP];
            float x[FS][16 * XHP / 2];
            bf16 s[FS][64][4];
        } in;
        float Cs[16][TN + 4];
    };
};

// The bf16 pair of fragment pair q (0..7) of 16-k chunk ks from a row's raw words of one stage (64 k).
template <int BITS>
__device__ __forceinline__ unsigned wpair(const unsigned* rw, int ks, int q) {
    if (BITS == 2) return bf2_sub(((rw[ks] >> (2 * q)) & 0x00030003u) | 0x43004300u, 0xC302C302u);
    if (BITS == 4) {
        unsigned wd = rw[ks * 2 + (q >> 2)];
        return bf2_sub(((wd >> (4 * (q & 3))) & 0x000F000Fu) | 0x43004300u, 0xC308C308u);
    }
    int u = ks * 2 + (q >> 2), bit = 24 * u;  // 3 bits: unit u = 8 codes = 24 bits
    unsigned v = __funnelshift_r(rw[bit >> 5], rw[(bit >> 5) + 1], bit & 31) >> (3 * (q & 3));
    return bf2_sub((v & 7u) | ((v << 4) & 0x70000u) | 0x43004300u, 0xC304C304u);
}
// The inputs of fragment pair q of chunk ks, in the same order.
template <int BITS>
__device__ __forceinline__ unsigned xpair(const float* xr, int ks, int q) {
    int a = BITS == 2 ? q : (q < 4 ? q : q + 4);
    int b = BITS == 2 ? q + 8 : a + 4;
    return pack2h(xr[ks * 16 + a], xr[ks * 16 + b]);
}

// acc (as tile_gemm<1>) += X[16][K] . W[64][K]^T. xrow(i): f32 row (0 = zeros), wrow(j): code row (0 = zeros),
// srow(j): bf16 scales (one per GROUP of k). K a multiple of 64.
// XH: the input rows are bf16 already in fragment order (perm_dst) and come in with ldmatrix; else f32 rows.
// MT: 16-token tiles per block (2 only with XH; the weights are decoded once for both).
// KH: warp groups splitting each stage's K (block of 128 * KH threads; few_store adds their sums).
// PRE: the kernel has not called pdl_start; the first stages' weights are requested before it (they do not
// depend on the kernel before), the inputs after.
template <int BITS, int GROUP, bool XH, int MT = 1, int KH = 1, bool PRE = false, int NTT = 2, typename SM,
          typename XR, typename WR, typename SR>
__device__ __forceinline__ void few_gemm(int K, const void* xany, XR xrow, WR wrow, SR srow, SM& sm,
                                         float acc[MT][2][4]) {
    static_assert(XH || MT == 1, "two token tiles need bf16 inputs");
    constexpr int KSv = SM::KS_, Fv = SM::F_, WPv = SM::WP_, XPv = SM::XP_, XHPv = SM::XHP_;
    static_assert(KSv % 128 == 0 && Fv >= 2, "stages of 128 values or more");
    const int RB = BITS * KSv / 8;  // bytes of a row per stage
    // NTT: 8-row tiles per warp (2: 4 warps cover the 64 rows; 1: 8 warps, each half the work)
    static_assert(NTT == 2 || KH == 1, "8 warps only without K groups");
    const int NTH = 128 * KH * (2 / NTT);
    const int WN = 64 * RB / 16;                    // 16-byte weight pieces per stage
    const int XN = XH ? 16 * MT * KSv / 8 : 16 * KSv / 4;  // 16-byte input pieces per stage
    const int WJ = (WN + NTH - 1) / NTH, XJ = (XN + NTH - 1) / NTH;
    int tid = threadIdx.x, lane = tid & 31, l4 = lane & 3, ln = lane >> 2;
    int w = NTT == 1 ? tid >> 5 : (tid >> 5) & 3, kh = NTT == 1 ? 0 : tid >> 7;
    int steps = K / KSv;
    // this thread's copies, fixed for the whole loop
    const u8* wp[WJ];
    int wo[WJ];
#pragma unroll
    for (int j = 0; j < WJ; j++) {
        int i = tid + j * NTH;
        int r = i / (RB / 16), c = i % (RB / 16);
        wp[j] = i < WN ? wrow(r) : (const u8*)0;
        wo[j] = i < WN ? r * WPv + c * 16 : -1;
        if (wp[j]) wp[j] += c * 16;
    }
    const char* xp[XJ];
    int xo[XJ];
#pragma unroll
    for (int j = 0; j < XJ; j++) {
        int i = tid + j * NTH;
        const int PR = XH ? KSv / 8 : KSv / 4;  // pieces per row
        int r = i / PR, c = i % PR;
        const char* xr = i < XN ? (const char*)xrow(r) : (const char*)0;
        xp[j] = xr ? xr + c * 16 : (const char*)0;
        xo[j] = i < XN ? (XH ? (r * XHPv + c * 8) * 2 : (r * XPv + c * 4) * 4) : -1;
    }
    const bf16* sp = tid < 64 ? srow(tid) : (const bf16*)0;
    auto issue_w = [&](int st, int k0) {  // weights and scales
        if (k0 < K) {
#pragma unroll
            for (int j = 0; j < WJ; j++)
                if (wo[j] >= 0) cp16(&sm.in.w[st][0][0] + wo[j], wp[j] ? (const void*)(wp[j] + (long)k0 * BITS / 8) : xany, wp[j] != 0);
            if (tid < 64) {
                // KSv / GROUP scales of 2 bytes: 4, 8, 16 or 32 bytes
                constexpr int SB = KSv / GROUP * 2;
                const bf16* src = sp + k0 / GROUP;
                if (SB % 16 == 0) {
#pragma unroll
                    for (int q = 0; q < SB / 16; q++) cp16(&sm.in.s[st][tid][q * 8], sp ? (const void*)(src + q * 8) : xany, sp != 0);
                } else if (SB % 8 == 0) {
#pragma unroll
                    for (int q = 0; q < SB / 8; q++) cp8(&sm.in.s[st][tid][q * 4], sp ? (const void*)(src + q * 4) : xany, sp != 0);
                } else {
#pragma unroll
                    for (int q = 0; q < SB / 4; q++) cp4(&sm.in.s[st][tid][q * 2], sp ? (const void*)(src + q * 2) : xany, sp != 0);
                }
            }
        }
    };
    auto issue_x = [&](int st, int k0) {  // inputs
        if (k0 < K) {
#pragma unroll
            for (int j = 0; j < XJ; j++)
                if (xo[j] >= 0) cp16((char*)sm.in.x[st] + xo[j], xp[j] ? xp[j] + (long)k0 * (XH ? 2 : 4) : (const char*)xany, xp[j] != 0);
        }
    };
    auto issue = [&](int st, int k0) {
        issue_w(st, k0);
        issue_x(st, k0);
        cp_commit();
    };
    if (PRE) {
        // the weights of the first stages go into the first group, with the first inputs
#pragma unroll
        for (int st = 0; st < Fv - 1; st++) issue_w(st, st * KSv);
        pdl_start();
#pragma unroll
        for (int st = 0; st < Fv - 1; st++) {
            issue_x(st, st * KSv);
            cp_commit();
        }
    } else {
#pragma unroll
        for (int st = 0; st < Fv - 1; st++) issue(st, st * KSv);
    }
    int n0 = w * 8 * NTT + ln;  // this lane's weight rows: n0 (nt 0) and n0 + 8 (nt 1)
    for (int s = 0; s < steps; s++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Fv - 2));
        __syncthreads();
        issue((s + Fv - 1) % Fv, (s + Fv - 1) * KSv);
        int st = s % Fv;
#pragma unroll
        for (int h = 0; h < KSv / 64; h++) {
            unsigned rw[NTT][BITS * 2 + 1];
#pragma unroll
            for (int nt = 0; nt < NTT; nt++) {
                const unsigned* src = (const unsigned*)sm.in.w[st][n0 + nt * 8] + h * BITS * 2;
#pragma unroll
                for (int i = 0; i < BITS * 2 + 1; i++) rw[nt][i] = src[i];
            }
            const float* xa = (const float*)sm.in.x[st] + ln * XPv + h * 64;
            const float* xb = (const float*)sm.in.x[st] + (ln + 8) * XPv + h * 64;
            float part[MT][2][4];
#pragma unroll
            for (int g = 0; g < (GROUP < 64 ? 64 / GROUP : 1); g++) {
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int nt = 0; nt < NTT; nt++)
#pragma unroll
                        for (int c = 0; c < 4; c++) part[m][nt][c] = 0.f;
                const int GS = (GROUP < 64 ? GROUP : 64) / 16;
#pragma unroll
                for (int ks = g * GS; ks < (g + 1) * GS; ks++) {
                    if (KH > 1 && ks / (4 / KH) != kh) continue;
                    unsigned A[MT][4];
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        if (XH) {
                            const bf16* xh = (const bf16*)sm.in.x[st];
                            int row = m * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ko = (lane >> 4) * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(A[m][0]), "=r"(A[m][1]), "=r"(A[m][2]), "=r"(A[m][3])
                                         : "r"(smem_u32(xh + row * XHPv + h * 64 + ks * 16 + ko)));
                        } else {
                            A[m][0] = xpair<BITS>(xa, ks, l4); A[m][1] = xpair<BITS>(xb, ks, l4);
                            A[m][2] = xpair<BITS>(xa, ks, l4 + 4); A[m][3] = xpair<BITS>(xb, ks, l4 + 4);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < NTT; nt++) {
                        unsigned b0 = wpair<BITS>(rw[nt], ks, l4), b1 = wpair<BITS>(rw[nt], ks, l4 + 4);
#pragma unroll
                        for (int m = 0; m < MT; m++) mma16816(part[m][nt], A[m][0], A[m][1], A[m][2], A[m][3], b0, b1);
                    }
                }
                // the scale of this group: index within the stage's scales of the row
                int si = GROUP == 16 ? h * 4 + g : GROUP == 32 ? h * 2 + g : h * 64 / GROUP;
#pragma unroll
                for (int nt = 0; nt < NTT; nt++) {
                    int n = w * 8 * NTT + nt * 8 + l4 * 2;
                    float fa = bf(sm.in.s[st][n][si]), fb = bf(sm.in.s[st][n + 1][si]);
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        acc[m][nt][0] += part[m][nt][0] * fa;
                        acc[m][nt][1] += part[m][nt][1] * fb;
                        acc[m][nt][2] += part[m][nt][2] * fa;
                        acc[m][nt][3] += part[m][nt][3] * fb;
                    }
                }
            }
        }
    }
    asm volatile("cp.async.wait_all;");
    __syncthreads();
}

// The block's sums of few_gemm<..., MT, KH> into Cs [16 * MT][TN + 4] (call after few_gemm; syncs).
template <int MT, int KH, int NTT = 2>
__device__ __forceinline__ void few_store(float acc[MT][2][4], float (*Cs)[TN + 4]) {
    int lane = threadIdx.x & 31;
    int w = NTT == 1 ? threadIdx.x >> 5 : (threadIdx.x >> 5) & 3, kh = NTT == 1 ? 0 : threadIdx.x >> 7;
#pragma unroll
    for (int g = KH - 1; g >= 0; g--) {
        if (kh == g) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTT; nt++) {
                    int m = mt * 16 + lane / 4, n = w * 8 * NTT + nt * 8 + (lane % 4) * 2;
                    if (g == KH - 1) {
                        Cs[m][n] = acc[mt][nt][0]; Cs[m][n + 1] = acc[mt][nt][1];
                        Cs[m + 8][n] = acc[mt][nt][2]; Cs[m + 8][n + 1] = acc[mt][nt][3];
                    } else {
                        Cs[m][n] += acc[mt][nt][0]; Cs[m][n + 1] += acc[mt][nt][1];
                        Cs[m + 8][n] += acc[mt][nt][2]; Cs[m + 8][n + 1] += acc[mt][nt][3];
                    }
                }
        }
        if (KH > 1) __syncthreads();
    }
}

// Gate/up of expert blockIdx.y for its tokens (as moe_up_mma16). grid (I / 32, n experts), block 128.
template <int BITS, typename SMT>
__device__ __forceinline__ void moe_up_few_t(const bf16* x, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                             long sb, int I, int r0, float gcap, float ucap, const int* pairs, bf16* a,
                                             SMT& sm) {
    for (int c0 = 0; c0 < cnt; c0 += 16) {
        float acc[1][2][4] = {};
        few_gemm<BITS, 64, true, 1, MOE_KH>(
            H, x, [&](int r) -> const void* { return c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const bf16*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * sb; }, sm, acc);
        few_store<1, MOE_KH>(acc, sm.Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * 32; q += blockDim.x) {
            int m = q / 32, j = q % 32;
            if (c0 + m < cnt) {
                float g = rbf(sm.Cs[m][j]), u = rbf(sm.Cs[m][32 + j]);
                float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
                int o = r0 + j;  // a, bf16 in this expert's fragment order (the down rows read it)
                a[(long)pairs[b + c0 + m] * I + (o & ~15) + perm_dst(BITS, o & 15)] = tobf(v);
            }
        }
        __syncthreads();
    }
}
// x8 / x16: the inputs from to_perm; a: bf16 [pairs, I] in fragment order.
extern "C" __global__ void __launch_bounds__(128 * MOE_KH, FEWB / MOE_KH) moe_up_few(const bf16* x8, const bf16* x16, const int* offs,
                                                                const int* pairs, int np, Part P, Part E, int I,
                                                                float gcap, float ucap, bf16* a) { pdl_start();
    extern __shared__ __align__(16) unsigned char few_dsm[];
    MoeUpSmem& sm = *reinterpret_cast<MoeUpSmem*>(few_dsm);
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 32;
    if (p) moe_up_few_t<3>(x8, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, pairs, a, sm);
    else moe_up_few_t<2>(x16, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, pairs, a, sm);
}

template <int BITS, typename SMT>
__device__ __forceinline__ void moe_down_few_t(const bf16* a, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                               long sb, int I, int r0, const int* pairs, float* ypair, SMT& sm) {
    for (int c0 = 0; c0 < cnt; c0 += 16) {
        float acc[1][2][4] = {};
        few_gemm<BITS, 64, true, 1, MOE_KH>(
            I, a, [&](int r) -> const void* { return c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const bf16*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm, acc);
        few_store<1, MOE_KH>(acc, sm.Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * TN; q += blockDim.x) {
            int m = q / TN, n = q % TN;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + n] = rbf(sm.Cs[m][n]);
        }
        __syncthreads();
    }
}
// grid (H / TN, n experts), block 128.
extern "C" __global__ void __launch_bounds__(128 * MOE_KH, FEWB / MOE_KH) moe_down_few(const bf16* a, const int* offs, const int* pairs, int np,
                                                                  Part P, Part E, int I, float* ypair) { pdl_start();
    FEW_SMEM_T(MoeDownSmem);
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * TN;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    if (p) moe_down_few_t<3>(a, b, cnt, base, sbase, rb, sb, I, r0, pairs, ypair, sm);
    else moe_down_few_t<2>(a, b, cnt, base, sbase, rb, sb, I, r0, pairs, ypair, sm);
}

// Dense 4-bit matrices for a few tokens, as q4s_mma16 (same arguments, split over K, or straight to y).
template <int GROUP, bool XH, int MT, typename SM>
__device__ __forceinline__ void q4s_few_t(Segs& S, int T, int K, float* part, int ntot, int mode, float cap, int* cnt,
                                          SM& sm) {
    int b = blockIdx.x, i = 0, off = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; off += S.s[i].n; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN, t0 = blockIdx.y * 16 * MT;
    int ks = K / gridDim.z, k0 = blockIdx.z * ks;
    float acc[MT][2][4] = {};
    few_gemm<4, GROUP, XH, MT, DENSE_KH, true, DENSE_NTT>(
        ks, g.x,
        [&](int r) -> const void* {
            if (t0 + r >= T) return (const void*)0;
            return XH ? (const void*)((const bf16*)g.x + (long)(t0 + r) * K + k0) : (const void*)(g.x + (long)(t0 + r) * K + k0);
        },
        [&](int r) -> const u8* { return n0 + r < g.n ? g.codes + (long)(n0 + r) * (K / 2) + k0 / 2 : (const u8*)0; },
        [&](int r) -> const bf16* { return n0 + r < g.n ? g.scale + (long)(n0 + r) * (K / GROUP) + k0 / GROUP : (const bf16*)0; },
        sm, acc);
    few_store<MT, DENSE_KH, DENSE_NTT>(acc, sm.Cs);
    __syncthreads();
    if (gridDim.z == 1) {
        for (int e = threadIdx.x; e < 16 * MT * TN; e += blockDim.x) {
            int m = e / TN, n = e % TN;
            if (t0 + m < T && n0 + n < g.n)
                g.y[(long)(t0 + m) * g.n + n0 + n] = mode == 2 ? tanhf(sm.Cs[m][n] / cap) * cap : rbf(sm.Cs[m][n]);
        }
        return;
    }
    // split over K: each split leaves its partial sums; the last of the tile to finish adds them up (bf16 out)
    for (int e = threadIdx.x; e < 16 * MT * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < g.n) part[((long)blockIdx.z * T + t0 + m) * ntot + off + n0 + n] = sm.Cs[m][n];
    }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0) {
        last = atomicAdd(&cnt[tile], 1) == (int)gridDim.z - 1;
        if (last) cnt[tile] = 0;  // ready for the next launch
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = threadIdx.x; e < 16 * MT * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < g.n) {
            float v = 0.f;
            for (int z = 0; z < (int)gridDim.z; z++) v += __ldcg(&part[((long)z * T + t0 + m) * ntot + off + n0 + n]);
            g.y[(long)(t0 + m) * g.n + n0 + n] = rbf(v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_few(Segs S, int T, int K, float* part, int ntot, int mode,
                                                             float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemF);
    q4s_few_t<32, false, 1>(S, T, K, part, ntot, mode, cap, cnt, sm);
}
// The same with one scale per 16 values (the output head).
extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_few16(Segs S, int T, int K, float* part, int ntot, int mode,
                                                               float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemF);
    q4s_few_t<16, false, 1>(S, T, K, part, ntot, mode, cap, cnt, sm);
}
// q4s_few with bf16 inputs in fragment order (segment x pointers are bf16).
extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_fewh(Segs S, int T, int K, float* part, int ntot, int mode,
                                                              float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemH);
    q4s_few_t<32, true, 1>(S, T, K, part, ntot, mode, cap, cnt, sm);
}
extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_fewh2(Segs S, int T, int K, float* part, int ntot, int mode,
                                                                 float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemH2);
    q4s_few_t<32, true, 2>(S, T, K, part, ntot, mode, cap, cnt, sm);
}
// The output head (group 16) with bf16 inputs from to_perm4, 16 or 32 tokens per block.
extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_few16h(Segs S, int T, int K, float* part, int ntot, int mode,
                                                                  float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemH);
    q4s_few_t<16, true, 1>(S, T, K, part, ntot, mode, cap, cnt, sm);
}
extern "C" __global__ void __launch_bounds__(128 * DENSE_KH * (2 / DENSE_NTT), FEWB / DENSE_KH) q4s_few16h2(Segs S, int T, int K, float* part, int ntot, int mode,
                                                                   float cap, int* cnt) {
    FEW_SMEM_T(DenseSmemH2);
    q4s_few_t<16, true, 2>(S, T, K, part, ntot, mode, cap, cnt, sm);
}

// Index of the largest value of each row of z [rows, n] (greedy decoding). grid rows, block 1024.
extern "C" __global__ void argmax(const float* z, int n, int* out) { pdl_start();
    __shared__ float bv[32];
    __shared__ int bi[32];
    z += (long)blockIdx.x * n;
    out += blockIdx.x;
    float best = -1e30f;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (z[i] > best) { best = z[i]; idx = i; }
    for (int m = WARP / 2; m > 0; m >>= 1) {
        float ob = SHFL_XOR(best, m);
        int oi = SHFL_XOR(idx, m);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    if (lane == 0) { bv[w] = best; bi[w] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)(blockDim.x / WARP); i++)
            if (bv[i] > best || (bv[i] == best && bi[i] < idx)) { best = bv[i]; idx = bi[i]; }
        *out = idx;
    }
}

// ---------------------------------------------------------------------------
// Image encoder (vision.rs): rows of one image, a CLS row then its native patches; width VW, VNH heads of VHD.
// Buffers are f32 holding bf16 values, rounded where the reference (vLLM's Inkling 2 vision encoder) rounds.

#define VW 1024
#define VNH 16
#define VHD 64
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define SHFL(v, src) __shfl((v), (src))
#else
#define SHFL(v, src) __shfl_sync(0xffffffffu, (v), (src))
#endif

// LayerNorm of one row (f32 statistics), as fma(w, (x - mean) * rstd, b) rounded to bf16. Each thread writes only
// the columns it reads.
__device__ __forceinline__ void ln_row(const float* xr, const bf16* w, const bf16* b, float* out, int C, float eps,
                                       float* red) {
    float s = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += xr[i];
    float mean = block_sum(s, red) / C;
    float v = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) { float d = xr[i] - mean; v += d * d; }
    float rstd = rsqrtf(block_sum(v, red) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) out[i] = rbf(fmaf(bf(w[i]), (xr[i] - mean) * rstd, bf(b[i])));
}

// grid T, block 256.
extern "C" __global__ void vis_ln(const float* x, const bf16* w, const bf16* b, float* out, int C, float eps) { pdl_start();
    __shared__ float red[32];
    long r = blockIdx.x;
    ln_row(x + r * C, w, b, out + r * C, C, eps, red);
}

// y = bf16(y + b) (b != 0), then bf16(gelu(y)) (exact, erf) when gelu. y [total / n, n]. grid ceil(total / 256).
extern "C" __global__ void vis_bias(float* y, const bf16* b, int n, int total, int gelu) { pdl_start();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = y[i];
    if (b) v = rbf(v + bf(b[i % n]));
    if (gelu) v = rbf(v * 0.5f * (1.f + erff(v * 0.70710678118654752f)));
    y[i] = v;
}

// 2-D rotary embedding, in place on the q and k thirds of qkv [T, 3 * VW]: pair p of a head is (2p, 2p + 1),
// rotated by the angle whose cos / sin are cs[t, p]. grid T, block VNH * 32 (a thread per head and pair).
extern "C" __global__ void vis_rope(float* qkv, const float* cs) { pdl_start();
    long t = blockIdx.x;
    int head = threadIdx.x / 32, p = threadIdx.x % 32;
    float c = cs[(t * 32 + p) * 2], s = cs[(t * 32 + p) * 2 + 1];
    float* q = qkv + t * 3 * VW + head * VHD + 2 * p;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        float* x = q + j * VW;
        float e = x[0], o = x[1];
        x[0] = rbf(fmaf(e, c, -(o * s)));
        x[1] = rbf(fmaf(o, c, e * s));
    }
}

// Attention of each row to all T rows (no mask), scale 1/sqrt(VHD), f32 softmax; out [T, VW] rounded to bf16.
// grid (ceil(T / 16), VNH), block 512: a query per warp; keys and values in tiles of 64 through shared memory,
// each lane scoring two keys of a tile and owning two output dimensions.
#define VKT 64
extern "C" __global__ void __launch_bounds__(512) vis_attend(const float* qkv, float* out, int T) { pdl_start();
    __shared__ float Ks[VKT][VHD + 1];
    __shared__ float Vs[VKT][VHD + 1];
    __shared__ float Qs[16][VHD];
    const long ld = 3 * VW;
    int head = blockIdx.y, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int qi = blockIdx.x * 16 + w;
    const float scale = 0.125f;  // 1 / sqrt(VHD), exact
    if (qi < T) {
        Qs[w][lane] = qkv[qi * ld + head * VHD + lane] * scale;
        Qs[w][lane + 32] = qkv[qi * ld + head * VHD + lane + 32] * scale;
    }
    float m = -1e30f, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int k0 = 0; k0 < T; k0 += VKT) {
        __syncthreads();
        for (int e = threadIdx.x; e < VKT * VHD; e += blockDim.x) {
            int j = e / VHD, d = e % VHD;
            long r = k0 + j;
            Ks[j][d] = r < T ? qkv[r * ld + VW + head * VHD + d] : 0.f;
            Vs[j][d] = r < T ? qkv[r * ld + 2 * VW + head * VHD + d] : 0.f;
        }
        __syncthreads();
        if (qi >= T) continue;
        float sa = 0.f, sb = 0.f;
#pragma unroll 16
        for (int d = 0; d < VHD; d++) {
            float q = Qs[w][d];
            sa = fmaf(q, Ks[lane][d], sa);
            sb = fmaf(q, Ks[lane + 32][d], sb);
        }
        if (k0 + lane >= T) sa = -1e30f;
        if (k0 + lane + 32 >= T) sb = -1e30f;
        float mn = fmaxf(m, warp_max(fmaxf(sa, sb)));
        float corr = __expf(m - mn);
        float pa = __expf(sa - mn), pb = __expf(sb - mn);
        l = l * corr + warp_sum(pa + pb);
        acc0 *= corr;
        acc1 *= corr;
#pragma unroll 8
        for (int j = 0; j < 32; j++) {
            float p = SHFL(pa, j);
            acc0 = fmaf(p, Vs[j][lane], acc0);
            acc1 = fmaf(p, Vs[j][lane + 32], acc1);
        }
#pragma unroll 8
        for (int j = 0; j < 32; j++) {
            float p = SHFL(pb, j);
            acc0 = fmaf(p, Vs[j + 32][lane], acc0);
            acc1 = fmaf(p, Vs[j + 32][lane + 32], acc1);
        }
        m = mn;
    }
    if (qi < T) {
        out[(long)qi * VW + head * VHD + lane] = rbf(acc0 / l);
        out[(long)qi * VW + head * VHD + lane + 32] = rbf(acc1 / l);
    }
}

// h = bf16(h + bf16(u * gamma)) in place; then normed = LayerNorm(h) with (w, b) when w != 0. grid T, block 256.
extern "C" __global__ void vis_resid(float* h, const float* u, const bf16* gamma, const bf16* w, const bf16* b,
                                     float* normed, int C, float eps) { pdl_start();
    __shared__ float red[32];
    long r = blockIdx.x;
    float* hr = h + r * C;
    const float* ur = u + r * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) hr[i] = rbf(hr[i] + rbf(ur[i] * bf(gamma[i])));
    if (w) ln_row(hr, w, b, normed + r * C, C, eps, red);
}

// 2x2 merge: out row y * cols + x, part j = (dy, dx) = x's row 1 + (2y + dy) * 2cols + 2x + dx. grid (rows * cols, 4),
// block 256.
extern "C" __global__ void vis_merge(const float* x, float* out, int cols, int C) { pdl_start();
    int cell = blockIdx.x, j = blockIdx.y;
    int y = cell / cols, xx = cell % cols, dy = j / 2, dx = j % 2;
    long src = 1 + (long)(2 * y + dy) * (2 * cols) + 2 * xx + dx;
    const float* s = x + src * C;
    float* d = out + ((long)cell * 4 + j) * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) d[i] = s[i];
}

// ---------------------------------------------------------------------------
// p4lb experts for a prompt's tokens on tensor cores (tile_gemm): NVFP4 rows decode to E2M1 values with one scale
// per 16 (E4M3 times the expert's factor); sign rows decode to +-1. Low-rank first products read their inputs
// scaled per column by g_p (lb_scale), second products scale path p's columns by h_p.
struct P4Rows {
    const u8* s;
    float f;
    __device__ float operator[](int i) const { return e4m3(s[i]) * f; }
};
struct OneScale {
    __device__ float operator[](int) const { return 1.f; }
};
// The column scales of a row of an LB second product: h[row] for path 0 (groups of 64 before r), h[n + row] for
// path 1. Both are read once, when the row is set up, not at every k step.
struct PathScale {
    unsigned short s0, s1;
    int r;
    PathScale() = default;
    __device__ PathScale(const bf16* h, int n, int r_, int row)
        : s0(*(const unsigned short*)&h[row]), s1(*(const unsigned short*)&h[n + row]), r(r_) {}
    __device__ float operator[](int g) const { return __uint_as_float((unsigned)(g * 64 >= r ? s1 : s0) << 16); }
};

// xg[pair, p] = in(pair) * g_p of the pair's low-rank expert (other pairs untouched). grid (K / 256, 2, 8T).
extern "C" __global__ void lb_scale(const float* in, const int* idx, int np, Lb B, int which, int I, float* xg) { pdl_start();
    int q = blockIdx.z, p = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
    int e = idx[q], K = which ? I : H;
    if (e < np || k >= K) return;
    const bf16* g = (which ? B.g2 : B.g13) + ((long)(e - np) * 2 + p) * K;
    xg[((long)q * 2 + p) * K + k] = in[(long)(which ? q : q / 8) * K + k] * bf(g[k]);
}

extern "C" __global__ void __launch_bounds__(128, 3) p4_up_mma(const float* x, const int* offs, const int* pairs, int np, P4 P, int I,
                                                              float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    if (e >= np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    long rb = H / 2, sb = H / 16;
    const u8* base = P.w13 + (long)e * 2 * I * rb;
    const u8* sbase = P.s13 + (long)e * 2 * I * sb;
    float f = P.f13[e];
    int r0 = blockIdx.x * 32;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        // tile rows 0..31: gate rows of outputs r0.., 32..63: their up rows (file rows alternate gate and up)
        tile_gemm<4>(
            5, 16, H,
            [&](int r) -> const float* { return c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(2 * (r0 + r % 32) + r / 32) * rb; },
            [&](int r) -> P4Rows { return P4Rows{sbase + (long)(2 * (r0 + r % 32) + r / 32) * sb, f}; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * 32; q += blockDim.x) {
            int m = q / 32, j = q % 32;
            if (c0 + m < cnt) {
                float g = rbf(Cs[m][j]), u = rbf(Cs[m][32 + j]);
                a[(long)pairs[b + c0 + m] * I + r0 + j] = rbf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) p4_down_mma(const float* a, const int* offs, const int* pairs, int np, P4 P, int I,
                                                                float* ypair) { pdl_start();
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int e = blockIdx.y;
    if (e >= np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    long rb = I / 2, sb = I / 16;
    const u8* base = P.w2 + (long)e * H * rb;
    const u8* sbase = P.s2 + (long)e * H * sb;
    float f = P.f2[e];
    int r0 = blockIdx.x * TN;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        tile_gemm<4>(
            5, 16, I,
            [&](int r) -> const float* { return c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> P4Rows { return P4Rows{sbase + (long)(r0 + r) * sb, f}; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * TN; q += blockDim.x) {
            int m = q / TN, j = q % TN;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + j] = rbf(Cs[m][j]);
        }
        __syncthreads();
    }
}

// Wide tiles (256 threads, 128 weight rows a block): each input tile serves twice the rows (prompts).
union __align__(16) GemmSmemW {
    struct {
        bf16 Xs[TM][LDS];
        bf16 Ws[2 * TN][LDS];
        float Ss[2 * TN][4];
    } in;
    float Cs[TM][2 * TN + 4];
};

// Low-rank first product: t[pair, j] = l_p * (V[j] . xg[pair, p]) for NB rank rows j of one path p a block (rows
// past the path's r are zero). grid (2 ceil(rmax / NB), n), block 2 NB.
template <int MT, int NB, typename SM>
__device__ __forceinline__ void lb_v_mma_t(const float* xg, const int* offs, const int* pairs, int np, Lb B,
                                           int which, int I, float* t, int ldt, SM& sm) {
    float (*Cs)[NB + 4] = sm.Cs;
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    int r = (int)(which ? B.r2 : B.r13), bpp = (r + NB - 1) / NB, p = blockIdx.x / bpp;
    if (cnt == 0 || p > 1) return;
    int j0 = (blockIdx.x % bpp) * NB, r0 = p * r + j0;  // j0: row within the path
    int le = e - np, K = which ? I : H;
    const u8* V = (which ? B.v2 : B.v13) + (long)le * 2 * r * (K / 8);
    const bf16* L = (which ? B.l2 : B.l13) + ((long)le * 2 + p) * r;
    for (int c0 = 0; c0 < cnt; c0 += 16 * MT) {
        float acc[MT][2][4] = {};
        tile_gemm<MT>(
            1, 64, K,
            [&](int i) -> const float* { return c0 + i < cnt ? xg + ((long)pairs[b + c0 + i] * 2 + p) * K : (const float*)0; },
            [&](int i) -> const u8* { return j0 + i < r ? V + (long)(r0 + i) * (K / 8) : (const u8*)0; },
            [&](int) -> OneScale { return OneScale{}; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<MT, NB + 4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * MT * NB; q += blockDim.x) {
            int m = q / NB, j = q % NB;
            if (c0 + m < cnt && j0 + j < r) t[(long)pairs[b + c0 + m] * ldt + r0 + j] = rbf(Cs[m][j] * bf(L[j0 + j]));
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(128, 3) lb_v_mma(const float* xg, const int* offs, const int* pairs, int np, Lb B,
                                                             int which, int I, float* t, int ldt) { pdl_start();
    __shared__ GemmSmem sm;
    lb_v_mma_t<4, TN>(xg, offs, pairs, np, B, which, I, t, ldt, sm);
}
// as lb_v_mma, 16-token tiles (writing several replies: an expert has few of the step's tokens)
extern "C" __global__ void __launch_bounds__(128, 6) lb_v_mma16(const float* xg, const int* offs, const int* pairs, int np, Lb B,
                                                               int which, int I, float* t, int ldt) { pdl_start();
    __shared__ GemmSmem16 sm;
    lb_v_mma_t<1, TN>(xg, offs, pairs, np, B, which, I, t, ldt, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_v_mmaw(const float* xg, const int* offs, const int* pairs, int np, Lb B,
                                                              int which, int I, float* t, int ldt) { pdl_start();
    __shared__ GemmSmemW sm;
    lb_v_mma_t<4, 2 * TN>(xg, offs, pairs, np, B, which, I, t, ldt, sm);
}

// Second product of w13 and SwiGLU: NB / 2 gate rows and their up rows a block. grid (2 I / NB, n), block 2 NB.
template <int MT, int NB, typename SM>
__device__ __forceinline__ void lb_u13_mma_t(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                             int I, float gcap, float ucap, float* a, SM& sm) {
    constexpr int HB = NB / 2;
    float (*Cs)[NB + 4] = sm.Cs;
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int le = e - np, r = (int)B.r13, n = 2 * I, r0 = blockIdx.x * HB;
    const u8* U = B.u13 + (long)le * n * (2 * r / 8);
    const bf16* hh = B.h13 + (long)le * 2 * n;
    for (int c0 = 0; c0 < cnt; c0 += 16 * MT) {
        float acc[MT][2][4] = {};
        tile_gemm<MT>(
            1, 64, 2 * r,
            [&](int i) -> const float* { return c0 + i < cnt ? t + (long)pairs[b + c0 + i] * ldt : (const float*)0; },
            [&](int i) -> const u8* { return U + (long)(r0 + i % HB + (i / HB) * I) * (2 * r / 8); },
            [&](int i) -> PathScale { return PathScale{hh, n, r, r0 + i % HB + (i / HB) * I}; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<MT, NB + 4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * MT * HB; q += blockDim.x) {
            int m = q / HB, j = q % HB;
            if (c0 + m < cnt) {
                float g = rbf(Cs[m][j]), u = rbf(Cs[m][HB + j]);
                a[(long)pairs[b + c0 + m] * I + r0 + j] = rbf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(128, 3) lb_u13_mma(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                               int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem sm;
    lb_u13_mma_t<4, TN>(t, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
// as lb_u13_mma, 16-token tiles (writing several replies: an expert has few of the step's tokens)
extern "C" __global__ void __launch_bounds__(128, 6) lb_u13_mma16(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                                 int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem16 sm;
    lb_u13_mma_t<1, TN>(t, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_u13_mmaw(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                                int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmemW sm;
    lb_u13_mma_t<4, 2 * TN>(t, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}

// Second product of w2, unweighted: ypair[pair, row]. grid (H / NB, n), block 2 NB.
template <int MT, int NB, typename SM>
__device__ __forceinline__ void lb_u2_mma_t(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                            float* ypair, SM& sm) {
    float (*Cs)[NB + 4] = sm.Cs;
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    int le = e - np, r = (int)B.r2, r0 = blockIdx.x * NB;
    const u8* U = B.u2 + (long)le * H * (2 * r / 8);
    const bf16* hh = B.h2 + (long)le * 2 * H;
    for (int c0 = 0; c0 < cnt; c0 += 16 * MT) {
        float acc[MT][2][4] = {};
        tile_gemm<MT>(
            1, 64, 2 * r,
            [&](int i) -> const float* { return c0 + i < cnt ? t + (long)pairs[b + c0 + i] * ldt : (const float*)0; },
            [&](int i) -> const u8* { return U + (long)(r0 + i) * (2 * r / 8); },
            [&](int i) -> PathScale { return PathScale{hh, H, r, r0 + i}; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile<MT, NB + 4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * MT * NB; q += blockDim.x) {
            int m = q / NB, j = q % NB;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + j] = rbf(Cs[m][j]);
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(128, 3) lb_u2_mma(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                              float* ypair) { pdl_start();
    __shared__ GemmSmem sm;
    lb_u2_mma_t<4, TN>(t, ldt, offs, pairs, np, B, ypair, sm);
}
// as lb_u2_mma, 16-token tiles (writing several replies: an expert has few of the step's tokens)
extern "C" __global__ void __launch_bounds__(128, 6) lb_u2_mma16(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                                float* ypair) { pdl_start();
    __shared__ GemmSmem16 sm;
    lb_u2_mma_t<1, TN>(t, ldt, offs, pairs, np, B, ypair, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_u2_mmaw(const float* t, int ldt, const int* offs, const int* pairs, int np, Lb B,
                                                               float* ypair) { pdl_start();
    __shared__ GemmSmemW sm;
    lb_u2_mma_t<4, 2 * TN>(t, ldt, offs, pairs, np, B, ypair, sm);
}

// ---------------------------------------------------------------------------
// Prompt reading on tensor cores (flash attention). Block: one kv head x FQ tokens; warp w: query head
// kvh * 3 + w / (FQ / 16), tokens t0 + 16 (w % (FQ / 16)) .. + 15 (16 rows). Keys in tiles of FK, bf16 in shared memory
// (decoded from 8 / 4-bit caches); S = Q K^T and O += P V with mma.m16n8k16 (P rounded to bf16); the relative bias of
// distances < REL from a per-warp table (r . proj, also on tensor cores). Same masks, sink and output gate as
// attend_tile. grid (NKV, ceil(T / FQ), nsplit), block 3 * FQ / 16 warps. With nsplit > 1, split z takes key tiles
// z, z + nsplit, ... and writes its unnormalized o, m and l (and split 0 the sink logits) for attend_merge.
#define FQ 64
#define FK 64
#define FW (3 * FQ / 16)
#define KLD (HD + 8)
#define VLD (FK + 8)
#define BLD (FK + 16)
// dynamic shared memory: (FK * KLD + HD * VLD + FW * 16 * BLD) * 2 + FW * 16 * 4 bytes = 67328 (nvidia/mod.rs FA_SMEM)
extern "C" __global__ void __launch_bounds__(FW * 32) attend_fa(const float* q, const float* r, const bf16* proj,
        const float* hq, const bf16* sink_w, const float* gatev, const u8* kc, const u8* vc, const int* posp, int ring,
        int sliding, float* out, int T, int kvb, int nsplit, float* po, float* pml, float* psk) { pdl_start();
    extern __shared__ unsigned char smraw[];
    bf16* Ks = (bf16*)smraw;                     // [FK][KLD]
    bf16* Vt = Ks + FK * KLD;                    // [HD][VLD]: V transposed
    bf16* bt = Vt + HD * VLD;                    // [FW][16][BLD]: bias by (row, distance - dbase)
    float* sks = (float*)(bt + FW * 16 * BLD);   // [FW][16]: sink logits
    const int kvh = blockIdx.x, t0 = blockIdx.y * FQ, sp = blockIdx.z;
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, g = lane / 4, tq = lane % 4;
    const int qh = kvh * (NH / NKV) + w / (FQ / 16);
    const int tw = t0 + (w % (FQ / 16)) * 16;    // the warp's first token
    const int pos0 = *posp, P0 = pos0 + tw;
    const int last = min(T, t0 + FQ) - 1;
    const int rb = kv_rb(kvb);
    bf16* mybt = bt + w * 16 * BLD;
    for (int i = 0; i < 16 && (nsplit == 1 || sp == 0); i++) {
        int tk = tw + i;
        float sd = 0.f;
        if (tk <= last)
            for (int k = lane; k < H; k += WARP) sd += hq[(long)tk * H + k] * bf(sink_w[(long)qh * H + k]);
        sd = warp_sum(sd);
        if (lane == 0) sks[w * 16 + i] = rbf(sd);
    }
    // A fragments: q of rows g and g + 8 (8 steps of 16 dims), r (one step of 16)
    const int ta = tw + g, tb = tw + g + 8;
    auto pk = [&](const float* base, int tk, int stride, int d) -> unsigned {
        if (tk > last) return 0u;
        const float* p = base + (long)tk * NH * stride + qh * stride + d;
        return pack2h(p[0], p[1]);
    };
    unsigned qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int d = ks * 16 + 2 * tq;
        qa[ks][0] = pk(q, ta, HD, d); qa[ks][1] = pk(q, tb, HD, d); qa[ks][2] = pk(q, ta, HD, d + 8); qa[ks][3] = pk(q, tb, HD, d + 8);
    }
    const unsigned ra[4] = {pk(r, ta, DREL, 2 * tq), pk(r, tb, DREL, 2 * tq), pk(r, ta, DREL, 2 * tq + 8), pk(r, tb, DREL, 2 * tq + 8)};
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    const int klo = sliding ? max(0, pos0 + t0 - (WIN - 1)) : 0;
    const int khi = pos0 + last;
    const float scale = rsqrtf((float)HD);
    for (int k0 = klo + sp * FK; k0 <= khi; k0 += nsplit * FK) {
        __syncthreads();
        for (int i = threadIdx.x; i < FK * HD / 8; i += blockDim.x) {
            int kk = i / (HD / 8), d8 = i % (HD / 8);
            int p = k0 + kk;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
            if (p <= khi) {
                long row = ((long)(p % ring) * NKV + kvh) * rb;
                kv = kv_get8(kc + row, d8, kvb);
                vv = kv_get8(vc + row, d8, kvb);
            }
            *(uint4*)(Ks + kk * KLD + d8 * 8) = kv;
            const bf16* vb = (const bf16*)&vv;
#pragma unroll
            for (int e = 0; e < 8; e++) Vt[(d8 * 8 + e) * VLD + kk] = vb[e];
        }
        __syncthreads();
        // nothing visible to this warp's rows in this tile
        if (tw > last || k0 > P0 + 15 || (sliding && k0 + FK - 1 < P0 - (WIN - 1))) continue;
        const int dbase = P0 - (k0 + FK - 1);    // distance of bias column 0 (row 0, last key)
        if (dbase < REL) {
#pragma unroll
            for (int nt = 0; nt < BLD / 8; nt++) {
                int dc = min(max(dbase + nt * 8 + g, 0), REL - 1);
                unsigned b0 = (unsigned)proj[(2 * tq) * REL + dc] | ((unsigned)proj[(2 * tq + 1) * REL + dc] << 16);
                unsigned b1 = (unsigned)proj[(2 * tq + 8) * REL + dc] | ((unsigned)proj[(2 * tq + 9) * REL + dc] << 16);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                mma16816(c, ra[0], ra[1], ra[2], ra[3], b0, b1);
                int col = nt * 8 + 2 * tq;
                mybt[g * BLD + col] = tobf(c[0]); mybt[g * BLD + col + 1] = tobf(c[1]);
                mybt[(g + 8) * BLD + col] = tobf(c[2]); mybt[(g + 8) * BLD + col + 1] = tobf(c[3]);
            }
            __syncwarp();
        }
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const bf16* kr = Ks + (nt * 8 + g) * KLD + 2 * tq;
#pragma unroll
            for (int ks = 0; ks < 8; ks++)
                mma16816(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], *(const unsigned*)(kr + ks * 16),
                         *(const unsigned*)(kr + ks * 16 + 8));
        }
        float mx[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                int p = k0 + j, dist = P0 + i - p;
                float x = -1e30f;
                if (p <= khi && dist >= 0 && (!sliding || dist < WIN) && tw + i <= last) {
                    x = s[nt][e] * scale;
                    if (dist < REL) x += bf(mybt[i * BLD + i - j + FK - 1]);
                }
                s[nt][e] = x;
                mx[e >> 1] = fmaxf(mx[e >> 1], x);
            }
        float sum[2] = {0.f, 0.f}, corr[2];
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 1));
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 2));
            float nm = fmaxf(m[h2], mx[h2]);
            corr[h2] = __expf(m[h2] - nm);
            m[h2] = nm;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float x = s[nt][e];
                float pe = x > -1e29f ? __expf(x - m[e >> 1]) : 0.f;
                s[nt][e] = pe;
                sum[e >> 1] += pe;
            }
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            sum[h2] += SHFL_XOR(sum[h2], 1);
            sum[h2] += SHFL_XOR(sum[h2], 2);
            l[h2] = l[h2] * corr[h2] + sum[h2];
        }
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            o[nt][0] *= corr[0]; o[nt][1] *= corr[0]; o[nt][2] *= corr[1]; o[nt][3] *= corr[1];
        }
#pragma unroll
        for (int kk = 0; kk < FK / 16; kk++) {
            unsigned a0 = pack2h(s[2 * kk][0], s[2 * kk][1]), a1 = pack2h(s[2 * kk][2], s[2 * kk][3]);
            unsigned a2 = pack2h(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack2h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const bf16* vr = Vt + (nt * 8 + g) * VLD + kk * 16 + 2 * tq;
                mma16816(o[nt], a0, a1, a2, a3, *(const unsigned*)vr, *(const unsigned*)(vr + 8));
            }
        }
    }
    __syncwarp();
    if (nsplit > 1) {
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            int i = g + h2 * 8, tk = tw + i;
            if (tk > last) continue;
            long row = ((long)sp * T + tk) * NH + qh;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
                *(float2*)(po + row * HD + nt * 8 + 2 * tq) = make_float2(o[nt][2 * h2], o[nt][2 * h2 + 1]);
            if (tq == 0) {
                pml[row * 2] = m[h2]; pml[row * 2 + 1] = l[h2];
                if (sp == 0) psk[(long)tk * NH + qh] = sks[w * 16 + i];
            }
        }
        return;
    }
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) {
        int i = g + h2 * 8, tk = tw + i;
        if (tk > last) continue;
        float sk = sks[w * 16 + i];
        float M = fmaxf(sk, m[h2]);
        float f = __expf(m[h2] - M) / (__expf(sk - M) + l[h2] * __expf(m[h2] - M));
#pragma unroll
        for (int nt = 0; nt < 16; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                long oi = (long)tk * NH * HD + qh * HD + nt * 8 + 2 * tq + c;
                float v = o[nt][2 * h2 + c] * f;
                out[oi] = kvb < 16 ? v : rbf(rbf(v) * sigm(gatev[oi]));
            }
    }
}

// ---------------------------------------------------------------------------
// Experts of a prompt with wide tiles: 128 weight rows per block (8 warps), so each token row of the inputs is read
// half as often as with moe_up_mma / moe_down_mma (whose inputs dominate the memory traffic). Same results.
#define TN2 (2 * TN)
union __align__(16) GemmSmem2 {
    struct {
        bf16 Xs[TM][LDS];
        bf16 Ws[TN2][LDS];
        float Ss[TN2][4];
    } in;
    float Cs[TM][TN2 + 4];
};

// Up: 64 gate rows and the matching 64 up rows per block. grid (I / 64, n experts), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_up_mma2(const float* x, const int* offs, const int* pairs, int np, Part P,
                                                                Part E, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ GemmSmem2 sm;
    float (*Cs)[TN2 + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 64;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        if (p) {
            constexpr int BB = 3;
            tile_gemm<4, BB, 64>(
            BB, 64, H,
            [&](int r) -> const float* { return r < TM && c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 64 ? r0 + r : I + r0 + r - 64) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 64 ? r0 + r : I + r0 + r - 64) * sb; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        } else {
            constexpr int BB = 2;
            tile_gemm<4, BB, 64>(
            BB, 64, H,
            [&](int r) -> const float* { return r < TM && c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 64 ? r0 + r : I + r0 + r - 64) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 64 ? r0 + r : I + r0 + r - 64) * sb; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        }
        store_tile<4, TN2 + 4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * 64; q += blockDim.x) {
            int m = q / 64, j = q % 64;
            if (c0 + m < cnt) {
                float g = rbf(Cs[m][j]), u = rbf(Cs[m][64 + j]);
                a[(long)pairs[b + c0 + m] * I + r0 + j] = rbf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
            }
        }
        __syncthreads();
    }
}

// Down: 128 output rows per block. grid (H / 128, n experts), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_down_mma2(const float* a, const int* offs, const int* pairs, int np, Part P,
                                                                  Part E, int I, float* ypair) { pdl_start();
    __shared__ GemmSmem2 sm;
    float (*Cs)[TN2 + 4] = sm.Cs;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * TN2;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    for (int c0 = 0; c0 < cnt; c0 += TM) {
        float acc[4][2][4] = {};
        if (p) {
            constexpr int BB = 3;
            tile_gemm<4, BB, 64>(
            BB, 64, I,
            [&](int r) -> const float* { return r < TM && c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        } else {
            constexpr int BB = 2;
            tile_gemm<4, BB, 64>(
            BB, 64, I,
            [&](int r) -> const float* { return r < TM && c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        }
        store_tile<4, TN2 + 4>(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * TN2; q += blockDim.x) {
            int m = q / TN2, n = q % TN2;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + n] = rbf(Cs[m][n]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Small f32 matrix products of a prompt on CUDA cores, tiled 64 x 64 (block 256: thread (ty, tx) = (tid / 16, tid % 16)
// owns rows ty + 16 i and columns tx + 16 j): acc[i][j] = sum_k A(row, k) B(col, k) over k < K (a multiple of 32).
template <typename AF, typename BF>
__device__ __forceinline__ void ftile64(int K, AF a, BF b, float acc[4][4]) {
    __shared__ float As[32][65], Bs[32][65];
    int ty = threadIdx.x / 16, tx = threadIdx.x % 16;
    for (int k0 = 0; k0 < K; k0 += 32) {
        __syncthreads();
        for (int e = threadIdx.x; e < 64 * 32; e += 256) {
            int row = e / 32, k = e % 32;
            As[k][row] = a(row, k0 + k);
            Bs[k][row] = b(row, k0 + k);
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float av[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { av[i] = As[k][ty + 16 * i]; bv[i] = Bs[k][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * bv[j];
        }
    }
}

// Router scores of a prompt: sigmoid(x . router[e]) as `router`. grid (ceil(n / 64), ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256) router_t(const float* x, const float* rw, int n, float* scores, int T) { pdl_start();
    int e0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    float acc[4][4] = {};
    ftile64(H,
            [&](int i, int k) { return t0 + i < T ? x[(long)(t0 + i) * H + k] : 0.f; },
            [&](int j, int k) { return e0 + j < n ? rw[(long)(e0 + j) * H + k] : 0.f; }, acc);
    int ty = threadIdx.x / 16, tx = threadIdx.x % 16;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int t = t0 + ty + 16 * i, e = e0 + tx + 16 * j;
            if (t < T && e < n) scores[(long)t * n + e] = sigm(acc[i][j]);
        }
}

// gate_z for 64 tokens of one controller per block (as gate_z). grid (1, n gates, ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256) gate_z_t(Gates G, int T) { pdl_start();
    __shared__ float fr[64][2];
    int gi = blockIdx.y, t0 = blockIdx.z * 64, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    for (int i = w; i < 64; i += 8) {
        float sh = 0.f, sm = 0.f;
        if (t0 + i < T) {
            const float* hr = G.h[gi] + (long)(t0 + i) * H;
            const float* mr = G.m[gi] + (long)(t0 + i) * H;
            for (int k = lane; k < H; k += WARP) { sh += hr[k] * hr[k]; sm += mr[k] * mr[k]; }
        }
        sh = warp_sum(sh);
        sm = warp_sum(sm);
        if (lane == 0) { fr[i][0] = rsqrtf(sh / H + EPS); fr[i][1] = rsqrtf(sm / H + EPS); }
    }
    __syncthreads();
    float acc[4][4] = {};
    const float* hb = G.h[gi];
    const float* mb = G.m[gi];
    const bf16* d = G.down[gi];
    ftile64(2 * H,
            [&](int i, int k) {
                if (t0 + i >= T) return 0.f;
                return k < H ? rbf(hb[(long)(t0 + i) * H + k] * fr[i][0]) : rbf(mb[(long)(t0 + i) * H + k - H] * fr[i][1]);
            },
            [&](int j, int k) { return bf(d[(long)j * 2 * H + k]); }, acc);
    int ty = threadIdx.x / 16, tx = threadIdx.x % 16;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int t = t0 + ty + 16 * i;
            if (t < T) G.z[((long)gi * T + t) * 64 + tx + 16 * j] = rbf(acc[i][j]);
        }
}

// gate_out for 64 tokens x 64 channels of one controller per block (as gate_out). grid (H / 64, n gates,
// ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256) gate_out_t(Gates G, int T) { pdl_start();
    __shared__ float zs[32][65], fw[32][65], gw[32][65];
    int gi = blockIdx.y, c0 = blockIdx.x * 64, t0 = blockIdx.z * 64;
    int ty = threadIdx.x / 16, tx = threadIdx.x % 16;
    float f[4][4] = {}, g[4][4] = {};
    for (int k0 = 0; k0 < 64; k0 += 32) {
        __syncthreads();
        for (int e = threadIdx.x; e < 64 * 32; e += 256) {
            int r = e / 32, k = e % 32;
            zs[k][r] = t0 + r < T ? G.z[((long)gi * T + t0 + r) * 64 + k0 + k] : 0.f;
            fw[k][r] = bf(G.fw[gi][(long)(c0 + r) * 64 + k0 + k]);
            gw[k][r] = bf(G.gw[gi][(long)(c0 + r) * 64 + k0 + k]);
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float zv[4], fv[4], gv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { zv[i] = zs[k][ty + 16 * i]; fv[i] = fw[k][tx + 16 * i]; gv[i] = gw[k][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) { f[i][j] += zv[i] * fv[j]; g[i][j] += zv[i] * gv[j]; }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int t = t0 + ty + 16 * i;
            if (t >= T) continue;
            long o = (long)t * H + c0 + tx + 16 * j;
            G.out[gi][o] = (1.f - tanhf(f[i][j])) * G.h[gi][o] + tanhf(g[i][j]) * G.m[gi][o];
        }
}

// gate_out then the sublayer's RMS norm (rms3) for a prompt, fused: the blend of 16 tokens x all H channels stays in
// registers (16 warps x 144 channels; f, g on tensor cores from z (bf16) and fw / gw), the rows' norms come from shared
// memory, and only the normed outputs are written (f32, and bf16 copies when outh != 0); the blend itself is not stored.
// grid (ceil(T / 16), n gates), block 512.
struct GateNorm {
    const bf16* w[3];
    float* out[3];
    bf16* outh[3];
};
extern "C" __global__ void __launch_bounds__(512, 1) gate_rms(Gates G, GateNorm N, int T) { pdl_start();
    constexpr int NW = 16, NT = H / NW / 8;
    __shared__ float part[NW][16];
    __shared__ float rr[16];
    int gi = blockIdx.y, t0 = blockIdx.x * 16;
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, g = lane / 4, tq = lane % 4;
    int ra = t0 + g, rb = t0 + g + 8;
    bool oka = ra < T, okb = rb < T;
    const float* za = G.z + ((long)gi * T + ra) * 64;
    const float* zb = G.z + ((long)gi * T + rb) * 64;
    unsigned A[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
        int k = ks * 16 + 2 * tq;
        A[ks][0] = oka ? pack2h(za[k], za[k + 1]) : 0u;
        A[ks][1] = okb ? pack2h(zb[k], zb[k + 1]) : 0u;
        A[ks][2] = oka ? pack2h(za[k + 8], za[k + 9]) : 0u;
        A[ks][3] = okb ? pack2h(zb[k + 8], zb[k + 9]) : 0u;
    }
    const bf16* fw = G.fw[gi];
    const bf16* gw = G.gw[gi];
    const float* hp = G.h[gi];
    const float* mp = G.m[gi];
    float y[NT][4];
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        int n0 = (w * NT + j) * 8;
        float f[4] = {0.f, 0.f, 0.f, 0.f}, q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const bf16* fr = fw + (long)(n0 + g) * 64 + ks * 16 + 2 * tq;
            const bf16* gr = gw + (long)(n0 + g) * 64 + ks * 16 + 2 * tq;
            mma16816(f, A[ks][0], A[ks][1], A[ks][2], A[ks][3], *(const unsigned*)fr, *(const unsigned*)(fr + 8));
            mma16816(q, A[ks][0], A[ks][1], A[ks][2], A[ks][3], *(const unsigned*)gr, *(const unsigned*)(gr + 8));
        }
        int c = n0 + 2 * tq;
        float2 ha = make_float2(0.f, 0.f), ma = ha, hb = ha, mb = ha;
        if (oka) { ha = *(const float2*)(hp + (long)ra * H + c); ma = *(const float2*)(mp + (long)ra * H + c); }
        if (okb) { hb = *(const float2*)(hp + (long)rb * H + c); mb = *(const float2*)(mp + (long)rb * H + c); }
        y[j][0] = (1.f - tanhf(f[0])) * ha.x + tanhf(q[0]) * ma.x;
        y[j][1] = (1.f - tanhf(f[1])) * ha.y + tanhf(q[1]) * ma.y;
        y[j][2] = (1.f - tanhf(f[2])) * hb.x + tanhf(q[2]) * mb.x;
        y[j][3] = (1.f - tanhf(f[3])) * hb.y + tanhf(q[3]) * mb.y;
        sa += y[j][0] * y[j][0] + y[j][1] * y[j][1];
        sb += y[j][2] * y[j][2] + y[j][3] * y[j][3];
    }
    sa += __shfl_xor_sync(0xffffffffu, sa, 1); sa += __shfl_xor_sync(0xffffffffu, sa, 2);
    sb += __shfl_xor_sync(0xffffffffu, sb, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
    if (tq == 0) { part[w][g] = sa; part[w][g + 8] = sb; }
    __syncthreads();
    if (threadIdx.x < 16) {
        float x = 0.f;
        for (int i = 0; i < NW; i++) x += part[i][threadIdx.x];
        rr[threadIdx.x] = rsqrtf(x / H + EPS);
    }
    __syncthreads();
    float r0 = rr[g], r1 = rr[g + 8];
    const bf16* nw = N.w[gi];
    float* out = N.out[gi];
    bf16* oh = N.outh[gi];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        int c = (w * NT + j) * 8 + 2 * tq;
        float w0 = bf(nw[c]), w1 = bf(nw[c + 1]);
        if (oka) {
            float o0 = rbf(y[j][0] * r0 * w0), o1 = rbf(y[j][1] * r0 * w1);
            *(float2*)(out + (long)ra * H + c) = make_float2(o0, o1);
            if (oh) *(unsigned*)(oh + (long)ra * H + c) = pack2h(o0, o1);
        }
        if (okb) {
            float o0 = rbf(y[j][2] * r1 * w0), o1 = rbf(y[j][3] * r1 * w1);
            *(float2*)(out + (long)rb * H + c) = make_float2(o0, o1);
            if (oh) *(unsigned*)(oh + (long)rb * H + c) = pack2h(o0, o1);
        }
    }
}

// gate_z on tensor cores: 16 tokens of one controller per block; warp w takes a quarter of K (h or m, half of H)
// for all 64 outputs, the 4 partial sums are added in shared memory. A = [rms(h), rms(m)] rounded to bf16 (as
// gate_z), B = down (bf16 rows). grid (1, n gates, ceil(T / 16)), block 128.
template <int NWp>
__device__ __forceinline__ void gate_z_mma_body(Gates G, int T) {
    __shared__ float fr[16][2];
    __shared__ float red[NWp][16][65];
    int gi = blockIdx.y, t0 = blockIdx.z * 16, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    int g = lane / 4, tq = lane % 4;
    const float* hb = G.h[gi];
    const float* mb = G.m[gi];
    for (int i = w; i < 16; i += NWp) {
        float sh = 0.f, sm = 0.f;
        if (t0 + i < T)
            for (int k = lane * 4; k < H; k += WARP * 4) {
                float4 a = *(const float4*)(hb + (long)(t0 + i) * H + k), b = *(const float4*)(mb + (long)(t0 + i) * H + k);
                sh += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                sm += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
            }
        sh = warp_sum(sh);
        sm = warp_sum(sm);
        if (lane == 0) { fr[i][0] = rsqrtf(sh / H + EPS); fr[i][1] = rsqrtf(sm / H + EPS); }
    }
    __syncthreads();
    constexpr int HALF = NWp / 2, KW = H / HALF;
    const int part = w / HALF, kb = (w % HALF) * KW;
    const float* src = part ? mb : hb;
    bool oka = t0 + g < T, okb = t0 + g + 8 < T;
    float fa = fr[g][part], fb = fr[g + 8][part];
    const float* pa = src + (long)(t0 + g) * H;
    const float* pb = src + (long)(t0 + g + 8) * H;
    const bf16* d = G.down[gi] + part * H;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll 2
    for (int k0 = kb; k0 < kb + KW; k0 += 16) {
        int k = k0 + 2 * tq;
        float2 xa = oka ? *(const float2*)(pa + k) : make_float2(0.f, 0.f);
        float2 xb = okb ? *(const float2*)(pb + k) : make_float2(0.f, 0.f);
        float2 xc = oka ? *(const float2*)(pa + k + 8) : make_float2(0.f, 0.f);
        float2 xd = okb ? *(const float2*)(pb + k + 8) : make_float2(0.f, 0.f);
        unsigned a0 = pack2h(rbf(xa.x * fa), rbf(xa.y * fa));
        unsigned a1 = pack2h(rbf(xb.x * fb), rbf(xb.y * fb));
        unsigned a2 = pack2h(rbf(xc.x * fa), rbf(xc.y * fa));
        unsigned a3 = pack2h(rbf(xd.x * fb), rbf(xd.y * fb));
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const bf16* dr = d + (long)(nt * 8 + g) * 2 * H + k;
            mma16816(acc[nt], a0, a1, a2, a3, *(const unsigned*)dr, *(const unsigned*)(dr + 8));
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        int c = nt * 8 + 2 * tq;
        red[w][g][c] = acc[nt][0]; red[w][g][c + 1] = acc[nt][1];
        red[w][g + 8][c] = acc[nt][2]; red[w][g + 8][c + 1] = acc[nt][3];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * 64; e += blockDim.x) {
        int i = e / 64, c = e % 64;
        float x = 0.f;
#pragma unroll
        for (int q = 0; q < NWp; q++) x += red[q][i][c];
        if (t0 + i < T) G.z[((long)gi * T + t0 + i) * 64 + c] = rbf(x);
    }
}
extern "C" __global__ void __launch_bounds__(128) gate_z_mma(Gates G, int T) { pdl_start(); gate_z_mma_body<4>(G, T); }
// the same with 8 warps (each an eighth of K): twice the loads in flight per SM for prompts. grid as gate_z_mma, block 256.
extern "C" __global__ void __launch_bounds__(256) gate_z_mma8(Gates G, int T) { pdl_start(); gate_z_mma_body<8>(G, T); }

// Dense 4-bit matrices of a prompt with wide tiles (128 rows per block, 8 warps; as q4seg_mma / q4mm).
// q4seg_mma2: grid (sum over segments of ceil(n / 128), ceil(T / TM)), block 256 (Seg.blocks counts 128-row blocks).
extern "C" __global__ void __launch_bounds__(256, 2) q4seg_mma2(Segs S, int T) { pdl_start();
    __shared__ GemmSmem2 sm;
    float (*Cs)[TN2 + 4] = sm.Cs;
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN2, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm<4, 4, 32>(
        4, 32, H,
        [&](int r) -> const float* { return t0 + r < T ? g.x + (long)(t0 + r) * H : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < g.n ? g.codes + (long)(n0 + r) * (H / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return g.scale + (long)(n0 + r) * (H / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile<4, TN2 + 4>(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN2; e += blockDim.x) {
        int m = e / TN2, n = e % TN2;
        if (t0 + m < T && n0 + n < g.n) g.y[(long)(t0 + m) * g.n + n0 + n] = rbf(Cs[m][n]);
    }
}
// q4mm2: grid (ceil(N / 128), ceil(T / TM)), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q4mm2(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K,
                                                          float* y, int ldy, int T) { pdl_start();
    __shared__ GemmSmem2 sm;
    float (*Cs)[TN2 + 4] = sm.Cs;
    int n0 = blockIdx.x * TN2, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm<4, 4, 32>(
        4, 32, K,
        [&](int r) -> const float* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < N ? codes + (long)(n0 + r) * (K / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return scale + (long)(n0 + r) * (K / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile<4, TN2 + 4>(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN2; e += blockDim.x) {
        int m = e / TN2, n = e % TN2;
        if (t0 + m < T && n0 + n < N) y[(long)(t0 + m) * ldy + n0 + n] = rbf(Cs[m][n]);
    }
}

// ---------------------------------------------------------------------------
// Experts of a prompt, weights straight to registers (no shared memory for them): each lane loads the codes of its
// own B fragments (rows nt * 8 + g of the warp's 16 columns) from the file layout and decodes only the 4 of 16
// decode32 words it needs per 32 codes (words t, t + 4, t + 8, t + 12: the k order of the tiles is decode32's).
// Inputs as in tile_gemm (permuted per BITS, 64 x 64 bf16 tiles, double buffered), A fragments by ldmatrix.
// Block 256 = 8 warps x 16 columns; warp tile 64 tokens x 16 columns; one group of 64 per k step.
__device__ __forceinline__ void ldm_x4(const bf16* p, unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(s));
}
template <int BITS>
__device__ __forceinline__ void bq_load(const u8* row, int kofs, unsigned raw[4]) {
    if (BITS == 4) {
        uint4 w = *(const uint4*)(row + kofs / 2);
        raw[0] = w.x; raw[1] = w.y; raw[2] = w.z; raw[3] = w.w;
    } else if (BITS == 3) {
        const unsigned* p = (const unsigned*)(row + kofs * 3 / 8);
        raw[0] = p[0]; raw[1] = p[1]; raw[2] = p[2];
    } else if (BITS == 1) {
        raw[0] = *(const unsigned*)(row + kofs / 8);
        raw[1] = raw[2] = 0u;
    } else {
        uint2 w = *(const uint2*)(row + kofs / 4);
        raw[0] = w.x; raw[1] = w.y; raw[2] = 0u;
    }
}
// decode32 words t, t + 4, t + 8, t + 12 of 32 codes.
template <int BITS>
__device__ __forceinline__ void bq_words(const unsigned raw[4], int t, unsigned w[4]) {
    if (BITS == 4) {
#pragma unroll
        for (int k = 0; k < 4; k++) w[k] = bf2_sub(((raw[k] >> (4 * t)) & 0x000F000Fu) | 0x43004300u, 0xC308C308u);
    } else if (BITS == 3) {
        unsigned u[4] = {raw[0] & 0xffffffu, (raw[0] >> 24) | ((raw[1] & 0xffffu) << 8), (raw[1] >> 16) | ((raw[2] & 0xffu) << 16), raw[2] >> 8};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned v = u[k] >> (3 * t);
            w[k] = bf2_sub((v & 7u) | ((v << 4) & 0x70000u) | 0x43004300u, 0xC304C304u);
        }
    } else if (BITS == 1) {
        // signs (bit 1 = +1) in the P32 order: word k pairs codes 4 k + t and 4 k + t + 16, whose bits one left shift
        // puts at 15 and 31 (a shift and one lop3 per word; MX1_OLD: shift, and, shift, xor)
#ifdef MX1_OLD
#pragma unroll
        for (int k = 0; k < 4; k++) w[k] = 0xBF80BF80u ^ (((raw[0] >> (4 * k + t)) & 0x00010001u) << 15);
#else
#pragma unroll
        for (int k = 0; k < 4; k++) w[k] = ((raw[0] << (15 - t - 4 * k)) & 0x80008000u) ^ 0xBF80BF80u;
#endif
    } else {
        // P8 order (pairs (8 j + p, 8 j + p + 4)) from the file's 2-bit words, where code 16 j + r sits at bit 2 r
        // (r < 8) or 16 + 2 (r - 8) of word j
#pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned v = raw[k >> 1] >> (2 * t + 16 * (k & 1));
            w[k] = bf2_sub((v & 3u) | ((v << 8) & 0x30000u) | 0x43004300u, 0xC302C302u);
        }
    }
}
// bq_words<1> with an input scale folded in: +-g instead of +-1 (exact in bf16), gw: the words' g pairs negated.
__device__ __forceinline__ void bq_words1g(const unsigned raw[4], int t, const unsigned gw[4], unsigned w[4]) {
#pragma unroll
    for (int k = 0; k < 4; k++) w[k] = ((raw[0] << (15 - t - 4 * k)) & 0x80008000u) ^ gw[k];
}
// 16 inputs (from k = 16 q of a 64 step, q = 0..3) in the permuted order of pack_x32: words 8 q .. 8 q + 7 of the row.
template <int BITS>
__device__ __forceinline__ void pack_x16(const float* x, int q, unsigned* d) {
    if (BITS == 2) {  // pairs (16 j + p, 16 j + p + 8): one group of 16
#pragma unroll
        for (int p = 0; p < 8; p++) d[p] = pack2h(x[p], x[p + 8]);
    } else {          // pairs (8 j + p, 8 j + p + 4): two groups of 8
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p = 0; p < 4; p++) d[j * 4 + p] = pack2h(x[8 * j + p], x[8 * j + p + 4]);
    }
}


// acc[mt][nt][4] (16 MT tokens x the warp's 16 columns) += X . W^T over K. xrow(i): f32 row of token i (0 = none);
// wrow(j): code row of the warp's column j (0..15); srow(j): its scale row (bf16, one per GROUP). The 16 B words of a
// k step are decoded first; then two m tiles at a time run their 4 k steps (4 independent mma chains) and are scaled.
template <int MT>
struct __align__(16) MxSmemT {
    union {
        bf16 Xs[3][16 * MT][LDS];           // three stages of 64-wide input tiles
        float Cs[64][TN2 + 4];              // 64 rows: larger tiles leave theirs in parts
    };
};
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

// acc[mt][nt][4] (16 MT tokens x the warp's 16 columns) += X . W^T over K. xrow(i): bf16 row of token i in the P8
// order (to_p8; 0 = none); wrow(j): code row of the warp's column j (0..15); srow(j): its scale row (bf16, one per
// GROUP). Inputs arrive by cp.async, three stages; the 16 B words of a k step are decoded first, then two m tiles at a
// time run their 4 k steps (4 independent mma chains) and are scaled.
template <int BITS, int GROUP, int MT, typename XR, typename WR, typename SR, typename SMT>
__device__ __forceinline__ void mx_gemm(int K, XR xrow, WR wrow, SR srow, SMT& sm, float acc[MT][2][4],
                                        int mlim = MT, const unsigned* gq = nullptr) {
    constexpr int NG = 64 / GROUP;          // scale groups per k step (1 or 2)
    constexpr int NX = 16 * MT * 8;         // 16-byte input chunks per k step (16 MT rows x 8)
    constexpr int CPT = (NX + 255) / 256;   // per thread
    const int tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u8* wr0 = wrow(g);
    const u8* wr1 = wrow(8 + g);
    const auto sr0 = srow(2 * t);
    const auto sr1 = srow(2 * t + 1);
    const auto sr2 = srow(8 + 2 * t);
    const auto sr3 = srow(8 + 2 * t + 1);
    const bf16* xs[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) xs[c] = tid + 256 * c < NX ? xrow((tid + 256 * c) / 8) : (const bf16*)0;
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            if (e < NX) cp16(&sm.Xs[buf][row][c8 * 8], xs[c] ? (const void*)(xs[c] + k0 + c8 * 8) : (const void*)wr0, xs[c] != 0);
        }
    };
    unsigned rn[2][2][4];
    float sn[NG][4];
    unsigned gn[2][4];  // 1-bit rows with a folded input scale (gq): its words of this k step
    auto fetch = [&](int k0) {
#pragma unroll
        for (int h = 0; h < 2; h++) { bq_load<BITS>(wr0, k0 + 32 * h, rn[0][h]); bq_load<BITS>(wr1, k0 + 32 * h, rn[1][h]); }
        if (BITS == 1 && gq) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint4 v = *(const uint4*)(gq + (k0 + 32 * h) / 32 * 16 + t * 4);
                gn[h][0] = v.x; gn[h][1] = v.y; gn[h][2] = v.z; gn[h][3] = v.w;
            }
        }
#pragma unroll
        for (int q = 0; q < NG; q++) {
            int gi = k0 / GROUP + q;
            sn[q][0] = sval(sr0[gi]); sn[q][1] = sval(sr1[gi]); sn[q][2] = sval(sr2[gi]); sn[q][3] = sval(sr3[gi]);
        }
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    fetch(0);
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8;
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += TK, it++) {
        cp_wait1();
        __syncthreads();
        if (k0 + 2 * TK < K) issue(k0 + 2 * TK, (it + 2) % 3);
        cp_commit();
        const int buf = it % 3;
        unsigned wd[2][2][4];               // [n tile][half][word]
        float sc[NG][4];
        if (BITS == 1 && gq) {
#pragma unroll
            for (int h = 0; h < 2; h++) { bq_words1g(rn[0][h], t, gn[h], wd[0][h]); bq_words1g(rn[1][h], t, gn[h], wd[1][h]); }
        } else {
#pragma unroll
            for (int h = 0; h < 2; h++) { bq_words<BITS>(rn[0][h], t, wd[0][h]); bq_words<BITS>(rn[1][h], t, wd[1][h]); }
        }
#pragma unroll
        for (int q = 0; q < NG; q++)
#pragma unroll
            for (int i = 0; i < 4; i++) sc[q][i] = sn[q][i];
        if (k0 + TK < K) fetch(k0 + TK);
#pragma unroll
        for (int m2 = 0; m2 < MT; m2 += 2) {
            if (m2 >= mlim) break;      // m tiles without tokens
            constexpr int MI = MT < 2 ? 1 : 2;
#pragma unroll
            for (int q = 0; q < NG; q++) {
                float part[2][2][4];
#pragma unroll
                for (int a = 0; a < 2; a++)
#pragma unroll
                    for (int b = 0; b < 2; b++) part[a][b][0] = part[a][b][1] = part[a][b][2] = part[a][b][3] = 0.f;
#pragma unroll
                for (int ks = 0; ks < 4 / NG; ks++) {
                    int kk = q * (4 / NG) + ks, h = kk / 2, k2 = kk % 2;
#pragma unroll
                    for (int mi = 0; mi < MI; mi++) {
                        unsigned a0, a1, a2, a3;
                        ldm_x4(&sm.Xs[buf][(m2 + mi) * 16 + lr][kk * 16 + lc], a0, a1, a2, a3);
                        mma16816(part[mi][0], a0, a1, a2, a3, wd[0][h][2 * k2], wd[0][h][2 * k2 + 1]);
                        mma16816(part[mi][1], a0, a1, a2, a3, wd[1][h][2 * k2], wd[1][h][2 * k2 + 1]);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < MI; mi++) {
                    float (*A)[4] = acc[m2 + mi];
                    A[0][0] += part[mi][0][0] * sc[q][0]; A[0][1] += part[mi][0][1] * sc[q][1];
                    A[0][2] += part[mi][0][2] * sc[q][0]; A[0][3] += part[mi][0][3] * sc[q][1];
                    A[1][0] += part[mi][1][0] * sc[q][2]; A[1][1] += part[mi][1][1] * sc[q][3];
                    A[1][2] += part[mi][1][2] * sc[q][2]; A[1][3] += part[mi][1][3] * sc[q][3];
                }
            }
        }
    }
    __syncthreads();
}
// Position of value j of a row in the P8 order (within each group of 8: (0, 4), (1, 5), (2, 6), (3, 7) side by side).
__device__ __forceinline__ int p8(int j) { return (j & ~7) + 2 * (j & 3) + ((j >> 2) & 1); }
// f32 rows -> bf16 rows in the P8 order. grid (ceil(K / 2048), T), block 256 (8 values per thread).
extern "C" __global__ void to_p8(const float* x, int ldx, bf16* y, int K) { pdl_start();
    int t = blockIdx.y, k8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (k8 >= K) return;
    const float4* s = (const float4*)(x + (long)t * ldx + k8);
    float4 a = s[0], b = s[1];
    *(uint4*)(y + (long)t * K + k8) = make_uint4(pack2h(a.x, b.x), pack2h(a.y, b.y), pack2h(a.z, b.z), pack2h(a.w, b.w));
}
using MxSmem = MxSmemT<4>;
// mx_gemm's shared memory for a 16 MT-row tile and its sums (MT 1: few tokens per expert).
template <int MT>
struct __align__(16) MxSmemS {
    union {
        bf16 Xs[3][16 * MT][LDS];
        float Cs[16 * MT][TN2 + 4];
    };
};

// ---------------------------------------------------------------------------
// LB experts of a prompt on mx_gemm (1-bit rows, weights straight to registers). Inputs: bf16 rows in the P32 order.
// Position of value j of a row in the P32 order (within each 32: (0, 16), (1, 17), ... side by side).
__device__ __forceinline__ int p32(int j) { return (j & ~31) + 2 * (j & 15) + ((j >> 4) & 1); }
// lb_scale's xg as bf16 in the P32 order, both paths: a thread makes word j of a 32 (values j, j + 16).
// grid (K / 512, 8T), block 256.
extern "C" __global__ void lb_scale_h(const float* in, const int* idx, int np, Lb B, int which, int I, bf16* xg) { pdl_start();
    int q = blockIdx.y, e = idx[q], K = which ? I : H;
    int k32 = (blockIdx.x * blockDim.x + threadIdx.x) / 16 * 32, j = threadIdx.x % 16;
    if (e < np || k32 >= K) return;
    const float* x = in + (long)(which ? q : q / 8) * K + k32;
    float x0 = x[j], x1 = x[j + 16];
#pragma unroll
    for (int p = 0; p < 2; p++) {
        const bf16* g = (which ? B.g2 : B.g13) + ((long)(e - np) * 2 + p) * K + k32;
        *(unsigned*)(xg + ((long)q * 2 + p) * K + k32 + 2 * j) = pack2h(x0 * bf(g[j]), x1 * bf(g[j + 16]));
    }
}
// f32 rows as bf16 rows in the P32 order (lb_scale_h without the scale, for the folded first products).
// grid (K / 512, rows), block 256.
extern "C" __global__ void to_p32(const float* in, int K, bf16* out) { pdl_start();
    int q = blockIdx.y, k32 = (blockIdx.x * blockDim.x + threadIdx.x) / 16 * 32, j = threadIdx.x % 16;
    if (k32 >= K) return;
    const float* x = in + (long)q * K + k32;
    *(unsigned*)(out + (long)q * K + k32 + 2 * j) = pack2h(x[j], x[j + 16]);
}
// First product: th[pair, p32(j)] = bf16(l_p * (V[j] . xg[pair, p])), 128 rank rows of one path a block (warp w: 16).
// grid (2 ceil(rmax / 128), n), block 256.
template <int MT, typename SMT>
__device__ __forceinline__ void lb_v_mx_body(const bf16* xg, const int* offs, const int* pairs, int np, const Lb& B, int which,
                                             int I, bf16* th, int ldt, SMT& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    // which & 2: g folded into the weights (B.g13p / g2p), xg one bf16 P32 row per token (first) or pair (second)
    const bool fold = which & 2;
    which &= 1;
    int b = offs[e], cnt = offs[e + 1] - b;
    int r = (int)(which ? B.r2 : B.r13), bpp = (r + TN2 - 1) / TN2, p = blockIdx.x / bpp;
    if (cnt == 0 || p > 1) return;
    int j0 = (blockIdx.x % bpp) * TN2, w = threadIdx.x / 32, K = which ? I : H, le = e - np;
    const unsigned* gq = fold ? (which ? B.g2p : B.g13p) + ((long)le * 2 + p) * (K / 2) : (const unsigned*)0;
    const u8* V = (which ? B.v2 : B.v13) + ((long)le * 2 * r + p * r) * (K / 8);
    const bf16* L = (which ? B.l2 : B.l13) + ((long)le * 2 + p) * r;
    for (int c0 = 16 * MT * blockIdx.z; c0 < cnt; c0 += 16 * MT * gridDim.z) {  // grid z: an expert's tiles over z blocks
        float acc[MT][2][4] = {};
        mx_gemm<1, 64, MT>(
            K,
            [&](int i) -> const bf16* {
                if (c0 + i >= cnt) return (const bf16*)0;
                int pr = pairs[b + c0 + i];
                return xg + (fold ? (long)(which ? pr : pr / 8) : (long)pr * 2 + p) * K;
            },
            [&](int j) -> const u8* { return V + (long)min(j0 + 16 * w + j, r - 1) * (K / 8); },
            [&](int) -> OneScale { return OneScale{}; }, sm, acc, min(MT, (cnt - c0 + 15) / 16), gq);
        store_tile<MT, TN2 + 4>(acc, sm.Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < 16 * MT * TN2; q += blockDim.x) {
            int m = q / TN2, j = q % TN2;
            if (c0 + m < cnt && j0 + j < r)
                th[(long)pairs[b + c0 + m] * ldt + p32(p * r + j0 + j)] = tobf(sm.Cs[m][j] * bf(L[j0 + j]));
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_v_mx(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                            int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmem sm;
    lb_v_mx_body<4>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
// The same for w2's first product (its own name in profiles).
extern "C" __global__ void __launch_bounds__(256, 2) lb_v2_mx(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                             int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmem sm;
    lb_v_mx_body<4>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
// At most 16 tokens per expert (16 or fewer in the step): one 16-row tile, so fewer registers and less shared
// memory, more blocks per SM.
extern "C" __global__ void __launch_bounds__(256, 3) lb_v_mx_s(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                              int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmemS<1> sm;
    lb_v_mx_body<1>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
extern "C" __global__ void __launch_bounds__(256, 3) lb_v2_mx_s(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                               int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmemS<1> sm;
    lb_v_mx_body<1>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
// At most 32 tokens per expert: two 16-row tiles.
extern "C" __global__ void __launch_bounds__(256, 2) lb_v_mx_m(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                              int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmemS<2> sm;
    lb_v_mx_body<2>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_v2_mx_m(const bf16* xg, const int* offs, const int* pairs, int np, Lb B,
                                                               int which, int I, bf16* th, int ldt) { pdl_start();
    __shared__ MxSmemS<2> sm;
    lb_v_mx_body<2>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}

// Up: 64 gate rows (warps 0-3) and the matching 64 up rows (warps 4-7), 16 MT tokens per tile.
// moe_up_mx (MT 4): grid (I / 64, n experts), block 256.
template <int BITS, int MT>
__device__ __forceinline__ void moe_up_mx_body(const bf16* x, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                               long sb, int I, int r0, float gcap, float ucap, bf16* a, const int* pairs,
                                               MxSmemT<MT>& sm) {
    int w = threadIdx.x / 32;
    int col0 = w < 4 ? r0 + 16 * w : I + r0 + 16 * (w - 4);
    for (int c0 = 0; c0 < cnt; c0 += 16 * MT) {
        float acc[MT][2][4] = {};
        mx_gemm<BITS, 64, MT>(
            H,
            [&](int i) -> const bf16* { return c0 + i < cnt ? x + (long)(pairs[b + c0 + i] / 8) * H : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, sm, acc);
#pragma unroll
        for (int hb = 0; hb < MT / 4; hb++) {
            store_tile<4, TN2 + 4>(acc + 4 * hb, sm.Cs);
            __syncthreads();
            for (int q = threadIdx.x; q < 64 * 64; q += blockDim.x) {
                int m = q / 64, j = q % 64, row = c0 + 64 * hb + m;
                if (row < cnt) {
                    float gg = rbf(sm.Cs[m][j]), u = rbf(sm.Cs[m][64 + j]);
                    a[(long)pairs[b + row] * I + p8(r0 + j)] = tobf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
                }
            }
            __syncthreads();
        }
    }
}
#define MOE_UP_MX(NAME, MT)                                                                                              \
extern "C" __global__ void __launch_bounds__(256, 2) NAME(const bf16* x, const int* offs, const int* pairs, int np, Part P,   \
                                                         Part E, int I, float gcap, float ucap, bf16* a) { pdl_start();   \
    __shared__ MxSmemT<MT> sm;                                                                                         \
    int e = blockIdx.y;                                                                                                \
    int b = offs[e], cnt = offs[e + 1] - b;                                                                            \
    if (cnt == 0) return;                                                                                              \
    bool p = e < np;                                                                                                   \
    int le = p ? e : e - np, bits = p ? 3 : 2;                                                                         \
    const Part& Q = p ? P : E;                                                                                         \
    long rb = (long)H / 8 * bits, sb = H / 64;                                                                         \
    const u8* base = Q.w13 + (long)le * 2 * I * rb;                                                                    \
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;                                                                 \
    int r0 = blockIdx.x * 64;                                                                                          \
    if (p) moe_up_mx_body<3, MT>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, sm);                     \
    else moe_up_mx_body<2, MT>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, sm);                       \
}
MOE_UP_MX(moe_up_mx, 4)

// Down: 128 output rows per block. moe_down_mx: grid (H / 128, n experts), block 256.
template <int BITS, int MT>
__device__ __forceinline__ void moe_down_mx_body(const bf16* a, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                                 long sb, int I, int r0, float* ypair, const int* pairs, MxSmemT<MT>& sm) {
    int w = threadIdx.x / 32;
    int col0 = r0 + 16 * w;
    for (int c0 = 0; c0 < cnt; c0 += 16 * MT) {
        float acc[MT][2][4] = {};
        mx_gemm<BITS, 64, MT>(
            I,
            [&](int i) -> const bf16* { return c0 + i < cnt ? a + (long)pairs[b + c0 + i] * I : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, sm, acc);
#pragma unroll
        for (int hb = 0; hb < MT / 4; hb++) {
            store_tile<4, TN2 + 4>(acc + 4 * hb, sm.Cs);
            __syncthreads();
            for (int q = threadIdx.x; q < 64 * TN2; q += blockDim.x) {
                int m = q / TN2, n = q % TN2, row = c0 + 64 * hb + m;
                if (row < cnt) ypair[(long)pairs[b + row] * H + r0 + n] = rbf(sm.Cs[m][n]);
            }
            __syncthreads();
        }
    }
}
#define MOE_DOWN_MX(NAME, MT)                                                                                            \
extern "C" __global__ void __launch_bounds__(256, 2) NAME(const bf16* a, const int* offs, const int* pairs, int np, Part P,   \
                                                         Part E, int I, float* ypair) { pdl_start();                       \
    __shared__ MxSmemT<MT> sm;                                                                                         \
    int e = blockIdx.y;                                                                                                \
    int b = offs[e], cnt = offs[e + 1] - b;                                                                            \
    if (cnt == 0) return;                                                                                              \
    bool p = e < np;                                                                                                   \
    int le = p ? e : e - np, bits = p ? 3 : 2;                                                                         \
    const Part& Q = p ? P : E;                                                                                         \
    long rb = (long)I / 8 * bits, sb = I / 64;                                                                         \
    int r0 = blockIdx.x * TN2;                                                                                         \
    const u8* base = Q.w2 + (long)le * H * rb;                                                                         \
    const bf16* sbase = Q.s2 + (long)le * H * sb;                                                                      \
    if (p) moe_down_mx_body<3, MT>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);                           \
    else moe_down_mx_body<2, MT>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);                             \
}
MOE_DOWN_MX(moe_down_mx, 4)

// Dense 4-bit matrices of a prompt, weights straight to registers (as q4seg_mma2 / q4mm2; group 32). Rows past n
// read row n - 1 (results dropped). q4seg_mx: grid (sum over segments of ceil(n / 128), ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q4seg_mx(Segs S, int T) { pdl_start();
    __shared__ MxSmem sm;
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN2, t0 = blockIdx.y * TM, col0 = n0 + 16 * (threadIdx.x / 32);
    float acc[4][2][4] = {};
    mx_gemm<4, 32, 4>(
        H,
        [&](int r) -> const bf16* { return t0 + r < T ? (const bf16*)g.x + (long)(t0 + r) * H : (const bf16*)0; },
        [&](int j) -> const u8* { return g.codes + (long)min(col0 + j, g.n - 1) * (H / 2); },
        [&](int j) -> const bf16* { return g.scale + (long)min(col0 + j, g.n - 1) * (H / 32); }, sm, acc);
    store_tile<4, TN2 + 4>(acc, sm.Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN2; e += blockDim.x) {
        int m = e / TN2, n = e % TN2;
        if (t0 + m < T && n0 + n < g.n) g.y[(long)(t0 + m) * g.n + n0 + n] = rbf(sm.Cs[m][n]);
    }
}
// q4mm_mx: grid (ceil(N / 128), ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q4mm_mx(const bf16* x, int ldx, const u8* codes, const bf16* scale, int N, int K,
                                                            float* y, int ldy, int T) { pdl_start();
    __shared__ MxSmem sm;
    int n0 = blockIdx.x * TN2, t0 = blockIdx.y * TM, col0 = n0 + 16 * (threadIdx.x / 32);
    float acc[4][2][4] = {};
    mx_gemm<4, 32, 4>(
        K,
        [&](int r) -> const bf16* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const bf16*)0; },
        [&](int j) -> const u8* { return codes + (long)min(col0 + j, N - 1) * (K / 2); },
        [&](int j) -> const bf16* { return scale + (long)min(col0 + j, N - 1) * (K / 32); }, sm, acc);
    store_tile<4, TN2 + 4>(acc, sm.Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN2; e += blockDim.x) {
        int m = e / TN2, n = e % TN2;
        if (t0 + m < T && n0 + n < N) y[(long)(t0 + m) * ldy + n0 + n] = rbf(sm.Cs[m][n]);
    }
}

// The splits of attend_fa combined, with the sink and (16-bit caches) the output gate. grid (NH, T), block HD.
extern "C" __global__ void attend_merge(const float* po, const float* pml, const float* psk, const float* gatev, float* out,
                                        int T, int nsplit, int kvb, const bf16* gh, int gld) { pdl_start();
    int qh = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    float sk = psk[(long)tk * NH + qh];
    float M = sk;
    for (int z = 0; z < nsplit; z++) M = fmaxf(M, pml[(((long)z * T + tk) * NH + qh) * 2]);
    float den = __expf(sk - M), num = 0.f;
    for (int z = 0; z < nsplit; z++) {
        long row = ((long)z * T + tk) * NH + qh;
        float f = __expf(pml[row * 2] - M);
        den += pml[row * 2 + 1] * f;
        num += po[row * HD + d] * f;
    }
    long oi = (long)tk * NH * HD + qh * HD + d;
    float v = num / den;
    out[oi] = kvb < 16 ? v : rbf(rbf(v) * sigm(gate_at(gatev, gh, gld, tk, oi)));
}

// attend_fa with K and V row-major in shared memory read by ldmatrix (V by ldmatrix.trans), two buffers, the next
// tile of a 16-bit cache loading (cp.async) while this one is used. Same arguments and results.
// dynamic shared memory: (4 * FK * KLD + FW * 16 * BLD) * 2 + FW * 16 * 4 bytes = 101120 (nvidia/mod.rs FA2_SMEM)
__device__ __forceinline__ void ldm_x4t(const void* p, unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(s));
}
// Sink logits of a prompt for attend_fa2: sink[t][h] = bf16(hq[t] . sink_w[h]), the same sums in the same order as
// attend_fa2 made them itself (lane k, k + 32, ..., then warp_sum). 8 tokens per block, warp h = head h; the tokens'
// rows go through shared memory 256 columns at a time, read once for all 24 heads. grid ceil(T / 8), block NH * 32.
extern "C" __global__ void __launch_bounds__(NH * 32) sink_lg(const float* hq, const bf16* sink_w, float* sink, int T) { pdl_start();
    __shared__ float xs[8][256];
    const int lane = threadIdx.x % WARP, h = threadIdx.x / WARP, t0 = blockIdx.x * 8;
    float sd[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const bf16* sw = sink_w + (long)h * H;
    for (int k0 = 0; k0 < H; k0 += 256) {
        __syncthreads();
        for (int i = threadIdx.x; i < 8 * 64; i += blockDim.x) {
            int tt = i / 64, c4 = i % 64;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + tt < T) v = *(const float4*)(hq + (long)(t0 + tt) * H + k0 + c4 * 4);
            *(float4*)&xs[tt][c4 * 4] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 256; kk += WARP) {
            float wv = bf(sw[k0 + kk + lane]);
#pragma unroll
            for (int i = 0; i < 8; i++) sd[i] += xs[i][kk + lane] * wv;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float v = warp_sum(sd[i]);
        if (lane == 0 && t0 + i < T) sink[(long)(t0 + i) * NH + h] = rbf(v);
    }
}

// slots != null (speculative verify): blockIdx.y is a conversation of T (<= FQ) rows at consecutive positions, rows
// [y T, y T + T) of every row-indexed input and output; its caches at kc / vc + slots[y T] * kvs, its first position
// posp[y T]. The splits' po / pml / psk rows are then indexed over all gridDim.y * T rows.
extern "C" __global__ void __launch_bounds__(FW * 32) attend_fa2(const float* q, const float* r, const bf16* proj,
        const float* hq, const bf16* sink_w, const float* gatev, const u8* kc, const u8* vc, const int* posp, int ring,
        int sliding, float* out, int T, int kvb, int nsplit, float* po, float* pml, float* psk, const bf16* gh, int gld,
        const float* sink, const int* slots, long kvs) { pdl_start();
    extern __shared__ unsigned char smraw[];
    bf16* KV = (bf16*)smraw;                     // [2 buffers][K, V][FK][KLD], both row-major by key
    bf16* bt = KV + 4 * FK * KLD;                // [FW][16][BLD]: bias by (row, distance - dbase)
    float* sks = (float*)(bt + FW * 16 * BLD);   // [FW][16]: sink logits
    const int gb = slots ? blockIdx.y * T : 0, TT = slots ? gridDim.y * T : T, ny = slots ? 1 : gridDim.y;
    const int yb = slots ? 0 : blockIdx.y;
    if (slots) {
        q += (long)gb * NH * HD; r += (long)gb * NH * DREL; hq += (long)gb * H; gatev += (long)gb * NH * HD;
        out += (long)gb * NH * HD; posp += gb;
        if (sink) sink += (long)gb * NH;
        kc += slots[gb] * kvs; vc += slots[gb] * kvs;
    }
    // the last tokens first: under the causal mask their blocks have the most keys, so the long blocks start in the
    // first wave and the short ones fill the gaps (FA2_FWD=1: in order)
#ifdef FA2_FWD
    const int kvh = blockIdx.x, t0 = yb * FQ, sp = blockIdx.z;
#else
    const int kvh = blockIdx.x, t0 = (ny - 1 - yb) * FQ, sp = blockIdx.z;
#endif
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, g = lane / 4, tq = lane % 4;
    const int qh = kvh * (NH / NKV) + w / (FQ / 16);
    const int tw = t0 + (w % (FQ / 16)) * 16;    // the warp's first token
    const int pos0 = *posp, P0 = pos0 + tw;
    const int last = min(T, t0 + FQ) - 1;
    const int rb = kv_rb(kvb);
    bf16* mybt = bt + w * 16 * BLD;
    if (sink) {
        // the sink logits made beforehand (sink_lg)
        if (lane < 16 && (nsplit == 1 || sp == 0)) sks[w * 16 + lane] = tw + lane <= last ? sink[(long)(tw + lane) * NH + qh] : 0.f;
    } else {
        for (int i = 0; i < 16 && (nsplit == 1 || sp == 0); i++) {
            int tk = tw + i;
            float sd = 0.f;
            if (tk <= last)
                for (int k = lane; k < H; k += WARP) sd += hq[(long)tk * H + k] * bf(sink_w[(long)qh * H + k]);
            sd = warp_sum(sd);
            if (lane == 0) sks[w * 16 + i] = rbf(sd);
        }
    }
    // A fragments: q of rows g and g + 8 (8 steps of 16 dims), r (one step of 16)
    const int ta = tw + g, tb = tw + g + 8;
    auto pk = [&](const float* base, int tk, int stride, int d) -> unsigned {
        if (tk > last) return 0u;
        const float* p = base + (long)tk * NH * stride + qh * stride + d;
        return pack2h(p[0], p[1]);
    };
    unsigned qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int d = ks * 16 + 2 * tq;
        qa[ks][0] = pk(q, ta, HD, d); qa[ks][1] = pk(q, tb, HD, d); qa[ks][2] = pk(q, ta, HD, d + 8); qa[ks][3] = pk(q, tb, HD, d + 8);
    }
    const unsigned ra[4] = {pk(r, ta, DREL, 2 * tq), pk(r, tb, DREL, 2 * tq), pk(r, ta, DREL, 2 * tq + 8), pk(r, tb, DREL, 2 * tq + 8)};
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    const int klo = sliding ? max(0, pos0 + t0 - (WIN - 1)) : 0;
    const int khi = pos0 + last;
    const float scale = rsqrtf((float)HD);
    const int kstep = nsplit * FK;
    // tile k0 into buffer b: 16-bit caches by cp.async (zero rows past khi), others decoded here
    auto load = [&](int k0, int b) {
        bf16* Kd = KV + b * 2 * FK * KLD;
        bf16* Vd = Kd + FK * KLD;
        for (int i = threadIdx.x; i < FK * HD / 8; i += blockDim.x) {
            int kk = i / (HD / 8), d8 = i % (HD / 8);
            int p = k0 + kk;
            long row = ((long)(min(p, khi) % ring) * NKV + kvh) * rb;
            if (kvb == 16) {
                cp16(Kd + kk * KLD + d8 * 8, kc + row + d8 * 16, p <= khi);
                cp16(Vd + kk * KLD + d8 * 8, vc + row + d8 * 16, p <= khi);
            } else {
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
                if (p <= khi) { kv = kv_get8(kc + row, d8, kvb); vv = kv_get8(vc + row, d8, kvb); }
                *(uint4*)(Kd + kk * KLD + d8 * 8) = kv;
                *(uint4*)(Vd + kk * KLD + d8 * 8) = vv;
            }
        }
    };
    const int kfirst = klo + sp * FK;
    if (kfirst <= khi) load(kfirst, 0);
    cp_commit();
    const int lmi = lane / 8, lr8 = lane % 8;
    int buf = 0;
    for (int k0 = kfirst; k0 <= khi; k0 += kstep, buf ^= 1) {
        if (k0 + kstep <= khi) {
            load(k0 + kstep, buf ^ 1);
            cp_commit();
            cp_wait1();
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const bf16* Ks = KV + buf * 2 * FK * KLD;
        const bf16* Vs = Ks + FK * KLD;
        // nothing visible to this warp's rows in this tile
        if (!(tw > last || k0 > P0 + 15 || (sliding && k0 + FK - 1 < P0 - (WIN - 1)))) {
        const int dbase = P0 - (k0 + FK - 1);    // distance of bias column 0 (row 0, last key)
        if (dbase < REL) {
#pragma unroll
            for (int nt = 0; nt < BLD / 8; nt++) {
                int dc = min(max(dbase + nt * 8 + g, 0), REL - 1);
                unsigned b0 = (unsigned)proj[(2 * tq) * REL + dc] | ((unsigned)proj[(2 * tq + 1) * REL + dc] << 16);
                unsigned b1 = (unsigned)proj[(2 * tq + 8) * REL + dc] | ((unsigned)proj[(2 * tq + 9) * REL + dc] << 16);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                mma16816(c, ra[0], ra[1], ra[2], ra[3], b0, b1);
                int col = nt * 8 + 2 * tq;
                mybt[g * BLD + col] = tobf(c[0]); mybt[g * BLD + col + 1] = tobf(c[1]);
                mybt[(g + 8) * BLD + col] = tobf(c[2]); mybt[(g + 8) * BLD + col + 1] = tobf(c[3]);
            }
            __syncwarp();
        }
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                unsigned b0, b1, b2, b3;
                ldm_x4(Ks + (nt * 8 + lr8) * KLD + (ks + lmi / 2) * 16 + (lmi % 2) * 8, b0, b1, b2, b3);
                mma16816(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma16816(s[nt], qa[ks + 1][0], qa[ks + 1][1], qa[ks + 1][2], qa[ks + 1][3], b2, b3);
            }
        }
        float mx[2] = {-1e30f, -1e30f};
        // every key of the tile visible to all 16 rows (behind the first row, inside the window, rows all real):
        // no masks; and no bias when every distance is >= REL, or no distance test when all are < REL
        // (FA2_NOFAST: the general path for every tile)
#ifndef FA2_NOFAST
        const bool inside = k0 + FK - 1 <= P0 && tw + 15 <= last && (!sliding || P0 + 15 - k0 < WIN);
#else
        const bool inside = false;
#endif
        if (inside && dbase >= REL) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    float x = s[nt][e] * scale;
                    s[nt][e] = x;
                    mx[e >> 1] = fmaxf(mx[e >> 1], x);
                }
        } else if (inside && dbase + FK - 1 + 15 < REL) {
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int i = g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                    float x = s[nt][e] * scale + bf(mybt[i * BLD + i - j + FK - 1]);
                    s[nt][e] = x;
                    mx[e >> 1] = fmaxf(mx[e >> 1], x);
                }
        } else {
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                int p = k0 + j, dist = P0 + i - p;
                float x = -1e30f;
                if (p <= khi && dist >= 0 && (!sliding || dist < WIN) && tw + i <= last) {
                    x = s[nt][e] * scale;
                    if (dist < REL) x += bf(mybt[i * BLD + i - j + FK - 1]);
                }
                s[nt][e] = x;
                mx[e >> 1] = fmaxf(mx[e >> 1], x);
            }
        }
        float sum[2] = {0.f, 0.f}, corr[2];
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 1));
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 2));
            float nm = fmaxf(m[h2], mx[h2]);
            corr[h2] = __expf(m[h2] - nm);
            m[h2] = nm;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float x = s[nt][e];
                float pe = x > -1e29f ? __expf(x - m[e >> 1]) : 0.f;
                s[nt][e] = pe;
                sum[e >> 1] += pe;
            }
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            sum[h2] += SHFL_XOR(sum[h2], 1);
            sum[h2] += SHFL_XOR(sum[h2], 2);
            l[h2] = l[h2] * corr[h2] + sum[h2];
        }
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            o[nt][0] *= corr[0]; o[nt][1] *= corr[0]; o[nt][2] *= corr[1]; o[nt][3] *= corr[1];
        }
#pragma unroll
        for (int kk = 0; kk < FK / 16; kk++) {
            unsigned a0 = pack2h(s[2 * kk][0], s[2 * kk][1]), a1 = pack2h(s[2 * kk][2], s[2 * kk][3]);
            unsigned a2 = pack2h(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack2h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                unsigned b0, b1, b2, b3;
                ldm_x4t(Vs + (kk * 16 + (lmi % 2) * 8 + lr8) * KLD + (nt + lmi / 2) * 8, b0, b1, b2, b3);
                mma16816(o[nt], a0, a1, a2, a3, b0, b1);
                mma16816(o[nt + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        }
        __syncthreads();
    }
    __syncwarp();
    if (nsplit > 1) {
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            int i = g + h2 * 8, tk = tw + i;
            if (tk > last) continue;
            long row = ((long)sp * TT + gb + tk) * NH + qh;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
                *(float2*)(po + row * HD + nt * 8 + 2 * tq) = make_float2(o[nt][2 * h2], o[nt][2 * h2 + 1]);
            if (tq == 0) {
                pml[row * 2] = m[h2]; pml[row * 2 + 1] = l[h2];
                if (sp == 0) psk[(long)(gb + tk) * NH + qh] = sks[w * 16 + i];
            }
        }
        return;
    }
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) {
        int i = g + h2 * 8, tk = tw + i;
        if (tk > last) continue;
        float sk = sks[w * 16 + i];
        float M = fmaxf(sk, m[h2]);
        float f = __expf(m[h2] - M) / (__expf(sk - M) + l[h2] * __expf(m[h2] - M));
#pragma unroll
        for (int nt = 0; nt < 16; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                long oi = (long)tk * NH * HD + qh * HD + nt * 8 + 2 * tq + c;
                float v = o[nt][2 * h2 + c] * f;
                out[oi] = kvb < 16 ? v : rbf(rbf(v) * sigm(gate_at(gatev, gh, gld, tk, oi)));
            }
    }
}


// attend_fa2 for verify steps (slots != null, T <= 16 rows a conversation): 16 rows a block (one warp per query
// head) and tiles of 32 keys, so a block needs ~40 KB of shared memory and 3 fit an SM (attend_fa2's 101 KB: one,
// with 3 of its 12 warps holding rows). Same arguments and results.
// dynamic shared memory: (4 * VK * KLD + VW * 16 * VBLD) * 2 + VW * 16 * 4 bytes = 39616 (nvidia/mod.rs FV_SMEM)
#define VQ 16
#define VK 32
#define VW (3 * VQ / 16)
#define VBLD (VK + 16)
// slots != null (speculative verify): blockIdx.y is a conversation of T (<= VQ) rows at consecutive positions, rows
// [y T, y T + T) of every row-indexed input and output; its caches at kc / vc + slots[y T] * kvs, its first position
// posp[y T]. The splits' po / pml / psk rows are then indexed over all gridDim.y * T rows.
extern "C" __global__ void __launch_bounds__(VW * 32) attend_fv(const float* q, const float* r, const bf16* proj,
        const float* hq, const bf16* sink_w, const float* gatev, const u8* kc, const u8* vc, const int* posp, int ring,
        int sliding, float* out, int T, int kvb, int nsplit, float* po, float* pml, float* psk, const bf16* gh, int gld,
        const float* sink, const int* slots, long kvs) { pdl_start();
    extern __shared__ unsigned char smraw[];
    bf16* KV = (bf16*)smraw;                     // [2 buffers][K, V][VK][KLD], both row-major by key
    bf16* bt = KV + 4 * VK * KLD;                // [VW][16][VBLD]: bias by (row, distance - dbase)
    float* sks = (float*)(bt + VW * 16 * VBLD);   // [VW][16]: sink logits
    const int gb = slots ? blockIdx.y * T : 0, TT = slots ? gridDim.y * T : T, ny = slots ? 1 : gridDim.y;
    const int yb = slots ? 0 : blockIdx.y;
    if (slots) {
        q += (long)gb * NH * HD; r += (long)gb * NH * DREL; hq += (long)gb * H; gatev += (long)gb * NH * HD;
        out += (long)gb * NH * HD; posp += gb;
        if (sink) sink += (long)gb * NH;
        kc += slots[gb] * kvs; vc += slots[gb] * kvs;
    }
    // the last tokens first: under the causal mask their blocks have the most keys, so the long blocks start in the
    // first wave and the short ones fill the gaps (FA2_FWD=1: in order)
#ifdef FA2_FWD
    const int kvh = blockIdx.x, t0 = yb * VQ, sp = blockIdx.z;
#else
    const int kvh = blockIdx.x, t0 = (ny - 1 - yb) * VQ, sp = blockIdx.z;
#endif
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, g = lane / 4, tq = lane % 4;
    const int qh = kvh * (NH / NKV) + w / (VQ / 16);
    const int tw = t0 + (w % (VQ / 16)) * 16;    // the warp's first token
    const int pos0 = *posp, P0 = pos0 + tw;
    const int last = min(T, t0 + VQ) - 1;
    const int rb = kv_rb(kvb);
    bf16* mybt = bt + w * 16 * VBLD;
    if (sink) {
        // the sink logits made beforehand (sink_lg)
        if (lane < 16 && (nsplit == 1 || sp == 0)) sks[w * 16 + lane] = tw + lane <= last ? sink[(long)(tw + lane) * NH + qh] : 0.f;
    } else {
        for (int i = 0; i < 16 && (nsplit == 1 || sp == 0); i++) {
            int tk = tw + i;
            float sd = 0.f;
            if (tk <= last)
                for (int k = lane; k < H; k += WARP) sd += hq[(long)tk * H + k] * bf(sink_w[(long)qh * H + k]);
            sd = warp_sum(sd);
            if (lane == 0) sks[w * 16 + i] = rbf(sd);
        }
    }
    // A fragments: q of rows g and g + 8 (8 steps of 16 dims), r (one step of 16)
    const int ta = tw + g, tb = tw + g + 8;
    auto pk = [&](const float* base, int tk, int stride, int d) -> unsigned {
        if (tk > last) return 0u;
        const float* p = base + (long)tk * NH * stride + qh * stride + d;
        return pack2h(p[0], p[1]);
    };
    unsigned qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int d = ks * 16 + 2 * tq;
        qa[ks][0] = pk(q, ta, HD, d); qa[ks][1] = pk(q, tb, HD, d); qa[ks][2] = pk(q, ta, HD, d + 8); qa[ks][3] = pk(q, tb, HD, d + 8);
    }
    const unsigned ra[4] = {pk(r, ta, DREL, 2 * tq), pk(r, tb, DREL, 2 * tq), pk(r, ta, DREL, 2 * tq + 8), pk(r, tb, DREL, 2 * tq + 8)};
    float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    const int klo = sliding ? max(0, pos0 + t0 - (WIN - 1)) : 0;
    const int khi = pos0 + last;
    const float scale = rsqrtf((float)HD);
    const int kstep = nsplit * VK;
    // tile k0 into buffer b: 16-bit caches by cp.async (zero rows past khi), others decoded here
    auto load = [&](int k0, int b) {
        bf16* Kd = KV + b * 2 * VK * KLD;
        bf16* Vd = Kd + VK * KLD;
        for (int i = threadIdx.x; i < VK * HD / 8; i += blockDim.x) {
            int kk = i / (HD / 8), d8 = i % (HD / 8);
            int p = k0 + kk;
            long row = ((long)(min(p, khi) % ring) * NKV + kvh) * rb;
            if (kvb == 16) {
                cp16(Kd + kk * KLD + d8 * 8, kc + row + d8 * 16, p <= khi);
                cp16(Vd + kk * KLD + d8 * 8, vc + row + d8 * 16, p <= khi);
            } else {
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
                if (p <= khi) { kv = kv_get8(kc + row, d8, kvb); vv = kv_get8(vc + row, d8, kvb); }
                *(uint4*)(Kd + kk * KLD + d8 * 8) = kv;
                *(uint4*)(Vd + kk * KLD + d8 * 8) = vv;
            }
        }
    };
    const int kfirst = klo + sp * VK;
    if (kfirst <= khi) load(kfirst, 0);
    cp_commit();
    const int lmi = lane / 8, lr8 = lane % 8;
    int buf = 0;
    for (int k0 = kfirst; k0 <= khi; k0 += kstep, buf ^= 1) {
        if (k0 + kstep <= khi) {
            load(k0 + kstep, buf ^ 1);
            cp_commit();
            cp_wait1();
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const bf16* Ks = KV + buf * 2 * VK * KLD;
        const bf16* Vs = Ks + VK * KLD;
        // nothing visible to this warp's rows in this tile
        if (!(tw > last || k0 > P0 + 15 || (sliding && k0 + VK - 1 < P0 - (WIN - 1)))) {
        const int dbase = P0 - (k0 + VK - 1);    // distance of bias column 0 (row 0, last key)
        if (dbase < REL) {
#pragma unroll
            for (int nt = 0; nt < VBLD / 8; nt++) {
                int dc = min(max(dbase + nt * 8 + g, 0), REL - 1);
                unsigned b0 = (unsigned)proj[(2 * tq) * REL + dc] | ((unsigned)proj[(2 * tq + 1) * REL + dc] << 16);
                unsigned b1 = (unsigned)proj[(2 * tq + 8) * REL + dc] | ((unsigned)proj[(2 * tq + 9) * REL + dc] << 16);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                mma16816(c, ra[0], ra[1], ra[2], ra[3], b0, b1);
                int col = nt * 8 + 2 * tq;
                mybt[g * VBLD + col] = tobf(c[0]); mybt[g * VBLD + col + 1] = tobf(c[1]);
                mybt[(g + 8) * VBLD + col] = tobf(c[2]); mybt[(g + 8) * VBLD + col + 1] = tobf(c[3]);
            }
            __syncwarp();
        }
        float s[VK / 8][4];
#pragma unroll
        for (int nt = 0; nt < VK / 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                unsigned b0, b1, b2, b3;
                ldm_x4(Ks + (nt * 8 + lr8) * KLD + (ks + lmi / 2) * 16 + (lmi % 2) * 8, b0, b1, b2, b3);
                mma16816(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma16816(s[nt], qa[ks + 1][0], qa[ks + 1][1], qa[ks + 1][2], qa[ks + 1][3], b2, b3);
            }
        }
        float mx[2] = {-1e30f, -1e30f};
        // every key of the tile visible to all 16 rows (behind the first row, inside the window, rows all real):
        // no masks; and no bias when every distance is >= REL, or no distance test when all are < REL
        // (FA2_NOFAST: the general path for every tile)
#ifndef FA2_NOFAST
        const bool inside = k0 + VK - 1 <= P0 && tw + 15 <= last && (!sliding || P0 + 15 - k0 < WIN);
#else
        const bool inside = false;
#endif
        if (inside && dbase >= REL) {
#pragma unroll
            for (int nt = 0; nt < VK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    float x = s[nt][e] * scale;
                    s[nt][e] = x;
                    mx[e >> 1] = fmaxf(mx[e >> 1], x);
                }
        } else if (inside && dbase + VK - 1 + 15 < REL) {
#pragma unroll
            for (int nt = 0; nt < VK / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int i = g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                    float x = s[nt][e] * scale + bf(mybt[i * VBLD + i - j + VK - 1]);
                    s[nt][e] = x;
                    mx[e >> 1] = fmaxf(mx[e >> 1], x);
                }
        } else {
#pragma unroll
        for (int nt = 0; nt < VK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = g + (e >> 1) * 8, j = nt * 8 + 2 * tq + (e & 1);
                int p = k0 + j, dist = P0 + i - p;
                float x = -1e30f;
                if (p <= khi && dist >= 0 && (!sliding || dist < WIN) && tw + i <= last) {
                    x = s[nt][e] * scale;
                    if (dist < REL) x += bf(mybt[i * VBLD + i - j + VK - 1]);
                }
                s[nt][e] = x;
                mx[e >> 1] = fmaxf(mx[e >> 1], x);
            }
        }
        float sum[2] = {0.f, 0.f}, corr[2];
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 1));
            mx[h2] = fmaxf(mx[h2], SHFL_XOR(mx[h2], 2));
            float nm = fmaxf(m[h2], mx[h2]);
            corr[h2] = __expf(m[h2] - nm);
            m[h2] = nm;
        }
#pragma unroll
        for (int nt = 0; nt < VK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float x = s[nt][e];
                float pe = x > -1e29f ? __expf(x - m[e >> 1]) : 0.f;
                s[nt][e] = pe;
                sum[e >> 1] += pe;
            }
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            sum[h2] += SHFL_XOR(sum[h2], 1);
            sum[h2] += SHFL_XOR(sum[h2], 2);
            l[h2] = l[h2] * corr[h2] + sum[h2];
        }
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            o[nt][0] *= corr[0]; o[nt][1] *= corr[0]; o[nt][2] *= corr[1]; o[nt][3] *= corr[1];
        }
#pragma unroll
        for (int kk = 0; kk < VK / 16; kk++) {
            unsigned a0 = pack2h(s[2 * kk][0], s[2 * kk][1]), a1 = pack2h(s[2 * kk][2], s[2 * kk][3]);
            unsigned a2 = pack2h(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack2h(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                unsigned b0, b1, b2, b3;
                ldm_x4t(Vs + (kk * 16 + (lmi % 2) * 8 + lr8) * KLD + (nt + lmi / 2) * 8, b0, b1, b2, b3);
                mma16816(o[nt], a0, a1, a2, a3, b0, b1);
                mma16816(o[nt + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        }
        __syncthreads();
    }
    __syncwarp();
    if (nsplit > 1) {
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            int i = g + h2 * 8, tk = tw + i;
            if (tk > last) continue;
            long row = ((long)sp * TT + gb + tk) * NH + qh;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
                *(float2*)(po + row * HD + nt * 8 + 2 * tq) = make_float2(o[nt][2 * h2], o[nt][2 * h2 + 1]);
            if (tq == 0) {
                pml[row * 2] = m[h2]; pml[row * 2 + 1] = l[h2];
                if (sp == 0) psk[(long)(gb + tk) * NH + qh] = sks[w * 16 + i];
            }
        }
        return;
    }
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) {
        int i = g + h2 * 8, tk = tw + i;
        if (tk > last) continue;
        float sk = sks[w * 16 + i];
        float M = fmaxf(sk, m[h2]);
        float f = __expf(m[h2] - M) / (__expf(sk - M) + l[h2] * __expf(m[h2] - M));
#pragma unroll
        for (int nt = 0; nt < 16; nt++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                long oi = (long)tk * NH * HD + qh * HD + nt * 8 + 2 * tq + c;
                float v = o[nt][2 * h2 + c] * f;
                out[oi] = kvb < 16 ? v : rbf(rbf(v) * sigm(gate_at(gatev, gh, gld, tk, oi)));
            }
    }
}


// ---------------------------------------------------------------------------
// Register-fed matrices, wide warps: warp w covers 64 tokens x 32 columns (4 n tiles), so each A fragment from
// ldmatrix feeds 4 mma and 16 accumulator chains run side by side. The decoded weights are multiplied by their
// column's scale in bf16 before the mma (as Marlin does), so the sums go straight into acc.
__device__ __forceinline__ unsigned bf2_mul(unsigned x, unsigned s) {
    unsigned d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(s), "r"(0x80008000u));
    return d;
}
// A scale's bf16 bits: element i of a bf16 row, or of OneScale / PathScale (kernels of the LB experts).
__device__ __forceinline__ unsigned short sbits(const bf16* s, int i) { return *(const unsigned short*)&s[i]; }
__device__ __forceinline__ unsigned short sbits(const OneScale&, int) { return 0x3F80; }
__device__ __forceinline__ unsigned short sbits(const PathScale& s, int g) { return g * 64 >= s.r ? s.s1 : s.s0; }
template <int MT>
struct __align__(16) Mx2SmemT {
    union {
        bf16 Xs[3][16 * MT][LDS];
        float Us[16 * MT][128 + 4];         // moe_up_mx2 / lb_u13_mx2: the up warps' sums for the gate warps
    };
};
using Mx2Smem = Mx2SmemT<4>;
// acc[mt][nt][4] += X . W^T for the warp's 32 columns. xrow(i): bf16 row of token i in the P8 order (0 = none);
// wrow(j) / srow(j): code and scale rows of the warp's column j (0..31), one bf16 scale per GROUP (64 or 32).
// mlim: m tiles (of 16 tokens) holding tokens; the others are skipped.
template <int BITS, int GROUP, int MT = 4, typename XR, typename WR, typename SR, typename SMT>
__device__ __forceinline__ void mx2_gemm(int K, XR xrow, WR wrow, SR srow, SMT& sm, float acc[MT][4][4], int mlim) {
    constexpr int NX = 16 * MT * 8, CPT = (NX + 255) / 256;  // 16-byte input chunks per k step, per thread
    const int tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u8* wr[4];
    decltype(srow(0)) sr[4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { wr[nt] = wrow(nt * 8 + g); sr[nt] = srow(nt * 8 + g); }
    const bf16* xs[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) xs[c] = tid + 256 * c < NX ? xrow((tid + 256 * c) / 8) : (const bf16*)0;
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            if (e < NX) cp16(&sm.Xs[buf][row][c8 * 8], xs[c] ? (const void*)(xs[c] + k0 + c8 * 8) : (const void*)wr[0], xs[c] != 0);
        }
    };
    unsigned rn[4][2][4];
    unsigned sn[4][2];                      // bf16x2 scales by n tile and half (equal halves when GROUP is 64)
    auto fetch = [&](int k0) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                bq_load<BITS>(wr[nt], k0 + 32 * h, rn[nt][h]);
                unsigned short b = sbits(sr[nt], (k0 + 32 * h) / GROUP);
                sn[nt][h] = (unsigned)b | ((unsigned)b << 16);
            }
        }
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    fetch(0);
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8;
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += TK, it++) {
        cp_wait1();
        __syncthreads();
        if (k0 + 2 * TK < K) issue(k0 + 2 * TK, (it + 2) % 3);
        cp_commit();
        const int buf = it % 3;
        unsigned rc[4][2][4], sc[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                sc[nt][h] = sn[nt][h];
#pragma unroll
                for (int c = 0; c < 4; c++) rc[nt][h][c] = rn[nt][h][c];
            }
        if (k0 + TK < K) fetch(k0 + TK);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned wd[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                bq_words<BITS>(rc[nt][h], t, wd[nt]);
#pragma unroll
                for (int c = 0; c < 4; c++) wd[nt][c] = bf2_mul(wd[nt][c], sc[nt][h]);
            }
#pragma unroll
            for (int k2 = 0; k2 < 2; k2++) {
                const int kk = 2 * h + k2;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    if (mt >= mlim) break;
                    unsigned a0, a1, a2, a3;
                    ldm_x4(&sm.Xs[buf][mt * 16 + lr][kk * 16 + lc], a0, a1, a2, a3);
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) mma16816(acc[mt][nt], a0, a1, a2, a3, wd[nt][2 * k2], wd[nt][2 * k2 + 1]);
                }
            }
        }
    }
    __syncthreads();
}

// Up: 128 gate rows (warps 0-3) and the matching 128 up rows (warps 4-7) per block. grid (I / 128, n), block 256.
template <int BITS>
__device__ __forceinline__ void moe_up_mx2_body(const bf16* x, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                                long sb, int I, int r0, float gcap, float ucap, bf16* a, const int* pairs,
                                                Mx2Smem& sm) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int col0 = w < 4 ? r0 + 32 * w : I + r0 + 32 * (w - 4);
    for (int c0 = 0; c0 < cnt; c0 += 64) {
        float acc[4][4][4] = {};
        mx2_gemm<BITS, 64>(
            H,
            [&](int i) -> const bf16* { return c0 + i < cnt ? x + (long)(pairs[b + c0 + i] / 8) * H : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, sm, acc, min(4, (cnt - c0 + 15) / 16));
        if (w >= 4) {
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    int c = 32 * (w - 4) + nt * 8 + 2 * t, m = mt * 16 + g;
                    *(float2*)&sm.Us[m][c] = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                    *(float2*)&sm.Us[m + 8][c] = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int m = mt * 16 + g + (e >> 1) * 8, row = c0 + m;
                    if (row >= cnt) continue;
                    long ob = (long)pairs[b + row] * I + r0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c = 32 * w + nt * 8 + 2 * t + (e & 1);
                        float gg = rbf(acc[mt][nt][e]), u = rbf(sm.Us[m][c]);
                        a[ob + p8(c)] = tobf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
                    }
                }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) moe_up_mx2(const bf16* x, const int* offs, const int* pairs, int np, Part P,
                                                               Part E, int I, float gcap, float ucap, bf16* a) { pdl_start();
    __shared__ Mx2Smem sm;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 128;
    if (p) moe_up_mx2_body<3>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, sm);
    else moe_up_mx2_body<2>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, sm);
}

// Down: 256 output rows per block, written from the registers. grid (H / 256, n), block 256.
template <int BITS, bool HALF = false>
__device__ __forceinline__ void moe_down_mx2_body(const bf16* a, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                                  long sb, int I, int r0, float* ypair, const int* pairs, Mx2Smem& sm) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int col0 = r0 + 32 * w;
    for (int c0 = 0; c0 < cnt; c0 += 64) {
        float acc[4][4][4] = {};
        mx2_gemm<BITS, 64>(
            I,
            [&](int i) -> const bf16* { return c0 + i < cnt ? a + (long)pairs[b + c0 + i] * I : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, sm, acc, min(4, (cnt - c0 + 15) / 16));
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                int row = c0 + mt * 16 + g + hh * 8;
                if (row >= cnt) continue;
                if (HALF) {
                    // bf16 pairs (the same values: they are rounded to bf16 anyway)
                    bf16* yr = (bf16*)ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
                        *(unsigned*)(yr + nt * 8 + 2 * t) = pack2h(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
                } else {
                    float* yr = ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
                        *(float2*)(yr + nt * 8 + 2 * t) = make_float2(rbf(acc[mt][nt][2 * hh]), rbf(acc[mt][nt][2 * hh + 1]));
                }
            }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) moe_down_mx2(const bf16* a, const int* offs, const int* pairs, int np, Part P,
                                                                 Part E, int I, float* ypair) { pdl_start();
    __shared__ Mx2Smem sm;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * 256;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    if (p) moe_down_mx2_body<3>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);
    else moe_down_mx2_body<2>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);
}
// moe_down_mx2 writing bf16 pairs (for moe_sum_h).
extern "C" __global__ void __launch_bounds__(256, 1) moe_down_mx2h(const bf16* a, const int* offs, const int* pairs, int np, Part P,
                                                                 Part E, int I, float* ypair) { pdl_start();
    __shared__ Mx2Smem sm;
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * 256;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    if (p) moe_down_mx2_body<3, true>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);
    else moe_down_mx2_body<2, true>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, sm);
}

// LB experts of a prompt on mx2_gemm (warp: 64 tokens x 32 columns; 1-bit rows times their scale stay exact in bf16).
// (The first product stays on mx_gemm: its rows are per path, and 256-row blocks would idle at r = 576.)
// Second product of w13 and SwiGLU: 128 gate rows (warps 0-3) and their up rows (warps 4-7) a block, a[pair, i] (f32).
// grid (I / 128, n).
// PH: a is written as bf16 rows in the P32 order (the folded second first product's input: no to_p32 pass).
template <int MT, typename SMT, bool PH = false>
__device__ __forceinline__ void lb_u13_mx2_body(const bf16* th, int ldt, const int* offs, const int* pairs, int np, const Lb& B,
                                                int I, float gcap, float ucap, float* a, SMT& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int le = e - np, r = (int)B.r13, n = 2 * I, r0 = blockIdx.x * 128;
    const int col0 = w < 4 ? r0 + 32 * w : I + r0 + 32 * (w - 4);
    const u8* U = B.u13 + (long)le * n * (2 * r / 8);
    const bf16* hh = B.h13 + (long)le * 2 * n;
    for (int c0 = 16 * MT * blockIdx.z; c0 < cnt; c0 += 16 * MT * gridDim.z) {  // grid z: an expert's tiles over z blocks
        float acc[MT][4][4] = {};
        mx2_gemm<1, 64, MT>(
            2 * r,
            [&](int i) -> const bf16* { return c0 + i < cnt ? th + (long)pairs[b + c0 + i] * ldt : (const bf16*)0; },
            [&](int j) -> const u8* { return U + (long)(col0 + j) * (2 * r / 8); },
            [&](int j) -> PathScale { return PathScale{hh, n, r, col0 + j}; }, sm, acc, min(MT, (cnt - c0 + 15) / 16));
        if (w >= 4) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    int c = 32 * (w - 4) + nt * 8 + 2 * t, m = mt * 16 + g;
                    *(float2*)&sm.Us[m][c] = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                    *(float2*)&sm.Us[m + 8][c] = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    int m = mt * 16 + g + (q >> 1) * 8, row = c0 + m;
                    if (row >= cnt) continue;
                    float v[4];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        int c = 32 * w + nt * 8 + 2 * t + (q & 1);
                        float gg = rbf(acc[mt][nt][q]), u = rbf(sm.Us[m][c]);
                        v[nt] = rbf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
                    }
                    if (PH) {
                        // columns c and c + 16 (n tiles nt, nt + 2) are side by side in the P32 order
                        bf16* ah = (bf16*)a + (long)pairs[b + row] * I + r0 + 32 * w;
#pragma unroll
                        for (int nt = 0; nt < 2; nt++) {
                            int j = nt * 8 + 2 * t + (q & 1);
                            *(unsigned*)(ah + 2 * j) = pack2h(v[nt], v[nt + 2]);
                        }
                    } else {
                        float* ar = a + (long)pairs[b + row] * I + r0;
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) ar[32 * w + nt * 8 + 2 * t + (q & 1)] = v[nt];
                    }
                }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) lb_u13_mx2(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                               Lb B, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ Mx2Smem sm;
    lb_u13_mx2_body<4>(th, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
// The same with a as bf16 P32 rows (PH).
extern "C" __global__ void __launch_bounds__(256, 1) lb_u13_mx2p(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                                Lb B, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ Mx2Smem sm;
    lb_u13_mx2_body<4, Mx2Smem, true>(th, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
// At most 16 tokens per expert: one 16-row tile (fewer registers, more blocks per SM).
extern "C" __global__ void __launch_bounds__(256, 2) lb_u13_mx2_s(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                                 Lb B, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ Mx2SmemT<1> sm;
    lb_u13_mx2_body<1>(th, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_u13_mx2_m(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                                 Lb B, int I, float gcap, float ucap, float* a) { pdl_start();
    __shared__ Mx2SmemT<2> sm;
    lb_u13_mx2_body<2>(th, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);
}
// Second product of w2, unweighted: ypair[pair, row], 256 rows a block. grid (H / 256, n).
// YH: ypair rows as bf16 (Humming's staged [8T, H] buffer of a p3lb prompt, LB pairs' rows; values are bf16 already).
template <int MT, typename SMT, bool YH = false>
__device__ __forceinline__ void lb_u2_mx2_body(const bf16* th, int ldt, const int* offs, const int* pairs, int np, const Lb& B,
                                               float* ypair, SMT& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int le = e - np, r = (int)B.r2, col0 = blockIdx.x * 256 + 32 * w;
    const u8* U = B.u2 + (long)le * H * (2 * r / 8);
    const bf16* hh = B.h2 + (long)le * 2 * H;
    for (int c0 = 16 * MT * blockIdx.z; c0 < cnt; c0 += 16 * MT * gridDim.z) {  // grid z: an expert's tiles over z blocks
        float acc[MT][4][4] = {};
        mx2_gemm<1, 64, MT>(
            2 * r,
            [&](int i) -> const bf16* { return c0 + i < cnt ? th + (long)pairs[b + c0 + i] * ldt : (const bf16*)0; },
            [&](int j) -> const u8* { return U + (long)(col0 + j) * (2 * r / 8); },
            [&](int j) -> PathScale { return PathScale{hh, H, r, col0 + j}; }, sm, acc, min(MT, (cnt - c0 + 15) / 16));
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int h2 = 0; h2 < 2; h2++) {
                int row = c0 + mt * 16 + g + h2 * 8;
                if (row >= cnt) continue;
                if (YH) {
                    bf16* yr = (bf16*)ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
                        *(unsigned*)(yr + nt * 8 + 2 * t) = pack2h(acc[mt][nt][2 * h2], acc[mt][nt][2 * h2 + 1]);
                    continue;
                }
                float* yr = ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
                    *(float2*)(yr + nt * 8 + 2 * t) = make_float2(rbf(acc[mt][nt][2 * h2]), rbf(acc[mt][nt][2 * h2 + 1]));
            }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) lb_u2_mx2(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                              Lb B, float* ypair) { pdl_start();
    __shared__ Mx2Smem sm;
    lb_u2_mx2_body<4>(th, ldt, offs, pairs, np, B, ypair, sm);
}
extern "C" __global__ void __launch_bounds__(256, 1) lb_u2_mx2h(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                               Lb B, float* ypair) { pdl_start();
    __shared__ Mx2Smem sm;
    lb_u2_mx2_body<4, Mx2Smem, true>(th, ldt, offs, pairs, np, B, ypair, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_u2_mx2_s(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                                Lb B, float* ypair) { pdl_start();
    __shared__ Mx2SmemT<1> sm;
    lb_u2_mx2_body<1>(th, ldt, offs, pairs, np, B, ypair, sm);
}
extern "C" __global__ void __launch_bounds__(256, 2) lb_u2_mx2_m(const bf16* th, int ldt, const int* offs, const int* pairs, int np,
                                                                Lb B, float* ypair) { pdl_start();
    __shared__ Mx2SmemT<2> sm;
    lb_u2_mx2_body<2>(th, ldt, offs, pairs, np, B, ypair, sm);
}

// ---------------------------------------------------------------------------
// LB experts with few tokens each (a step of a few replies: ~4-8 tokens per expert), swapped tiles: the 1-bit weight
// rows are the A operand (16 rows a tile) and the tokens the B operand (8 a tile), so an expert with 8 or fewer tokens
// costs half the mma work of 16-token tiles. The A fragment of rows (g, g + 8) is the pair of B fragments the mx
// kernels decode for n tiles g and 8 + g, so the decoding is the same.
// SW_PART=1: the first products add each k step's sums to acc as lb_v_mx does (its rounding exactly; a 58-position
// check scores both the same, and adding into acc directly is ~4% faster at 32 replies)
#ifndef SW_PART
#define SW_PART 0
#endif
template <class T> struct IsOneScale { static constexpr bool v = false; };
template <> struct IsOneScale<OneScale> { static constexpr bool v = true; };
template <int TT>
struct __align__(16) SwSmem {
    union {
        bf16 Xs[3][8 * TT][LDS];
        float Cs[8 * TT][TN2 + 4];          // sums by token and column (lb_u13: the up warps' for the gate warps)
    };
};
// acc[tt][wh][e] += X . W^T for the warp's 16 NW columns: column wh * 16 + g (+ 8 for e = 2, 3), token tt * 8 + 2 t
// (+ 1 for e = 1, 3). xrow(i): bf16 row of token i in the P32 order (0 = none); wrow(j) / srow(j): code and scale rows
// of the warp's column j (one bf16 scale per 64). tlim: 8-token tiles holding tokens (the others are skipped).
template <int NW, int TT, bool FG = false, typename XR, typename WR, typename SR, typename SMT>
__device__ __forceinline__ void sw_gemm1(int K, XR xrow, WR wrow, SR srow, SMT& sm, float acc[TT][NW][4], int tlim,
                                         const unsigned* gq = nullptr) {
    constexpr int NX = 8 * TT * 8, CPT = (NX + 255) / 256;
    constexpr bool ONE = IsOneScale<decltype(srow(0))>::v;
    const int tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u8* wr[2 * NW];
    decltype(srow(0)) sr[2 * NW];
#pragma unroll
    for (int i = 0; i < 2 * NW; i++) { wr[i] = wrow(i * 8 + g); sr[i] = srow(i * 8 + g); }
    const bf16* xs[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) xs[c] = tid + 256 * c < NX ? xrow((tid + 256 * c) / 8) : (const bf16*)0;
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            if (e < NX) cp16(&sm.Xs[buf][row][c8 * 8], xs[c] ? (const void*)(xs[c] + k0 + c8 * 8) : (const void*)wr[0], xs[c] != 0);
        }
    };
    unsigned rn[2 * NW][2], sn[2 * NW];
    unsigned gn[2][4];  // FG: a folded input scale (gq, as mx_gemm)
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2 * NW; i++) {
            uint2 v = *(const uint2*)(wr[i] + k0 / 8);
            rn[i][0] = v.x; rn[i][1] = v.y;
            if (!ONE) { unsigned short b = sbits(sr[i], k0 / 64); sn[i] = (unsigned)b | ((unsigned)b << 16); }
        }
        if (FG) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint4 v = *(const uint4*)(gq + (k0 + 32 * h) / 32 * 16 + t * 4);
                gn[h][0] = v.x; gn[h][1] = v.y; gn[h][2] = v.z; gn[h][3] = v.w;
            }
        }
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    fetch(0);
    const int xr = lane % 8, xc = (lane / 8) * 8;
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += TK, it++) {
        cp_wait1();
        __syncthreads();
        if (k0 + 2 * TK < K) issue(k0 + 2 * TK, (it + 2) % 3);
        cp_commit();
        const int buf = it % 3;
        unsigned rc[2 * NW][2], sc[2 * NW], gc[2][4];
#pragma unroll
        for (int i = 0; i < 2 * NW; i++) { rc[i][0] = rn[i][0]; rc[i][1] = rn[i][1]; sc[i] = sn[i]; }
        if (FG) {
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int c = 0; c < 4; c++) gc[h][c] = gn[h][c];
        }
        if (k0 + TK < K) fetch(k0 + TK);
        // first products: each k step's sums first, then added to acc (lb_v_mx's rounding: one add per 64 values)
        float part[TT][NW][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int wh = 0; wh < NW; wh++) part[tt][wh][0] = part[tt][wh][1] = part[tt][wh][2] = part[tt][wh][3] = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned wd[2 * NW][4];
#pragma unroll
            for (int i = 0; i < 2 * NW; i++) {
                unsigned raw[4] = {rc[i][h], 0u, 0u, 0u};
                if (FG) bq_words1g(raw, t, gc[h], wd[i]);
                else bq_words<1>(raw, t, wd[i]);
                if (!ONE) {
#pragma unroll
                    for (int c = 0; c < 4; c++) wd[i][c] = bf2_mul(wd[i][c], sc[i]);
                }
            }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                if (tt >= tlim) break;
                unsigned b0, b1, b2, b3;
                ldm_x4(&sm.Xs[buf][tt * 8 + xr][h * 32 + xc], b0, b1, b2, b3);
#pragma unroll
                for (int wh = 0; wh < NW; wh++) {
                    float* d = NW == 1 && SW_PART ? part[tt][wh] : acc[tt][wh];
                    mma16816(d, wd[2 * wh][0], wd[2 * wh + 1][0], wd[2 * wh][1], wd[2 * wh + 1][1], b0, b1);
                    mma16816(d, wd[2 * wh][2], wd[2 * wh + 1][2], wd[2 * wh][3], wd[2 * wh + 1][3], b2, b3);
                }
            }
        }
        if (NW == 1 && SW_PART) {
#pragma unroll
            for (int tt = 0; tt < TT; tt++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[tt][0][c] += part[tt][0][c];
        }
    }
    __syncthreads();
}
// First products (as lb_v_mx_body): 128 rank rows of one path a block (warp w: 16), 8 TT tokens per tile.
template <int TT, bool FG = false>
__device__ __forceinline__ void lb_v_sw_body(const bf16* xg, const int* offs, const int* pairs, int np, const Lb& B, int which,
                                             int I, bf16* th, int ldt, SwSmem<TT>& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    const bool fold = FG;  // g folded in (lb_v_swf1; the host passes which | 2)
    which &= 1;
    int b = offs[e], cnt = offs[e + 1] - b;
    int r = (int)(which ? B.r2 : B.r13), bpp = (r + TN2 - 1) / TN2, p = blockIdx.x / bpp;
    if (cnt == 0 || p > 1) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int j0 = (blockIdx.x % bpp) * TN2, K = which ? I : H, le = e - np;
    const unsigned* gq = fold ? (which ? B.g2p : B.g13p) + ((long)le * 2 + p) * (K / 2) : (const unsigned*)0;
    const u8* V = (which ? B.v2 : B.v13) + ((long)le * 2 * r + p * r) * (K / 8);
    const bf16* L = (which ? B.l2 : B.l13) + ((long)le * 2 + p) * r;
    for (int c0 = 0; c0 < cnt; c0 += 8 * TT) {
        float acc[TT][1][4] = {};
        sw_gemm1<1, TT, FG>(
            K,
            [&](int i) -> const bf16* {
                if (c0 + i >= cnt) return (const bf16*)0;
                int pr = pairs[b + c0 + i];
                return xg + (fold ? (long)(which ? pr : pr / 8) : (long)pr * 2 + p) * K;
            },
            [&](int j) -> const u8* { return V + (long)min(j0 + 16 * w + j, r - 1) * (K / 8); },
            [&](int) -> OneScale { return OneScale{}; }, sm, acc, min(TT, (cnt - c0 + 7) / 8), gq);
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int q = 0; q < 4; q++) sm.Cs[tt * 8 + 2 * t + (q & 1)][16 * w + g + (q >> 1) * 8] = acc[tt][0][q];
        __syncthreads();
        for (int q = threadIdx.x; q < 8 * TT * TN2; q += blockDim.x) {
            int m = q / TN2, j = q % TN2;
            if (c0 + m < cnt && j0 + j < r)
                th[(long)pairs[b + c0 + m] * ldt + p32(p * r + j0 + j)] = tobf(sm.Cs[m][j] * bf(L[j0 + j]));
        }
        __syncthreads();
    }
}
// Second product of w13 and SwiGLU (as lb_u13_mx2_body): 128 gate rows (warps 0-3) and their up rows (warps 4-7).
template <int TT>
__device__ __forceinline__ void lb_u13_sw_body(const bf16* th, int ldt, const int* offs, const int* pairs, int np, const Lb& B,
                                               int I, float gcap, float ucap, float* a, SwSmem<TT>& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int le = e - np, r = (int)B.r13, n = 2 * I, r0 = blockIdx.x * 128;
    const int col0 = w < 4 ? r0 + 32 * w : I + r0 + 32 * (w - 4);
    const u8* U = B.u13 + (long)le * n * (2 * r / 8);
    const bf16* hh = B.h13 + (long)le * 2 * n;
    for (int c0 = 0; c0 < cnt; c0 += 8 * TT) {
        float acc[TT][2][4] = {};
        sw_gemm1<2, TT>(
            2 * r,
            [&](int i) -> const bf16* { return c0 + i < cnt ? th + (long)pairs[b + c0 + i] * ldt : (const bf16*)0; },
            [&](int j) -> const u8* { return U + (long)(col0 + j) * (2 * r / 8); },
            [&](int j) -> PathScale { return PathScale{hh, n, r, col0 + j}; }, sm, acc, min(TT, (cnt - c0 + 7) / 8));
        if (w >= 4) {
#pragma unroll
            for (int tt = 0; tt < TT; tt++)
#pragma unroll
                for (int wh = 0; wh < 2; wh++)
#pragma unroll
                    for (int q = 0; q < 4; q++)
                        sm.Cs[tt * 8 + 2 * t + (q & 1)][32 * (w - 4) + wh * 16 + g + (q >> 1) * 8] = acc[tt][wh][q];
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int tt = 0; tt < TT; tt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    int m = tt * 8 + 2 * t + (q & 1), row = c0 + m;
                    if (row >= cnt) continue;
                    float* ar = a + (long)pairs[b + row] * I + r0;
#pragma unroll
                    for (int wh = 0; wh < 2; wh++) {
                        int c = 32 * w + wh * 16 + g + (q >> 1) * 8;
                        float gg = rbf(acc[tt][wh][q]), u = rbf(sm.Cs[m][c]);
                        ar[c] = rbf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
                    }
                }
        }
        __syncthreads();
    }
}
// Second product of w2 (as lb_u2_mx2_body): ypair[pair, row], 256 rows a block.
template <int TT>
__device__ __forceinline__ void lb_u2_sw_body(const bf16* th, int ldt, const int* offs, const int* pairs, int np, const Lb& B,
                                              float* ypair, SwSmem<TT>& sm) {
    int e = blockIdx.y;
    if (e < np) return;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int le = e - np, r = (int)B.r2, col0 = blockIdx.x * 256 + 32 * w;
    const u8* U = B.u2 + (long)le * H * (2 * r / 8);
    const bf16* hh = B.h2 + (long)le * 2 * H;
    for (int c0 = 0; c0 < cnt; c0 += 8 * TT) {
        float acc[TT][2][4] = {};
        sw_gemm1<2, TT>(
            2 * r,
            [&](int i) -> const bf16* { return c0 + i < cnt ? th + (long)pairs[b + c0 + i] * ldt : (const bf16*)0; },
            [&](int j) -> const u8* { return U + (long)(col0 + j) * (2 * r / 8); },
            [&](int j) -> PathScale { return PathScale{hh, H, r, col0 + j}; }, sm, acc, min(TT, (cnt - c0 + 7) / 8));
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int row = c0 + tt * 8 + 2 * t + (q & 1);
                if (row >= cnt) continue;
                float* yr = ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                for (int wh = 0; wh < 2; wh++) yr[wh * 16 + g + (q >> 1) * 8] = rbf(acc[tt][wh][q]);
            }
    }
}
#ifndef SW_V_MB
#define SW_V_MB 3
#endif
#ifndef SW_U_MB
#define SW_U_MB 2
#endif
#define LB_SW_KERNELS(SUF, TT, VMB, UMB)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, VMB) lb_v_sw##SUF(const bf16* xg, const int* offs, const int* pairs,    \
                                                                       int np, Lb B, int which, int I, bf16* th, int ldt) {  \
        pdl_start();                                                                                                         \
        __shared__ SwSmem<TT> sm;                                                                                            \
        lb_v_sw_body<TT>(xg, offs, pairs, np, B, which, I, th, ldt, sm);                                                     \
    }                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, VMB) lb_v2_sw##SUF(const bf16* xg, const int* offs, const int* pairs,   \
                                                                        int np, Lb B, int which, int I, bf16* th, int ldt) { \
        pdl_start();                                                                                                         \
        __shared__ SwSmem<TT> sm;                                                                                            \
        lb_v_sw_body<TT>(xg, offs, pairs, np, B, which, I, th, ldt, sm);                                                     \
    }                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, UMB) lb_u13_sw##SUF(const bf16* th, int ldt, const int* offs,           \
                                                                         const int* pairs, int np, Lb B, int I, float gcap,  \
                                                                         float ucap, float* a) {                             \
        pdl_start();                                                                                                         \
        __shared__ SwSmem<TT> sm;                                                                                            \
        lb_u13_sw_body<TT>(th, ldt, offs, pairs, np, B, I, gcap, ucap, a, sm);                                               \
    }                                                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, UMB) lb_u2_sw##SUF(const bf16* th, int ldt, const int* offs,            \
                                                                        const int* pairs, int np, Lb B, float* ypair) {      \
        pdl_start();                                                                                                         \
        __shared__ SwSmem<TT> sm;                                                                                            \
        lb_u2_sw_body<TT>(th, ldt, offs, pairs, np, B, ypair, sm);                                                           \
    }
// 8 / 16 / 32 tokens per block pass (steps of at most 8 / 16 / 32 tokens)
LB_SW_KERNELS(1, 1, SW_V_MB, SW_U_MB)
LB_SW_KERNELS(2, 2, SW_V_MB, SW_U_MB)
LB_SW_KERNELS(4, 4, 2, SW_U_MB)
// with g folded into the weights (one input row per token or pair): steps of at most 8 tokens
extern "C" __global__ void __launch_bounds__(256, SW_V_MB) lb_v_swf1(const bf16* xg, const int* offs, const int* pairs,
                                                                     int np, Lb B, int which, int I, bf16* th, int ldt) {
    pdl_start();
    __shared__ SwSmem<1> sm;
    lb_v_sw_body<1, true>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}
extern "C" __global__ void __launch_bounds__(256, SW_V_MB) lb_v2_swf1(const bf16* xg, const int* offs, const int* pairs,
                                                                      int np, Lb B, int which, int I, bf16* th, int ldt) {
    pdl_start();
    __shared__ SwSmem<1> sm;
    lb_v_sw_body<1, true>(xg, offs, pairs, np, B, which, I, th, ldt, sm);
}

// Dense 4-bit matrices of a prompt on wide warps (group 32), written from the registers. Columns past n read row
// n - 1 (results dropped). q4seg_mx2: grid (sum over segments of ceil(n / 256), ceil(T / 64)), block 256.
__device__ __forceinline__ void mx2_store(float acc[4][4][4], float* y, int ldy, int t0, int T, int col0, int n, int mlim) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        if (mt >= mlim) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int row = t0 + mt * 16 + g + hh * 8;
            if (row >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                int c = col0 + nt * 8 + 2 * t;
                if (c + 1 < n) *(float2*)(y + (long)row * ldy + c) = make_float2(rbf(acc[mt][nt][2 * hh]), rbf(acc[mt][nt][2 * hh + 1]));
                else if (c < n) y[(long)row * ldy + c] = rbf(acc[mt][nt][2 * hh]);
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) q4seg_mx2(Segs S, int T) { pdl_start();
    __shared__ Mx2Smem sm;
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    int t0 = blockIdx.y * 64, col0 = b * 256 + 32 * (threadIdx.x / 32);
    int mlim = min(4, (T - t0 + 15) / 16);
    float acc[4][4][4] = {};
    mx2_gemm<4, 32>(
        H,
        [&](int r) -> const bf16* { return t0 + r < T ? (const bf16*)g.x + (long)(t0 + r) * H : (const bf16*)0; },
        [&](int j) -> const u8* { return g.codes + (long)min(col0 + j, g.n - 1) * (H / 2); },
        [&](int j) -> const bf16* { return g.scale + (long)min(col0 + j, g.n - 1) * (H / 32); }, sm, acc, mlim);
    mx2_store(acc, g.y, g.n, t0, T, col0, g.n, mlim);
}
// q4mm_mx2: grid (ceil(N / 256), ceil(T / 64)), block 256.
extern "C" __global__ void __launch_bounds__(256, 1) q4mm_mx2(const bf16* x, int ldx, const u8* codes, const bf16* scale, int N, int K,
                                                             float* y, int ldy, int T) { pdl_start();
    __shared__ Mx2Smem sm;
    int t0 = blockIdx.y * 64, col0 = blockIdx.x * 256 + 32 * (threadIdx.x / 32);
    int mlim = min(4, (T - t0 + 15) / 16);
    float acc[4][4][4] = {};
    mx2_gemm<4, 32>(
        K,
        [&](int r) -> const bf16* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const bf16*)0; },
        [&](int j) -> const u8* { return codes + (long)min(col0 + j, N - 1) * (K / 2); },
        [&](int j) -> const bf16* { return scale + (long)min(col0 + j, N - 1) * (K / 32); }, sm, acc, mlim);
    mx2_store(acc, y, ldy, t0, T, col0, N, mlim);
}

// Router scores of a prompt in tiles of 16 tokens x 64 experts (more blocks than router_t: 128 at 1024 tokens), k in
// steps of 64 with the next step loading while this one is summed. Thread: one token, 4 experts (tx * 4 ..).
// grid (ceil(n / 64), ceil(T / 16)), block 256.
extern "C" __global__ void __launch_bounds__(256) router_t16(const float* x, const float* rw, int n, float* scores, int T) { pdl_start();
    __shared__ float As[16][65];
    __shared__ __align__(16) float Bs[64][68];
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    const int e0 = blockIdx.x * 64, t0 = blockIdx.y * 16;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    // B: expert tid / 4, k (tid % 4) * 16 .. + 15; A: token tid / 16, k (tid % 16) * 4 .. + 3
    const int be = tid / 4, bk = (tid % 4) * 16;
    const float* brow = e0 + be < n ? rw + (long)(e0 + be) * H : (const float*)0;
    const int ar = tid / 16, ak = (tid % 16) * 4;
    const float* arow = t0 + ar < T ? x + (long)(t0 + ar) * H : (const float*)0;
    float4 b[4], a;
    auto fetch = [&](int k0) {
#pragma unroll
        for (int q = 0; q < 4; q++) b[q] = brow ? *(const float4*)(brow + k0 + bk + 4 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
        a = arow ? *(const float4*)(arow + k0 + ak) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    fetch(0);
    for (int k0 = 0; k0 < H; k0 += 64) {
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            Bs[bk + 4 * q][be] = b[q].x; Bs[bk + 4 * q + 1][be] = b[q].y; Bs[bk + 4 * q + 2][be] = b[q].z; Bs[bk + 4 * q + 3][be] = b[q].w;
        }
        As[ar][ak] = a.x; As[ar][ak + 1] = a.y; As[ar][ak + 2] = a.z; As[ar][ak + 3] = a.w;
        __syncthreads();
        if (k0 + 64 < H) fetch(k0 + 64);
#pragma unroll
        for (int k = 0; k < 64; k++) {
            float av = As[ty][k];
            float4 bv = *(const float4*)&Bs[k][tx * 4];
            acc[0] += av * bv.x; acc[1] += av * bv.y; acc[2] += av * bv.z; acc[3] += av * bv.w;
        }
    }
    int t = t0 + ty;
    if (t < T)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int e = e0 + tx * 4 + j;
            if (e < n) scores[(long)t * n + e] = sigm(acc[j]);
        }
}

// Router scores of a prompt on tensor cores: x and the router rows rounded to bf16 (as the reference: bf16 inputs,
// f32 sums). Block: 64 tokens x 64 experts, warp w: tokens 16 w .. + 15 (8 n tiles). grid (ceil(n / 64), ceil(T / 64)),
// block 128.
extern "C" __global__ void __launch_bounds__(128) router_mma(const float* x, const float* rw, int n, float* scores, int T) { pdl_start();
    __shared__ __align__(16) bf16 As[64][40];
    __shared__ __align__(16) bf16 Bs[64][40];
    const int tid = threadIdx.x, lane = tid % 32, w = tid / 32, g = lane / 4, t = lane % 4;
    const int e0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    // loads: row tid / 2, k (tid % 2) * 16 .. + 15 of A and of B
    const int lrow = tid / 2, lk = (tid % 2) * 16;
    const float* ar = t0 + lrow < T ? x + (long)(t0 + lrow) * H : (const float*)0;
    const float* br = e0 + lrow < n ? rw + (long)(e0 + lrow) * H : (const float*)0;
    float4 av[4], bv[4];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            av[q] = ar ? *(const float4*)(ar + k0 + lk + 4 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
            bv[q] = br ? *(const float4*)(br + k0 + lk + 4 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    float acc[8][4] = {};
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8, lmi = lane / 8, lr8 = lane % 8;
    fetch(0);
    for (int k0 = 0; k0 < H; k0 += 32) {
        __syncthreads();
        *(uint4*)&As[lrow][lk] = make_uint4(pack2h(av[0].x, av[0].y), pack2h(av[0].z, av[0].w), pack2h(av[1].x, av[1].y), pack2h(av[1].z, av[1].w));
        *(uint4*)&As[lrow][lk + 8] = make_uint4(pack2h(av[2].x, av[2].y), pack2h(av[2].z, av[2].w), pack2h(av[3].x, av[3].y), pack2h(av[3].z, av[3].w));
        *(uint4*)&Bs[lrow][lk] = make_uint4(pack2h(bv[0].x, bv[0].y), pack2h(bv[0].z, bv[0].w), pack2h(bv[1].x, bv[1].y), pack2h(bv[1].z, bv[1].w));
        *(uint4*)&Bs[lrow][lk + 8] = make_uint4(pack2h(bv[2].x, bv[2].y), pack2h(bv[2].z, bv[2].w), pack2h(bv[3].x, bv[3].y), pack2h(bv[3].z, bv[3].w));
        __syncthreads();
        if (k0 + 32 < H) fetch(k0 + 32);
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            unsigned a0, a1, a2, a3;
            ldm_x4(&As[16 * w + lr][ks * 16 + lc], a0, a1, a2, a3);
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                unsigned b0, b1, b2, b3;
                ldm_x4(&Bs[(nt + lmi / 2) * 8 + lr8][ks * 16 + (lmi % 2) * 8], b0, b1, b2, b3);
                mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
                mma16816(acc[nt + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int tk = t0 + 16 * w + g + (e >> 1) * 8, ex = e0 + nt * 8 + 2 * t + (e & 1);
            if (tk < T && ex < n) scores[(long)tk * n + ex] = sigm(acc[nt][e]);
        }
}

// moe_sum over bf16 pairs (moe_down_mx2h), same order of sums. grid T, block H / 8 (8 values per thread).
// The experts' weighted sum of a p3lb prompt: P pairs' rows (idx < np) from Humming's bf16 yh, LB ones from ypair,
// as moe_sum. grid (H / 256, T).
extern "C" __global__ void moe_sum_mix(const float* ypair, const bf16* yh, const int* idx, int np, const float* wt,
                                       float* out) { pdl_start();
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.f;
    for (int k = 0; k < 8; k++) {
        long q = (long)t * 8 + k;
        acc += (idx[q] < np ? bf(yh[q * H + i]) : ypair[q * H + i]) * wt[q];
    }
    out[(long)t * H + i] = rbf(acc);
}
// Position p0 + blockIdx.x of a k (y = 0) or v (y = 1) cache from one ring to another (NKV rows of rb bytes per
// position, position p at p % ring). grid (n, 2), block 256.
extern "C" __global__ void kv_ring_copy(const u8* sk, const u8* sv, int sring, u8* dk, u8* dv, int dring, int p0, int rb) { pdl_start();
    long p = p0 + blockIdx.x;
    const uint4* src = (const uint4*)((blockIdx.y ? sv : sk) + (p % sring) * NKV * rb);
    uint4* dst = (uint4*)((blockIdx.y ? dv : dk) + (p % dring) * NKV * rb);
    for (int i = threadIdx.x; i < NKV * rb / 16; i += blockDim.x) dst[i] = src[i];
}
extern "C" __global__ void moe_sum_h(const bf16* ypair, const float* wt, float* out) { pdl_start();
    int t = blockIdx.x, i = threadIdx.x * 8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < 8; k++) {
        uint4 v = *(const uint4*)(ypair + ((long)t * 8 + k) * H + i);
        float w = wt[t * 8 + k];
        const bf16* q = (const bf16*)&v;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j] += bf(q[j]) * w;
    }
    float4* o = (float4*)(out + (long)t * H + i);
    o[0] = make_float4(rbf(acc[0]), rbf(acc[1]), rbf(acc[2]), rbf(acc[3]));
    o[1] = make_float4(rbf(acc[4]), rbf(acc[5]), rbf(acc[6]), rbf(acc[7]));
}

// ---------------------------------------------------------------------------
// Register-fed matrices with tall warps: warp w covers 16 MT tokens x 16 NT columns (MT 8, NT 2: 128 tokens x 16
// columns), so each weight is decoded once per 128 tokens (as Humming's 128-row tiles). Inputs in three stages of
// dynamic shared memory: xs[3][16 MT][LDS] bf16 (union with the up kernel's exchange buffer).
template <int BITS, int GROUP, int MT, int NT, typename XR, typename WR, typename SR>
__device__ __forceinline__ void mxt_gemm(int K, XR xrow, WR wrow, SR srow, bf16* xs, float acc[MT][NT][4], int mlim) {
    constexpr int ROWS = 16 * MT, CPT = ROWS * 8 / 256;   // 16-byte input chunks per thread per k step
    const int tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    auto X = [&](int buf, int r, int c) -> bf16* { return xs + ((long)buf * ROWS + r) * LDS + c; };
    const u8* wr[NT];
    const bf16* sr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) { wr[nt] = wrow(nt * 8 + g); sr[nt] = srow(nt * 8 + g); }
    const bf16* xp[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) xp[c] = xrow((tid + 256 * c) / 8);
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < CPT; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            cp16(X(buf, row, c8 * 8), xp[c] ? (const void*)(xp[c] + k0 + c8 * 8) : (const void*)wr[0], xp[c] != 0);
        }
    };
    unsigned rn[NT][2][4], sn[NT][2];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                bq_load<BITS>(wr[nt], k0 + 32 * h, rn[nt][h]);
                unsigned short b = sbits(sr[nt], (k0 + 32 * h) / GROUP);
                sn[nt][h] = (unsigned)b | ((unsigned)b << 16);
            }
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    fetch(0);
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8;
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += TK, it++) {
        cp_wait1();
        __syncthreads();
        if (k0 + 2 * TK < K) issue(k0 + 2 * TK, (it + 2) % 3);
        cp_commit();
        const int buf = it % 3;
        unsigned rc[NT][2][4], sc[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                sc[nt][h] = sn[nt][h];
#pragma unroll
                for (int c = 0; c < 4; c++) rc[nt][h][c] = rn[nt][h][c];
            }
        if (k0 + TK < K) fetch(k0 + TK);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned wd[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                bq_words<BITS>(rc[nt][h], t, wd[nt]);
#pragma unroll
                for (int c = 0; c < 4; c++) wd[nt][c] = bf2_mul(wd[nt][c], sc[nt][h]);
            }
#pragma unroll
            for (int k2 = 0; k2 < 2; k2++) {
                const int kk = 2 * h + k2;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    if (mt >= mlim) break;
                    unsigned a0, a1, a2, a3;
                    ldm_x4(X(buf, mt * 16 + lr, kk * 16 + lc), a0, a1, a2, a3);
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) mma16816(acc[mt][nt], a0, a1, a2, a3, wd[nt][2 * k2], wd[nt][2 * k2 + 1]);
                }
            }
        }
    }
    __syncthreads();
}
// dynamic shared memory of the tall kernels: 3 stages of 128 rows (55296 bytes; the up kernel's exchange buffer,
// 128 x 68 floats = 34816 bytes, shares it). nvidia/mod.rs MXT_SMEM.
#define MXT_SMEM (3 * 128 * LDS * 2)

// Up: 64 gate rows (warps 0-3) and the matching 64 up rows (warps 4-7), 128 tokens. grid (I / 64, n), block 256.
template <int BITS>
__device__ __forceinline__ void moe_up_mxt_body(const bf16* x, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                                long sb, int I, int r0, float gcap, float ucap, bf16* a, const int* pairs,
                                                bf16* xs) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int col0 = w < 4 ? r0 + 16 * w : I + r0 + 16 * (w - 4);
    float (*Us)[68] = (float (*)[68])xs;
    for (int c0 = 0; c0 < cnt; c0 += 128) {
        float acc[8][2][4] = {};
        const int mlim = min(8, (cnt - c0 + 15) / 16);
        mxt_gemm<BITS, 64, 8, 2>(
            H,
            [&](int i) -> const bf16* { return c0 + i < cnt ? x + (long)(pairs[b + c0 + i] / 8) * H : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, xs, acc, mlim);
        if (w >= 4) {
#pragma unroll
            for (int mt = 0; mt < 8; mt++) {
                if (mt >= mlim) break;
#pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    int c = 16 * (w - 4) + nt * 8 + 2 * t, m = mt * 16 + g;
                    *(float2*)&Us[m][c] = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                    *(float2*)&Us[m + 8][c] = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int mt = 0; mt < 8; mt++) {
                if (mt >= mlim) break;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    int m = mt * 16 + g + (e >> 1) * 8, row = c0 + m;
                    if (row >= cnt) continue;
                    long ob = (long)pairs[b + row] * I + r0;
#pragma unroll
                    for (int nt = 0; nt < 2; nt++) {
                        int c = 16 * w + nt * 8 + 2 * t + (e & 1);
                        float gg = rbf(acc[mt][nt][e]), u = rbf(Us[m][c]);
                        a[ob + p8(c)] = tobf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
                    }
                }
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) moe_up_mxt(const bf16* x, const int* offs, const int* pairs, int np, Part P,
                                                               Part E, int I, float gcap, float ucap, bf16* a) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    int r0 = blockIdx.x * 64;
    if (p) moe_up_mxt_body<3>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, (bf16*)smraw);
    else moe_up_mxt_body<2>(x, b, cnt, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, (bf16*)smraw);
}

// Down: 128 output rows per block (16 per warp), 128 tokens, bf16 pairs. grid (H / 128, n), block 256.
template <int BITS>
__device__ __forceinline__ void moe_down_mxt_body(const bf16* a, int b, int cnt, const u8* base, const bf16* sbase, long rb,
                                                  long sb, int I, int r0, bf16* ypair, const int* pairs, bf16* xs) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int col0 = r0 + 16 * w;
    for (int c0 = 0; c0 < cnt; c0 += 128) {
        float acc[8][2][4] = {};
        const int mlim = min(8, (cnt - c0 + 15) / 16);
        mxt_gemm<BITS, 64, 8, 2>(
            I,
            [&](int i) -> const bf16* { return c0 + i < cnt ? a + (long)pairs[b + c0 + i] * I : (const bf16*)0; },
            [&](int j) -> const u8* { return base + (long)(col0 + j) * rb; },
            [&](int j) -> const bf16* { return sbase + (long)(col0 + j) * sb; }, xs, acc, mlim);
#pragma unroll
        for (int mt = 0; mt < 8; mt++) {
            if (mt >= mlim) break;
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                int row = c0 + mt * 16 + g + hh * 8;
                if (row >= cnt) continue;
                bf16* yr = ypair + (long)pairs[b + row] * H + col0;
#pragma unroll
                for (int nt = 0; nt < 2; nt++)
                    *(unsigned*)(yr + nt * 8 + 2 * t) = pack2h(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) moe_down_mxt(const bf16* a, const int* offs, const int* pairs, int np, Part P,
                                                                 Part E, int I, bf16* ypair) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    int e = blockIdx.y;
    int b = offs[e], cnt = offs[e + 1] - b;
    if (cnt == 0) return;
    bool p = e < np;
    int le = p ? e : e - np, bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)I / 8 * bits, sb = I / 64;
    int r0 = blockIdx.x * 128;
    const u8* base = Q.w2 + (long)le * H * rb;
    const bf16* sbase = Q.s2 + (long)le * H * sb;
    if (p) moe_down_mxt_body<3>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, (bf16*)smraw);
    else moe_down_mxt_body<2>(a, b, cnt, base, sbase, rb, sb, I, r0, ypair, pairs, (bf16*)smraw);
}

// P16 order (2-bit weights): in each group of 16 values, (p, p + 8) side by side, so the file's 2-bit codes p and
// p + 8 of a word sit 16 bits apart and one shift + mask makes a bf16 pair.
__device__ __forceinline__ int p16(int j) { return (j & ~15) + 2 * (j & 7) + ((j >> 3) & 1); }
// mma B words of 32 2-bit codes (two u32 words) for inputs in the P16 order: words t / t + 4 of each 16-k step.
__device__ __forceinline__ unsigned and_or(unsigned a, unsigned b, unsigned c) {   // (a & b) | c in one LOP3
    unsigned d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ void bq_words16(const unsigned raw[4], int t, unsigned w[4]) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
        w[2 * q] = bf2_sub(and_or(raw[q] >> (2 * t), 0x00030003u, 0x43004300u), 0xC302C302u);
        w[2 * q + 1] = bf2_sub(and_or(raw[q] >> (2 * t + 8), 0x00030003u, 0x43004300u), 0xC302C302u);
    }
}
// mma B words of 32 3-bit codes kept as nibbles (p3to4; inputs in the P8 order): code - 4.
__device__ __forceinline__ void bq_words4o(const unsigned raw[4], int t, unsigned w[4]) {
#pragma unroll
    for (int k = 0; k < 4; k++) w[k] = bf2_sub(and_or(raw[k] >> (4 * t), 0x000F000Fu, 0x43004300u), 0xC304C304u);
}
// 3-bit code rows (8 codes in 3 bytes) -> nibble rows (8 codes in 4 bytes, low nibble first). One unit of 8 per thread.
extern "C" __global__ void p3to4(const u8* src, u8* dst, long units) {
    long u = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= units) return;
    const u8* s3 = src + u * 3;
    unsigned v = (unsigned)s3[0] | ((unsigned)s3[1] << 8) | ((unsigned)s3[2] << 16), o = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) o |= ((v >> (3 * i)) & 7u) << (4 * i);
    ((unsigned*)dst)[u] = o;
}
// f32 rows -> bf16 rows in the P16 order. grid (ceil(K / 4096), T), block 256 (16 values per thread).
extern "C" __global__ void to_p16(const float* x, int ldx, bf16* y, int K) { pdl_start();
    int t = blockIdx.y, k = (blockIdx.x * 256 + threadIdx.x) * 16;
    if (k >= K) return;
    const float4* s = (const float4*)(x + (long)t * ldx + k);
    float v[16];
#pragma unroll
    for (int q = 0; q < 4; q++) { float4 f = s[q]; v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w; }
    uint4* d = (uint4*)(y + (long)t * K + k);
    d[0] = make_uint4(pack2h(v[0], v[8]), pack2h(v[1], v[9]), pack2h(v[2], v[10]), pack2h(v[3], v[11]));
    d[1] = make_uint4(pack2h(v[4], v[12]), pack2h(v[5], v[13]), pack2h(v[6], v[14]), pack2h(v[7], v[15]));
}

// ---------------------------------------------------------------------------
// Experts of a prompt as Humming does them (file layout kept): block = 128 tokens of one expert x 256 weight rows,
// 8 warps as 2 (tokens) x 4 (rows), warp tile 64 x 64. Per 64-k stage, cp.async brings the 128 input rows (bf16,
// P8 order) and each weight row's 16 / 24 bytes into shared memory (3 stages); the tile's scales come once. Each half
// stage's weights are decoded (and scaled) while the other half's mma run; one barrier per stage.
// Persistent blocks over a tile list (hm_tiles): (expert, 128-token slice, block of weight rows).
#define HM_BW 32                                  // bytes per weight row and stage in shared memory
#define HM_A (3 * 128 * LDS * 2)                  // 55296
#define HM_B (3 * 256 * HM_BW)                    // 24576
#define HM_SG 36                                  // scale groups per row in shared memory (K / 64 <= 36)
#define HM_SMEM (HM_A + HM_B + 256 * HM_SG * 2)   // 98304 (nvidia/mod.rs HM_SMEM)
template <int BITS, bool UP, typename XR, typename WR, typename SR>
__device__ __forceinline__ void hm_tile(int K, XR xrow, WR wrow, SR srow, unsigned char* sm, float acc[4][8][4], int mlim) {
    constexpr int U = BITS == 2 ? 2 : BITS == 3 ? 3 : 4;   // 8-byte units per weight row and stage (4: 3-bit codes as nibbles)
    const int tid = threadIdx.x, lane = tid % 32, w = tid / 32, wm = w / 4, wn = w % 4, g = lane / 4, t = lane % 4;
    bf16* As = (bf16*)sm;
    unsigned char* Bs = sm + HM_A;
    bf16* Ss = (bf16*)(sm + HM_A + HM_B);
    const int G = K / 64;
    // scales of the whole tile: 256 rows x G bf16, in 4-byte units
    for (int u = tid; u < 256 * (G / 2); u += 256) {
        int r = u / (G / 2), q = u % (G / 2);
        cp4(Ss + r * HM_SG + 2 * q, srow(r) + 2 * q, true);
    }
    const bf16* xp[4];
#pragma unroll
    for (int c = 0; c < 4; c++) xp[c] = xrow((tid + 256 * c) / 8);
    const u8* wp[U];
#pragma unroll
    for (int q = 0; q < U; q++) wp[q] = wrow((tid + 256 * q) / U);
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            cp16(As + ((long)buf * 128 + row) * LDS + c8 * 8, xp[c] ? (const void*)(xp[c] + k0 + c8 * 8) : (const void*)wp[0], xp[c] != 0);
        }
#pragma unroll
        for (int q = 0; q < U; q++) {
            int u = tid + 256 * q, row = u / U, part = u % U;
            cp8(Bs + ((long)buf * 256 + row) * HM_BW + 8 * part, wp[q] + (long)k0 * BITS / 8 + 8 * part, true);
        }
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    cp_wait1();
    __syncthreads();
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8;
    const int rbase = wn * 64 + g;                // the lane's weight row for n tile nt: rbase + 8 nt
    unsigned raw[8][4];
    auto lds_raw = [&](int buf, int h) {
#pragma unroll
        for (int nt = 0; nt < 8; nt++) bq_load<BITS>(Bs + ((long)buf * 256 + rbase + 8 * nt) * HM_BW, 32 * h, raw[nt]);
    };
    lds_raw(0, 0);
    const int nsteps = K / TK;
    for (int s = 0; s < nsteps; s++) {
        const int buf = s % 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned wd[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                unsigned short sb = *(const unsigned short*)&Ss[(rbase + 8 * nt) * HM_SG + s];
                unsigned s2 = (unsigned)sb | ((unsigned)sb << 16);
                if (BITS == 2) bq_words16(raw[nt], t, wd[nt]);
                else if (BITS == 4) bq_words4o(raw[nt], t, wd[nt]);
                else bq_words<BITS>(raw[nt], t, wd[nt]);
#pragma unroll
                for (int c = 0; c < 4; c++) wd[nt][c] = bf2_mul(wd[nt][c], s2);
            }
            if (h == 0) {
                lds_raw(buf, 1);
            } else if (s + 1 < nsteps) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if (s + 2 < nsteps) issue((s + 2) * TK, (s + 2) % 3);
                cp_commit();
                lds_raw((s + 1) % 3, 0);
            }
#pragma unroll
            for (int k2 = 0; k2 < 2; k2++) {
                const int kk = 2 * h + k2;
#pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    if (mt >= mlim) break;
                    unsigned a0, a1, a2, a3;
                    ldm_x4(As + ((long)buf * 128 + wm * 64 + mt * 16 + lr) * LDS + kk * 16 + lc, a0, a1, a2, a3);
#pragma unroll
                    for (int nt = 0; nt < 8; nt++) mma16816(acc[mt][nt], a0, a1, a2, a3, wd[nt][2 * k2], wd[nt][2 * k2 + 1]);
                }
            }
        }
    }
    __syncthreads();
}

// Up: block rows = 128 gate rows + the matching 128 up rows (2-bit experts: inputs and activations in the P16 order); warp wn: gate rows r0 + 32 wn .. + 31 (n tiles 0-3) and
// their up rows (n tiles 4-7), so SwiGLU pairs acc[mt][nt] with acc[mt][nt + 4]. grid (I / 128, n, ceil(T / 128)).
template <int BITS>
__device__ __forceinline__ void moe_up_hm_body(const bf16* x, int b, int cnt, int c0, const u8* base, const bf16* sbase,
                                               long rb, long sb, int I, int r0, float gcap, float ucap, bf16* a,
                                               const int* pairs, unsigned char* sm) {
    const int w = threadIdx.x / 32, wm = w / 4, wn = w % 4, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    auto rowof = [&](int r) -> long {            // block-local weight row r (0..255) -> row of w13
        int q = r / 64, j = r % 64;
        return j < 32 ? r0 + 32 * q + j : I + r0 + 32 * q + j - 32;
    };
    float acc[4][8][4] = {};
    const int mlim = max(0, min(4, (cnt - c0 - wm * 64 + 15) / 16));
    hm_tile<BITS, true>(
        H,
        [&](int i) -> const bf16* { return c0 + i < cnt ? x + (long)(pairs[b + c0 + i] / 8) * H : (const bf16*)0; },
        [&](int r) -> const u8* { return base + rowof(r) * rb; },
        [&](int r) -> const bf16* { return sbase + rowof(r) * sb; }, sm, acc, mlim);
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        if (mt >= mlim) break;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = c0 + wm * 64 + mt * 16 + g + (e >> 1) * 8;
            if (row >= cnt) continue;
            long ob = (long)pairs[b + row] * I;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                int col = r0 + 32 * wn + nt * 8 + 2 * t + (e & 1);
                float gg = rbf(acc[mt][nt][e]), u = rbf(acc[mt][nt + 4][e]);
                a[ob + (BITS == 2 ? p16(col) : p8(col))] = tobf((tanhf(gg / gcap) * gcap) * sigm(gg) * (tanhf(u / ucap) * ucap));
            }
        }
    }
}
// Tiles of a prompt's experts: (expert, 128-token slice) in expert order, nb weight-row blocks each (nb fastest).
// Persistent blocks take tiles blockIdx.x, + gridDim.x, ...; *mbs (shared) gets each expert's first slice.
__device__ __forceinline__ int hm_tiles(const int* offs, int ne, int* mbs) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < ne; e++) { mbs[e] = acc; acc += (offs[e + 1] - offs[e] + 127) / 128; }
        mbs[ne] = acc;
    }
    __syncthreads();
    return mbs[ne];
}
__device__ __forceinline__ int hm_expert(const int* mbs, int ne, int m) {   // the expert of global slice m
    int lo = 0, hi = ne - 1;
    while (lo < hi) { int mid = (lo + hi + 1) / 2; if (mbs[mid] <= m) lo = mid; else hi = mid - 1; }
    return lo;
}
// moe_up_hm: grid (persistent blocks), block 256; ne experts (pairs grouped by moe_sort).
extern "C" __global__ void __launch_bounds__(256, 1) moe_up_hm(const bf16* x, const bf16* x16, const int* offs, const int* pairs, int np, Part P,
                                                              Part E, int I, float gcap, float ucap, bf16* a, int ne, const u8* p4) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    __shared__ int mbs[132];
    const int nb = I / 128, total = hm_tiles(offs, ne, mbs) * nb;
    for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
        int m = tile / nb, e = hm_expert(mbs, ne, m);
        int b = offs[e], cnt = offs[e + 1] - b, c0 = (m - mbs[e]) * 128;
        bool p = e < np;
        int le = p ? e : e - np, bits = p ? 3 : 2;
        const Part& Q = p ? P : E;
        long rb = (long)H / 8 * bits, sb = H / 64;
        const u8* base = Q.w13 + (long)le * 2 * I * rb;
        const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
        int r0 = (tile % nb) * 128;
        if (p && p4) moe_up_hm_body<4>(x, b, cnt, c0, p4 + (long)le * 2 * I * (H / 2), sbase, H / 2, sb, I, r0, gcap, ucap, a, pairs, smraw);
        else if (p) moe_up_hm_body<3>(x, b, cnt, c0, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, smraw);
        else moe_up_hm_body<2>(x16, b, cnt, c0, base, sbase, rb, sb, I, r0, gcap, ucap, a, pairs, smraw);
    }
}

// Down: 256 output rows per block, bf16 pairs. grid (H / 256, n, ceil(T / 128)).
template <int BITS>
__device__ __forceinline__ void moe_down_hm_body(const bf16* a, int b, int cnt, int c0, const u8* base, const bf16* sbase,
                                                 long rb, long sb, int I, int r0, bf16* ypair, const int* pairs,
                                                 unsigned char* sm) {
    const int w = threadIdx.x / 32, wm = w / 4, wn = w % 4, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    float acc[4][8][4] = {};
    const int mlim = max(0, min(4, (cnt - c0 - wm * 64 + 15) / 16));
    hm_tile<BITS, false>(
        I,
        [&](int i) -> const bf16* { return c0 + i < cnt ? a + (long)pairs[b + c0 + i] * I : (const bf16*)0; },
        [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
        [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm, acc, mlim);
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        if (mt >= mlim) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int row = c0 + wm * 64 + mt * 16 + g + hh * 8;
            if (row >= cnt) continue;
            bf16* yr = ypair + (long)pairs[b + row] * H + r0 + 64 * wn;
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
                *(unsigned*)(yr + nt * 8 + 2 * t) = pack2h(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
        }
    }
}
// moe_down_hm: grid (persistent blocks), block 256.
extern "C" __global__ void __launch_bounds__(256, 1) moe_down_hm(const bf16* a, const int* offs, const int* pairs, int np, Part P,
                                                                Part E, int I, bf16* ypair, int ne, const u8* p4) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    __shared__ int mbs[132];
    const int nb = H / 256, total = hm_tiles(offs, ne, mbs) * nb;
    for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
        int m = tile / nb, e = hm_expert(mbs, ne, m);
        int b = offs[e], cnt = offs[e + 1] - b, c0 = (m - mbs[e]) * 128;
        bool p = e < np;
        int le = p ? e : e - np, bits = p ? 3 : 2;
        const Part& Q = p ? P : E;
        long rb = (long)I / 8 * bits, sb = I / 64;
        int r0 = (tile % nb) * 256;
        const u8* base = Q.w2 + (long)le * H * rb;
        const bf16* sbase = Q.s2 + (long)le * H * sb;
        if (p && p4) moe_down_hm_body<4>(a, b, cnt, c0, p4 + (long)le * H * (I / 2), sbase, I / 2, sb, I, r0, ypair, pairs, smraw);
        else if (p) moe_down_hm_body<3>(a, b, cnt, c0, base, sbase, rb, sb, I, r0, ypair, pairs, smraw);
        else moe_down_hm_body<2>(a, b, cnt, c0, base, sbase, rb, sb, I, r0, ypair, pairs, smraw);
    }
}

// ---------------------------------------------------------------------------
// Dense 4-bit matrices (group 32) of a prompt in Humming-style tiles: 128 tokens x 256 rows per block, warps 2 x 4 of
// 64 x 64; per 64-k stage, cp.async brings the 128 input rows (bf16, P8 order), each weight row's 32 bytes (rows
// 48 bytes apart in shared memory: no bank conflicts) and its 2 scales. Rows past n read row n - 1 (dropped).
#define HMD_BW 48
#define HMD_A (3 * 128 * LDS * 2)                 // 55296
#define HMD_B (3 * 256 * HMD_BW)                  // 36864
#define HMD_SMEM (HMD_A + HMD_B + 3 * 256 * 4)    // 95232 (nvidia/mod.rs HMD_SMEM)
template <typename XR, typename WR, typename SR>
__device__ __forceinline__ void hmd_tile(int K, XR xrow, WR wrow, SR srow, unsigned char* sm, float acc[4][8][4], int mlim) {
    const int tid = threadIdx.x, lane = tid % 32, w = tid / 32, wm = w / 4, wn = w % 4, g = lane / 4, t = lane % 4;
    bf16* As = (bf16*)sm;
    unsigned char* Bs = sm + HMD_A;
    unsigned* Ss = (unsigned*)(sm + HMD_A + HMD_B);
    const bf16* xp[4];
#pragma unroll
    for (int c = 0; c < 4; c++) xp[c] = xrow((tid + 256 * c) / 8);
    const u8* wp[4];
#pragma unroll
    for (int q = 0; q < 4; q++) wp[q] = wrow((tid + 256 * q) / 4);
    const bf16* sp = srow(tid);
    auto issue = [&](int k0, int buf) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int e = tid + 256 * c, row = e / 8, c8 = e % 8;
            cp16(As + ((long)buf * 128 + row) * LDS + c8 * 8, xp[c] ? (const void*)(xp[c] + k0 + c8 * 8) : (const void*)wp[0], xp[c] != 0);
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            int u = tid + 256 * q, row = u / 4, part = u % 4;
            cp8(Bs + ((long)buf * 256 + row) * HMD_BW + 8 * part, wp[q] + k0 / 2 + 8 * part, true);
        }
        cp4(Ss + buf * 256 + tid, sp + k0 / 32, true);
    };
    issue(0, 0);
    cp_commit();
    if (TK < K) issue(TK, 1);
    cp_commit();
    cp_wait1();
    __syncthreads();
    const int lr = (lane % 8) + ((lane / 8) % 2) * 8, lc = (lane / 16) * 8;
    const int rbase = wn * 64 + g;
    unsigned raw[8][4];
    auto lds_raw = [&](int buf, int h) {
#pragma unroll
        for (int nt = 0; nt < 8; nt++) bq_load<4>(Bs + ((long)buf * 256 + rbase + 8 * nt) * HMD_BW, 32 * h, raw[nt]);
    };
    lds_raw(0, 0);
    const int nsteps = K / TK;
    for (int s = 0; s < nsteps; s++) {
        const int buf = s % 3;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned wd[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                unsigned sw = Ss[buf * 256 + rbase + 8 * nt];
                unsigned sb = h ? (sw >> 16) : (sw & 0xffffu);
                unsigned s2 = sb | (sb << 16);
                bq_words<4>(raw[nt], t, wd[nt]);
#pragma unroll
                for (int c = 0; c < 4; c++) wd[nt][c] = bf2_mul(wd[nt][c], s2);
            }
            if (h == 0) {
                lds_raw(buf, 1);
            } else if (s + 1 < nsteps) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                if (s + 2 < nsteps) issue((s + 2) * TK, (s + 2) % 3);
                cp_commit();
                lds_raw((s + 1) % 3, 0);
            }
#pragma unroll
            for (int k2 = 0; k2 < 2; k2++) {
                const int kk = 2 * h + k2;
#pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    if (mt >= mlim) break;
                    unsigned a0, a1, a2, a3;
                    ldm_x4(As + ((long)buf * 128 + wm * 64 + mt * 16 + lr) * LDS + kk * 16 + lc, a0, a1, a2, a3);
#pragma unroll
                    for (int nt = 0; nt < 8; nt++) mma16816(acc[mt][nt], a0, a1, a2, a3, wd[nt][2 * k2], wd[nt][2 * k2 + 1]);
                }
            }
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void hmd_store(float acc[4][8][4], float* y, int ldy, int t0, int T, int col0, int n, int mlim) {
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, wm = w / 4, wn = w % 4, g = lane / 4, t = lane % 4;
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        if (mt >= mlim) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            int row = t0 + wm * 64 + mt * 16 + g + hh * 8;
            if (row >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                int c = col0 + wn * 64 + nt * 8 + 2 * t;
                if (c + 1 < n) *(float2*)(y + (long)row * ldy + c) = make_float2(rbf(acc[mt][nt][2 * hh]), rbf(acc[mt][nt][2 * hh + 1]));
                else if (c < n) y[(long)row * ldy + c] = rbf(acc[mt][nt][2 * hh]);
            }
        }
    }
}
// q4seg_hm: grid (sum over segments of ceil(n / 256), ceil(T / 128)), block 256.
extern "C" __global__ void __launch_bounds__(256, 1) q4seg_hm(Segs S, int T) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& gs = S.s[i];
    const int t0 = blockIdx.y * 128, col0 = b * 256, wm = threadIdx.x / 32 / 4;
    const int mlim = max(0, min(4, (T - t0 - wm * 64 + 15) / 16));
    float acc[4][8][4] = {};
    hmd_tile(
        H,
        [&](int r) -> const bf16* { return t0 + r < T ? (const bf16*)gs.x + (long)(t0 + r) * H : (const bf16*)0; },
        [&](int j) -> const u8* { return gs.codes + (long)min(col0 + j, gs.n - 1) * (H / 2); },
        [&](int j) -> const bf16* { return gs.scale + (long)min(col0 + j, gs.n - 1) * (H / 32); }, smraw, acc, mlim);
    hmd_store(acc, gs.y, gs.n, t0, T, col0, gs.n, mlim);
}
// q4mm_hm: grid (ceil(N / 256), ceil(T / 128)), block 256.
extern "C" __global__ void __launch_bounds__(256, 1) q4mm_hm(const bf16* x, int ldx, const u8* codes, const bf16* scale, int N, int K,
                                                            float* y, int ldy, int T) { pdl_start();
    extern __shared__ __align__(16) unsigned char smraw[];
    const int t0 = blockIdx.y * 128, col0 = blockIdx.x * 256, wm = threadIdx.x / 32 / 4;
    const int mlim = max(0, min(4, (T - t0 - wm * 64 + 15) / 16));
    float acc[4][8][4] = {};
    hmd_tile(
        K,
        [&](int r) -> const bf16* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const bf16*)0; },
        [&](int j) -> const u8* { return codes + (long)min(col0 + j, N - 1) * (K / 2); },
        [&](int j) -> const bf16* { return scale + (long)min(col0 + j, N - 1) * (K / 32); }, smraw, acc, mlim);
    hmd_store(acc, y, ldy, t0, T, col0, N, mlim);
}

// ---------------------------------------------------------------------------
// Helpers of the Humming path (nvidia/humming.rs).
// Scales [n][N][G] -> Humming's [n][G][N] with an 8 x 8 transpose in each 64-column block. grid ceil(n G N / 256).
extern "C" __global__ void hum_scales(const bf16* in, bf16* out, int n, int N, int G) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)n * G * N) return;
    long e = idx / ((long)G * N);
    int r = (int)(idx % ((long)G * N)), g = r / N, c = r % N, a = c / 64, i = (c % 64) / 8, j = c % 8;
    out[idx] = in[((long)e * N + 64 * a + 8 * j + i) * G + g];
}
// Humming's sorted ids for the two parts (P: experts < np, E: the rest) from moe_sort's offs / pairs: each expert's
// pairs padded to whole bm-row blocks (bm: the GEMM's block rows, 128 / 96 / 64; pads: T * 8), one part-local expert
// id per block, the padded total. sorted [2][cap], eids [2][cap / bm], ntp [2]. grid 1, block 1024.
extern "C" __global__ void hum_align(const int* offs, const int* pairs, int np, int n, int T, int cap, unsigned* sorted,
                                     unsigned* eids, unsigned* ntp, int bm) { pdl_start();
    __shared__ int base[132];
    if (threadIdx.x == 0) {
        for (int q = 0; q < 2; q++) {
            int acc = 0;
            for (int e = q ? np : 0; e < (q ? n : np); e++) { base[e] = acc; acc += (offs[e + 1] - offs[e] + bm - 1) / bm * bm; }
            ntp[q] = acc;
        }
    }
    __syncthreads();
    for (int e = 0; e < n; e++) {
        int q = e >= np, cnt = offs[e + 1] - offs[e], padded = (cnt + bm - 1) / bm * bm;
        unsigned* so = sorted + (long)q * cap;
        for (int r = threadIdx.x; r < padded; r += blockDim.x) {
            int pos = base[e] + r;
            so[pos] = r < cnt ? (unsigned)pairs[offs[e] + r] : (unsigned)(T * 8);
            if (r % bm == 0) eids[(long)q * (cap / bm) + pos / bm] = e - (q ? np : 0);
        }
    }
}
// hum_align over blocks: block e (an expert) finds its padded base in its part by a warp sum, fills its sorted ids and
// block expert ids; the last expert of a part writes the part's padded total (block 0 writes 0 for an empty part).
// grid n, block 256.
extern "C" __global__ void hum_align_b(const int* offs, const int* pairs, int np, int n, int T, int cap, unsigned* sorted,
                                       unsigned* eids, unsigned* ntp, int bm) { pdl_start();
    __shared__ int sb;
    int e = blockIdx.x, q = e >= np, f0 = q ? np : 0;
    int cnt = offs[e + 1] - offs[e], padded = (cnt + bm - 1) / bm * bm;
    if (threadIdx.x < 32) {
        int acc = 0;
        for (int f = f0 + threadIdx.x; f < e; f += 32) acc += (offs[f + 1] - offs[f] + bm - 1) / bm * bm;
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (threadIdx.x == 0) {
            sb = acc;
            if (e == (q ? n - 1 : np - 1)) ntp[q] = acc + padded;
            if (e == 0 && np == 0) ntp[0] = 0;
            if (e == 0 && n == np) ntp[1] = 0;
        }
    }
    __syncthreads();
    unsigned* so = sorted + (long)q * cap;
    for (int r = threadIdx.x; r < padded; r += blockDim.x) {
        int pos = sb + r;
        so[pos] = r < cnt ? (unsigned)pairs[offs[e] + r] : (unsigned)(T * 8);
        if (r % bm == 0) eids[(long)q * (cap / bm) + pos / bm] = e - f0;
    }
}
// SwiGLU of Humming's gate_up rows (gate columns, then up) into bf16 activations. grid ceil(rows I / 256).
// pidx != 0: only pairs of the first np experts (pidx[pair] < np; the others are not Humming's).
extern "C" __global__ void hum_act(const bf16* gu, bf16* a, int rows, int I, float gcap, float ucap, const int* pidx, int np) { pdl_start();
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)rows * I) return;
    long r = idx / I;
    if (pidx && pidx[r] >= np) return;
    int j = (int)(idx % I);
    float g = bf(gu[r * 2 * I + j]), u = bf(gu[r * 2 * I + I + j]);
    a[idx] = tobf((tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap));
}
// f32 -> bf16 (n values, a multiple of 4). grid ceil(n / 1024), block 256.
extern "C" __global__ void hum_bf16(const float* x, bf16* y, long n) { pdl_start();
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    float4 v = *(const float4*)(x + i);
    *(uint2*)(y + i) = make_uint2(pack2h(v.x, v.y), pack2h(v.z, v.w));
}

// ---------------------------------------------------------------------------
// DFlash2 draft (draft.rs): 5 bidirectional layers over blocks of DB rows [anchor, mask x 7], reading the target's
// features of earlier positions as keys / values. Activations f32 holding bf16 values where the reference rounds.
#define DNH 32
#define DNKV 8
#define DHD 128
#define DB 8
#define DWIN 2047
#define DRANK 256
#define DTOP 16
#define DLAYERS 5

// y[t, n] = bf16(x[t] . w[n]) for T rows of x (f32, or bf16 when xbf; row stride ldx), w bf16 [N, K], K % 256 == 0.
// grid (ceil(N / 16), ceil(T / 8), ks), block 256: warp w makes columns (blockIdx.x * 8 + w) * 2 + {0, 1} for 8 rows,
// each lane 8 consecutive K values per 256 (the rows' x in registers, each weight read once). ks > 1: K split over
// blockIdx.z, partial sums to part [ks, T, N] (df_mmr rounds their sum).
extern "C" __global__ void df_mm(const void* x, int xbf, int ldx, const bf16* w, int N, int K, float* y, int ldy, int T,
                                 float* part) {
    pdl_start();
    int wid = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int n0 = (blockIdx.x * 8 + wid) * 2;
    if (n0 >= N) return;
    int t0 = blockIdx.y * 8, nt = min(8, T - t0);
    int ks = gridDim.z, kc = K / 256, c0 = blockIdx.z * kc / ks, c1 = (blockIdx.z + 1) * kc / ks;
    float acc[2][8];
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
        for (int r = 0; r < 8; r++) acc[o][r] = 0.f;
    for (int c = c0; c < c1; c++) {
        int k = c * 256 + lane * 8;
        uint4 wv[2];
#pragma unroll
        for (int o = 0; o < 2; o++)
            if (n0 + o < N) wv[o] = __ldg((const uint4*)(w + (long)(n0 + o) * K + k));
        float xr[8][8];
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if (r < nt) {
                long off = (long)(t0 + r) * ldx + k;
                if (xbf) {
                    uint4 u = *(const uint4*)((const bf16*)x + off);
                    const bf16* ub = (const bf16*)&u;
#pragma unroll
                    for (int j = 0; j < 8; j++) xr[r][j] = bf(ub[j]);
                } else {
                    float4 f0 = *(const float4*)((const float*)x + off), f1 = *(const float4*)((const float*)x + off + 4);
                    xr[r][0] = f0.x; xr[r][1] = f0.y; xr[r][2] = f0.z; xr[r][3] = f0.w;
                    xr[r][4] = f1.x; xr[r][5] = f1.y; xr[r][6] = f1.z; xr[r][7] = f1.w;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) xr[r][j] = 0.f;
            }
        }
#pragma unroll
        for (int o = 0; o < 2; o++) {
            if (n0 + o >= N) continue;
            const bf16* wb = (const bf16*)&wv[o];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float wf = bf(wb[j]);
#pragma unroll
                for (int r = 0; r < 8; r++) acc[o][r] += wf * xr[r][j];
            }
        }
    }
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float v = warp_sum(acc[o][r]);
            if (lane == 0 && n0 + o < N && r < nt) {
                if (ks == 1) y[(long)(t0 + r) * ldy + n0 + o] = rbf(v);
                else part[((long)blockIdx.z * T + t0 + r) * N + n0 + o] = v;
            }
        }
}
// y[t, n] = bf16(sum over ks of part[z, t, n]). grid ceil(N * T / 256), block 256.
extern "C" __global__ void df_mmr(const float* part, int ks, int N, int T, float* y, int ldy) {
    pdl_start();
    long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long)N * T) return;
    long t = i / N, n = i % N;
    float v = 0.f;
    for (int z = 0; z < ks; z++) v += part[((long)z * T + t) * N + n];
    y[t * ldy + n] = rbf(v);
}

// df_mm on tensor cores for many rows: y[t, n] = bf16(x[t] . w[n]), the same arguments (K % 32 == 0). Block tile
// 64 rows x 128 columns, 8 warps of 32 x 32 (2 x 4 mma m16n8k16 per 16 of K), K in steps of 32 through a 3-stage
// pipeline: w rows by cp.async, x rows (f32: loaded to registers during the step before and stored as bf16 after
// it; bf16: cp.async). grid (ceil(N / 128), ceil(T / 64), ks); ks > 1 as df_mm (partial sums, df_mmr).
#define DMT_M 64
#define DMT_N 128
#define DMT_K 32
#define DMT_L (DMT_K + 8)
template <bool XBF>
__device__ __forceinline__ void df_mmt_body(const void* x, int ldx, const bf16* w, int N, int K, float* y, int ldy,
                                            int T, float* part, bf16 (*As)[DMT_M][DMT_L], bf16 (*Bs)[DMT_N][DMT_L]) {
    const int tid = threadIdx.x, lane = tid % WARP, wid = tid / WARP, wm = wid / 4, wn = wid % 4;
    const int n0 = blockIdx.x * DMT_N, t0 = blockIdx.y * DMT_M;
    const int nk = K / DMT_K, ks = gridDim.z;
    const int c0 = blockIdx.z * nk / ks, c1 = (blockIdx.z + 1) * nk / ks, cn = c1 - c0;
    float4 ar[2];
    auto loadB = [&](int c, int st) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * 256, r = idx / 4, ch = idx % 4;
            bool ok = n0 + r < N;
            cp16(&Bs[st][r][ch * 8], w + (long)(ok ? n0 + r : 0) * K + c * DMT_K + ch * 8, ok);
        }
    };
    auto loadA = [&](int c, int st) {
        if (XBF) {
            int r = tid / 4, ch = tid % 4;
            bool ok = t0 + r < T;
            cp16(&As[st][r][ch * 8], (const bf16*)x + (long)(ok ? t0 + r : 0) * ldx + c * DMT_K + ch * 8, ok);
        } else {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int idx = tid + i * 256, r = idx / 8, ch = idx % 8;
                ar[i] = t0 + r < T ? *(const float4*)((const float*)x + (long)(t0 + r) * ldx + c * DMT_K + ch * 4)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto storeA = [&](int st) {
        if (!XBF) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int idx = tid + i * 256, r = idx / 8, ch = idx % 8;
                *(uint2*)&As[st][r][ch * 4] = make_uint2(pack2(ar[i].x, ar[i].y), pack2(ar[i].z, ar[i].w));
            }
        }
    };
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[a][b][e] = 0.f;
    pdl_start();
#pragma unroll
    for (int s = 0; s < 2; s++) {
        if (s < cn) {
            loadB(c0 + s, s);
            loadA(c0 + s, s);
            storeA(s);
        }
        cp_commit();
    }
    for (int i = 0; i < cn; i++) {
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const bool more = i + 2 < cn;
        if (more) {
            loadB(c0 + i + 2, (i + 2) % 3);
            loadA(c0 + i + 2, (i + 2) % 3);
        }
        cp_commit();
        const int st = i % 3;
#pragma unroll
        for (int kk = 0; kk < DMT_K; kk += 16) {
            unsigned a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
                ldm_x4(&As[st][wm * 32 + mt * 16 + (lane % 16)][kk + (lane / 16) * 8], a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
#pragma unroll
            for (int np = 0; np < 2; np++)
                ldm_x4(&Bs[st][wn * 32 + np * 16 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8],
                       b[np][0], b[np][1], b[np][2], b[np][3]);
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
                    mma16816(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[nt / 2][(nt % 2) * 2],
                             b[nt / 2][(nt % 2) * 2 + 1]);
        }
        if (more) storeA((i + 2) % 3);
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int t = t0 + wm * 32 + mt * 16 + lane / 4 + (e / 2) * 8, n = n0 + wn * 32 + nt * 8 + (lane % 4) * 2 + e % 2;
                if (t >= T || n >= N) continue;
                if (ks == 1) y[(long)t * ldy + n] = rbf(acc[mt][nt][e]);
                else part[((long)blockIdx.z * T + t) * N + n] = acc[mt][nt][e];
            }
}
extern "C" __global__ void __launch_bounds__(256) df_mmt(const void* x, int xbf, int ldx, const bf16* w, int N, int K,
                                                         float* y, int ldy, int T, float* part) {
    __shared__ __align__(16) bf16 As[3][DMT_M][DMT_L];
    __shared__ __align__(16) bf16 Bs[3][DMT_N][DMT_L];
    if (xbf) df_mmt_body<true>(x, ldx, w, N, K, y, ldy, T, part, As, Bs);
    else df_mmt_body<false>(x, ldx, w, N, K, y, ldy, T, part, As, Bs);
}

// s = x (mode 0) or x + res (mode 1); res = bf16(s); out = bf16(rms(s) * w). grid T, block 256.
extern "C" __global__ void df_rms(const float* x, float* res, const bf16* w, float* out, int mode) {
    pdl_start();
    __shared__ float red[32];
    long t = blockIdx.x;
    float v[H / 256];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        int i = threadIdx.x + j * 256;
        float s = x[t * H + i];
        if (mode) s += res[t * H + i];
        v[j] = s;
        ss += s * s;
    }
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        int i = threadIdx.x + j * 256;
        res[t * H + i] = rbf(v[j]);
        out[t * H + i] = rbf(v[j] * r * bf(w[i]));
    }
}

// Two-tap grouped dynamic convolution within blocks of DB rows: out[t, c] = bf16((b0[c] + coef[t, side, 0, c/16]) * x[t, c]
// + (b1[c] + coef[t, side, 1, c/16]) * x[t-1, c]), x[t-1] = 0 on a block's first row. coef [T, 2, 2, 144] (bf16 values),
// base: the side's [2 taps][H]. grid (H / 256, T), block 256.
extern "C" __global__ void df_conv(const float* x, const float* coef, int side, const bf16* base, float* out) {
    pdl_start();
    int c = blockIdx.x * 256 + threadIdx.x;
    long t = blockIdx.y;
    int g = c / 16;
    const float* cf = coef + t * 576 + side * 288;
    float a0 = bf(base[c]) + cf[g], a1 = bf(base[H + c]) + cf[144 + g];
    float y = a0 * x[t * H + c];
    if (t % DB) y += a1 * x[(t - 1) * H + c];
    out[t * H + c] = rbf(y);
}

// Per-head RMS norm, then NeoX rotary (theta 10000, all 128 dims) at pos[t], of q [T, 32, 128] (q != 0) and k [T, 8, 128],
// in place. grid (T, 40), block 128: head h < 32 is a q head, else k head h - 32.
extern "C" __global__ void df_qk(float* q, float* k, const bf16* qn, const bf16* kn, const int* pos) {
    pdl_start();
    __shared__ float red[32];
    __shared__ float hv[DHD];
    int hh = blockIdx.y, d = threadIdx.x;
    long t = blockIdx.x;
    float* p;
    const bf16* w;
    if (hh < DNH) {
        if (!q) return;
        p = q + (t * DNH + hh) * DHD;
        w = qn;
    } else {
        p = k + (t * DNKV + hh - DNH) * DHD;
        w = kn;
    }
    float v = p[d];
    float ss = block_sum(v * v, red);
    hv[d] = rbf(v * rsqrtf(ss / DHD + EPS) * bf(w[d]));
    __syncthreads();
    int i = d % 64;
    float inv = 1.f / powf(10000.f, (float)(2 * i) / DHD);
    float f = (float)pos[t] * inv;
    float cs = cosf(f), sn = sinf(f);
    float o = d < 64 ? hv[d] * cs - hv[d + 64] * sn : hv[d] * cs + hv[d - 64] * sn;
    p[d] = rbf(o);
}

// k, v rows [T, 1024] -> ring[slot][layer][pos % R][1024] (bf16). grid T, block 256.
extern "C" __global__ void df_kv_put(const float* k, const float* v, bf16* rk, bf16* rv, const int* slots, const int* pos,
                                     int layer, int R) {
    pdl_start();
    long t = blockIdx.x;
    long o = (((long)slots[t] * DLAYERS + layer) * R + pos[t] % R) * (DNKV * DHD);
    for (int i = threadIdx.x; i < DNKV * DHD; i += blockDim.x) {
        rk[o + i] = tobf(k[t * DNKV * DHD + i]);
        rv[o + i] = tobf(v[t * DNKV * DHD + i]);
    }
}

// Draft attention of B blocks: row j of block b (position P_b + j) sees the slot's ring positions
// [max(0, P_b + j - DWIN), P_b) and the block's own DB keys (both ways). q [T, 32, 128], kb / vb [T, 8, 128],
// out [T, 4096] (bf16 values). grid (B, 32), block DB * DKS warps: warp (j, part) takes part of row j's keys, the
// parts merged at the end.
#define DKS 4
extern "C" __global__ void df_attend(const float* q, const float* kb, const float* vb, const bf16* rk, const bf16* rv,
                                     const int* bslot, const int* bpos, int layer, int R, float* out) {
    pdl_start();
    __shared__ float pm[DB][DKS], pl[DB][DKS], pa[DB][DKS][DHD];
    int b = blockIdx.x, h = blockIdx.y, wid = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int j = wid % DB, part = wid / DB;
    int kvh = h / (DNH / DNKV);
    long t = (long)b * DB + j;
    int P = bpos[b];
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; i++) qv[i] = q[(t * DNH + h) * DHD + lane * 4 + i];
    const float scale = rsqrtf((float)DHD);
    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    long base = ((long)bslot[b] * DLAYERS + layer) * R;
    int lo = max(0, P + j - DWIN), n = P - lo;
    int a0 = lo + part * n / DKS, a1 = lo + (part + 1) * n / DKS;
    for (int p = a0; p < a1; p++) {
        long o = (base + p % R) * (DNKV * DHD) + kvh * DHD + lane * 4;
        uint2 kk = *(const uint2*)(rk + o), vv = *(const uint2*)(rv + o);
        const bf16* kp = (const bf16*)&kk;
        const bf16* vp = (const bf16*)&vv;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) s += qv[i] * bf(kp[i]);
        s = warp_sum(s) * scale;
        float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
        l = l * c + e;
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] = acc[i] * c + e * bf(vp[i]);
        m = mn;
    }
    if (part == DKS - 1) {
        for (int r = 0; r < DB; r++) {
            long o = (((long)b * DB + r) * DNKV + kvh) * DHD + lane * 4;
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) s += qv[i] * kb[o + i];
            s = warp_sum(s) * scale;
            float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
            l = l * c + e;
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i] = acc[i] * c + e * vb[o + i];
            m = mn;
        }
    }
    if (lane == 0) { pm[j][part] = m; pl[j][part] = l; }
#pragma unroll
    for (int i = 0; i < 4; i++) pa[j][part][lane * 4 + i] = acc[i];
    __syncthreads();
    if (part) return;
    float M = pm[j][0];
    for (int k = 1; k < DKS; k++) M = fmaxf(M, pm[j][k]);
    float L = 0.f, A[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < DKS; k++) {
        float f = expf(pm[j][k] - M);
        L += pl[j][k] * f;
#pragma unroll
        for (int i = 0; i < 4; i++) A[i] += pa[j][k][lane * 4 + i] * f;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) out[t * DNH * DHD + h * DHD + lane * 4 + i] = rbf(A[i] / L);
}

// out = bf16(silu(g) * u), n values. grid ceil(n / 256), block 256.
extern "C" __global__ void df_swiglu(const float* g, const float* u, float* out, long n) {
    pdl_start();
    long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    out[i] = rbf(x / (1.f + expf(-x)) * u[i]);
}

__device__ __forceinline__ bool df_better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// The block's 16 best (value, id) pairs, best first, from n entries got by at(k) -> (value, id); writes them through
// put(r, id, value) on thread 0. blockDim.x a multiple of WARP, at most 1024.
template <typename At, typename Put>
__device__ void top16_block(int n, At at, Put put) {
    __shared__ float wv[32];
    __shared__ int wi[32];
    __shared__ int win;
    float lv[DTOP];
    int li[DTOP];
    for (int k = 0; k < DTOP; k++) { lv[k] = -__int_as_float(0x7f800000); li[k] = 0x7fffffff; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x;
        int id;
        at(i, x, id);
        if (df_better(x, id, lv[DTOP - 1], li[DTOP - 1])) {
            int k = DTOP - 1;
            while (k > 0 && df_better(x, id, lv[k - 1], li[k - 1])) { lv[k] = lv[k - 1]; li[k] = li[k - 1]; k--; }
            lv[k] = x;
            li[k] = id;
        }
    }
    int head = 0, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    for (int r = 0; r < DTOP; r++) {
        float bv = head < DTOP ? lv[head] : -__int_as_float(0x7f800000);
        int bi = head < DTOP ? li[head] : 0x7fffffff;
        for (int m = WARP / 2; m > 0; m >>= 1) {
            float ov = SHFL_XOR(bv, m);
            int oi = SHFL_XOR(bi, m);
            if (df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[w] = bv; wi[w] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int k = 1; k < (int)(blockDim.x / WARP); k++)
                if (df_better(wv[k], wi[k], bv, bi)) { bv = wv[k]; bi = wi[k]; }
            put(r, bi, bv);
            win = bi;
        }
        __syncthreads();
        if (head < DTOP && li[head] == win) head++;
        __syncthreads();
    }
}

// Top 16 of each row of z (V columns, stride ld), in two stages: chunk blockIdx.y of gridDim.y -> part [rows, nch, 16].
// grid (rows, nch), block 256.
extern "C" __global__ void df_top16(const float* z, int ld, int V, int* pids, float* pvals) {
    pdl_start();
    int nch = gridDim.y, len = (V + nch - 1) / nch, a = blockIdx.y * len, b = min(V, a + len);
    const float* zr = z + (long)blockIdx.x * ld;
    long o = ((long)blockIdx.x * nch + blockIdx.y) * DTOP;
    top16_block(max(b - a, 0), [&](int k, float& x, int& id) { id = a + k; x = zr[id]; },
                [&](int r, int id, float v) { pids[o + r] = id; pvals[o + r] = v; });
}
// Stage 2: the 16 best of each row's n partial candidates. grid rows, block 256.
extern "C" __global__ void df_top16m(const int* pids, const float* pvals, int n, int* ids, float* vals) {
    pdl_start();
    long o = (long)blockIdx.x * n;
    top16_block(n, [&](int k, float& x, int& id) { id = pids[o + k]; x = pvals[o + k]; },
                [&](int r, int id, float v) { ids[blockIdx.x * DTOP + r] = id; vals[blockIdx.x * DTOP + r] = v; });
}

// Selector scores. Block row e (0..6) of block b is draft row b * DB + 1 + e: z (bf16 values, [T, 256]), its candidates
// cand [T, 16] with unary vals; the predecessor of candidate slot e is the block's anchor (e = 0) or candidate p of
// row b * DB + e. S[b, e, p, c] = 30 tanh((u_c + bf16(sum_r bf16(A[pred][r] z[r]) B[cand_c][r])) / 30).
// grid B * 7, block 256 (p = tid / 16, c = tid % 16).
extern "C" __global__ void df_sel(const float* z, const int* cand, const float* vals, const int* anchor, const bf16* pcb,
                                  const bf16* scb, float* S) {
    pdl_start();
    int b = blockIdx.x / (DB - 1), e = blockIdx.x % (DB - 1), p = threadIdx.x / DTOP, c = threadIdx.x % DTOP;
    long row = (long)b * DB + 1 + e;
    long pred = e == 0 ? anchor[b] : cand[(row - 1) * DTOP + p];
    long cc = cand[row * DTOP + c];
    const bf16* A = pcb + pred * DRANK;
    const bf16* B = scb + cc * DRANK;
    const float* zr = z + row * DRANK;
    float s = 0.f;
    for (int r = 0; r < DRANK; r++) s += rbf(bf(A[r]) * zr[r]) * bf(B[r]);
    float x = vals[row * DTOP + c] + rbf(s);
    S[((long)blockIdx.x * DTOP + p) * DTOP + c] = 30.f * tanhf(x / 30.f);
}

// Per row r of z (V columns, stride ld): out[2 r] = max, out[2 r + 1] = sum exp((z - max) / T[r]) (T <= 0 counts as 1).
// grid rows, block 1024.
extern "C" __global__ void df_lse(const float* z, int ld, int V, const float* temps, float* out) {
    pdl_start();
    __shared__ float red[32];
    z += (long)blockIdx.x * ld;
    float temp = temps[blockIdx.x] > 0.f ? temps[blockIdx.x] : 1.f;
    float m = -__int_as_float(0x7f800000);
    for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, z[i]);
    m = block_max(m, red);
    float s = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += expf((z[i] - m) / temp);
    s = block_sum(s, red);
    if (threadIdx.x == 0) { out[2 * blockIdx.x] = m; out[2 * blockIdx.x + 1] = s; }
}

// out[i] = z[row(i) * ld + idx[i]] for n (row, id) pairs given as idx[2 i], idx[2 i + 1]. grid ceil(n / 256), block 256.
extern "C" __global__ void df_gather(const float* z, int ld, const int* idx, float* out, int n) {
    pdl_start();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = z[(long)idx[2 * i] * ld + idx[2 * i + 1]];
}

// Sample b (one block each): one token of row ip[0] of z (V columns, stride ld) by inverse CDF over exp((z - mx) / T),
// skipping the ip[1] ids at ip[2..]: the first index where the running sum passes thr (else the last counted one).
// ip = ex + b * (2 + DTOP), [mx, T, thr] = par[3 b ..]. grid n, block 1024; out[b] = token.
extern "C" __global__ void df_sample(const float* z, int ld, int V, const int* ex, const float* par, int* out) {
    pdl_start();
    __shared__ float part[1024];
    __shared__ int exs[DTOP];
    __shared__ int found;
    int tid = threadIdx.x;
    const int* ip = ex + blockIdx.x * (2 + DTOP);
    z += (long)ip[0] * ld;
    int nex = ip[1];
    float mx = par[3 * blockIdx.x], temp = par[3 * blockIdx.x + 1], thr = par[3 * blockIdx.x + 2];
    if (tid < nex) exs[tid] = ip[2 + tid];
    if (tid == 0) found = 0x7fffffff;
    __syncthreads();
    int len = (V + 1023) / 1024, a = tid * len, b = min(V, a + len);
    auto skip = [&](int i) { for (int k = 0; k < nex; k++) if (exs[k] == i) return true; return false; };
    float s = 0.f;
    for (int i = a; i < b; i++) if (!skip(i)) s += expf((z[i] - mx) / temp);
    part[tid] = s;
    __syncthreads();
    // inclusive scan (Hillis-Steele)
    for (int o = 1; o < 1024; o <<= 1) {
        float v = tid >= o ? part[tid - o] : 0.f;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
    }
    float before = tid ? part[tid - 1] : 0.f;
    if (before <= thr && part[tid] > thr) {
        float run = before;
        int pick = -1;
        for (int i = a; i < b; i++) {
            if (skip(i)) continue;
            run += expf((z[i] - mx) / temp);
            pick = i;
            if (run > thr) break;
        }
        atomicMin(&found, pick);
    }
    __syncthreads();
    if (tid == 0) {
        int r = found;
        if (r == 0x7fffffff) {
            r = V - 1;
            while (r > 0 && skip(r)) r--;
        }
        out[blockIdx.x] = r;
    }
}

// Target features for the draft: dst[t, which * H + c] = bf16(src[t, c]) (src f32 when f32src, else bf16). grid (H / 256, T).
extern "C" __global__ void df_feat(const void* src, int f32src, bf16* dst, int which) {
    pdl_start();
    int c = blockIdx.x * 256 + threadIdx.x;
    long t = blockIdx.y;
    dst[t * 4 * H + which * H + c] = f32src ? tobf(((const float*)src)[t * H + c]) : ((const bf16*)src)[t * H + c];
}

// dst row i = src row idx[i] (bf16 rows of w values). grid (ceil(w / 256), n), block 256.
extern "C" __global__ void df_rows(const bf16* src, int w, const int* idx, bf16* dst) {
    pdl_start();
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c < w) dst[(long)blockIdx.y * w + c] = src[(long)idx[blockIdx.y] * w + c];
}

// Speculative verify: each short-convolution state after the rows its conversation keeps. tab: (history, state, C,
// state stride) per convolution as 4 longs; history of conversation s: rows [s * 11, s * 11 + 11) of C values
// (the 3 state rows before the step, then the step's inputs); keep[s] rows kept (1..8): state = history rows keep..keep+2.
// grid (ceil(2304 / 128), nseg, ntab), block 128.
extern "C" __global__ void conv_commit(const long* tab, const int* slots, const int* keep) {
    pdl_start();
    const long* e = tab + 4 * blockIdx.z;
    int C = (int)e[2], c = blockIdx.x * 128 + threadIdx.x, s = blockIdx.y;
    if (c >= C) return;
    const float* hs = (const float*)e[0] + (long)s * 11 * C;
    float* st = (float*)e[1] + (long)slots[s] * e[3];
    int k = keep[s];
    float a = hs[(long)k * C + c], b = hs[(long)(k + 1) * C + c], d = hs[(long)(k + 2) * C + c];
    st[c] = a; st[C + c] = b; st[2 * C + c] = d;
}
