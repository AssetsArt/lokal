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
extern "C" __global__ void embed(const int* ids, const u8* codes, const bf16* scale, const bf16* norm_w, float* out) {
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
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[(long)t * H + i] = rbf(v[n++] * r * bf(norm_w[i]));
}

// RMS norm with optional weight, output rounded to bf16. grid T.
extern "C" __global__ void rms_w(const float* x, const bf16* w, float* out, int C) {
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
__device__ __forceinline__ void mix_body(const float* s0, const float* s1, const float* s2, const float* s3,
                                         const float* s4, const float* s5, int n, const float* q, int m, float* out,
                                         int T, const bf16* nw) {
    const int PER = 3, NT = 768, NS = 6, NA = NS + NS * NQ;
    __shared__ float part[NT / 32][NA];
    __shared__ float tot[NA];
    __shared__ float red[32];
    const float* st[NS] = {s0, s1, s2, s3, s4, s5};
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
            float x = i < n ? st[i][(long)t * H + threadIdx.x + k * NT] : 0.f;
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
            out[((long)j * T + t) * H + c] = nw ? rbf(o[k] * r * bf(nw[c])) : o[k];
        }
    }
}

// Variants by the number of queries, so only the needed reductions run.
extern "C" __global__ void mix(const float* s0, const float* s1, const float* s2, const float* s3,
                               const float* s4, const float* s5, int n, const float* q, int m, float* out, int T,
                               const bf16* nw) {
    if (m == 1) mix_body<1>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw);
    else if (m == 3) mix_body<3>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw);
    else mix_body<4>(s0, s1, s2, s3, s4, s5, n, q, m, out, T, nw);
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
extern "C" __global__ void gate_z(Gates G, int T) {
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
extern "C" __global__ void gate_out(Gates G, int T) {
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
extern "C" __global__ void gate_out8(Gates G, int T) {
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

// Up to 3 RMS norms with weights (output bf16). grid (T, n), block 768.
struct Norms {
    const float* x[3];
    const bf16* w[3];
    float* out[3];
};
extern "C" __global__ void rms3(Norms N) {
    __shared__ float red[32];
    int j = blockIdx.y;
    const float* xr = N.x[j] + (long)blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, red);
    float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) N.out[j][(long)blockIdx.x * H + i] = rbf(xr[i] * r * bf(N.w[j][i]));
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
                                float* y, int ldy, int mode, float cap, int T, int rpw) {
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
extern "C" __global__ void q4seg(Segs S, int T, int rpw) {
    extern __shared__ bf16 xs16[];
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    q4_rows(g.x, H, g.codes, g.scale, g.n, H, 32, g.y, g.n, 0, 0.f, T, b, xs16, rpw);
}

// Same with a bf16 matrix (attention sinks). mode 0 only.
extern "C" __global__ void bmv(const float* x, int ldx, const bf16* w, int N, int K, float* y, int ldy) {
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
                                   float* q, float* r) {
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
extern "C" __global__ void sconv(const float* x, const bf16* w, const float* dyn, float* state, float* out,
                                 int T, int C, int out_mode, const float* add, const float* wt) {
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
        if (add) {
            o = add[(long)t * C + c] + rbf(o);
            out[(long)t * C + c] = out_mode ? rbf(o) : o;
        } else {
            out[(long)t * C + c] = out_mode ? rbf(o) : o;
        }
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
    float* ck; float* cv; bf16* kc; bf16* vc; float* q; float* r; const int* posp;
    int ring; int full; float qclip; float rclip; float log_alpha; float log_floor;
};
extern "C" __global__ void attn_prep(AttnPrep A, int T) {
    __shared__ float red[32];
    int b = blockIdx.x, d = threadIdx.x;
    int pos0 = *A.posp;
    if (b < NH) {
        int h = b;
        for (int t = 0; t < T; t++) {
            float ls = 1.f;
            if (A.full) ls = 1.f + A.log_alpha * logf(fmaxf((float)(pos0 + t + 1) / A.log_floor, 1.f));
            float v = A.qraw[(long)t * NH * HD + h * HD + d] * bf(A.q_scale[h * HD + d]);
            float ss = block_sum(v * v, red);
            A.q[(long)t * NH * HD + h * HD + d] = rbf(v * fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls);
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
    bf16* cache = isv ? A.vc : A.kc;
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
        cache[(slot * NKV + h) * HD + d] = tobf(o * f);
        p0 = p1; p1 = p2; p2 = xc;
    }
    st[c] = p0; st[C + c] = p1; st[2 * C + c] = p2;
}

// ---------------------------------------------------------------------------
// Prompt reading: short convolutions with the tokens in parallel. Each output reads its 3 previous inputs
// (from the state before the chunk for the first tokens); the state is updated afterwards by conv_state.

__device__ __forceinline__ float prev_in(const float* x, const float* st, int t, int j, int c, int C) {
    // input of token t - j (j = 1..3); negative tokens come from the state (oldest first)
    int u = t - j;
    return u >= 0 ? x[(long)u * C + c] : st[(3 + u) * C + c];
}

// out[t, c] like sconv (static taps or dyn), out_mode / add as in sconv. grid (ceil(C/128), T), block 128.
extern "C" __global__ void sconv_par(const float* x, const bf16* w, const float* dyn, const float* state, float* out,
                                     int T, int C, int out_mode, const float* add) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float xc = x[(long)t * C + c];
    float p2 = prev_in(x, state, t, 1, c, C), p1 = prev_in(x, state, t, 2, c, C), p0 = prev_in(x, state, t, 3, c, C);
    float y;
    if (dyn) {
        const float* d = dyn + (long)t * NKV * 4 + (c / HD) * 4;
        y = xc * (bf(w[c]) + d[0]) + p2 * (bf(w[C + c]) + d[1]) + p1 * (bf(w[2 * C + c]) + d[2]) + p0 * (bf(w[3 * C + c]) + d[3]);
    } else {
        y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
    }
    float o = (y + xc) * (dyn ? rsqrtf(9.f) : rsqrtf(5.f));
    if (add) o = add[(long)t * C + c] + rbf(o);
    out[(long)t * C + c] = out_mode ? rbf(o) : o;
}

// state <- the last 3 inputs of [state, x_0..x_{T-1}]. grid ceil(C/128), block 128.
extern "C" __global__ void conv_state(const float* x, float* state, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; j++) v[j] = prev_in(x, state, T, 3 - j, c, C);
    for (int j = 0; j < 3; j++) state[j * C + c] = v[j];
}

// Attention inputs with the tokens in parallel (see attn_prep). grid (NH + 2 * NKV, T), block HD.
// The k/v convolution states are updated afterwards by conv_state.
struct AttnPrepP {
    const float* qraw; const float* rraw; const bf16* q_scale; const bf16* r_scale;
    const float* kraw; const float* vraw; const bf16* kw; const bf16* vw; const float* kdyn; const float* vdyn;
    float* ck; float* cv; bf16* kc; bf16* vc; float* q; float* r; const int* posp;
    int ring; int full; float qclip; float rclip; float log_alpha; float log_floor;
};
extern "C" __global__ void attn_prep_par(AttnPrepP A, int T) {
    __shared__ float red[32];
    int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    int pos0 = *A.posp;
    if (b < NH) {
        int h = b;
        float ls = 1.f;
        if (A.full) ls = 1.f + A.log_alpha * logf(fmaxf((float)(pos0 + t + 1) / A.log_floor, 1.f));
        float v = A.qraw[(long)t * NH * HD + h * HD + d] * bf(A.q_scale[h * HD + d]);
        float ss = block_sum(v * v, red);
        A.q[(long)t * NH * HD + h * HD + d] = rbf(v * fminf(A.qclip / (sqrtf(ss) + 1e-6f), 1.f) * ls);
        float rv = d < DREL ? A.rraw[(long)t * NH * DREL + h * DREL + d] * bf(A.r_scale[h * DREL + d]) : 0.f;
        float rs = block_sum(rv * rv, red);
        if (d < DREL) A.r[(long)t * NH * DREL + h * DREL + d] = rbf(rv * fminf(A.rclip / (sqrtf(rs) + 1e-6f), 1.f) * ls);
        return;
    }
    int isv = (b - NH) / NKV, h = (b - NH) % NKV;
    int c = h * HD + d;
    const int C = NKV * HD;
    const float* x = isv ? A.vraw : A.kraw;
    const bf16* w = isv ? A.vw : A.kw;
    const float* dyn = isv ? A.vdyn : A.kdyn;
    const float* st = isv ? A.cv : A.ck;
    float xc = x[(long)t * C + c];
    float p2 = prev_in(x, st, t, 1, c, C), p1 = prev_in(x, st, t, 2, c, C), p0 = prev_in(x, st, t, 3, c, C);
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
    (isv ? A.vc : A.kc)[(slot * NKV + h) * HD + d] = tobf(o * f);
}

// After the k/v convolutions: k L2-clipped per head, v RMS-normed per head, both bf16 into the cache.
// slot(pos) = pos % ring. grid (T, 2 * NKV), block WARP.
extern "C" __global__ void kv_store(const float* k, const float* v, bf16* kc, bf16* vc, const int* posp, int ring, float qclip) {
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
extern "C" __global__ void attend(const float* q, const float* r, const bf16* proj, const float* hq, const bf16* sink_w,
                                  const float* gatev, const bf16* kc, const bf16* vc, const int* posp, int ring,
                                  int sliding, float* out) {
    const int DPL = HD / WARP;  // dims per lane
    __shared__ float bias[REL];
    __shared__ float rs[DREL];
    __shared__ float wm[32], wd[32];
    __shared__ float wo[32][HD];
    __shared__ float red[32];
    int pos0 = *posp;
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    int kvh = h / (NH / NKV);
    if (threadIdx.x < DREL) rs[threadIdx.x] = r[(long)t * NH * DREL + h * DREL + threadIdx.x];
    __syncthreads();
    for (int dist = threadIdx.x; dist < REL; dist += blockDim.x) {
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
    int pos = pos0 + t;
    int lo = sliding ? max(0, pos - (WIN - 1)) : 0;
    const float scale = rsqrtf((float)HD);
    float m = -1e30f, den = 0.f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; i++) acc[i] = 0.f;
    for (int p = lo + w; p <= pos; p += nw) {
        long base = ((long)(p % ring) * NKV + kvh) * HD + lane * DPL;
        float kv[DPL], vv[DPL];
        if (DPL == 4) {
            uint2 k2 = *(const uint2*)(kc + base);
            uint2 v2 = *(const uint2*)(vc + base);
            kv[0] = __uint_as_float(k2.x << 16); kv[1] = __uint_as_float(k2.x & 0xffff0000u);
            kv[2] = __uint_as_float(k2.y << 16); kv[3] = __uint_as_float(k2.y & 0xffff0000u);
            vv[0] = __uint_as_float(v2.x << 16); vv[1] = __uint_as_float(v2.x & 0xffff0000u);
            vv[2] = __uint_as_float(v2.y << 16); vv[3] = __uint_as_float(v2.y & 0xffff0000u);
        } else {
            for (int i = 0; i < DPL; i++) { kv[i] = bf(kc[base + i]); vv[i] = bf(vc[base + i]); }
        }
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
        out[oi] = rbf(rbf(o / D) * sigm(gatev[oi]));
    }
}

// Prompt reading: attention of 16 tokens of one query head per block, so each key and value is read once per
// 16 tokens (and once per query head). Keys in tiles of 64 in shared memory (K transposed so that lane = key reads
// without bank conflicts); online softmax per query row; same arithmetic as `attend` (relative bias, sink,
// output gate). grid (NH, ceil(T / 16)), block 256, dynamic shared memory 36 KB.
#define QT 16
#define KT 64
extern "C" __global__ void attend_tile(const float* q, const float* r, const bf16* proj, const float* hq,
                                       const bf16* sink_w, const float* gatev, const bf16* kc, const bf16* vc,
                                       const int* posp, int ring, int sliding, float* out, int T) {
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
                long base = ((long)(p % ring) * NKV + kvh) * HD + d8 * 8;
                kv = *(const uint4*)(kc + base);
                vv = *(const uint4*)(vc + base);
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
            out[oi] = rbf(rbf(acc[j][d] * f) * sigm(gatev[oi]));
        }
    }
}

// o * sigmoid(gate), rounded to bf16 (in place on o). n elements.
extern "C" __global__ void gate_mul(float* o, const float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = rbf(o[i] * sigm(g[i]));
}

// out = a + b, optionally rounded to bf16. n elements.
extern "C" __global__ void add(const float* a, const float* b, float* out, int n, int round) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = a[i] + b[i]; out[i] = round ? rbf(v) : v; }
}

// ---------------------------------------------------------------------------
// Experts of one layer. The kept experts are numbered 0..n-1: the first np are 3-bit, the rest 2-bit.

// Router scores sigmoid(x . router[e]) (router f32). grid (n, T), block 256.
extern "C" __global__ void router(const float* x, const float* rw, int n, float* scores) {
    __shared__ float red[32];
    int e = blockIdx.x, t = blockIdx.y;
    float d = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) d += x[(long)t * H + i] * rw[(long)e * H + i];
    d = block_sum(d, red);
    if (threadIdx.x == 0) scores[(long)t * n + e] = sigm(d);
}

// Top 8 of scores + bias; weights = scores / sum * route_scale. grid T, block WARP.
extern "C" __global__ void topk(const float* scores, const float* bias, int n, float route_scale, int* idx, float* wt) {
    int t = blockIdx.x, lane = threadIdx.x;
    const float* s = scores + (long)t * n;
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
                                  float* a) {
    int k = blockIdx.y, t = blockIdx.z;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 2;
    if (row >= I) return;
    int e = idx[t * 8 + k];
    bool p = e < np;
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
extern "C" __global__ void moe_down8(const float* a, const int* idx, int np, Part P, Part E, int I, float* y8) {
    int k = blockIdx.y, t = blockIdx.z;
    int row = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * 8;
    if (row >= H) return;
    int e = idx[t * 8 + k];
    bool p = e < np;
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
                                    float* out) {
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

// Groups the pairs: offs[e]..offs[e+1] index into pairs (= t * 8 + k). grid 1, block 1024. n <= 128.
extern "C" __global__ void moe_sort(const int* idx, int n, int T, int* offs, int* pairs) {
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
        for (int j = 0; j < nx; j++) {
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
                                    float gcap, float ucap, float* a) {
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
        for (int j = 0; j < nx; j++) {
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
                                      float* ypair) {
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
        for (int j = 0; j < nx; j++) {
            float y = rbf(warp_sum(acc[j]));
            if (threadIdx.x % WARP == 0) ypair[(long)pairs[b + c0 + j] * H + row] = y;
        }
    }
}

// out[t, i] = bf16(sum_k ypair[t*8+k, i] * wt[t*8+k]) in slot order. grid (ceil(H/256), T), block 256.
extern "C" __global__ void moe_sum(const float* ypair, const float* wt, float* out) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.f;
    for (int k = 0; k < 8; k++) acc += ypair[((long)t * 8 + k) * H + i] * wt[t * 8 + k];
    out[(long)t * H + i] = rbf(acc);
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
    if (bits == 4) return *(const uint4*)(row + kofs / 2);
    if (bits == 3) {
        const unsigned* p = (const unsigned*)(row + kofs * 3 / 8);
        return make_uint4(p[0], p[1], p[2], 0u);
    }
    uint2 w = *(const uint2*)(row + kofs / 4);
    return make_uint4(w.x, w.y, 0u, 0u);
}
__device__ __forceinline__ void decode32(int bits, uint4 raw, bf16* dst) {
    unsigned* d32 = (unsigned*)dst;
    if (bits == 4) {
        unsigned ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            unsigned b = ws[i / 4] >> ((i % 4) * 8);
            d32[i] = pack2((float)((int)(b & 15u) - 8), (float)((int)((b >> 4) & 15u) - 8));
        }
    } else if (bits == 3) {
        unsigned w0 = raw.x, w1 = raw.y, w2 = raw.z;
        unsigned u[4] = {w0 & 0xffffffu, (w0 >> 24) | ((w1 & 0xffffu) << 8), (w1 >> 16) | ((w2 & 0xffu) << 16), w2 >> 8};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                d32[j * 4 + i] = pack2((float)((int)((u[j] >> (6 * i)) & 7u) - 4), (float)((int)((u[j] >> (6 * i + 3)) & 7u) - 4));
    } else {
        unsigned ws[2] = {raw.x, raw.y};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            unsigned b = ws[i / 8] >> ((i % 8) * 4);
            d32[i] = pack2((float)((int)(b & 3u) - 2), (float)((int)((b >> 2) & 3u) - 2));
        }
    }
}

// The shared tile loop. xrow(i) gives the f32 input row of tile row i (0 = masked), wrow(j) the code row
// and srow(j) the scale row of tile row j. acc[mt][nt][4] accumulates the warp's 64 x 16 result.
template <typename XR, typename WR, typename SR>
__device__ __forceinline__ void tile_gemm(int bits, int group, int K, XR xrow, WR wrow, SR srow, bf16 (*Xs)[LDS],
                                          bf16 (*Ws)[LDS], float (*Ss)[4], float acc[4][2][4]) {
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    int r = tid / 2, half = tid % 2;
    const float* xr = xrow(r);
    const u8* wr = wrow(r);
    const bf16* sr = srow(r);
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
                for (int g = 0; g < 4; g++) if (g < gpk) sn[g] = bf(sr[k0 / group + g]);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
        unsigned* xd = (unsigned*)&Xs[r][half * 32];
        if (xr) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                xd[2 * i] = pack2(xn[i].x, xn[i].y);
                xd[2 * i + 1] = pack2(xn[i].z, xn[i].w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; i++) xd[i] = 0u;
        }
        if (wr) {
            decode32(bits, wn, &Ws[r][half * 32]);
            if (half == 0)
                for (int g = 0; g < gpk; g++) Ss[r][g] = sn[g];
        } else {
            unsigned* wd = (unsigned*)&Ws[r][half * 32];
#pragma unroll
            for (int i = 0; i < 16; i++) wd[i] = 0u;
            if (half == 0)
                for (int g = 0; g < gpk; g++) Ss[r][g] = 0.f;
        }
        if (k0 + TK < K) fetch(k0 + TK);
        __syncthreads();
        int ks_per_g = group / 16;
        for (int g = 0; g < gpk; g++) {
            float part[4][2][4];
#pragma unroll
            for (int a = 0; a < 4; a++)
#pragma unroll
                for (int b = 0; b < 2; b++)
#pragma unroll
                    for (int c = 0; c < 4; c++) part[a][b][c] = 0.f;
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
                for (int mt = 0; mt < 4; mt++) {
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
                for (int mt = 0; mt < 4; mt++) {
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

// The warp's results into a [TM][TN] f32 tile in shared memory.
__device__ __forceinline__ void store_tile(float acc[4][2][4], float (*Cs)[TN + 4]) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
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
union GemmSmem {
    struct {
        bf16 Xs[TM][LDS];
        bf16 Ws[TN][LDS];
        float Ss[TN][4];
    } in;
    float Cs[TM][TN + 4];
};

// Dense 4-bit matrices of several segments (as q4seg: K = H, group 32, bf16 outputs), T tokens.
// grid (sum over segments of ceil(n / TN), ceil(T / TM)), block 128.
extern "C" __global__ void __launch_bounds__(128, 3) q4seg_mma(Segs S, int T) {
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int b = blockIdx.x, i = 0;
    while (i < S.count - 1 && b >= S.s[i].blocks) { b -= S.s[i].blocks; i++; }
    const Seg& g = S.s[i];
    int n0 = b * TN, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm(
        4, 32, H,
        [&](int r) -> const float* { return t0 + r < T ? g.x + (long)(t0 + r) * H : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < g.n ? g.codes + (long)(n0 + r) * (H / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return g.scale + (long)(n0 + r) * (H / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < g.n) g.y[(long)(t0 + m) * g.n + n0 + n] = rbf(Cs[m][n]);
    }
}

// One dense 4-bit matrix with any K (multiple of 64) and group 32: y = bf16(x W^T). grid (ceil(N/TN), ceil(T/TM)).
extern "C" __global__ void __launch_bounds__(128, 3) q4mm(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K, float* y,
                                int ldy, int T) {
    __shared__ GemmSmem sm;
    float (*Cs)[TN + 4] = sm.Cs;
    int n0 = blockIdx.x * TN, t0 = blockIdx.y * TM;
    float acc[4][2][4] = {};
    tile_gemm(
        4, 32, K,
        [&](int r) -> const float* { return t0 + r < T ? x + (long)(t0 + r) * ldx : (const float*)0; },
        [&](int r) -> const u8* { return n0 + r < N ? codes + (long)(n0 + r) * (K / 2) : (const u8*)0; },
        [&](int r) -> const bf16* { return scale + (long)(n0 + r) * (K / 32); }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
    store_tile(acc, Cs);
    __syncthreads();
    for (int e = threadIdx.x; e < TM * TN; e += blockDim.x) {
        int m = e / TN, n = e % TN;
        if (t0 + m < T && n0 + n < N) y[(long)(t0 + m) * ldy + n0 + n] = rbf(Cs[m][n]);
    }
}

// Experts grouped (pairs sorted by expert, see moe_sort). Up: 32 gate rows and the matching 32 up rows per block,
// then the softcapped SwiGLU. grid (I / 32, n experts), block 128; token tiles looped inside.
extern "C" __global__ void __launch_bounds__(128, 3) moe_up_mma(const float* x, const int* offs, const int* pairs, int np, Part P, Part E, int I,
                                      float gcap, float ucap, float* a) {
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
        tile_gemm(
            bits, 64, H,
            [&](int r) -> const float* { return c0 + r < cnt ? x + (long)(pairs[b + c0 + r] / 8) * H : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r < 32 ? r0 + r : I + r0 + r - 32) * sb; },
            sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile(acc, Cs);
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
                                        float* ypair) {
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
        tile_gemm(
            bits, 64, I,
            [&](int r) -> const float* { return c0 + r < cnt ? a + (long)pairs[b + c0 + r] * I : (const float*)0; },
            [&](int r) -> const u8* { return base + (long)(r0 + r) * rb; },
            [&](int r) -> const bf16* { return sbase + (long)(r0 + r) * sb; }, sm.in.Xs, sm.in.Ws, sm.in.Ss, acc);
        store_tile(acc, Cs);
        __syncthreads();
        for (int q = threadIdx.x; q < TM * TN; q += blockDim.x) {
            int m = q / TN, n = q % TN;
            if (c0 + m < cnt) ypair[(long)pairs[b + c0 + m] * H + r0 + n] = rbf(Cs[m][n]);
        }
        __syncthreads();
    }
}

// Index of the largest value (greedy decoding). grid 1, block 1024.
extern "C" __global__ void argmax(const float* z, int n, int* out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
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
