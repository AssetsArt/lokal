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
// out[j] ([T, H], j < m) = sum_i softmax_i(rms(s_i) . q_j / sqrt(H)) rms(s_i). grid T, block 256.
extern "C" __global__ void mix(const float* s0, const float* s1, const float* s2, const float* s3,
                               const float* s4, const float* s5, int n, const float* q, int m, float* out, int T) {
    __shared__ float red[32];
    __shared__ float logit[6][4];
    const float* st[6] = {s0, s1, s2, s3, s4, s5};
    int t = blockIdx.x;
    const int PER = H / 256;
    float v[6][PER];
    for (int i = 0; i < n; i++) {
        float ss = 0.f;
        for (int k = 0; k < PER; k++) {
            float x = st[i][(long)t * H + threadIdx.x + k * 256];
            v[i][k] = x;
            ss += x * x;
        }
        ss = block_sum(ss, red);
        float r = rsqrtf(ss / H + EPS);
        for (int k = 0; k < PER; k++) v[i][k] *= r;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) {
            float d = 0.f;
            for (int k = 0; k < PER; k++) d += v[i][k] * q[j * H + threadIdx.x + k * 256];
            d = block_sum(d, red);
            if (threadIdx.x == 0) logit[i][j] = d * rsqrtf((float)H);
        }
    __syncthreads();
    for (int j = 0; j < m; j++) {
        float mx = -1e30f;
        for (int i = 0; i < n; i++) mx = fmaxf(mx, logit[i][j]);
        float a[6], den = 0.f;
        for (int i = 0; i < n; i++) { a[i] = __expf(logit[i][j] - mx); den += a[i]; }
        for (int k = 0; k < PER; k++) {
            float o = 0.f;
            for (int i = 0; i < n; i++) o += a[i] / den * v[i][k];
            out[((long)j * T + t) * H + threadIdx.x + k * 256] = o;
        }
    }
}

// Message controller (loop passes 2 and 3): mixes a pass message m into a stream h.
// z = bf16([rms(h), rms(m)] @ down^T) (64), out = (1 - tanh(z f^T)) h + tanh(z g^T) m. grid T, block 256.
extern "C" __global__ void gate(const float* h, const float* msg, const bf16* down, const bf16* fw, const bf16* gw, float* out) {
    __shared__ float red[32];
    __shared__ float cat[2 * H];
    __shared__ float z[64];
    int t = blockIdx.x;
    const float* hr = h + (long)t * H;
    const float* mr = msg + (long)t * H;
    float sh = 0.f, sm = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { sh += hr[i] * hr[i]; sm += mr[i] * mr[i]; }
    sh = block_sum(sh, red);
    sm = block_sum(sm, red);
    float rh = rsqrtf(sh / H + EPS), rm = rsqrtf(sm / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) { cat[i] = rbf(hr[i] * rh); cat[H + i] = rbf(mr[i] * rm); }
    __syncthreads();
    int lane = threadIdx.x % WARP, w = threadIdx.x / WARP, nw = blockDim.x / WARP;
    for (int k = w; k < 64; k += nw) {
        const bf16* d = down + (long)k * 2 * H;
        float acc = 0.f;
        for (int i = lane; i < 2 * H; i += WARP) acc += cat[i] * bf(d[i]);
        acc = warp_sum(acc);
        if (lane == 0) z[k] = rbf(acc);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float f = 0.f, g = 0.f;
        for (int k = 0; k < 64; k++) { f += z[k] * bf(fw[i * 64 + k]); g += z[k] * bf(gw[i * 64 + k]); }
        out[(long)t * H + i] = (1.f - tanhf(f)) * hr[i] + tanhf(g) * mr[i];
    }
}

// y[t, n] = x[t, :] . W[n, :] for a 4-bit matrix. grid (ceil(N / (block/WARP)), T).
// mode 0: y rounded to bf16; 1: f32; 2: f32 then softcap(cap).
extern "C" __global__ void q4mv(const float* x, int ldx, const u8* codes, const bf16* scale, int N, int K, int group,
                                float* y, int ldy, int mode, float cap) {
    extern __shared__ float xs[];
    int t = blockIdx.y;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[(long)t * ldx + i];
    __syncthreads();
    int r = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (r >= N) return;
    float d = row_dot<4>(codes + (long)r * (K / 2), scale + (long)r * (K / group), group, xs, K);
    if (threadIdx.x % WARP == 0) {
        if (mode == 0) d = rbf(d);
        else if (mode == 2) d = tanhf(d / cap) * cap;
        y[(long)t * ldy + r] = d;
    }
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
extern "C" __global__ void sconv(const float* x, const bf16* w, const float* dyn, float* state, float* out,
                                 int T, int C, int out_mode) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float p0 = state[c], p1 = state[C + c], p2 = state[2 * C + c];
    float norm = dyn ? rsqrtf(9.f) : rsqrtf(5.f);
    for (int t = 0; t < T; t++) {
        float xc = x[(long)t * C + c];
        float y;
        if (dyn) {
            const float* d = dyn + (long)t * NKV * 4 + (c / HD) * 4;
            y = xc * (bf(w[c]) + d[0]) + p2 * (bf(w[C + c]) + d[1]) + p1 * (bf(w[2 * C + c]) + d[2]) +
                p0 * (bf(w[3 * C + c]) + d[3]);
        } else {
            y = p0 * bf(w[c * 4]) + p1 * bf(w[c * 4 + 1]) + p2 * bf(w[c * 4 + 2]) + xc * bf(w[c * 4 + 3]);
        }
        float o = (y + xc) * norm;
        out[(long)t * C + c] = out_mode ? rbf(o) : o;
        p0 = p1; p1 = p2; p2 = xc;
    }
    state[c] = p0; state[C + c] = p1; state[2 * C + c] = p2;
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

// Attention of token t, head h over the cached keys of positions [lo, pos], with the learned relative
// bias (distance < REL), a per-token sink logit, online softmax. Output rounded to bf16.
// grid (NH, T), block 4 * WARP.
extern "C" __global__ void attend(const float* q, const float* r, const bf16* proj, const float* sink, const bf16* kc,
                                  const bf16* vc, const int* posp, int ring, int sliding, float* out) {
    int pos0 = *posp;
    const int NWP = 4;
    __shared__ float qs[HD];
    __shared__ float rs[DREL];
    __shared__ float wm[NWP], wd[NWP];
    __shared__ float wo[NWP][HD];
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    int kvh = h / (NH / NKV);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) qs[i] = q[(long)t * NH * HD + h * HD + i];
    if (threadIdx.x < DREL) rs[threadIdx.x] = r[(long)t * NH * DREL + h * DREL + threadIdx.x];
    __syncthreads();
    int pos = pos0 + t;
    int lo = sliding ? max(0, pos - (WIN - 1)) : 0;
    const float scale = rsqrtf((float)HD);
    float m = -1e30f, den = 0.f;
    float acc[HD / 32];
    for (int i = 0; i < HD / WARP; i++) acc[i] = 0.f;
    for (int p = lo + w; p <= pos; p += NWP) {
        long slot = (long)(p % ring);
        const bf16* kr = kc + (slot * NKV + kvh) * HD;
        float d = 0.f;
        for (int i = lane; i < HD; i += WARP) d += qs[i] * bf(kr[i]);
        d = warp_sum(d) * scale;
        int dist = pos - p;
        if (dist < REL) {
            float b = 0.f;
            for (int j = 0; j < DREL; j++) b += rs[j] * bf(proj[j * REL + dist]);
            d += rbf(b);
        }
        float nm = fmaxf(m, d);
        float c = __expf(m - nm), e = __expf(d - nm);
        den = den * c + e;
        const bf16* vr = vc + (slot * NKV + kvh) * HD;
        int n = 0;
        for (int i = lane; i < HD; i += WARP) { acc[n] = acc[n] * c + e * bf(vr[i]); n++; }
        m = nm;
    }
    if (lane == 0) { wm[w] = m; wd[w] = den; }
    {
        int n = 0;
        for (int i = lane; i < HD; i += WARP) wo[w][i] = acc[n++];
    }
    __syncthreads();
    float sk = sink[(long)t * NH + h];
    float M = sk;
    for (int i = 0; i < NWP; i++) M = fmaxf(M, wm[i]);
    float D = __expf(sk - M);
    for (int i = 0; i < NWP; i++) D += wd[i] * __expf(wm[i] - M);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        float o = 0.f;
        for (int j = 0; j < NWP; j++) o += wo[j][i] * __expf(wm[j] - M);
        out[(long)t * NH * HD + h * HD + i] = rbf(o / D);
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
    unsigned long long taken0 = 0ull, taken1 = 0ull;  // n <= 128
    float sel[8];
    int ids[8];
    float sum = 0.f;
    for (int k = 0; k < 8; k++) {
        float best = -1e30f;
        int bi = 0x7fffffff;
        for (int e = lane; e < n; e += WARP) {
            bool tk = e < 64 ? (taken0 >> e) & 1ull : (taken1 >> (e - 64)) & 1ull;
            float v = s[e] + bias[e];
            if (!tk && (v > best || (v == best && e < bi))) { best = v; bi = e; }
        }
        for (int m = WARP / 2; m > 0; m >>= 1) {
            float ob = SHFL_XOR(best, m);
            int oi = SHFL_XOR(bi, m);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (bi < 64) taken0 |= 1ull << bi; else taken1 |= 1ull << (bi - 64);
        ids[k] = bi;
        sel[k] = s[bi];
        sum += sel[k];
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

// Gate/up rows of the 8 chosen experts and the softcapped SwiGLU: a[t, k, i] (bf16 values).
// grid (I / (block/WARP), 8, T). Part P (3-bit) for e < np, part E (2-bit) otherwise.
extern "C" __global__ void moe_up(const float* x, const int* idx, int np, Part P, Part E, int I, float gcap, float ucap,
                                  float* a) {
    __shared__ float xs[H];
    int k = blockIdx.y, t = blockIdx.z;
    for (int i = threadIdx.x; i < H; i += blockDim.x) xs[i] = x[(long)t * H + i];
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= I) return;
    int e = idx[t * 8 + k];
    bool p = e < np;
    int le = p ? e : e - np;
    int bits = p ? 3 : 2;
    const Part& Q = p ? P : E;
    long rb = (long)H / 8 * bits, sb = H / 64;
    const u8* base = Q.w13 + (long)le * 2 * I * rb;
    const bf16* sbase = Q.s13 + (long)le * 2 * I * sb;
    float g = rbf(row_dot_bits(bits, base + (long)row * rb, sbase + (long)row * sb, 64, xs, H));
    float u = rbf(row_dot_bits(bits, base + (long)(row + I) * rb, sbase + (long)(row + I) * sb, 64, xs, H));
    if (threadIdx.x % WARP == 0) {
        float v = (tanhf(g / gcap) * gcap) * sigm(g) * (tanhf(u / ucap) * ucap);
        a[((long)t * 8 + k) * I + row] = rbf(v);
    }
}

// Down rows of the 8 chosen experts, weighted and summed: out[t] (bf16 values). grid (H / (block/WARP), T).
extern "C" __global__ void moe_down(const float* a, const int* idx, const float* wt, int np, Part P, Part E, int I,
                                    float* out) {
    extern __shared__ float as[];  // 8 * I
    int t = blockIdx.y;
    for (int i = threadIdx.x; i < 8 * I; i += blockDim.x) as[i] = a[(long)t * 8 * I + i];
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= H) return;
    float acc = 0.f;
    for (int k = 0; k < 8; k++) {
        int e = idx[t * 8 + k];
        bool p = e < np;
        int le = p ? e : e - np;
        int bits = p ? 3 : 2;
        const Part& Q = p ? P : E;
        long rb = (long)I / 8 * bits, sb = I / 64;
        const u8* rowp = Q.w2 + ((long)le * H + row) * rb;
        const bf16* srow = Q.s2 + ((long)le * H + row) * sb;
        float y = rbf(row_dot_bits(bits, rowp, srow, 64, as + k * I, I));
        acc += y * wt[t * 8 + k];
    }
    if (threadIdx.x % WARP == 0) out[(long)t * H + row] = rbf(acc);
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
