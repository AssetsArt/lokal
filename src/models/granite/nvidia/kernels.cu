// Granite 3.0 1B A400M. Each cache row holds 8 K heads followed by 8 V heads.
// All matrix products, attention, cache and residual additions are FP32.
__device__ float half_value(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ int nibble(const unsigned char *codes, int index) {
    return (codes[index/2] >> (4*(index%2))) & 15;
}

__device__ float factor(const unsigned char *codes, const unsigned short *scale, int index) {
    return (nibble(codes,index)-8)*half_value(scale[index/64]);
}

// One CTA per output row. Decode 128-weight blocks, add the low-rank update,
// then apply the normalized Walsh-Hadamard transform and the original signs.
extern "C" __global__ void unpack_expert(
    float *dst, const unsigned char *codes, const unsigned short *bounds,
    const unsigned char *scales, const unsigned char *lc, const unsigned short *ls,
    const unsigned char *rc, const unsigned short *rs, const float *sign,
    int width, int bits, int first, int rank, float gain) {
    __shared__ float s[1024];
    int row = blockIdx.x, t = threadIdx.x;
    for (int j=t; j<width; j+=512) {
        int ix = row*width+j, block = ix/128, k = ix%128;
        float lo = half_value(bounds[block/128*2]), hi = half_value(bounds[block/128*2+1]);
        float scale = lo + (nibble(scales,block)/15.f)*(hi-lo);
        int q;
        if (bits == 1) {
            const int power[] = {1,3,9,27,81};
            q = codes[ix/5]/power[ix%5]%3 - 1;
        } else {
            const unsigned char *p = codes + block*(16*bits);
            int level = (p[k/4] >> (2*(k%4))) & 3;
            if (bits == 3) level += 4*((p[32+k/8]>>(k%8))&1);
            q = 2*level - ((1<<bits)-1);
        }
        float delta = 0.f;
        for (int r=first; r<first+rank; r++)
            delta += factor(lc,ls,r*1024+row)*factor(rc,rs,r*width+j);
        s[j] = (scale*q+delta)*gain;
    }
    __syncthreads();
    for (int step=1; step<width; step*=2) {
        if (t<width/2) {
            int a = 2*(t/step)*step + t%step;
            float x = s[a], y = s[a+step];
            s[a] = x+y;
            s[a+step] = x-y;
        }
        __syncthreads();
    }
    for (int j=t; j<width; j+=512) dst[row*width+j] = s[j]*rsqrtf(float(width))*sign[j];
}

__device__ float sum(float x) {
    for (int k=16; k; k>>=1) x += __shfl_down_sync(0xffffffff,x,k);
    return x;
}

__device__ float dot(const float *x, const float *y, int n) {
    float total=0;
    for (int i=threadIdx.x%32; i<n; i+=32) total += x[i]*y[i];
    return sum(total);
}

extern "C" __global__ void embed(float *x, const float *row) {
    int i=threadIdx.x;
    x[i] = 12.f*row[i];
}

// Launch one 1024-thread block for each vector operation.
__device__ float ms(float x) {
    __shared__ float partial[32];
    int i=threadIdx.x;
    float v = sum(x*x);
    if (i%32==0) partial[i/32]=v;
    __syncthreads();
    float total = sum(partial[i%32]);
    __syncthreads();
    return __shfl_sync(0xffffffff,total,0)/1024.f;
}

extern "C" __global__ void granite_norm(const float *x, const float *w, float *y) {
    int i=threadIdx.x;
    float v=x[i];
    y[i]=v*rsqrtf(ms(v)+1.e-6f)*w[i];
}

extern "C" __global__ void revisit(float *x, const float *prefix, const float *mid, const float *gates) {
    int i=threadIdx.x;
    float p=prefix[i], a=mid[i]-p, b=x[i]-mid[i];
    float scale=sqrtf(ms(p));
    float da=a*rsqrtf(ms(a)+1.e-6f)*scale;
    float db=b*rsqrtf(ms(b)+1.e-6f)*scale;
    x[i]=p+(gates[i]*da+gates[1024+i]*db);
}

// One warp per output coordinate. A launch has exactly rows/8 blocks.
extern "C" __global__ void project(const float *x, const float *matrix, float *out, float scale, int residual) {
    int r=blockIdx.x*8+threadIdx.x/32;
    float v=dot(x,matrix+r*1024,1024);
    if (threadIdx.x%32==0) out[r]=(residual ? out[r] : 0.f) + scale*v;
}

extern "C" __global__ void rope(float *qkv, float *kv, int pos) {
    int i=threadIdx.x, j=i%32;
    if (i<768) {
        int k=(i/32)*64+j;
        float theta=pos*powf(10000.f,-j/32.f), c=cosf(theta), s=sinf(theta);
        float a=qkv[k], b=qkv[k+32];
        qkv[k]=a*c-b*s;
        qkv[k+32]=b*c+a*s;
    }
    __syncthreads();
    kv[pos*1024+i]=qkv[1024+i];
}

// One block per query head. Eight warps split the causal prefix, including this token.
extern "C" __global__ void attend(const float *q, const float *kv, int pos, float *out) {
    __shared__ float scores[4096];
    __shared__ float inv;
    int t=threadIdx.x, h=blockIdx.x, group=(h/2)*64;
    for(int p=t/32; p<=pos; p+=8) {
        float v=dot(q+h*64,kv+p*1024+group,64);
        if(t%32==0) scores[p]=v/64.f;
    }
    __syncthreads();
    if(t==0) {
        float high=scores[0], total=0;
        for(int p=1; p<=pos; p++) high=fmaxf(high,scores[p]);
        for(int p=0; p<=pos; p++) {
            scores[p]=expf(scores[p]-high);
            total+=scores[p];
        }
        inv=1.f/total;
    }
    __syncthreads();
    if(t<64) {
        float v=0;
        for(int p=0; p<=pos; p++) v+=scores[p]*inv*kv[p*1024+512+group+t];
        out[h*64+t]=v;
    }
}

// Route before applying the trained input-channel gains. Normalize only the eight winners.
extern "C" __global__ void route(float *x, const float *router, const float *channel, const float *expert,
                                  int *ids, float *weight) {
    __shared__ float z[32];
    int t=threadIdx.x;
    float v=dot(x,router+(t/32)*1024,1024);
    if(t%32==0) z[t/32]=v;
    __syncthreads();
    if(channel) x[t]*=channel[t];
    if(t==0) {
        float high=0, total=0;
        for(int k=0; k<8; k++) {
            int e=0;
            for(int j=1; j<32; j++) if(z[j]>z[e]) e=j;
            if(!k) high=z[e];
            ids[k]=e;
            weight[k]=expf(z[e]-high);
            total+=weight[k];
            z[e]=-3.402823e38f;
        }
        for(int k=0; k<8; k++) weight[k]=weight[k]/total*(expert ? expert[ids[k]] : 1.f);
    }
}

extern "C" __global__ void gate_up(const float *x, const float *gu, const int *ids, float *inter) {
    int k=blockIdx.y, r=blockIdx.x*8+threadIdx.x/32;
    const float *w=gu+(ids[k]*1024+r)*1024;
    float g=dot(x,w,1024), u=dot(x,w+512*1024,1024);
    if(threadIdx.x%32==0) inter[k*512+r]=(g/(1.f+expf(-g)))*u;
}

extern "C" __global__ void down(const float *inter, const float *matrix, const int *ids,
                                const float *weight, const float *channel, float *x) {
    int r=blockIdx.x*8+threadIdx.x/32;
    float total=0;
    for (int k=0; k<8; k++) {
        float v=dot(inter+k*512,matrix+(ids[k]*1024+r)*512,512);
        total+=weight[k]*v;
    }
    if(threadIdx.x%32==0) x[r]+=.22f*(channel ? total*channel[1024+r] : total);
}
