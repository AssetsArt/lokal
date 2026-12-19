// Granite 3.0 1B A400M. Each cache row holds 8 K heads followed by 8 V heads.
// Matrix products, attention and residuals stay FP32 for all cache widths.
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

// Host packs six 64-bit words. The small correction factors stay separate from Q.
struct Expert {
    const unsigned char *codes;
    const float *scales, *left, *right, *sign;
    int bits, rank;
};
static_assert(sizeof(Expert)==48, "expert descriptor layout");

// One block per row. Within each 128-element group the four coefficients
// used by one lane are packed into one byte (or two for three-bit weights).
extern "C" __global__ void pack_expert(
    unsigned char *dst, float *mul, float *left, float *right,
    const unsigned char *codes, const unsigned short *bounds,
    const unsigned char *scales, const unsigned char *lc, const unsigned short *ls,
    const unsigned char *rc, const unsigned short *rs,
    int width, int bits, int first, int rank, float gain) {
    int row=blockIdx.x, t=threadIdx.x, block=row*(width/128)+t/32;
    if (t<width/4) {
        if (!(t%32)) {
            float lo=half_value(bounds[block/128*2]), hi=half_value(bounds[block/128*2+1]);
            float scale=lo+(nibble(scales,block)/15.f)*(hi-lo);
            mul[block]=scale*(bits==1 ? gain : 2.f*gain);
        }
        unsigned packed=0;
        #pragma unroll
        for (int i=0;i<4;i++) {
            int k=i*32+t%32, ix=block*128+k, q;
            if (bits==1) {
                const int power[]={1,3,9,27,81};
                q=codes[ix/5]/power[ix%5]%3;
            } else {
                const unsigned char *p=codes+block*(16*bits);
                q=(p[k/4] >> (2*(k%4))) & 3;
                if (bits==3) q+=4*((p[32+k/8]>>(k%8))&1);
            }
            packed|=q<<(i*(bits==3 ? 4 : 2));
        }
        // Lane-major codes permit one aligned vector load per lane and row.
        int out=row*(width/4)+(t%32)*(width/128)+t/32;
        if (bits==3) ((unsigned short*)dst)[out]=packed;
        else dst[out]=packed;
    }
    if (t<rank) {
        left[row*rank+t]=factor(lc,ls,(first+t)*1024+row)*gain;
        if (row<width) right[t*width+row]=factor(rc,rs,(first+t)*width+row);
    }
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

// The compact path restores the original FP32 bit pattern in registers.
#ifdef GRANITE_BF16
using Weight = unsigned short;
__device__ float value(Weight w) { return __uint_as_float(unsigned(w)<<16); }
#else
using Weight = float;
__device__ float value(Weight w) { return w; }
#endif

template<int N>
__device__ __forceinline__ float project_dot(const float *x, const Weight *w) {
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<N;j+=32) {
        int k=j+threadIdx.x%32;
        acc+=x[k]*value(w[k]);
    }
    return sum(acc);
}

extern "C" __global__ void embed(float *x, const Weight *row, const unsigned *tokens) {
    x+=blockIdx.z*1024;
    if(tokens) row+=tokens[blockIdx.z]*1024;
    int i=threadIdx.x;
    x[i] = 12.f*value(row[i]);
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
    int z=blockIdx.z; x+=z*1024; y+=z*1024;
    int i=threadIdx.x;
    float v=x[i];
    y[i]=v*rsqrtf(ms(v)+1.e-6f)*w[i];
}

extern "C" __global__ void revisit(float *x, const float *prefix, const float *mid, const float *gates) {
    int z=blockIdx.z; x+=z*1024; prefix+=z*1024; mid+=z*1024;
    int i=threadIdx.x;
    float p=prefix[i], a=mid[i]-p, b=x[i]-mid[i];
    float scale=sqrtf(ms(p));
    float da=a*rsqrtf(ms(a)+1.e-6f)*scale;
    float db=b*rsqrtf(ms(b)+1.e-6f)*scale;
    x[i]=p+(gates[i]*da+gates[1024+i]*db);
}

// One warp per output coordinate. A launch has exactly rows/8 blocks.
extern "C" __global__ void project(const float *x, const Weight *matrix, float *out, float scale, int residual, int stride) {
    int z=blockIdx.z; x+=z*1024; out+=z*stride;
    int r=blockIdx.x*8+threadIdx.x/32;
    float v=project_dot<1024>(x,matrix+r*1024);
    if (threadIdx.x%32==0) out[r]=(residual ? out[r] : 0.f) + scale*v;
}

// Static layout is layer-major. Dynamic layout groups all logical layers
// for the same block of positions so a single range can be mapped at once.
__device__ __forceinline__ int kv_offset(int p) {
#if KV_PAGED
    return ((p/KV_BLOCK)*KV_DEPTH*KV_BLOCK + p%KV_BLOCK)*KV_BYTES;
#else
    return p*KV_BYTES;
#endif
}

__device__ __forceinline__ float kv_read(const unsigned char *row, int i) {
#if KV_BITS == 8
    return float(((const signed char*)row)[i])*((const float*)(row+1024))[i/64];
#elif KV_BITS == 16
    return half_value(((const unsigned short*)row)[i]);
#else
    return ((const float*)row)[i];
#endif
}

// One warp per K or V head. Store 1024 signed bytes followed by 16 scales.
extern "C" __global__ void quantize_kv(const float *stage, unsigned char *kv,
                                       int pos, const unsigned *params) {
    int z=blockIdx.z, lane=threadIdx.x%32, head=blockIdx.x*8+threadIdx.x/32;
    int i=head*64+lane;
    unsigned char *dst=kv+kv_offset((pos<0 ? params[1] : pos)+z);
    float a=stage[z*1024+i], b=stage[z*1024+i+32];
    float peak=fmaxf(fabsf(a),fabsf(b));
    for(int k=16;k;k>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,k));
    float scale=fmaxf(peak/127.f,1.e-30f);
    if(!lane) ((float*)(dst+1024))[head]=scale;
    ((signed char*)dst)[i]=(signed char)__float2int_rn(fmaxf(-127.f,fminf(127.f,a/scale)));
    ((signed char*)dst)[i+32]=(signed char)__float2int_rn(fmaxf(-127.f,fminf(127.f,b/scale)));
}

// Combine the three projections without concatenating the checkpoint weights.
extern "C" __global__ void qkv_project(const float *x, const Weight *q, const Weight *k,
                                       const Weight *v, float *out, unsigned char *kv,
                                       int pos, const unsigned *params) {
    // Warps 0..1 and 2..3 produce corresponding halves of two RoPE pairs.
    int z=blockIdx.z, warp=threadIdx.x/32, h=blockIdx.x/16;
    int pair=2*(blockIdx.x%16)+warp%2;
    int row=h*64+pair+(warp/2)*32;
    const Weight *m=row<1024 ? q+row*1024 : row<1536 ? k+(row-1024)*1024 : v+(row-1536)*1024;
    float a=project_dot<1024>(x+z*1024,m);
    __shared__ float half_pair[4];
    if(!(threadIdx.x%32)) half_pair[warp]=a;
    __syncthreads();
    if(threadIdx.x%32==0) {
        pos=(pos<0 ? params[1] : pos)+z;
        if(row<1536) {
            float theta=pos*powf(10000.f,-pair/32.f);
            float b=half_pair[warp^2];
            a=a*cosf(theta)+(warp<2 ? -b : b)*sinf(theta);
        }
        if(row<1024) out[z*1024+row]=a;
        else {
#if KV_BITS == 8
            ((float*)kv)[z*1024+row-1024]=a;
#elif KV_BITS == 16
            unsigned short bits;
            float bounded=fmaxf(-65504.f,fminf(65504.f,a));
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(bounded));
            ((unsigned short*)(kv+kv_offset(pos)))[row-1024]=bits;
#else
            ((float*)(kv+kv_offset(pos)))[row-1024]=a;
#endif
        }
    }
}

// A packed row contains its logical position, the state length, the
// physical start of its question and that question's length. K/V storage
// stays contiguous. Attention reads only the ancestors in the original order.
__device__ __forceinline__ int ancestor(uint4 path, int physical, int p) {
    if (p<int(path.y)) return p;
    if (p<int(path.y+path.w)) return int(path.z)+p-int(path.y);
    return physical+p-int(path.x);
}

// Reuse a weight across four independent tokens. Retain the same warp
// reduction and per-lane multiply-add order as project_dot.
constexpr int ROWS=4;
struct RowDots { float v[ROWS]; };
__device__ __forceinline__ RowDots row_dots(const float *x, const Weight *w, int first, int count) {
    RowDots a={};
    #pragma unroll 8
    for(int j=0;j<1024;j+=32) {
        int k=j+threadIdx.x%32;
        float v=value(w[k]);
        #pragma unroll
        for (int r=0;r<ROWS;r++) a.v[r]+=x[min(first+r,count-1)*1024+k]*v;
    }
    #pragma unroll
    for(int r=0;r<ROWS;r++) a.v[r]=sum(a.v[r]);
    return a;
}

extern "C" __global__ void branch_project(const float *x, const Weight *matrix, float *out,
                                            float scale, int residual, int stride, int count) {
    int first=blockIdx.z*ROWS, row=blockIdx.x*8+threadIdx.x/32;
    auto a=row_dots(x,matrix+row*1024,first,count);
    if(threadIdx.x%32==0) {
        #pragma unroll
        for (int r=0;r<ROWS;r++) if (first+r<count) {
            int dst=(first+r)*stride+row;
            out[dst]=(residual ? out[dst] : 0.f)+scale*a.v[r];
        }
    }
}

extern "C" __global__ void branch_norm(const float *x, const float *w, float *y, const unsigned *indices) {
    int z=blockIdx.z, i=threadIdx.x;
    float v=x[indices[z]*1024+i];
    y[z*1024+i]=v*rsqrtf(ms(v)+1.e-6f)*w[i];
}

extern "C" __global__ void branch_qkv(const float *x, const Weight *q, const Weight *k,
                                      const Weight *v, float *out, unsigned char *kv,
                                      int offset, const uint4 *paths, int count) {
    int first=blockIdx.z*ROWS, warp=threadIdx.x/32, h=blockIdx.x/16;
    int pair=2*(blockIdx.x%16)+warp%2;
    int row=h*64+pair+(warp/2)*32;
    const Weight *m=row<1024 ? q+row*1024 : row<1536 ? k+(row-1024)*1024 : v+(row-1536)*1024;
    auto dot=row_dots(x,m,first,count);
    __shared__ float half_pair[4][ROWS];
    if(!(threadIdx.x%32)) {
        #pragma unroll
        for(int r=0;r<ROWS;r++) half_pair[warp][r]=dot.v[r];
    }
    __syncthreads();
    if(threadIdx.x%32==0) {
        #pragma unroll
        for(int r=0;r<ROWS;r++) {
            int z=first+r;
            if(z>=count) break;
            float a=dot.v[r];
            if(row<1536) {
                float theta=(paths ? int(paths[z].x) : offset+z)*powf(10000.f,-pair/32.f);
                float b=half_pair[warp^2][r];
                a=a*cosf(theta)+(warp<2 ? -b : b)*sinf(theta);
            }
            if(row<1024) out[z*1024+row]=a;
            else ((float*)(kv+kv_offset(offset+z)))[row-1024]=a;
        }
    }
}

// One block per query head. Eight warps split the causal prefix, including this token.
template<bool tree>
__device__ __forceinline__ void attention(const float *q, const unsigned char *kv, int pos, const unsigned *params, float *out) {
    if (pos<0) pos=params[1];
    int z=blockIdx.z; q+=z*1024; out+=z*1024; pos+=z;
    int physical=pos;
    uint4 path={};
    if constexpr(tree) {
        path=((const uint4*)params)[z];
        pos=int(path.x);
    }
    __shared__ float scores[4096];
    __shared__ float inv;
    int t=threadIdx.x, h=blockIdx.x, group=(h/2)*64;
    for(int p=t/32; p<=pos; p+=8) {
        const unsigned char *row=kv+kv_offset(tree ? ancestor(path,physical,p) : p);
        int j=t%32;
        float v=0.f;
        #pragma unroll
        for(int i=j;i<64;i+=32) v+=q[h*64+i]*kv_read(row,group+i);
        v=sum(v);
        if(t%32==0) scores[p]=v/64.f;
    }
    __syncthreads();
    // Stable softmax over the live prefix. Split the value accumulation
    // over four groups so each row reads a contiguous 64-float vector.
    __shared__ float mx, partial[256];
    if(t<32) {
        float high=-3.402823e38f;
        for(int p=t;p<=pos;p+=32) high=fmaxf(high,scores[p]);
        for(int j=16;j;j>>=1) high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,j));
        if(!t) mx=high;
    }
    __syncthreads();
    for(int p=t;p<=pos;p+=256) scores[p]=expf(scores[p]-mx);
    __syncthreads();
    if(t<32) {
        float total=0.f;
        for(int p=t;p<=pos;p+=32) total+=scores[p];
        total=sum(total);
        if(!t) inv=1.f/total;
    }
    __syncthreads();
    float v=0;
    for(int p=t/64;p<=pos;p+=4) v+=scores[p]*inv*kv_read(kv+kv_offset(tree ? ancestor(path,physical,p) : p),512+group+t%64);
    partial[t]=v;
    __syncthreads();
    if(t<64) out[h*64+t]=(partial[t]+partial[t+64])+(partial[t+128]+partial[t+192]);
}

extern "C" __global__ void attend(const float *q, const unsigned char *kv, int pos, const unsigned *params, float *out) {
    attention<false>(q,kv,pos,params,out);
}

extern "C" __global__ void branch_attend(const float *q, const unsigned char *kv, int pos, const unsigned *params, float *out) {
    attention<true>(q,kv,pos,params,out);
}

// The signs are shared across all experts of a projection. Ping-pong
// buffers avoid a second block barrier at every cross-warp stage.
template<int n>
__device__ float hadamard(float v, float (&mem)[2][1024]) {
    int t=threadIdx.x;
    #pragma unroll
    for (int s=1;s<32;s*=2) {
        float other=__shfl_xor_sync(0xffffffff,v,s);
        v=other+((t&s) ? -v : v);
    }
    int plane=0;
    #pragma unroll
    for (int s=32;s<n;s*=2) {
        mem[plane][t]=v;
        __syncthreads();
        float other=mem[plane][t^s];
        plane^=1;
        v=other+((t&s) ? -v : v);
    }
    v*=rsqrtf(float(n));
    mem[plane][t]=v;
    __syncthreads();
    return v;
}

__device__ int rotated_index(int t) {
    return (t/128)*128+(t%32)*4+(t%128)/32;
}

extern "C" __global__ void rotate_down(const float *x, const Expert *mat,
                                       float *rotated, float *tmp) {
    int z=blockIdx.z, k=blockIdx.x, t=threadIdx.x;
    Expert e=mat[z*16+8+k];
    int base=z*4096+k*512;
    __shared__ float mem[2][1024];
    float v=hadamard<512>(x[base+t]*e.sign[t],mem);
    rotated[base+rotated_index(t)]=v;
    int r=t/32;
    if(r<e.rank) {
        float q=dot(mem[0],e.right+r*512,512);
        if(!(t%32)) tmp[z*96+k*12+r]=q;
    }
}

// Normalize and route before applying the trained input-channel gains.
// The packed path reuses the same Hadamard result for all eight B factors.
extern "C" __global__ void route(const float *resid, const float *norm, const float *router,
                                 const float *channel, const float *expert, int *ids,
                                 float *weight, const Expert *gu, float *out, float *tmp,
                                 const Expert *down, Expert *active) {
    int tile=blockIdx.z; ids+=tile*8; weight+=tile*8;
    __shared__ float z[32], mem[2][1024];
    __shared__ int selected[8];
    int t=threadIdx.x;
    float a=resid[tile*1024+t];
    a=a*rsqrtf(ms(a)+1.e-6f)*norm[t];
    mem[0][t]=a;
    __syncthreads();
    float v=dot(mem[0],router+(t/32)*1024,1024);
    if(t%32==0) z[t/32]=v;
    __syncthreads();
    if(gu) {
        float h=hadamard<1024>(a*channel[t]*gu[0].sign[t],mem);
        out[tile*4096+rotated_index(t)]=h;
    } else {
        out[tile*1024+t]=a;
    }
    // One warp ranks each candidate against the full router. Break
    // ties by expert index. Keep the scalar softmax accumulation order.
    int candidate=t/32, lane=t%32;
    float mine=z[candidate], other=z[lane];
    unsigned ahead=__ballot_sync(0xffffffff,
        other>mine || (other==mine && lane<candidate));
    int rank=__popc(ahead);
    if(lane==0 && rank<8) selected[rank]=candidate;
    __syncthreads();
    if(t<8) {
        int id=selected[t];
        float high=z[selected[0]], total=0.f;
        #pragma unroll
        for(int j=0;j<8;j++) total+=expf(z[selected[j]]-high);
        ids[t]=id;
        weight[t]=expf(z[id]-high)/total*(expert ? expert[id] : 1.f);
    }
    if(gu) {
        // Resolve the two descriptors once per selection. Each subsequent
        // block can load its pointers without waiting for a router index.
        int k=(t/32)%8;
        Expert e=gu[selected[k]];
        if(t<256 && t%32==0) {
            active[tile*16+k]=e;
            active[tile*16+k+8]=down[selected[k]];
        }
        for(int r=t/256;r<e.rank;r+=4) {
            float q=dot(mem[1],e.right+r*1024,1024);
            if(!(t%32)) tmp[tile*96+k*12+r]=q;
        }
    }
}

extern "C" __global__ void gate_up(const float *x, const Weight *gu, const int *ids, float *inter) {
    int z=blockIdx.z; x+=z*1024; ids+=z*8; inter+=z*4096;
    int k=blockIdx.y, r=blockIdx.x*8+threadIdx.x/32;
    const Weight *w=gu+(ids[k]*1024+r)*1024;
    float g=project_dot<1024>(x,w), u=project_dot<1024>(x,w+512*1024);
    if(threadIdx.x%32==0) inter[k*512+r]=(g/(1.f+expf(-g)))*u;
}

extern "C" __global__ void down(const float *inter, const Weight *matrix, const int *ids,
                                const float *weight, const float *channel, float *x) {
    int z=blockIdx.z; inter+=z*4096; ids+=z*8; weight+=z*8; x+=z*1024;
    int r=blockIdx.x*8+threadIdx.x/32;
    float total=0;
    for (int k=0; k<8; k++) {
        float v=project_dot<512>(inter+k*512,matrix+(ids[k]*1024+r)*512);
        total+=weight[k]*v;
    }
    if(threadIdx.x%32==0) x[r]+=.22f*(channel ? total*channel[1024+r] : total);
}

// Group routed prompt tokens in sets of four sharing an expert.
// Entry zero is the number of groups. Padding uses -1 and is never written back.
extern "C" __global__ void group_tokens(const int *ids, int *groups, int count) {
    __shared__ int counts[32], start[32];
    int t=threadIdx.x;
    if(t<32) counts[t]=0;
    for(int i=t;i<count+96;i+=512) groups[1+i]=-1;
    __syncthreads();
    int e=t<count ? ids[t] : 0;
    int slot=t<count ? atomicAdd(&counts[e],1) : 0;
    __syncthreads();
    if(t<32) {
        int n=(counts[t]+3)/4;
        int prefix=n;
        for(int d=1;d<32;d*=2) {
            int previous=__shfl_up_sync(0xffffffff,prefix,d);
            if(t>=d) prefix+=previous;
        }
        start[t]=(prefix-n)*4;
        if(t==31) groups[0]=prefix;
    }
    __syncthreads();
    if(t<count) groups[1+start[e]+slot]=t;
}

template<int T> struct Values { float v[T]; };

template<int N, int B, int T>
__device__ __forceinline__ Values<T> qdot(const float *x, const Expert &e, int row, const int (&index)[T]) {
    int lane=threadIdx.x%32;
    const int mask=(1<<B)-1;
    const float bias=4194304.f+(B==4 ? 3.5f : (e.bits==1 ? 1.f : 1.5f));
    constexpr int count=N/128;
    constexpr int bytes=count*B/2;
    const unsigned char* ptr=e.codes+(row*32+lane)*bytes;
    unsigned words[bytes/4];
    if constexpr(bytes==4) words[0]=*(const unsigned*)ptr;
    if constexpr(bytes==8) {
        uint2 a=*(const uint2*)ptr;
        words[0]=a.x; words[1]=a.y;
    }
    if constexpr(bytes==16) {
        uint4 a=*(const uint4*)ptr;
        words[0]=a.x; words[1]=a.y; words[2]=a.z; words[3]=a.w;
    }
    float scales[count];
    #pragma unroll
    for(int i=0;i<count;i+=4) {
        float4 a=*(const float4*)(e.scales+row*count+i);
        scales[i]=a.x;scales[i+1]=a.y;scales[i+2]=a.z;scales[i+3]=a.w;
    }
    Values<T> acc={};
    #pragma unroll
    for(int j=0;j<count;j++) {
        float w[4];
        #pragma unroll
        for(int b=0;b<4;b++) {
            int bit=(j*4+b)*B;
            unsigned raw=words[bit/32];
            unsigned code=((bit%32) ? raw>>((bit%32)-1) : raw<<1)&(mask<<1);
            // FP32 has a 0.5 spacing at 2^22, so bit one is the units digit.
            w[b]=__uint_as_float(0x4a800000u | code)-bias;
        }
        #pragma unroll
        for(int t=0;t<T;t++) {
            int base=N==1024 ? (index[t]/8)*4096 : index[t]*512;
            float4 a=((const float4*)(x+base))[j*32+lane];
            float part=__fmul_rn(w[0],a.x);
            part=__fmaf_rn(w[1],a.y,part);
            part=__fmaf_rn(w[2],a.z,part);
            part=__fmaf_rn(w[3],a.w,part);
            acc.v[t]+=part*scales[j];
        }
    }
    #pragma unroll
    for(int t=0;t<T;t++) acc.v[t]=sum(acc.v[t]);
    return acc;
}

template<int N, int T>
__device__ __forceinline__ Values<T> affine(const float *x, const Expert &e, int row,
                                             const float *tmp, const int (&index)[T]) {
    auto v=e.bits==3 ? qdot<N,4>(x,e,row,index) : qdot<N,2>(x,e,row,index);
    #pragma unroll 4
    for(int r=0;r<e.rank;r++) {
        float a=e.left[row*e.rank+r];
        #pragma unroll
        for(int t=0;t<T;t++) v.v[t]+=a*tmp[index[t]*12+r];
    }
    return v;
}

template<int N,int T>
__device__ __forceinline__ void packed(const float *x, const Expert *mat, const float *tmp,
                                       const float *weight, float *out, const int *groups) {
    // Keep rows of the same group adjacent during prefill. During single
    // token decoding, spread the longer rank corrections across the grid.
    int row=(T==1 ? blockIdx.y : blockIdx.x)*4+threadIdx.x/32;
    int ids[T], index[T];
    if constexpr(T==1) {
        ids[0]=index[0]=blockIdx.z*8+blockIdx.x;
    } else {
        if(blockIdx.y>=groups[0]) return;
        #pragma unroll
        for(int t=0;t<T;t++) {
            ids[t]=groups[1+blockIdx.y*T+t];
            index[t]=ids[t]>=0 ? ids[t] : ids[0];
        }
    }
    int first=index[0];
    Expert e=mat[(first/8)*16+first%8+(N==512 ? 8 : 0)];
    auto a=affine<N>(x,e,row,tmp,index);
    Values<T> b;
    if constexpr(N==1024) b=affine<N>(x,e,row+512,tmp,index);
    if(threadIdx.x%32==0) {
        #pragma unroll
        for(int t=0;t<T;t++) {
            int id=ids[t];
            if(id>=0) {
                if constexpr(N==1024) out[id*512+row]=a.v[t]/(1.f+expf(-a.v[t]))*b.v[t];
                else out[id*1024+row]=a.v[t]*weight[id];
            }
        }
    }
}

extern "C" __global__ void packed_gu(const float *x, const Expert *mat,
                                       const float *tmp, float *inter) {
    packed<1024,1>(x,mat,tmp,nullptr,inter,nullptr);
}
extern "C" __global__ void packed_down(const float *x, const Expert *mat,
                                       const float *tmp, const float *weight, float *partial) {
    packed<512,1>(x,mat,tmp,weight,partial,nullptr);
}
extern "C" __global__ void grouped_gu(const float *x, const Expert *mat, const float *tmp,
                                       float *inter, const int *groups) {
    packed<1024,4>(x,mat,tmp,nullptr,inter,groups);
}
extern "C" __global__ void grouped_down(const float *x, const Expert *mat, const float *tmp,
                                         const float *weight, float *partial, const int *groups) {
    packed<512,4>(x,mat,tmp,weight,partial,groups);
}

// Keep the residual for taps and fold the next RMSNorm into this block.
extern "C" __global__ void combine(const float *partial, const float *channel, float *out,
                                    const float *next, float *normalized) {
    int z=blockIdx.z, row=threadIdx.x;
    float total=0;
    #pragma unroll
    for(int i=0;i<8;i++) total+=partial[(z*8+i)*1024+row];
    float a=out[z*1024+row]+.22f*total*channel[1024+row];
    out[z*1024+row]=a;
    if(next) normalized[z*1024+row]=a*rsqrtf(ms(a)+1.e-6f)*next[row];
}

// One tiny launch patches the inputs for every node of a captured decode.
extern "C" __global__ void set_token(unsigned *params, unsigned token, unsigned pos) {
    params[0]=token;
    params[1]=pos;
}

// Match Rust f32::total_cmp, including its last-index tie break.
__device__ unsigned long long ordered(float x, unsigned i) {
    unsigned b=__float_as_uint(x);
    unsigned key=(b&0x80000000u) ? ~b : (b^0x80000000u);
    return (static_cast<unsigned long long>(key)<<32) | i;
}
extern "C" __global__ void greedy(const float *logits, unsigned *ids) {
    __shared__ unsigned long long winners[16];
    int t=threadIdx.x;
    logits+=blockIdx.x*49152;
    unsigned long long best=0;
    for(int i=t;i<49152;i+=512) {
        auto pair=ordered(logits[i],i);
        if(pair>best) best=pair;
    }
    for(int j=16;j;j/=2) {
        auto other=__shfl_down_sync(0xffffffff,best,j);
        if(other>best) best=other;
    }
    if(!(t%32)) winners[t/32]=best;
    __syncthreads();
    if(t<32) {
        best=t<16 ? winners[t] : 0;
        for(int j=8;j;j/=2) {
            auto other=__shfl_down_sync(0xffffffff,best,j);
            if(other>best) best=other;
        }
        if(!t) ids[blockIdx.x]=unsigned(best);
    }
}

// One block per distinct distribution. Retain the FP32 subtraction and
// double-precision exponential and moments used by the reference scorer.
// Multiple outgoing tokens (e.g. every first choice) share one reduction.
extern "C" __global__ void branch_stats(const float *logits, const unsigned *edges, float4 *stats) {
    int t=threadIdx.x, lane=t%32, warp=t/32;
    const float *row=logits+blockIdx.x*49152;
    __shared__ float maxima[32], best, logz, entropy;
    __shared__ double sums[32], moments[32];
    float hi=-3.402823e38f;
    for(int j=t;j<49152;j+=1024) hi=fmaxf(hi,row[j]);
    for(int i=16;i;i>>=1) hi=fmaxf(hi,__shfl_down_sync(0xffffffff,hi,i));
    if(!lane) maxima[warp]=hi;
    __syncthreads();
    if(!warp) {
        hi=maxima[lane];
        for(int i=16;i;i>>=1) hi=fmaxf(hi,__shfl_down_sync(0xffffffff,hi,i));
        if(!lane) best=hi;
    }
    __syncthreads();
    double den=0.,moment=0.;
    #pragma unroll 4
    for(int j=t;j<49152;j+=1024) {
        double d=double(row[j]-best);
        double p=exp(d);
        den+=p;
        moment+=p*d;
    }
    for(int i=16;i;i>>=1) {
        den+=__shfl_down_sync(0xffffffff,den,i);
        moment+=__shfl_down_sync(0xffffffff,moment,i);
    }
    if(!lane) { sums[warp]=den; moments[warp]=moment; }
    __syncthreads();
    if(!warp) {
        den=sums[lane]; moment=moments[lane];
        for(int i=16;i;i>>=1) {
            den+=__shfl_down_sync(0xffffffff,den,i);
            moment+=__shfl_down_sync(0xffffffff,moment,i);
        }
        if(!lane) {
            logz=float(log(den));
            entropy=logz-float(moment/den);
        }
    }
    __syncthreads();
    const unsigned *ids=edges+gridDim.x+1;
    for(unsigned i=edges[blockIdx.x]+t;i<edges[blockIdx.x+1];i+=1024) {
        float v=row[ids[i]];
        stats[i]=make_float4(v-best-logz,-logz,entropy,float(v==best));
    }
}
