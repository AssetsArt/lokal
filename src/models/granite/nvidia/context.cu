// Reorder a single layer for the current tile only. Each warp moves two
// 64-wide heads, keeping V row-major while transposing K for per-key dots.
extern "C" __global__ void context_stage(const unsigned char *kv, float *scratch, int stride) {
    __shared__ float x[16][65];
    int i=threadIdx.x%32, base=blockIdx.x*16, h=blockIdx.y;
    // One half head per warp load, two rows per warp.
    for(int r=threadIdx.x/32;r<16;r+=8) {
        const float* src=(const float*)(kv+kv_offset(base+r))+h*64;
        float *dst=scratch+(512+h*64)*stride+(base+r)*64;
        x[r][i]=src[i];
        x[r][i+32]=src[i+32];
        dst[i]=src[512+i];dst[i+32]=src[544+i];
    }
    __syncthreads();
    int r=threadIdx.x%16;
    #pragma unroll
    for(int c=threadIdx.x/16;c<64;c+=16)
        scratch[(h*64+c)*stride+base+r]=x[r][c];
}

// Each thread walks a single key. Gather 32 lane pairs in bit-reversed
// order, preserving the exact binary tree of the warp reference.
extern "C" __global__ void context_scores(const float *q,const float *kv,int pos,float *scores) {
    constexpr int R=4;
    int h=blockIdx.y, p=blockIdx.x*blockDim.x+threadIdx.x;
    int first=blockIdx.z*R, stride=pos+64;
    __shared__ float a[R][64];
    for(int t=threadIdx.x;t<R*64;t+=blockDim.x){
        int i=first+t/64;
        a[t/64][t%64]=q[(i/2)*1024+(2*h+i%2)*64+t%64];
    }
    __syncthreads();
    if(p>=stride)return;
    const float *x=kv+(h*64)*stride+p;
    float carry[6][R];
    #pragma unroll
    for(int step=0;step<32;step++){
        const int d=__brev(step)>>27;
        float l=x[d*stride],r=x[(d+32)*stride];
        #pragma unroll
        for(int j=0;j<R;j++) {
            float v=__fmaf_rn(a[j][d+32],r,__fmul_rn(a[j][d],l));
            #pragma unroll
            for(int i=0;i<=5;i++){
                if(step&(1<<i))v=carry[i][j]+v;
                else {carry[i][j]=v;break;}
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++) scores[((first+r)*8+h)*stride+p]=carry[5][r]/64.f;
}
extern "C" __global__ void context_softmax(float *s,int pos) {
    int t=threadIdx.x, n=pos+blockIdx.x/16;
    s+=blockIdx.x*(pos+64);
    __shared__ float mx,inv,scores[4096];
    for(int i=t;i<=n;i+=256)scores[i]=s[i];
    __syncthreads();
    if(t<32) {
        float high=-3.402823e38f;
        for(int p=t;p<=n;p+=32)high=fmaxf(high,scores[p]);
        for(int j=16;j;j>>=1)high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,j));
        if(!t) mx=high;
    }
    __syncthreads();
    for(int p=t;p<=n;p+=256)scores[p]=expf(scores[p]-mx);
    __syncthreads();
    if(t<32){
        float total=0;
        for(int p=t;p<=n;p+=32)total+=scores[p];
        total=sum(total);
        if(!t)inv=1.f/total;
    }
    __syncthreads();
    for(int p=t;p<pos+64;p+=256)s[p]=p<=n ? scores[p]*inv : 0.f;
}
extern "C" __global__ void context_values(const float *s,const float *kv,int pos,float *out){
    constexpr int R=2;
    int t=threadIdx.x, group=blockIdx.x, h=blockIdx.y;
    s+=(group*R*8+h)*(pos+64);
    float acc[R]={};
    #pragma unroll 8
    for(int p=t/64;p<pos+64;p+=4) {
        float v=kv[(512+h*64)*(pos+64)+p*64+t%64];
        #pragma unroll
        for(int r=0;r<R;r++)acc[r]+=v*s[r*8*(pos+64)+p];
    }
    __shared__ float partial[R][256];
    #pragma unroll
    for(int r=0;r<R;r++)partial[r][t]=acc[r];
    __syncthreads();
    if(t<64){
        #pragma unroll
        for(int r=0;r<R;r++){
            int i=group*R+r;
            out[(i/2)*1024+(h*2+i%2)*64+t]=(partial[r][t]+partial[r][t+64])+(partial[r][t+128]+partial[r][t+192]);
        }
    }
}

// Every warp projects four rows for four tokens. The FMA and reduction
// order per entry are the same as in the single-row kernels.
template<int N,int T>
struct Dots { float a[N][T]; };

template<int N,int T,int separation>
__device__ __forceinline__ Dots<N,T> block_dots(const float *x, const Weight *w, int count) {
    Dots<N,T> dst={};
    int lane=threadIdx.x%32;
    #pragma unroll 4
    for(int j=lane;j<1024;j+=32){
        float xx[T];
        #pragma unroll
        for(int t=0;t<T;t++)xx[t]=x[min(t,count-1)*1024+j];
        #pragma unroll
        for(int row=0;row<N;row++){
            float v=value(w[1024*(row% (N/2) + (row/(N/2))*separation)+j]);
            #pragma unroll
            for(int t=0;t<T;t++)dst.a[row][t]=__fmaf_rn(v,xx[t],dst.a[row][t]);
        }
    }
    #pragma unroll
    for(int r=0;r<N;r++){
        #pragma unroll
        for(int t=0;t<T;t++)dst.a[r][t]=sum(dst.a[r][t]);
    }
    return dst;
}

extern "C" __global__ void context_qkv(const float *x, const Weight *q,const Weight *k,const Weight *v,
                         float *out,unsigned char *kv,int pos,const uint4 *paths,int count){
    constexpr int N=4,T=4;
    int group=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int h=group/(64/N), b=(group%(64/N))*(N/2);
    int row=h*64+b;
    int first=blockIdx.z*T;
    const Weight *m=row<1024?q+row*1024:row<1536?k+(row-1024)*1024:v+(row-1536)*1024;
    auto dot=block_dots<N,T,32>(x+first*1024,m,count-first);
    if(threadIdx.x%32==0){
        #pragma unroll
        for(int r=0;r<N/2;r++){
            #pragma unroll
            for(int t=0;t<T;t++){
                int z=first+t;
                if(z>=count) break;
                float a=dot.a[r][t],d=dot.a[r+N/2][t];
                if(row<1536){
                    int logical=paths ? int(paths[z].x) : pos+z;
                    float theta=logical*powf(10000.f,-(b+r)/32.f);
                    // Match the reference RoPE contraction on both half heads.
                    float u=__fmaf_rn(a,cosf(theta),__fmul_rn(-d,sinf(theta)));
                    float v2=__fmaf_rn(d,cosf(theta),__fmul_rn(a,sinf(theta)));
                    a=u;d=v2;
                }
                float *dst=row<1024?out+z*1024+row:((float*)(kv+kv_offset(pos+z)))+row-1024;
                dst[r]=a; dst[r+32]=d;
            }
        }
    }
}

extern "C" __global__ void context_project(const float *src,const Weight *w,float *dst,int count){
    int row=(blockIdx.x*4+threadIdx.x/32)*4;
    int token=blockIdx.z*4;
    auto dot=block_dots<4,4,2>(src+token*1024,w+row*1024,count-token);
    if(threadIdx.x%32==0){
        #pragma unroll
        for(int t=0;t<4;t++){
            if(token+t>=count) break;
            #pragma unroll
            for(int r=0;r<4;r++)
                dst[(token+t)*1024+row+r]+=.22f*dot.a[r][t];
        }
    }
}
