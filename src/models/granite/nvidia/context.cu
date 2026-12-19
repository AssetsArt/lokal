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
