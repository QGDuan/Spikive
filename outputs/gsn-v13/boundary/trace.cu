// Fixed-seed random walks on the 12-neighbor physical graph.
// Accumulate only integer hit counts. The lookup to the compressed
// synapse address is used at observation times, never for motion.
#include <cuda_runtime.h>
#include <cstdint>
using U=uint32_t;
__device__ __forceinline__ U scramble(U x){
    x^=x>>16; x*=0x7feb352du; x^=x>>15;x*=0x846ca68bu; x^=x>>16;return x;
}
__device__ __forceinline__ U next(U &s){
    s^=s<<13;s^=s>>17;s^=s<<5;return s;
}
__global__ void trace(const int n,const int walkers,const int *adj,const float4 *cdf,
        const int *cell,int* counts,int depth){
    U tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=U(n*walkers))return;
    int i=tid/walkers,c=cell[i];
    if(c==0)return;
    int j=i;
    U rnd=scramble(tid+1);
    int clock=0;
    for(int level=0;level<depth;level++){
        const int end=8<<(2*level);
        for(;clock<end;clock++){
            // Read all packed prefix sums before selecting the edge.
            int q=3*j;float4 a=cdf[q],b=cdf[q+1],d=cdf[q+2];
            float r=float(next(rnd)>>8)*0x1p-24f;
            int k=int(r>=a.x)+int(r>=a.y)+int(r>=a.z)+int(r>=a.w)
                 +int(r>=b.x)+int(r>=b.y)+int(r>=b.z)+int(r>=b.w)
                 +int(r>=d.x)+int(r>=d.y)+int(r>=d.z);
            if(r<d.w) j=adj[12*j+k];
        }
        atomicAdd(counts+level*2048*2048+c*2048+cell[j],1);
    }
}
extern "C" int launch(int n,int walkers,const int *adj,const float4 *cdf,const int* cell,int*counts,
                      int depth,cudaStream_t stream) {
    trace<<<(n*walkers+255)/256,256,0,stream>>>(n,walkers,adj,cdf,cell,counts,depth);
    return int(cudaPeekAtLastError());
}
