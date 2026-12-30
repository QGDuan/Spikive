// Optical adjoint and projection for ten direction columns, without materializing dense K.
// Tile order and thresholds are exactly those of the same FHGS raster pass.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
struct Rays {
    const int2* ranges; const int* list; const float2* xy;
    const float* mats; const float4* norm; const float* rgb; const int *uid;
};
__device__ __forceinline__ float3 project(float f,const float *w,const float *u) {
    return {f*w[0]-u[0],f*w[1]-u[1],f*w[2]-u[2]};
}
__device__ __forceinline__ void add(unsigned long long *acc,float v) {
    atomicAdd(acc,(unsigned long long)__double2ll_rn((double)v*4294967296.));
}
template<int mode>
__global__ void walk(int n,int w,Rays s,const float *images,unsigned long long *acc,const float *theta,float *out) {
    int px=blockIdx.x*blockDim.x+threadIdx.x;
    if(px>=n)return;
    int x=px%w,y=px/w,tile=(y>>4)*((w+15)>>4)+(x>>4);
    float T=1.f,orig[3]={0.f},proj[21]={0.f};
    int2 r=s.ranges[tile];
    for(int j=r.x;j<r.y;++j) {
        int id=s.list[j];
        const float *u=s.mats+9*id,*v=u+3,*q=v+3;
        float3 l=project(x,q,u),h=project(y,q,v);
        float z=l.x*h.y-l.y*h.x;
        if(z==0.f)continue;
        float rx=(l.y*h.z-l.z*h.y)/z,ry=(l.z*h.x-l.x*h.z)/z;
        float2 center=s.xy[id];float dx=center.x-x,dy=center.y-y;
        float dist=fminf(__fmaf_rn(rx,rx,__fmul_rn(ry,ry)),2.f*__fmaf_rn(dx,dx,__fmul_rn(dy,dy)));
        float depth=rx*q[0]+ry*q[1]+q[2];
        if(depth<.2f)continue;
        float alpha=fminf(.99f,s.norm[id].w*expf(-.5f*dist));
        if(alpha<1.f/255.f)continue;
        float next=T*(1.f-alpha);if(next<.0001f)break;
        float a=T*alpha;T=next;
        int k=s.uid[id];
        if(mode==0 || mode==2) {
            auto b=acc+16*k;
            add(b,a);
            #pragma unroll
            for(int ch=0;ch<15;ch++){
                if(mode==2 && ch<9)continue;
                float v=images[ch*n+px];
                if(ch>=6 && ch<9)v-=s.rgb[3*id+ch-6];
                add(b+1+ch,a*v);
            }
        } else {
            #pragma unroll
            for(int ch=0;ch<21;ch++)proj[ch]+=a*theta[21*k+ch];
        }
        #pragma unroll
        for(int ch=0;ch<3;ch++)orig[ch]+=a*s.rgb[3*id+ch];
    }
    #pragma unroll
    for(int ch=0;ch<3;ch++)out[n*ch+px]=orig[ch];
    out[3*n+px]=1.f-T;
    if(mode==1){
        #pragma unroll
        for(int ch=0;ch<21;ch++)out[n*(4+ch)+px]=proj[ch];
    }
}
extern "C" int gather(int h,int w,Rays s,const float* f,unsigned long long* m,const float* theta,float* out,int mode) {
    if(mode==0)walk<0><<<(h*w+127)/128,128>>>(h*w,w,s,f,m,theta,out);
    if(mode==1)walk<1><<<(h*w+127)/128,128>>>(h*w,w,s,f,m,theta,out);
    if(mode==2)walk<2><<<(h*w+127)/128,128>>>(h*w,w,s,f,m,theta,out);
    return cudaGetLastError();
}
