// Read-only, same-camera diagnostic. Reuse tile membership and ordering already
// computed by FHGS. The reference is D19 with exactly one physical row per UID.
#include <cuda_runtime.h>
#include <math.h>
struct Rays {
    const int2* ranges;
    const int* list;
    const float2* xy;
    const float* mats;
    const float4* norm;
    const float* rgb;
    const int* uid;
};
struct Mass {int uid;float weight;};
struct Result {
    float rgb0[3], alpha0, rgb1[3], alpha1;
    float tv,group,tag,source_transmission;
    float n0,n1,max0,max1;
};
__device__ __forceinline__ float3 project(float f,const float *w,const float *u){
    return {f*w[0]-u[0],f*w[1]-u[1],f*w[2]-u[2]};
}
__global__ void trace(int w,int start,int count,Rays a,Rays b,const int *groups,
                      Mass *scratch,int cap,Result *out,int *overflow) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int px=start+i, x=px%w,y=px/w,tile=(y>>4)*((w+15)>>4)+(x>>4);
    Mass *base=scratch+i;
    int size=0;
    Result stat{};
    double loss=0.,gain=0.;
    float delta[48]={0};
    // tag is a separately rendered, fixed subset. Its signed change must fit the bound.
    float tag=0.f;
    for (int pass=0;pass!=2;++pass) {
        Rays s=pass?b:a;
        int2 r=s.ranges[tile];
        int accepted=0;
        float T=1.f,peak=0.f,red=0.f,green=0.f,blue=0.f;
        for(int j=r.x;j<r.y;++j){
            int id=s.list[j],uid=pass?s.uid[id]:id;
            const float *u=s.mats+9*id,*v=u+3,*q=v+3;
            float3 l=project(x,q,u),h=project(y,q,v);
            float z=l.x*h.y-l.y*h.x;
            if (z==0.f) continue;
            float rx=(l.y*h.z-l.z*h.y)/z,ry=(l.z*h.x-l.x*h.z)/z;
            float2 c=s.xy[id];
            float dx=c.x-x,dy=c.y-y;
            float d=fminf(rx*rx+ry*ry,2.f*(dx*dx+dy*dy));
            float depth=rx*q[0]+ry*q[1]+q[2];
            if (depth<.2f)continue;
            float alpha=fminf(.99f,s.norm[id].w*expf(-.5f*d));
            if (alpha<1.f/255.f)continue;
            float next=T*(1.f-alpha);
            if (next<.0001f)break;
            float mw=T*alpha;
            T=next;
            int group=groups[uid];
            ++accepted;
            red+=s.rgb[3*id]*mw;green+=s.rgb[3*id+1]*mw;blue+=s.rgb[3*id+2]*mw;
            peak=fmaxf(peak,mw);
            delta[group]+=pass?mw:-mw;
            if (group<24)tag+=pass?mw:-mw;
            if (!pass){
                if (size>=cap){atomicAdd(overflow,1);return;}
                base[size*count]=Mass{uid,mw};
                ++size;
            } else {
                // Greedily match against the remaining *same UID* reference mass.
                // All siblings together consume at most its original contribution.
                for(int k=0;k<size;++k){
                    Mass &src=base[k*count];
                    if(src.uid!=uid)continue;
                    float common=fminf(mw,src.weight);
                    src.weight-=common;
                    mw-=common;
                    break;
                }
                gain+=mw;
            }
        }
        if (pass) {
            stat.alpha1=1.f-T;stat.n1=accepted;stat.max1=peak;
            stat.rgb1[0]=red;stat.rgb1[1]=green;stat.rgb1[2]=blue;
        } else {
            stat.alpha0=1.f-T;stat.n0=accepted;stat.max0=peak;
            stat.rgb0[0]=red;stat.rgb0[1]=green;stat.rgb0[2]=blue;
        }
    }
    for(int j=0;j<size;++j)loss+=base[j*count].weight;
    double groupsum=0.;
    for(int j=0;j<48;++j)groupsum+=fabsf(delta[j]);
    const float trans=fabsf(stat.alpha0-stat.alpha1);
    stat.tv=.5*(loss+gain+trans);
    stat.group=.5*(groupsum+trans);
    stat.tag=tag;
    stat.source_transmission=loss-gain-(stat.alpha0-stat.alpha1);
    out[px]=stat;
}
extern "C" int variation(int h,int w,Rays a,Rays b,const int* groups,Mass* scratch,int cap,
                         int limit,Result* out,int *overflow){
    for(int i=0;i<h*w;i+=limit){
        int n=h*w-i;
        if(n>limit)n=limit;
        trace<<<(n+127)/128,128>>>(w,i,n,a,b,groups,scratch,cap,out,overflow);
    }
    return cudaGetLastError();
}
