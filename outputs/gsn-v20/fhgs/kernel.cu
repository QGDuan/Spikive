// Sparse FHGS mini-batches. All camera projection and ordering come from native
// rasterizer buffers. Never use the rendered color of the union as an input.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

struct alignas(16) Path {
    int id; float raw; __half2 rg; __half2 bf;
};
struct alignas(16) Ray {
    int off, len; __half2 rg; __half2 bf;
};
struct alignas(16) Grad {
    float x,y,z,w,mass;
    float loss;
    float power;
    float count;
};
struct alignas(16) Rule {int start,end,parent; float opa;};

__device__ __forceinline__ float3 plane(float p,const float* w,const float* u) {
    return make_float3(p*w[0]-u[0],p*w[1]-u[1],p*w[2]-u[2]);
}
__host__ __device__ __forceinline__ float sq(float x) {return x*x;}

template<int MODE> __global__ void collect(int H,int W,const int2 *ranges,const int *ids,
    const float2 *xy,const float *m,const float4 *no,const float *rgb,
    const float *truth,const float *pred, const bool* clamped, float *probe,
    const int *px,int count,int *counter,int capacity,Ray *rays,Path *paths) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int p=px[i], x=p%W,y=p/W, wh=H*W;
    int2 span=ranges[(y>>4)*((W+15)>>4)+(x>>4)];
    float3 c=make_float3(truth[p],truth[p+wh],truth[p+2*wh]);
    float3 e=make_float3(c.x-pred[p],c.y-pred[p+wh],c.z-pred[p+2*wh]);
    float T=1;
    int j=0,off=0;
    if constexpr (MODE==2) { off=rays[i].off; }
    for(int s=span.x;s<span.y;s++){
        int id=ids[s];
        const float *b=m+9*id,*v=b+3,*w=b+6;
        float3 k=plane(x,w,b),l=plane(y,w,v);
        float z=k.x*l.y-k.y*l.x;
        if(z==0) continue;
        float u0=(k.y*l.z-k.z*l.y)/z,u1=(k.z*l.x-k.x*l.z)/z;
        float2 center=xy[id];
        float surf=u0*u0+u1*u1;
        float screen=2.f*(sq(center.x-x)+sq(center.y-y));
        if(u0*w[0]+u1*w[1]+w[2]<.2f) continue;
        float a=no[id].w*expf(-.5f*fminf(surf,screen));
        if constexpr (MODE==0){
            a=fminf(a,.99f);
            if (a<1.f/255)continue;
            float t=T*(1-a);
            if(t<.0001f)break;
            // A scale-normalised color dipole. Reject screen-filtered rays.
            if(surf<=screen && T*a>1e-5f){
                float *p0=probe+id*8;
                for(int b=0;b<2;b++){
                    float k=(b?u1:u0),f=T*a*k;
                    atomicAdd(p0+4*b+0,f*e.x);
                    atomicAdd(p0+4*b+1,f*e.y);
                    atomicAdd(p0+4*b+2,f*e.z);
                    atomicAdd(p0+4*b+3,k*f);
                }
            }
            T=t;
        } else {
            if(a*(1.f+1.f/8)<1.f/255.f)continue;
            if constexpr(MODE==2) {
                if (off+j<capacity) {
                    float r=clamped[id*3]?-1.f:rgb[id*3];
                    float g=clamped[id*3+1]?-1.f:rgb[id*3+1];
                    float b=clamped[id*3+2]?-1.f:rgb[id*3+2];
                    paths[off+j]=Path{id,a,__floats2half2_rn(r,g),__floats2half2_rn(b,0)};
                }
            }
            ++j;
            // Upper bound on surviving transmittance in every mini-batch.
            // Account only for always-active parents at minimum opacity.
            const Rule r=reinterpret_cast<const Rule*>(probe)[id];
            if(r.start==0 && r.end>30000 && .875f*a>=1.f/255.f){
                T*=1.f-.875f*a;
                if(T<.00009f)break;
            }
        }
    }
    if constexpr(MODE==1){
        int at=atomicAdd(counter,j);
        rays[i]=Ray{at,j,__floats2half2_rn(c.x,c.y),__floats2half2_rn(c.z,0.f)};
    }
    if constexpr(MODE==2){
        if (j!=rays[i].len) atomicAdd(counter+1,1);
    }
}

extern "C" int trace20(int mode,int H,int W,const int2* ranges,const int *ids,
    const float2 *xy,const float *m,const float4 *no,const float *rgb,
    const float *truth,const float *pred,const bool*clamped,float *probe,
    const int *px,int count,int *counter,int capacity,Ray *rays,Path *paths){
#define FIRE(T) collect<T><<<(count+127)/128,128>>>(H,W,ranges,ids,xy,m,no,rgb,truth,pred,clamped,probe,px,count,counter,capacity,rays,paths)
    if(mode==0){FIRE(0);}else if(mode==1){FIRE(1);}else{FIRE(2);}
    return cudaGetLastError();
}

__device__ __forceinline__ unsigned int permute20(unsigned int x){
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float3 col(const Path &s, const float4 &delta, float3 &valid){
    float2 rg=__half22float2(s.rg);
    float b=__low2float(s.bf);
    float3 f={rg.x+delta.x,rg.y+delta.y,b+delta.z};
    valid={float(f.x>=0),float(f.y>=0),float(f.z>=0)};
    return {fmaxf(0.f,f.x),fmaxf(0.f,f.y),fmaxf(0.f,f.z)};
}
__global__ void grad20(int n,int pool,const Ray* rays,const Path* paths,const Rule* rules,
    int step,int batch,int batch_id,float4* delta,Grad* grad, float4* log, float* probe){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=2*batch)return;
    int dense=j/batch;
    int sample=j-dense*batch;
    int i=probe?sample:__umulhi(permute20(sample+(batch_id+1)*batch),pool);
    const Ray ray=rays[i];
    int t=dense?step:0;
    grad+=dense*n;delta+=dense*n;
    float3 out={0,0,0};
    float trans=1;
    int last=0;
    for(int k=0;k<ray.len;k++){
        const Path e=paths[ray.off+k];
        const Rule r=rules[e.id];
        if(t<r.start||t>=r.end)continue;
        float4 h=delta[e.id];
        float a=fminf(.99f,e.raw*(1.f+h.w));
        if(a<1.f/255.f) continue;
        float nt=trans*(1-a);
        if(nt<.0001f)break;
        float3 valid,c=col(e,h,valid);
        out.x+=c.x*(a*trans);out.y+=c.y*(a*trans);out.z+=c.z*(a*trans);
        trans=nt;
        last=k+1;
    }
    if(probe){
        int l=j*4;probe[l]=out.x;probe[l+1]=out.y;probe[l+2]=out.z;probe[l+3]=1-trans;
        return;
    }
    const float2 rg=__half22float2(ray.rg);
    const float b=__low2float(ray.bf);
    float3 r={rg.x-out.x,rg.y-out.y,b-out.z};
    if(batch_id%100==99 || batch_id==0){
        float4* x=log+2*batch_id+dense;
        atomicAdd(&x->x,(r.x*r.x+r.y*r.y+r.z*r.z)/3);
        atomicAdd(&x->y,1-trans);atomicAdd(&x->z,float(last>0));
        atomicAdd(&x->w,float(last));
    }
    // Charbonnier loss in RGB, soft transition at four code values.
    float q=rsqrtf(1.f+(r.x*r.x+r.y*r.y+r.z*r.z)*(255.f*255.f/48.f));
    r.x*=q;r.y*=q;r.z*=q;
    trans=1;
    float3 tail=out;
    for(int k=0;k<last;k++){
        const Path e=paths[ray.off+k];
        int id=e.id;
        const Rule rr=rules[id];
        if(t<rr.start || t>=rr.end)continue;
        float4 h=delta[id];
        float alpha=e.raw*(1.f+h.w);
        float a=fminf(.99f,alpha);
        if(a<1.f/255.f)continue;
        float3 valid,c=col(e,h,valid);
        float w=a*trans;
        // dC / du = alpha_base * (T c - (C-Cprefix))/(1-alpha).
        float g=(r.x*(trans*c.x-tail.x)+r.y*(trans*c.y-tail.y)+r.z*(trans*c.z-tail.z));
        g=(alpha<.99f)?g*e.raw/(1-a):0;
        atomicAdd(&grad[id].x,w*r.x*valid.x);
        atomicAdd(&grad[id].y,w*r.y*valid.y);
        atomicAdd(&grad[id].z,w*r.z*valid.z);
        atomicAdd(&grad[id].w,g);
        atomicAdd(&grad[id].mass,w);
        trans*=1-a;
        tail.x-=w*c.x;tail.y-=w*c.y;tail.z-=w*c.z;
    }
}
__device__ __forceinline__ float clamp20(float v,float lo,float hi){return fmaxf(lo,fminf(hi,v));}
__global__ void optimize20(int n,int t,int batch_id,const Rule *rules,float4* delta,Grad* grad,float rate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*n)return;
    if (grad[i].mass==0.f) return;
    float4 d=delta[i];Grad g=grad[i];
    float q=rate/(1.f+g.mass);
    // Prior equivalent to one observed unit of visible mass.
    d.x=clamp20(d.x+q*(g.x-g.mass*d.x),-.062f,.062f);
    d.y=clamp20(d.y+q*(g.y-g.mass*d.y),-.062f,.062f);
    d.z=clamp20(d.z+q*(g.z-g.mass*d.z),-.062f,.062f);
    float mx=fminf(.124f,.999999f/rules[i<n?i:i-n].opa - 1.f);
    d.w=clamp20(d.w+q*(g.w-.25f*g.mass*d.w),-.124f,fmaxf(0.f,mx));
    delta[i]=d;
    grad[i]=Grad{};
}
__global__ void inherit20(int n,int t,const Rule *rules,float4* delta) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || rules[i].start!=t) return;
    float4 p=delta[n+rules[i].parent];
    // Inherit DC. Reset opacity changes to the analytic moment solution.
    delta[n+i]=make_float4(p.x,p.y,p.z,0);
}
extern "C" int learn20(int n,int pool,const Ray* rays,const Path* paths,const Rule* rules,
    int lo,int count,int batch,float4* delta, Grad* grad,float4* log, float* probe) {
    if(probe){
        grad20<<<(2*batch+127)/128,128>>>(n,pool,rays,paths,rules,lo,batch,0,delta,grad,log,probe);
    }else{
        for(int k=lo;k<lo+count;k++){
            if(k>500 && k<15000 && k%100==0)inherit20<<<(n+255)/256,256>>>(n,k,rules,delta);
            grad20<<<(2*batch+127)/128,128>>>(n,pool,rays,paths,rules,k,batch,k-1,delta,grad,log,nullptr);
            float rate=.15f*(.05f+.95f*sq(cosf(k*(1.570796326795f/30000))));
            optimize20<<<(2*n+255)/256,256>>>(n,k,k-1,rules,delta,grad,rate);
        }
    }
    return cudaGetLastError();
}
