// Exact D19 optical traversal (FHGS surfel raster). Only conditional radiance changes.
#include <cuda_runtime.h>
#include <cmath>
struct Rays { const int2* ranges; const int* list; const float2* xy; const float* mats; const float4* norm; const float* rgb; const int *uid; };
__device__ __forceinline__ float3 project(float f,const float *w,const float *u){
    return {f*w[0]-u[0],f*w[1]-u[1],f*w[2]-u[2]};
}
__device__ __forceinline__ void add(unsigned long long *acc,float v){
  atomicAdd(acc,(unsigned long long)__double2ll_rn((double)v*134217728.));
}
template<bool fit>
__global__ void walk(int n,int w,Rays s,const float *gt,const float *c,unsigned long long *acc,const float *theta,float *out){
  int px=blockIdx.x*blockDim.x+threadIdx.x;
  if(px>=n)return;
  int x=px%w,y=px/w,tile=(y>>4)*((w+15)>>4)+(x>>4);
  float T=1.f,dc[3]={0},ac[3]={0},err[3],orig[3]={0},loss=0.f;
  if(fit)for(int k=0;k<3;k++)err[k]=gt[k*n+px]-c[k*n+px];
  int2 r=s.ranges[tile];
  for(int j=r.x;j<r.y;j++){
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
    float X=tanhf(rx),Y=tanhf(ry);
    if(fit){
      auto b=acc+15*id;
      add(b,a);add(b+1,a*X);add(b+2,a*Y);
      add(b+3,a*X*X);add(b+4,a*X*Y);add(b+5,a*Y*Y);
      for(int k=0;k<3;k++){
        float v=a*err[k];add(b+6+k,v);add(b+9+k,X*v);add(b+12+k,Y*v);
      }
    }else{
      const float *coeff=theta+9*id;
      float left=.5f-.5f*X,top=.5f-.5f*Y;
      float m0=(a*left)*top,m1=(a*left)*(1-top),m2=(a*(1-left))*top,m3=(a*(1-left))*(1-top);
      loss+=fabsf(a-(m0+m1+m2+m3));
      for(int k=0;k<3;k++){
        orig[k]+=a*s.rgb[id*3+k];dc[k]+=a*coeff[k];
        ac[k]+=a*(X*coeff[k+3]+Y*coeff[k+6]);
      }
    }
  }
  if(!fit){
    out[n*9+px]=1.f-T;out[n*10+px]=loss;
    for(int k=0;k<3;k++){out[n*k+px]=orig[k];out[n*(k+3)+px]=dc[k];out[n*(k+6)+px]=ac[k];}
  }
}
extern "C" int sub(int h,int w,Rays s,const float *gt,const float *c,unsigned long long* acc,const float *theta,float *out){
  if(acc)walk<true><<<(h*w+127)/128,128>>>(h*w,w,s,gt,c,acc,theta,out);
  else walk<false><<<(h*w+127)/128,128>>>(h*w,w,s,gt,c,acc,theta,out);
  return cudaGetLastError();
}
