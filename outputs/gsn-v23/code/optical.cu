// Native FHGS alpha walk, using the renderer's sorted tile list. No cap on ray length.
// A[p,u] = sum of T alpha over physical children of u. Store triplets until
// the adjoint, so two children may interleave with another family in depth.
#include <cuda_runtime.h>
#include <cmath>
struct Rays { const int2* ranges; const int* list; const float2* xy; const float* mats; const float4* norm; const float* rgb; const int *uid; };
__device__ __forceinline__ float3 project(float f,const float *w,const float *u){
    return {f*w[0]-u[0],f*w[1]-u[1],f*w[2]-u[2]};
}
template<bool count>
__global__ void walk(int h,int w,int a,int b,Rays s,const int *mask,int *offs,int *idx,int *pixel,float *mass,float *check){
  int px=blockIdx.x*blockDim.x+threadIdx.x;
  if(px>=w*h)return;
  int x=px%w,y=px/w,tile=(y>>4)*((w+15)>>4)+(x>>4);
  int cell=((2*y+1)*a/(2*h))*b+(2*x+1)*b/(2*w);
  float T=1.f,c=0.f;int ptr=count?0:offs[px];
  int2 r=s.ranges[tile];
  for(int j=r.x;j<r.y;j++){
    int id=s.list[j];
    const float *u=s.mats+9*id,*v=u+3,*q=v+3;
    float3 l=project(x,q,u),g=project(y,q,v);
    float z=l.x*g.y-l.y*g.x;
    if(z==0.f)continue;
    float rx=(l.y*g.z-l.z*g.y)/z,ry=(l.z*g.x-l.x*g.z)/z;
    float2 center=s.xy[id];float dx=center.x-x,dy=center.y-y;
    float dist=fminf(__fmaf_rn(rx,rx,__fmul_rn(ry,ry)),2.f*__fmaf_rn(dx,dx,__fmul_rn(dy,dy)));
    float depth=rx*q[0]+ry*q[1]+q[2];
    if(depth<.2f)continue;
    float alpha=fminf(.99f,s.norm[id].w*expf(-.5f*dist));
    if(alpha<1.f/255.f)continue;
    float next=T*(1.f-alpha);if(next<.0001f)break;
    float val=T*alpha;T=next;
    if(!count){
      const int owner=s.uid[id];
      idx[ptr]=owner;pixel[ptr]=cell;mass[ptr]=val;
      if(mask[owner])c+=val;
    }
    ptr++;
  }
  if(count)offs[px+1]=ptr;
  else{
    check[px]=1.f-T;check[px+h*w]=ptr==offs[px+1]?c:-100.f;
  }
}
extern "C" int contacts(int h,int w,int a,int b,Rays s,const int *mask,int *offs,int *idx,int *px,float *mass,float *check){
  int grid=(h*w+127)/128;
  if(!idx)walk<true><<<grid,128>>>(h,w,a,b,s,mask,offs,idx,px,mass,check);
  else walk<false><<<grid,128>>>(h,w,a,b,s,mask,offs,idx,px,mass,check);
  return cudaGetLastError();
}
// Sum receiver footprints times this seed's own soft foreground map.
// Only the prompt's real pre-decision contacts are gathered.
__global__ void dot(int n,const int *start,const int *cell,const float *mass,const int *ep,const int *row,
                    int nc,const float *fg,float *out){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int g=row[i],q=ep[i];
    const float *s=fg+nc*q;
    double y=0;
    for(int j=start[g];j<start[g+1];j++)y+=double(mass[j])*s[cell[j]];
    out[i]=y;
}
extern "C" int adjoint(int n,const int *start,const int *cell,const float *mass,const int *ep,const int *row,
                       int nc,const float *fg,float *out){
    dot<<<(n+127)/128,128>>>(n,start,cell,mass,ep,row,nc,fg,out);return cudaGetLastError();
}
