// Raw vectors are read-only. The two scalar null responses are subtracted at the synapse.
#include <cuda_runtime.h>
__global__ void contacts(const float*x,const float*diag,int d,const int*grid,const int*bits,const int*primary,
 int views,const int*left,const int*right,int cols,int n,float*out){
 int p=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x%32;
 if(p>=n)return;
 int i=left[p/cols],j=right[p],common=bits[i]&bits[j]&views;
 float u=0;int count=0;
 do{
  int v=__ffs(common)-1,a=common?grid[i*15+v]:primary[i],b=common?grid[j*15+v]:primary[j];
  if(a<0||b<0){if(!lane)out[p]=-2;return;}
  float s=0;
  for(int k=lane;k<d;k+=32){float z=x[a*d+k]-x[b*d+k];s+=z*z;}
  for(int k=16;k;k>>=1)s+=__shfl_down_sync(0xffffffff,s,k);
  if(!lane){
   float r=diag[a],t=diag[b];
   u+=fmaxf(-1.f,fminf(1.f,(r+t-s)*.5f*rsqrtf(r*t)));
  }
  count++;common&=common-1;
 }while(common);
 if(!lane)out[p]=u/count;
}
extern "C" int contacts35(const float*x,const float*diag,int d,const int*grid,const int*bits,const int*primary,
 int views,const int*left,const int*right,int cols,int n,float*out,cudaStream_t stream){
 contacts<<<(n+3)/4,128,0,stream>>>(x,diag,d,grid,bits,primary,views,left,right,cols,n,out);
 return cudaGetLastError();
}
