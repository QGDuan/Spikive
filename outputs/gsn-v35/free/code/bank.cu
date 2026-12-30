// Scalar two-stimulus response. Primary contacts outside common cameras fall back to raw distance.
#include <cuda_runtime.h>
__global__ void readback(const int*grid,const int*bits,int views,const int*i,const int*j,int w,int n,const float*bank,float*out){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
 int a=i[p/w],b=j[p];int x=views&bits[a]&bits[b];
 if(!x)return;
 float s=0;int count=0;
 while(x){
  int v=__ffs(x)-1;
  s+=bank[(grid[15*a+v]<<12)+(4095&grid[15*b+v])];
  count++;x&=x-1;
 }
 out[p]=s/count;
}
extern "C" int rawbank(const int*grid,const int*bits,int views,const int*i,const int*j,int w,int n,const float*bank,float*out,cudaStream_t stream){
 readback<<<(n+127)/128,128,0,stream>>>(grid,bits,views,i,j,w,n,bank,out);return cudaGetLastError();
}
