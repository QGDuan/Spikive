// A different camera is required for the second factor. Missing co-observations never cast a vote.
#include <cuda_runtime.h>
#include <cmath>
__global__ void confidence(const int *obs, const int *mask, int views,
    const int *ii,const int *jj,int width,int n,const float*bank,const float*center,const float*dev,
    float*pair,int*count) {
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 if(p>=n)return;
 int i=ii[p/width],j=jj[p],v=views & mask[i] & mask[j];
 const int m=__popc(v);count[p]=m;
 float vote=0,mass=0,diagonal=0;
 if(m>1){
   while(v){
     int k=__ffs(v)-1;
     float z=bank[(obs[i*15+k]<<12)+(obs[j*15+k]&4095)]-*center;
     float a=z*rsqrtf(z*z+(*dev)*(*dev)+1.e-12f);
     vote+=a;mass+=fabsf(a);diagonal+=a*fabsf(a);
     v&=v-1;
   }
 }
 pair[p]=m>1?(vote*mass-diagonal)/float(m*(m-1)):0.f;
}
extern "C" int repeat32(const int*obs,const int*mask,int views,const int*i,const int*j,int width,int n,
    const float*bank,const float*ctr,const float*sd,float*out,int*cnt,cudaStream_t stream){
 confidence<<<(n+127)/128,128,0,stream>>>(obs,mask,views,i,j,width,n,bank,ctr,sd,out,cnt);
 return cudaGetLastError();
}
