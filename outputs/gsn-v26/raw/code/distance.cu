// Compute a scalar synaptic distance from intact native rows. No transformed descriptors are produced.
#include <cuda_runtime.h>
__global__ void links(const float *tokens,int dim,const int *obs,const int *valid,const int *best,
    int mask,const int *lhs,const int*rhs,int nr,int total,float *out){
 int p=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(p>=total)return;
 int u=lhs?lhs[p/nr]:p/nr,v=rhs[p];
 int both=valid[u]&valid[v]&mask;float dist=0.f;int count=0;
 do{
  int k=__ffs(both)-1;
  int a=both?obs[u*15+k]:best[u],b=both?obs[v*15+k]:best[v];
  if(a<0||b<0){if(!l)out[p]=-1.f;return;}
  if(a!=b){
   float sum=0;
   for(int c=l;c<dim;c+=32){
    float delta=tokens[a*dim+c]-tokens[b*dim+c];
    sum+=delta*delta;
   }
   #pragma unroll
   for(int shift=16;shift;shift/=2)sum+=__shfl_down_sync(0xffffffff,sum,shift);
   if(!l)dist+=log1pf(sum);
  }
  count++;both&=both-1;
 }while(both);
 if(!l)out[p]=dist/count;
}
extern "C" int calculate(const float* tokens,int dim,const int*obs,const int*valid,const int*best,int mask,
    const int*lhs,const int*rhs,int nr,int total,float*out,cudaStream_t stream){
 links<<<(total+3)/4,128,0,stream>>>(tokens,dim,obs,valid,best,mask,lhs,rhs,nr,total,out);
 return cudaGetLastError();
}
