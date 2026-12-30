// Diagnostic synchronous propagation. The per-tick intercept may switch once.
// A permanently blocked row must be unreachable under both intercepts.
#include <cstdint>
#include <cmath>
#include <vector>
extern "C" int phase(int n, int seed, const int *dst, const float *w,
 const float *early,const float *late,const float *amp,float gain,float rho,
 int *ids,int *ticks) {
 std::vector<float> m(n),sum(n);
 std::vector<int> last(n,-1),idx(n,-1),batch;
 std::vector<uint8_t> active(n);
 ids[0]=seed;ticks[0]=0;active[seed]=1;
 int begin=0,end=1;
 for(int t=1;begin<end;t++){
  batch.clear();
  for(int a=begin;a<end;a++){
   int src=ids[a];
   for(int k=16*src;k<16*src+16;k++){
    int i=dst[k];
    if(active[i]||w[k]<=0||amp[src]<=0) continue;
    if(early[i]+gain<0 && late[i]+gain<0)continue;
    if(idx[i]!=t){batch.push_back(i);idx[i]=t;sum[i]=0;}
    sum[i]+=w[k]*amp[src];
   }
  }
  begin=end;
  auto b=t==1?early:late;
  for(auto i:batch){
   if(last[i]>=0)m[i]*=std::pow(rho,float(t-last[i]));
   m[i]+=sum[i];last[i]=t;
   if(b[i]+gain*m[i]/(1+m[i])>=0){
    active[i]=1;ids[end]=i;ticks[end]=t;end++;
   }
  }
 }
 return end;
}
