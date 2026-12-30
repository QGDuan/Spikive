// Ordered, synchronous, single-use spikes; blocked is the conservative B+G < 0 bound.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
extern "C" int solve32(int n,int k,int seed,const int*dst,const float*W,
 const float*b,const float*amp,float G,float rho,float launch,int*ids,int*ticks,uint8_t*need,
 int*stats,uint8_t*seen,uint8_t*blocked) {
 if(n<=0||seed<0||seed>=n||k<1||k>16||G<0||rho<0||rho>1)return -1;
 std::vector<float> M(n),sum(n);
 std::vector<int> incoming(n,-1),last(n,-1),batch;
 std::vector<uint8_t> fired(n);
 int first=0,nf=1,t=0,events=0,integrated=0;
 ids[0]=seed;ticks[0]=0;need[0]=0;fired[seed]=seen[seed]=1;
 while(first<nf){
   ++t;batch.clear();
   for(int j=first;j<nf;++j){
      int i=ids[j];
      for(int edge=16*i;edge<16*i+k;edge++){
        int h=dst[edge];
        if(fired[h]||blocked[h]||W[edge]<=0||amp[i]<=0)continue;
        seen[h]=1;
        if(b[h]+G+(t==1?std::max(launch,0.f):0.f)<0){blocked[h]=1;continue;}
        if(incoming[h]!=t){batch.push_back(h);incoming[h]=t;sum[h]=0;}
        sum[h]+=W[edge]*amp[i];events++;
      }
   }
   first=nf;
   for(int h:batch){
      if(last[h]>=0){M[h]*=std::pow(rho,float(t-last[h]));integrated++;}
      M[h]+=sum[h];last[h]=t;
      const float threshold=b[h]+(t==1?launch:0.f);
      if(threshold+G*M[h]/(1+M[h])>=0){
       ids[nf]=h;ticks[nf]=t;need[nf]=threshold+G*sum[h]/(1+sum[h])<0;
       fired[h]=1;nf++;
      }
   }
 }
 stats[0]=events;stats[1]=integrated;
 return nf;
}
