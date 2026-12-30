// One monotone assignment step for consensus kernel K-means. Zero is missing.
// Every candidate is an actually overlapping cell of an observed channel.
#include <cstdint>
#include <algorithm>
constexpr int K=2048;
inline float dot(const float* __restrict__ a,const float* __restrict__ b) {
    float v=0;
    for(int j=0;j<32;j++)v+=a[j]*b[j];
    return v;
}
extern "C" void step(
  int n, const uint16_t *z, const uint16_t *obs,
  const uint16_t *candidate,const float *cost,
  const float *u, const float *x, const float *i,
  const float *f, const float *centroid, uint16_t *out) {
  for(int a=0;a<n;++a) {
    const uint16_t *p=obs+4*a;
    uint16_t best=z[a],ids[9]={best};
    if(!best){out[a]=0;continue;}
    int nids=1;
    for(int b=0;b<4;b++) {
      int pos=(std::min(b,2)*K+p[b])*2;
      for(int rank=0;rank<2;rank++) {
        uint16_t q=candidate[pos+rank];
        if(q && std::find(ids,ids+nids,q)==ids+nids)ids[nids++]=q;
      }
    }
    float maxscore=-1e30f;
    for(int k=0;k<nids;k++) {
      int c=ids[k], offset=c*K;
      const float sim=u[offset+p[0]]+x[offset+p[1]]+
          .5f*(i[offset+p[2]]+i[offset+p[3]]);
      float s=2*(sim+dot(f+32*a,centroid+32*c))-cost[c];
      if(s>maxscore){maxscore=s;best=c;}
    }
    out[a]=best;
  }
}
