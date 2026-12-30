// Exact Lloyd minimisation over observed overlapping cells. Frozen 32-D descriptors.
// For either split measurement, two children contribute half a parent apiece.
#include <algorithm>
#include <cstdint>
constexpr int K = 2048;
extern "C" void step18(
    int n, const uint16_t *z, const uint16_t *obs, const uint16_t *choice,
    const float *cost, const float *a, const float *x, const float *i, const float *d,
    const float *f, const float *centre, uint16_t *out) {
  const int density[6]={0,1,2,2,3,3};
  for(int q=0;q<n;q++){
    const uint16_t *p=obs+6*q;
    uint16_t best=z[q], ids[13]={best};
    if(best==0){out[q]=0;continue;}
    int count=1;
    for(int b=0;b<6;b++){
      for(int j=0;j<2;j++){
        auto h=choice[(density[b]*K+p[b])*2+j];
        if(h && std::find(ids,ids+count,h)==ids+count)ids[count++]=h;
      }
    }
    float highest=-1.e30f;
    for(int j=0;j<count;j++){
      int r=ids[j], v=K*r;
      float sim=0.f;
      for(int k=0;k<32;k++)sim+=f[32*q+k]*centre[32*r+k];
      sim+=a[v+p[0]]+x[v+p[1]]+
          .5f*((i[v+p[2]]+i[v+p[3]])+(d[v+p[4]]+d[v+p[5]]));
      float gain=2.f*sim-cost[r];
      if(gain>highest){best=r;highest=gain;}
    }
    out[q]=best;
  }
}
