// Dense per-view scan of compact, deduplicated view tokens. No device transfer.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
static int u32(const uint8_t*& b){int x;memcpy(&x,b,4);b+=4;return x;}
static int word(const uint8_t* b){return b[0]|(b[1]<<8);}
extern "C" int vote(const uint8_t *b,int s,int *positive,int *weight){
  const int N=u32(b), V=u32(b); int good=0;
  if(s<0||s>=N)return 0;
  std::vector<uint8_t> flags;
  for(int j=0;j<V;++j){
    int M=u32(b),K=u32(b),step=u32(b)+2;
    const uint8_t *q=b,*row=q+K,*cells=row+M*step,*conf=cells+2*N;
    b=conf+N;
    int token=word(row+word(cells+2*s)*step);
    if(!conf[s]||!token||!q[token])continue;
    int Q=q[token];good+=int(conf[s])*Q>=13770;
    flags.resize(M);
    const int pos=2+(token-1)/8, bit=7-(token-1)%8;
    for(int i=0;i<M;i++)flags[i]=row[i*step+pos]>>bit&1;
    for(int i=0;i<N;i++){
      const int a=Q*std::min(conf[s],conf[i]);
      weight[i]+=a;
      positive[i]+=a*flags[word(cells+2*i)];
    }
  }
  return good;
}
