// CPU-only candidate extraction and ranking. Compile without reassociation or FMA.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using I=uint32_t;using H=uint16_t;using B=uint8_t;using F=float;
struct Data {
 I n,w;
 const I *row,*edges;
 const F *feat,*sums;
 const H *key;
 const B *c,*table,*surf;
 const I *offset;
 const double *quality,*mass,*bg;
 double variance;
 const F *par;
};
// NumPy's contiguous addition reduction groups 8 lanes up to 128,
// then splits each longer array recursively on a multiple of 8.
template<class T> static inline T sum(const T*x,I n){
 if(n<8){T v=-0.;for(I i=0;i<n;i++)v+=x[i];return v;}
 if(n>128){I h=(n/2)&~7u;return sum(x,h)+sum(x+h,n-h);}
 T a[8];for(I j=0;j<8;j++)a[j]=x[j];
 I i=8;
 for(;i+7<n;i+=8)for(I j=0;j<8;j++)a[j]+=x[i+j];
 T v=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
 for(;i<n;i++)v+=x[i];
 return v;
}
static I val(const B*p){I x;std::memcpy(&x,p,4);return x;}
struct View {
 const B *record,*node;
 I byte,columns;
 const B* code(I i)const{return record+(I(node[2*i])+(I(node[2*i+1])<<8))*(byte+2)+2;}
};
extern "C" int collect8(const Data&d,I m,const I*seeds,const F*sim,int cap,
                         F*out,I*groups,I*labels,I*cols,int norm){
 const I n=d.n,w=d.w;
 if(w<1||w>1024||!n||!m)return -1;
 View views[15];
 const B*pos=d.table+8;
 I maxwidth=0;
 for(auto&v:views){
  I h=val(pos);v.columns=val(pos+4);v.byte=val(pos+8);
  v.record=pos+12+v.columns;v.node=v.record+h*(v.byte+2);
  pos=v.node+3*n;maxwidth=std::max(maxwidth,v.columns);
 }
 // Reuse a sparse accumulator within this call. No shared mutable state.
 std::vector<double> mass(maxwidth);
 std::vector<B> touched(maxwidth);
 std::vector<I> keys,adj;
 std::vector<double> weights;
 int t=0;
 alignas(64) double a[1024],b[1024],e[1024];
 alignas(64) F ff[1024];
 for(I i=0;i<m;i++){
  const I x=seeds[i];
  if(x>=n)return -2;
  const F* f=d.feat+size_t(w)*x;
  for(I j=0;j<w;j++){double q=f[j]-d.bg[j];a[j]=q*q;ff[j]=f[j]*f[j];}
  double null=sum(a,w)/d.variance;F valid=sum(ff,w);
  adj.clear();weights.clear();
  adj.push_back(x);weights.push_back(1.);
  for(I j=d.row[x];j<d.row[x+1];j++){
   I code=d.edges[j];double s=std::max(0.f,*sim++);
   if(s>0){adj.push_back(code>>12);weights.push_back(((code&4095)/4095.)*s);}
  }
  for(I v=0;v<15;v++){
   I p=v*n+x,off=d.offset[v],initial=d.key[p];
   if(!d.c[p])continue;
   const B*bits=views[v].code(x);
   const H*winner=d.key+v*n;const B*conf=d.c+v*n;
   double vis=d.c[p]/255.,base=d.mass[off+initial],total=0;
   keys.clear();
   auto add=[&](I k,double amount){
    if(k&&k<views[v].columns){
     if(!touched[k]){keys.push_back(k);touched[k]=1;}
     mass[k]+=amount;
    }
   };
   for(I j=0;j<adj.size();j++){
    I y=adj[j];double support=(conf[y]/255.)*weights[j];
    total+=support;
    if(support>0)add(winner[y],support);
   }
   for(I j=0;j<views[v].byte;j++){
    I code=bits[j];while(code){I b0=__builtin_ctz(code);add(8*j+8-b0,0);code&=code-1;}
   }
   std::sort(keys.begin(),keys.end());
   // Prefer the highest quality and lowest ID within each floor(log2(mass)) bin.
   I best[128]={};
   for(I k:keys)if(d.mass[off+k]>0 && d.quality[off+k]>0){
    int scale=std::ilogb(d.mass[off+k])+64;
    if(scale<0||scale>=128)return -3;
    I &old=best[scale];
    if(!old||d.quality[off+k]>d.quality[off+old])old=k;
   }
   for(I k:keys){
    I col=off+k;double size=d.mass[col],quality=d.quality[col],inc=mass[k];
    touched[k]=0;mass[k]=0;
    if(size<=0||quality<=0||(!inc&&best[std::ilogb(size)+64]!=k))continue;
    if(t>=cap)return -4;
    double member=(bits[(k-1)>>3]>>(7-((k-1)&7)))&1;
    double exc=member*vis,den=std::max(1.,1.+size-exc);
    const F* pooled=d.sums+size_t(col)*w;
    for(I j=0;j<w;j++){
     double mu=(pooled[j]-exc*f[j])/den;
     double err=mu-f[j];
     a[j]=mu*mu;b[j]=mu*f[j];e[j]=err*err;
    }
    double sq=sum(a,w);
    F* q=out+t*16;
    q[0]=member;q[1]=k==initial;q[2]=vis;q[3]=quality;q[4]=d.surf[15*x+v]/255.;
    q[5]=inc/std::max(total,1.e-12);q[6]=std::log1p(total);q[7]=std::log1p(size);
    q[8]=std::log((1.+size)/(1.+base));q[9]=std::sqrt(sq);q[10]=sum(b,w);q[11]=sum(e,w);
    q[12]=std::log(std::clamp(1.-sq,1.e-6,1.));q[13]=null;q[14]=std::log1p(inc);q[15]=valid;
    if(norm)for(I j=0;j<16;j++)q[j]=(q[j]-d.par[j])/d.par[16+j];
    groups[t]=15*i+v;labels[t]=k;cols[t]=col;t++;
   }
  }
 }
 return t;
}
extern "C" void rank8(const Data&d,I m,const I*seeds,I count,const I*groups,
                        const I*labels,const I*cols,const double*prob,I*winner,F*att){
 I j=0;
 for(I g=0;g<m*15;g++){
  I p=(g%15)*d.n+seeds[g/15];
  winner[g]=d.key[p];att[g]=0.;
  if(j<count&&groups[j]==g){
   I best=j;
   for(;j<count&&groups[j]==g;j++)if(prob[j]>prob[best])best=j;
   winner[g]=labels[best];
   att[g]=prob[best]*(d.c[p]/255.)*d.quality[cols[best]];
  }
 }
}
