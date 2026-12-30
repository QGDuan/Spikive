#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cassert>
struct V{float x,y,z; V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}float dot(V b)const{return x*b.x+y*b.y+z*b.z;}};
struct S{V a,b,n;float r2,vis;
 float rad(V d,float d2)const{float u=d.dot(a),v=d.dot(b);return (u*u+v*v)/d2;}
};
constexpr int K=2048;
extern "C" void contacts(int n,const V* x,const float* f,const float* z,const int* g,const uint16_t* c,float width,float* A,uint32_t* bridge,float* novelty){
 std::vector<S>s(n);
 for(int i=0;i<n;i++){
  const float*p=z+i*7;float w=p[3],a=p[4],b=p[5],d=p[6],len=std::sqrt(w*w+a*a+b*b+d*d+1e-30f);
  w/=len;a/=len;b/=len;d/=len;float u=std::exp(p[1]),v=std::exp(p[2]);
  V h=x[g[i*12+6]]-x[i];
  s[i]={{u*(1-2*(b*b+d*d)),u*2*(a*b+w*d),u*2*(a*d-w*b)},
         {v*2*(a*b-w*d),v*(1-2*(a*a+d*d)),v*2*(b*d+w*a)},
         {2*(a*d+w*b),2*(b*d-w*a),1-2*(a*a+b*b)},h.dot(h),1/(1+std::exp(-p[0]))};
 }
 for(int i=0;i<n;i++)if(c[i]){
  auto cosine=[&](int j){float cs=0;for(int t=0;t<32;t++)cs+=f[i*32+t]*f[j*32+t];return std::clamp(cs,-1.f,1.f);};
  auto strength=[&](int j){
   V dr=x[i]-x[j];float d2=dr.dot(dr)+1e-16f;
   float sigma=s[i].r2+s[j].r2+s[i].rad(dr,d2)+s[j].rad(dr,d2);
   return std::exp(-.5f*d2/std::max(sigma,1e-16f) - (1.f-cosine(j))/width);
  };
  auto add=[&](int j,float q){
    int lo=std::min(i,j),hi=std::max(i,j);
    unsigned fold=((unsigned(lo)*2654435761u)^(unsigned(hi)*2246822519u))>>31;
    float val=q*std::sqrt(s[i].vis*s[j].vis);
    A[fold*K*K+c[i]*K+c[j]]+=val;A[fold*K*K+c[j]*K+c[i]]+=val;
  };
  int b=-1;float best=0,amp=0;
  for(int t=0;t<12;t++){
   const int j=g[i*12+t];if(c[j]&&c[i]!=c[j])add(j,strength(j));
   // One candidate on the far side of each immediate neighbour, along the incoming direction.
   V a=x[j]-x[i];float advance=0;int k=-1;
   for(int l=0;l<12;l++){
    int v=g[j*12+l];if(!c[v]||c[v]==c[i])continue;
    float h=a.dot(x[v]-x[j]);if(h>advance){advance=h;k=v;}
   }
   if(k<0)continue;
   bool exists=false;for(int l=0;l<12;l++)if(g[i*12+l]==k||g[k*12+l]==i)exists=true;
   if(exists)continue;
   float q=strength(k),bend=1-std::min(1.f,std::abs(s[i].n.dot(s[k].n)));
   float merit=q*(1+bend);
   if(merit>best){b=k;best=merit;amp=q;}
  }
  if(b>=0){
   int q=std::clamp(int(std::round(4095*amp)),0,4095);
   if(q>0){bridge[i]=(uint32_t(b)<<12)|unsigned(q);novelty[i]=1-std::min(1.f,std::abs(s[i].n.dot(s[b].n)));add(b,amp);}
  }
 }
}
// For each source and diffusion proposal, evaluate every nonempty prefix that contains the seed.
// Ncut + posterior Jaccard risk, computed on disjoint folds of the underlying physical edge set.
extern "C" void sweep(const float* raw,const double* mass,const float* A,uint8_t* labels,float* metric){
 struct Link{int j;double value;};
 std::vector<std::vector<Link>> edges(K);
 std::vector<double> vol(K);double tot=0;
 for(int i=1;i<K;i++)for(int j=1;j<K;j++)if(A[i*K+j]>0){
  edges[i].push_back({j,A[i*K+j]});vol[i]+=A[i*K+j];tot+=A[i*K+j];}
 std::vector<int> order(K),rank(K,0);int tick=0;
 for(int i=1;i<K;i++)if(mass[i]>0){
  double best=1e10;
  for(int a=0;a<3;a++){
   const float*p=raw+(a*K+i)*K;int count=0;
   order[count++]=i;double area=mass[i];
   for(int j=1;j<K;j++)if(mass[j]>0&&j!=i&&p[j]>0){
    order[count++]=j;area+=mass[j]*p[j];}
   std::sort(order.begin()+1,order.begin()+count,[&](int u,int v){return p[u]==p[v]?u<v:p[u]>p[v];});
   double size=0,tp=0,cut=0,v=0;tick++;
   for(int t=0;t<count;t++){
    int j=order[t];size+=mass[j];tp+=p[j]*mass[j];v+=vol[j];cut+=vol[j];
    for(auto e:edges[j])if(rank[e.j]==tick)cut-=2*e.value;
    rank[j]=tick;
    const double cost=(v>0&&tot-v>1.e-10)?std::max(0.,cut)*(1/v+1/(tot-v)):1.;
    const double loss=cost+1.-tp/(area+size-tp);
    if(loss<best){
     best=loss;metric[4*i]=float(a);metric[4*i+1]=float(t+1);metric[4*i+2]=float(cost);metric[4*i+3]=float(loss);
     auto y=labels+i*K;std::fill(y,y+K,0);for(int h=0;h<=t;h++)y[order[h]]=1;
    }
   }
  }
 }
}
