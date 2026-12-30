// Receivers occupy the original sparse relay graph. Only the first threshold
// crossing is evaluated. Features and the learned depth-2 gate are identical
// in training and inference. No object, scene, evaluation or pixel identifiers.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <random>
#include <omp.h>
using U=uint32_t;using B=uint8_t;using H=uint16_t;
#ifndef FEATURE_WIDTH
#define FEATURE_WIDTH 32
#endif
constexpr int D=24,K=15,R=16;
static U take(const B*&p){U n;memcpy(&n,p,4);p+=4;return n;}
static U shortat(const B*p){return p[0]+256u*p[1];}
struct View{
 const B *node,*dictionary,*conf,*quality;
 U stride;
 const B* dict(U i)const{return dictionary+stride*shortat(node+2*i);}
 static bool member(const B*code,U k){return k&&((code[2+((k-1)>>3)]>>(7-((k-1)&7)))&1);}
};
struct Cell{
 U epoch=0,done=0,t0=0,t1=0,w0=0,w1=0;
 bool fire(U q,U t,U w,U m){
  if(w==4095)return true;
  if(epoch!=q){epoch=q;t0=t;t1=0;w0=w;w1=0;return false;}
  if(t-t0<=m&&(w+w0>=4095||(t-t1<=m&&w+w0+w1>=4095)))return true;
  w1=w0;t1=t0;t0=t;w0=w;return false;
 }
};
struct Param{
 float bias[R],W[D][R],out[R],b;
 float infer(const float*x)const{
  float h[R];memcpy(h,bias,sizeof h);
  for(int i=0;i<D;i++)
   for(int k=0;k<R;k++)h[k]+=x[i]*W[i][k];
  float y=b;
  for(int k=0;k<R;k++)y+=std::max(h[k],0.f)*out[k];
  return y;
 }
};
struct State{
 std::vector<Cell> cell; std::vector<int> queue;U q=0;
 State(U n):cell(n),queue(n){}
 U reset(){if(!++q){std::fill(cell.begin(),cell.end(),Cell{});q=1;}return q;}
};
struct Graph{
 U n;const U *row,*edge;const B* window,*surface;const float*semantic;
 View views[K];std::vector<State> workers;
 Graph(const U*g,const B*buf,const B*m,const B*s,const float*f,int parallel):n(*g),row(g+2),edge(g+n+3),window(m),surface(s),semantic(f){
  const B*p=buf;take(p);take(p);
  for(auto&c:views){
   U h=take(p),w=take(p);c.stride=take(p)+2;c.quality=p;p+=w;c.dictionary=p;p+=h*c.stride;
   c.node=p;p+=2*n;c.conf=p;p+=n;
  }
  for(int i=0;i<parallel;i++)workers.emplace_back(n);
 }
};
struct Obs{
 const B*code;U winner,label;float conf,w,a,surf;
};
static float ratio(float n,float d){return d>1e-8f?n/d:0.f;}
struct Prompt{
 const Graph&g;int seed;
 Obs obs[K];
 Prompt(Graph&g,int seed,const U*labels,const float*attention):g(g),seed(seed){
  for(int i=0;i<K;i++){
   auto&v=g.views[i];auto&z=obs[i];
   z.code=v.dict(seed);z.winner=shortat(z.code);z.label=labels[i];
   z.conf=v.conf[seed]/255.f;z.w=z.conf*v.quality[z.winner]/255.f;
   z.a=attention[i];z.surf=g.surface[(size_t)seed*K+i]/255.f;
  }
 }
 // Fold masks are source-independent. Ratios are conditional on co-visibility.
 void features(int j,U mask,float*x,float*evidence=nullptr)const{
  float cosine=0;
  for(int i=0;i<FEATURE_WIDTH;i++)cosine+=g.semantic[FEATURE_WIDTH*seed+i]*g.semantic[FEATURE_WIDTH*j+i];
  float vis=0,w=0,y=0,n=0,a=0,t=0,r=0,ry=0,m=0,my=0,u=0,uy=0,ss=0,s=0,sy=0,sr=0,sry=0,sa=0,say=0,p=0,peak=0,peakY=0,sep=0;
#ifdef GSN6_NEXT
  float missing=1;
#endif
  float unobserved=1,unsup=1; float maxA=0;
  for(int i=0;i<K;i++)if(mask>>i&1)maxA=std::max(maxA,obs[i].a);
  for(int i=0;i<K;i++)if(mask>>i&1){
   auto&v=g.views[i];auto&z=obs[i];float c=v.conf[j]/255.f;
   float vj=g.surface[(size_t)j*K+i]/255.f;
   p+=vj;vis+=c;
   if(c==0 || z.conf==0)continue;
   auto b=v.dict(j);
   U k=shortat(b);
   float h=View::member(b,z.winner),f=View::member(b,z.label),back=View::member(z.code,k);
   float l=std::min(c,z.conf),wt=l*v.quality[z.winner]/255.f;
   float rw=l*v.quality[k]/255.f,aw=ratio(z.a,maxA)*c;
#ifdef GSN6_NEXT
   // Relative weights normalize away all observations outside the given fold.
   missing*=1.f-aw;
#endif
   float surf=std::min(z.surf,vj);
   unobserved*=1.f-z.a*c;
   unsup*=1.f-z.a*c*f;
   w+=wt;y+=wt*h;n+=z.w;
   a+=aw;t+=aw*f;r+=rw;ry+=rw*back;
   m+=wt*rw;my+=wt*rw*h*back;sep+=wt*rw*(1-h)*(1-back);
   u+=wt*aw;uy+=wt*aw*h*f;
   ss+=surf;s+=wt*surf;sy+=wt*surf*h;
   sr+=rw*surf;sry+=rw*surf*back;
   sa+=aw*surf;say+=aw*surf*f;
   if(aw*surf>peak){peak=aw*surf;peakY=f;}
  }
  if(evidence){evidence[0]=1-unobserved;evidence[1]=1-unsup;evidence[2]=(2*t-a)*maxA;}
  float k=float(__builtin_popcount(mask));
  x[0]=cosine;x[1]=cosine*cosine;x[2]=ratio(y,w);x[3]=w/k;x[4]=ratio(w,vis);x[5]=vis/k;
  x[6]=w>0; x[7]=ratio(w,n);
#ifdef GSN6_NEXT
  x[1]=1.f-missing;
#endif
  x[8]=ratio(t,a);x[9]=ratio(ry,r);x[10]=ratio(my,m);x[11]=ratio(sep,m);x[12]=ratio(uy,u);
  x[13]=a/k;x[14]=r/k;x[15]=a>0;
  x[16]=ratio(sy,s);x[17]=p/k;x[18]=ss/k;x[19]=s/k;
  x[20]=ratio(say,sa);x[21]=ratio(sry,sr);x[22]=peakY;x[23]=sa/k;
 }
};
constexpr unsigned ALL=(1u<<K)-1;
static int wave(Graph&g,State&st,const Prompt&z,const Param*model,int limit,U*counts,int mode=0,const B*prior=nullptr){
 U q=st.reset(),a=0,b=1,t=0;st.cell[z.seed].done=q;st.queue[0]=z.seed;
 while(a<b&&b<U(limit)){
  U e=b,stops=0;++t;
  for(;a<e&&b<U(limit);++a){
   U i=st.queue[a];
   for(U k=g.row[i];k<g.row[i+1]&&b<U(limit);k++){
    U code=g.edge[k],j=code>>12;auto&c=st.cell[j];
    if(c.done==q||!c.fire(q,t,code&4095,g.window[j]))continue;
    c.done=q;
    if(model){
     float x[D],info[3];z.features(j,ALL,x,info);
     const float h=model->infer(x);
     float value=h;
     if(mode>0){
      float p=1.f/(1.f+std::exp(-h));
      if(mode==1)value=p*info[0]-.5f;
      if(mode==2)value=p*info[1]-.5f;
      if(mode==3)value=(2*p-1)+info[2];
      if(mode==4)value=(2*p-1)+info[2]+(prior[j]?1.f:-1.f);
      if(mode==5)value=info[0]*p+(1-info[0])*prior[j]-.5f;
      if(mode==6)value=x[8]*info[0]-.5f; // untrained visibility-conditioned vote
      if(mode==7)value=x[8]-.5f; // untrained vote
     }
     if(value<0){stops++;continue;}
    }
    st.queue[b++]=j;
   }
  }
  if(counts){counts[2*t]=b-e;counts[2*t+1]=stops;}
 }
 if(counts){counts[0]=t;counts[1]=b;}
 return b;
}
extern "C" Graph* open6(const U*g,const B*buf,const B*m,const B*s,const float*f,int p){return new Graph(g,buf,m,s,f,p);}
extern "C" void close6(Graph*g){delete g;}
extern "C" void infer6(Graph*g,const int*seeds,int N,const U*labels,const float*att,const Param*model,int threads,int*out,U*counts,int mode,const B*prior){
 #pragma omp parallel for schedule(dynamic) num_threads(threads) if(threads>1)
 for(int j=0;j<N;j++){
  auto& st=g->workers[omp_get_thread_num()];
  U*c=counts+j*(g->n+1)*2;
  if(seeds[j]<0){c[0]=c[1]=0;continue;}
  Prompt z(*g,seeds[j],labels+j*K,att+j*K);
  int n=wave(*g,st,z,model,g->n,c,mode,prior?prior+j*g->n:nullptr);
  memcpy(out+j*g->n,st.queue.data(),n*sizeof(int));
 }
}
extern "C" void probes6(Graph*g,const int*seeds,int N,const U*labels,const float*att,int threads,int cap,int size,const U*folds,float*out){
 #pragma omp parallel for schedule(dynamic) num_threads(threads)
 for(int j=0;j<N;j++){
  auto&st=g->workers[omp_get_thread_num()];Prompt z(*g,seeds[j],labels+j*K,att+j*K);
  int n=wave(*g,st,z,nullptr,cap,nullptr);
  std::mt19937 rng(231+j);
  std::shuffle(st.queue.begin()+1,st.queue.begin()+n,rng);
  for(int i=0;i<std::min(size,n-1);i++){
   int v=st.queue[1+i];float*dst=out+((size_t)j*size+i)*(2*D);
   z.features(v,folds[j],dst);z.features(v,ALL^folds[j],dst+D);
  }
 }
}
