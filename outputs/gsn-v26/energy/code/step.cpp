// Physical synapses, no address lookup. A click never reads an image, proposal or prior model.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <chrono>
using namespace std;
struct Arc{int j;float w;};
struct State{
 int epoch=0,done=0,last=0;
 double now=0,old=0,need=0,send=0;
};
struct Field{
 int n,c,size,epoch=0;
 const float *f,*opp;
 const int *obs,*flags,*strong;
 double par[9];
 vector<int> start,tstamp;
 vector<float> cache;
 vector<Arc> edges;
 vector<State> state;
 vector<double> cap;
 vector<int> fired,hit;
 Field(int n,int c,int size,const float*f,const int*obs,const int*flags,const int*strong,
   const int*g,const float*w,const float*opp,const double*params):
  n(n),c(c),size(size),f(f),opp(opp),obs(obs),flags(flags),strong(strong),
  start(n+1),tstamp(2*size),cache(2*size),state(n),cap(n),fired(n),hit(n){
  copy(params,params+9,par);
  for(int j=0;j<n;j++)for(int k=j*16;k<16*j+16;k++)if(w[k]>0){
   start[g[k]+1]++;cap[j]+=w[k];
  }
  for(int i=0;i<n;i++)start[i+1]+=start[i];
  edges.resize(start[n]);auto next=start;
  for(int j=0;j<n;j++)for(int k=j*16;k<16*j+16;k++)if(w[k]>0)edges[next[g[k]]++]={j,w[k]};
 }
 inline float diff(int a,int b,int key){
  if(a==b)return 0;
  if(tstamp[key]==epoch)return cache[key];
  const float *x=f+(long)a*c,*y=f+(long)b*c;
  alignas(64) float lane[32]={};
  for(int off=0;off<c;off+=32){
   for(int i=0;i<32;i++){float delta=x[off+i]-y[off+i];lane[i]+=delta*delta;}
  }
  for(int p=16;p;p/=2)for(int i=0;i<p;i++)lane[i]+=lane[i+p];
  tstamp[key]=epoch;
  return cache[key]=log1pf(lane[0]);
 }
 inline float dist(int seed,int j){
  int common=flags[seed]&flags[j];
  if(!common)return diff(strong[seed],strong[j],size+strong[j]);
  int count=__builtin_popcount(unsigned(common));float sum=0;
  while(common){int l=__builtin_ctz(unsigned(common)),b=obs[15*j+l];sum+=diff(obs[15*seed+l],b,b);common&=common-1;}
  return sum/count;
 }
 inline void condition(int j,double d,double& base,double& emit)const{
  const float *v=opp+5*j;
  double p=0.,neg=0.,e=0.;int nvalid=0;
  for(int l=0;l<5;l++)if(v[l]>=0.){
   double margin=double(v[l])-d,z=par[0]+par[1]*margin-par[2]*d;
   p+=1./(1.+exp(-z));neg+=1./(1.+exp(z));e+=1./(1.+exp(-par[7]-par[8]*margin));nvalid++;
  }
  base=nvalid?log(p/neg):par[0]-(par[1]+par[2])*d;
  emit=nvalid?e/nvalid:1./(1.+exp(-par[7]+par[8]*d));
 }
 void step(int seed,bool prune,int*ids,unsigned char*touched,int*stats,double*ms){
  auto tic=chrono::steady_clock::now();
  if(++epoch==2147483647){epoch=1;fill(tstamp.begin(),tstamp.end(),0);fill(state.begin(),state.end(),State{});}
  int left=0,right=0,waves=0,same=0,cross=0,contacts=0,blocks=0,events=0,limit=0,spont=0;
  if(seed>=0){
   fired[right++]=seed;hit[contacts++]=seed;
   state[seed].done=epoch;double v0=0.;
   if(flags[seed])condition(seed,0.,v0,state[seed].send);else state[seed].send=0.;
  }
  while(left<right){
   const int end=right;waves++;
   for(;left<end;left++){
    int src=fired[left];double emit=state[src].send;if(!(emit>0))continue;
    for(int l=start[src];l<start[src+1];l++){
     auto edge=edges[l];int j=edge.j;State& q=state[j];
     if(q.done==epoch)continue;
     events++;
     if(q.epoch!=epoch){
      q.epoch=epoch;q.now=q.old=0;q.last=waves;hit[contacts++]=j;
      float d=dist(seed,j);
      double base=0.,G=par[3];condition(j,d,base,q.send);
      if(base>=0)spont++;
      if(base<0&&base+G<=0)limit++;
      if(prune&&base+G*cap[j]/(1.+cap[j])< -1.e-10){q.done=epoch;blocks++;continue;}
      q.need=base>=0?0.:base+G<=0?INFINITY:-base/(base+G);
      
     }else if(q.last!=waves){
      int dt=waves-q.last;
      q.old=(q.old+q.now)*(dt==1?par[6]:pow(par[6],dt));q.now=0;q.last=waves;
     }
     q.now+=emit*edge.w;
     if(q.now>=q.need)same++;
     else if(q.old+q.now>=q.need)cross++;
     else continue;
     q.done=epoch;fired[right++]=j;
    }
   }
  }
  if(ids)memcpy(ids,fired.data(),right*sizeof(int));
  stats[0]=right;stats[1]=same;stats[2]=cross;stats[3]=contacts;stats[4]=events;stats[5]=blocks;
  stats[6]=waves;stats[7]=limit;stats[8]=spont;
  *ms=chrono::duration<double,milli>(chrono::steady_clock::now()-tic).count();
  // The extra diagnostic export is outside the decoding timer.
  if(touched){
   memset(touched,0,(n+7)/8);
   for(int i=0;i<contacts;i++){int v=hit[i];touched[v/8]|=128>>(v&7);}
  }
 }
};
extern "C" {
Field* create(int n,int c,int size,const float*f,const int*obs,const int*flags,const int*strong,
   const int*g,const float*w,const float*opp,const double*params){
 return new Field(n,c,size,f,obs,flags,strong,g,w,opp,params);
}
void query(Field*field,int id,int bound,int*ids,unsigned char*touch,int*stats,double*ms){field->step(id,bound,ids,touch,stats,ms);}
void drop(Field*field){delete field;}
}
