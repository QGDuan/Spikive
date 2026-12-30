// Event-driven two-threshold readout. Each state may commit and transmit once,
// in either order. Only a relay schedules any downstream inputs.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <chrono>
using namespace std;
struct Arc{int j;float w;int far;};
struct State{
 int epoch=0,last=0;
 bool relayed=false,member=false;
 double now=0,old=0,prior=0,arrive=0,carry=0,send=0,send_need=0,read_need=0;
};
struct Field{
 int n,c,size,epoch=0;
 const float *f,*opp;
 const int *obs,*flags,*strong;
 double par[19];
 vector<int> start,tstamp;
 vector<float> cache;
 vector<Arc> edges;
 vector<State> state;
 vector<double> cap;
 vector<int> fired,hit,front;
 Field(int n,int c,int size,const float*f,const int*obs,const int*flags,const int*strong,
   const int*g,const float*w,const float*opp,const double*params):
  n(n),c(c),size(size),f(f),opp(opp),obs(obs),flags(flags),strong(strong),
  start(n+1),tstamp(2*size),cache(2*size),state(n),cap(n),fired(n),hit(n),front(n){
  copy(params,params+19,par);
  for(int j=0;j<n;j++)for(int k=j*16;k<16*j+16;k++)if(w[k]>0){
   start[g[k]+1]++;cap[j]+=w[k];
  }
  for(int i=0;i<n;i++)start[i+1]+=start[i];
  edges.resize(start[n]);auto next=start;
  for(int j=0;j<n;j++)for(int k=j*16;k<16*j+16;k++)if(w[k]>0)edges[next[g[k]]++]={j,w[k],(k%16>=12)};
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
  return cache[key]=lane[0];
 }
 inline float dist(int seed,int j){
  int common=flags[seed]&flags[j];
  if(!common)return sqrtf(diff(strong[seed],strong[j],size+strong[j]));
  int count=__builtin_popcount(unsigned(common));float sum=0;
  while(common){int l=__builtin_ctz(unsigned(common)),b=obs[15*j+l];sum+=diff(obs[15*seed+l],b,b);common&=common-1;}
  return sqrtf(sum/count);
 }
 inline double condition(int seed,int j)const{
  const float *xs=opp+13*seed,*x=opp+13*j;
  double q=0.;
  for(int c=0;c<3;c++){double a=(x[c]-xs[c]);q+=a*a;}
  double r=max(1.e-12,sqrt(q));
  double best=-1.e300,z[5];
  for(int k=0;k<5;k++)if(x[k+3]>=0){
   double t=max(1.e-12,double(x[k+8]));
   z[k]=par[3]*log((2.*r*t)/(r*r+t*t));best=max(best,z[k]);
  }
  double sum=0.,norm=0.;
  for(int k=0;k<5;k++)if(x[k+3]>=0.){
   double w=exp(z[k]-best);
   sum+=w*x[k+3];norm+=w;
  }
  return norm>0.?sum/norm:0.;
 }
 // Of actual outgoing near/long arcs retain the ones with the greatest
 // geometric progress along the seed-to-receiver ray (one of each).
 inline double continuation(int seed,int j,int *out=nullptr) {
  const float *s=opp+13*seed,*x=opp+13*j;
  double u[3];for(int c=0;c<3;c++)u[c]=double(x[c])-s[c];
  double peak[2]={-INFINITY,-INFINITY};int id[2]={-1,-1};
  for(int k=start[j];k<start[j+1];k++){
   auto edge=edges[k];const float *y=opp+13*edge.j;
   double dot=0.;for(int c=0;c<3;c++)dot+=u[c]*(double(y[c])-x[c]);
   if(dot>peak[edge.far]){peak[edge.far]=dot;id[edge.far]=edge.j;}
  }
  double lambda=0.;
  for(int c=0;c<2;c++){
   int i=id[c];if(out)out[c]=i;
   if(i<0)continue;
   double d=dist(seed,i),delta=condition(seed,i)-d;
   lambda+=exp(par[12]*delta-par[13]*d);
  }
  return lambda>0.?log(.5*lambda):-INFINITY;
 }
 inline double need(int k,double delta,double d,int mode,double gain,double context=0.)const{
  double B=par[k+1]*delta-par[k+2]*d+context;
  // P=1-exp(-G exp(B) * m/(1+m+shunt*(count-1))). Multiply base threshold by the count factor at the event.
  double rate=gain*exp(par[k]+B);
  return rate>M_LN2?M_LN2/(rate-M_LN2):INFINITY;
 }
 inline double emit(double delta)const{return 2./(1.+exp(-par[2]*delta));}
 void step(int seed,int mode,int prune,double gain,double memory,int*ids,int*relay,unsigned char*bits,
           int*stats,double*ms,int*hist){
  auto tic=chrono::steady_clock::now();
  if(++epoch==2147483647){epoch=1;fill(tstamp.begin(),tstamp.end(),0);fill(state.begin(),state.end(),State{});}
  int left=0,right=0,members=0,waves=0,same=0,cross=0,ns=0,nc=0,contacts=0,events=0,stops=0,overlap=0;
  int rfirst=0,mfirst=0;
  if(seed>=0){
   fired[right++]=seed;ids[members++]=seed;hit[contacts++]=seed;overlap=1;
   State& h=state[seed];h=State{};h.epoch=epoch;h.relayed=true;h.member=true;
   h.send=flags[seed]?emit(condition(seed,seed)):0.;
  }
  while(left<right){
   const int end=right;int count=0;waves++;
   int f0=right,m0=members,e0=events;
   for(;left<end;left++){
    int src=fired[left];double send=state[src].send;
    if(!(send>0.))continue;
    for(int l=start[src];l<start[src+1];l++){
     auto edge=edges[l];int j=edge.j;State& q=state[j];
     if(q.epoch==epoch&&q.relayed&&q.member)continue;
     events++;
     if(q.epoch!=epoch){
      q=State{};q.epoch=epoch;hit[contacts++]=j;
      double d=dist(seed,j),delta=condition(seed,j)-d;
      q.send=emit(delta);
      double reverse=condition(j,seed)-d;
      q.send_need=need(4,delta,d,mode,gain,continuation(seed,j)+par[16]*reverse);
      q.read_need=need(7,delta,d,mode,gain,par[17]*reverse);
      if(min(q.send_need,q.read_need)>2*cap[j]+1.e-9)stops++;
     }
     if(prune&&min(q.send_need,q.read_need)>2*cap[j]+1.e-9)continue;
     if(q.last!=waves){
      front[count++]=j;
      if(q.last>0){double leak=pow(memory,waves-q.last);q.old=(q.old+q.now)*leak;double readLeak=pow(par[18],waves-q.last);q.prior=(q.prior+q.now)*readLeak;q.carry=(q.carry+q.arrive)*readLeak;}
      q.now=0;q.arrive=0;q.last=waves;
     }
     q.now+=send*edge.w;q.arrive+=1.;
    }
   }
   // The complete synchronous current is known before evaluating either decision.
   for(int l=0;l<count;l++){
    int j=front[l];State&q=state[j];double total=q.now+q.old;
    double count=q.arrive+q.carry;
    bool r=!q.relayed&&total>=q.send_need*(1.+par[14]*(count-1.));
    bool m=!q.member&&(q.now+q.prior)>=q.read_need*(1.+par[15]*(count-1.));
    if(r&&q.member)mfirst++;
    if(m&&q.relayed)rfirst++;
    if((m&&(q.relayed||r))||(r&&q.member))overlap++;
    if(r){fired[right++]=j;q.relayed=true; if(q.now>=q.send_need*(1.+par[14]*(q.arrive-1.)))same++;else cross++;}
    if(m){ids[members++]=j;q.member=true; if(q.now>=q.read_need*(1.+par[15]*(q.arrive-1.)))ns++;else nc++;}
   }
   if(hist){hist[(waves-1)*3]=right-f0;hist[(waves-1)*3+1]=members-m0;hist[(waves-1)*3+2]=events-e0;}
  }
  stats[0]=members;stats[1]=right;stats[2]=same;stats[3]=cross;stats[4]=ns;stats[5]=nc;
  stats[6]=contacts;stats[7]=events;stats[8]=waves;stats[9]=overlap;stats[10]=stops;
  stats[11]=rfirst;stats[12]=mfirst;
  *ms=chrono::duration<double,milli>(chrono::steady_clock::now()-tic).count();
  if(relay)memcpy(relay,fired.data(),right*sizeof(int));
  if(bits){
   memset(bits,0,(n+7)/8);
   for(int i=0;i<contacts;i++){int v=hit[i];bits[v/8]|=128>>(v&7);}
  }
 }
};
extern "C" {
Field* create(int n,int c,int size,const float*f,const int*obs,const int*flags,const int*strong,
   const int*g,const float*w,const float*opp,const double*params){
 return new Field(n,c,size,f,obs,flags,strong,g,w,opp,params);
}
void query(Field*field,int seed,int mode,int prune,double gain,double memory,int*ids,int*relay,
           unsigned char*bits,int*stats,double*ms,int*hist){
 field->step(seed,mode,prune,gain,memory,ids,relay,bits,stats,ms,hist);
}
// Independent diagnostic interface. Reset cached token distances between seeds.
void probe(Field*f,int n,const int*s,const int*j,int*ids,double*z){
 for(int k=0;k<n;k++){
  f->epoch++;int seed=s[k],dst=j[k];
  double d=f->dist(seed,dst),delta=f->condition(seed,dst)-d;
  double c=f->continuation(seed,dst,ids+2*k);
  double *row=z+6*k;
  row[0]=d;row[1]=delta;row[2]=c;double rev=f->condition(dst,seed)-d;row[3]=f->need(4,delta,d,0,1.,c+f->par[16]*rev);
  row[4]=f->need(7,delta,d,0,1.,f->par[17]*rev);row[5]=f->emit(delta);
 }
}
void drop(Field*field){delete field;}
}
