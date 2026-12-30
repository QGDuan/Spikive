// A single irreversible spike both reads the cell out and transmits its pulse.
// Point evidence is evaluated lazily on real arrivals, never for all n cells.
#include <algorithm>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstring>
using namespace std;
struct State{
 int epoch=0,last=0,sign=0;
 bool fired=false;
 double now=0,old=0,send=0,need=0,logL=0,retain=0;
};
inline double sigmoid(double x){return 1./(1.+exp(-x));}
struct Field{
 int n,size,epoch=0;
 const float *f,*weight,*length,*where;
 const unsigned char*range;
 const int *obs,*flags,*strong,*start,*targets;
 const double*par;
 vector<int> stamp,front,hit;
 vector<float> cache;
 vector<State> state;
 vector<double> cap;
 Field(int n,int size,const float*f,const int*obs,const int*flags,const int*strong,
       const int*start,const int*targets,const float*weight,const float*length,const unsigned char*range,const float*where,const double*par):
    n(n),size(size),f(f),weight(weight),length(length),where(where),range(range),obs(obs),flags(flags),strong(strong),
    start(start),targets(targets),par(par),front(n),hit(n),state(n),cap(n){
    for(int k=0;k<start[n];k++)cap[targets[k]]+=weight[k];
 }
 inline double logL(int j)const{return where[4*j+3];}
 inline float diff(int a,int b,int key){
    if(a==b)return 0;
    if(stamp[key]==epoch)return cache[key];
    const float*x=f+256*a,*y=f+256*b;
    alignas(64) float lane[32]={};
    for(int off=0;off<256;off+=32)
     for(int l=0;l<32;l++){float delta=x[off+l]-y[off+l];lane[l]+=delta*delta;}
    for(int p=16;p;p/=2)for(int l=0;l<p;l++)lane[l]+=lane[l+p];
    stamp[key]=epoch;return cache[key]=lane[0];
 }
 inline double energy(int seed,int j,int slot){
    int both=flags[seed]&flags[j],off=2*size*slot;
    if(!both)return diff(strong[seed],strong[j],off+size+strong[j])/par[9];
    int count=__builtin_popcount(unsigned(both));float sum=0;
    while(both){int l=__builtin_ctz(unsigned(both)),b=obs[15*j+l];sum+=diff(obs[15*seed+l],b,off+b);both&=both-1;}
    return (sum/count)/par[9];
 }
 inline double condition(int seed,int j,int slot,double &z,double &carry){
    double r2=0;
    for(int k=0;k<3;k++){double d=double(where[4*seed+k])-where[4*j+k];r2+=d*d;}
    double r=.5*log(max(r2,1e-24));
    z=energy(seed,j,slot);
    double cs=sigmoid(par[3]*(logL(seed)-r))-.5,cj=sigmoid(par[3]*(logL(j)-r))-.5;
    carry=par[1]+par[11]*(.5-z)+par[12]*cs+par[13]*cj+par[14]*(.5*(logL(seed)+logL(j))-par[16]);
    return par[4]+par[5]*(.5-z)+par[6]*cs+par[7]*cj;
 }
 inline void sense(int j,State&q,int count,const int*seeds,const int*labels,double gain){
    double pos=-INFINITY,neg=-INFINITY,best_z=0;
    for(int l=0;l<count;l++){
        int seed=seeds[l];if(!flags[seed])continue;
        double z=0,carry=0,drive=condition(seed,j,l,z,carry);
        if(par[10]>0){
           int used=max(1,__builtin_popcount(unsigned(flags[seed]&flags[j])));
           // Coherent amplitudes add as n. Independent fluctuation amplitudes add as sqrt(n).
           drive+=.5*log(double(used));
        }
        if(!labels[l])neg=max(neg,drive);
        else if(drive>pos){pos=drive;best_z=z;q.logL=logL(seed);q.retain=carry;}
    }
    // Three-way winner (positive, negative, quiet). Equal common membrane
    // drive cancels when comparing the signed causes. The positive cause
    // still has to beat the silent state using its actual incoming current.
    double odds=(pos>neg)?gain*exp(pos):0.;
    q.need=(odds>1.&&q.sign>=0)?1./(odds-1.):INFINITY;
    q.send=2.*sigmoid(par[2]*(.5-best_z));
 }
 void step(int count,const int*seeds,const int*labels,int near,int prune,double gain,double memory,
           int*ids,unsigned char*bits,int*stats,double*ms,int*hist){
    auto tic=chrono::steady_clock::now();
    if(++epoch==2147483647){epoch=1;fill(stamp.begin(),stamp.end(),0);fill(state.begin(),state.end(),State{});}
    if((int)cache.size()<2*size*count){cache.resize(2*size*count);stamp.resize(2*size*count);}
    double count_r=0,sum_r=0,min_r=1,max_r=0;
    int left=0,right=0,waves=0,same=0,cross=0,contacts=0,events=0,stops=0;
    for(int l=0;l<count;l++){
        int seed=seeds[l];State& h=state[seed];h=State{};h.epoch=epoch;
        if(!labels[l]){h.sign=-1;continue;}
        h.sign=1;h.fired=true;ids[right++]=seed;hit[contacts++]=seed;
        h.logL=logL(seed);h.send=flags[seed]?2.*sigmoid(.5*par[2]):0.;
    }
    while(left<right){
        int end=right,k=0,e0=events;waves++;
        for(;left<end;left++){
            int i=ids[left];const State& src=state[i];
            if(!(src.send>0.))continue;
            for(int l=start[i];l<start[i+1];l++){
                if(near&&range[l]==3)continue;
                int j=targets[l];State&q=state[j];
                if(q.epoch==epoch&&q.fired)continue;
                double pulse=src.send*weight[l]*sigmoid(par[8]*(src.logL-length[l]));
                if(!(pulse>0))continue;
                events++;
                if(q.epoch!=epoch||q.sign==-1){
                    int sign=q.epoch==epoch?q.sign:0;
                    q=State{};q.sign=sign;q.epoch=epoch;hit[contacts++]=j;
                    sense(j,q,count,seeds,labels,gain);
                    if(q.need>2*cap[j]+1e-9)stops++;
                    if(sign==-1)q.sign=-2; // clamped negative already counted
                }
                if(prune&&q.need>2*cap[j]+1e-9)continue;
                if(q.last!=waves){
                    front[k++]=j;
                    if(q.last){
                        // Exact skip of all empty ticks. The last transition uses
                        // the complete synchronous incoming current below.
                        int empty=waves-q.last-1;
                        double idle=memory>=0.?memory:sigmoid(q.retain);
                        q.old+=q.now;
                        if(empty)q.old*=pow(idle,empty);
                    }
                    q.now=0;q.last=waves;
                }
                q.now+=pulse;
            }
        }
        for(int l=0;l<k;l++){
            int j=front[l];State&q=state[j];
            if(q.old>0.){
                double a=memory>=0.?memory:sigmoid(q.retain+par[15]*log1p(q.now));
                q.old*=a;
                if(q.need<=2.*cap[j]+1e-9){
                    count_r++;sum_r+=a;min_r=min(min_r,a);max_r=max(max_r,a);
                }
            }
            if(q.now+q.old>=q.need){
                q.fired=true;ids[right++]=j;
                if(q.now>=q.need)same++;else cross++;
            }
        }
        if(hist){hist[3*(waves-1)]=hist[3*(waves-1)+1]=right-end;hist[3*(waves-1)+2]=events-e0;}
    }
    int values[]={right,right,same,cross,same,cross,contacts,events,waves,right,stops,0,0};copy(values,values+13,stats);
    ms[1]=count_r;ms[2]=count_r?sum_r/count_r:0;ms[3]=count_r?min_r:0;ms[4]=max_r;
    *ms=chrono::duration<double,milli>(chrono::steady_clock::now()-tic).count();
    if(bits){memset(bits,0,(n+7)/8);for(int i=0;i<contacts;i++){int v=hit[i];bits[v/8]|=128>>(v&7);}}
 }
};
extern "C" {
Field* create(int n,int size,const float*f,const int*obs,const int*flags,const int*strong,
              const int*start,const int*targets,const float*w,const float*length,const unsigned char*range,const float*where,const double*par){
 return new Field(n,size,f,obs,flags,strong,start,targets,w,length,range,where,par);
}
void query(Field*field,int count,const int*seeds,const int*labels,int near,int prune,double gain,double memory,
           int*ids,unsigned char*bits,int*stats,double*ms,int*hist){
 field->step(count,seeds,labels,near,prune,gain,memory,ids,bits,stats,ms,hist);
}
void drop(Field*field){delete field;}
}
