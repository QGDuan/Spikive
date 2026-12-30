// Temporal adaptation of an existing FHGS synaptic graph.
// All weak currents >=1365, all gates 4095. Before the first crossing,
// a finite rectangular integration window holds at most two inputs.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using u8 = uint8_t;
constexpr int B[]={0,1,25,40,53}, M[]={0,1,3};
constexpr u32 ONE=4095;
struct Graph {
    u32 n;
    const u32 *row,*edge;
    explicit Graph(const u32*a):n(*a),row(a+2),edge(a+3+n){}
};
inline u32 rd32(const u8*& p){u32 v;std::memcpy(&v,p,4);p+=4;return v;}
inline u32 rd16(const u8*p){return u32(p[0]) | (u32(p[1])<<8);}
struct Channel {
    const u8 *dict,*location,*conf;
    u32 stride,offset,shift,q,v,fold;
};
struct Votes {
    u32 yes[2]={},weight[2]={};
    bool pass()const{
        u32 y=yes[0]+yes[1],w=weight[0]+weight[1];
        return y>=13770 && y*100>=53*w;
    }
    bool allow(int bias)const{
        u32 y=yes[0]+yes[1],w=weight[0]+weight[1];
        return w<27540 || y*100>=bias*w;
    }
};
struct Observer {
    Channel a[32];
    u32 k=0,m=0,views;
    Observer(const u8*p,u32 s){
        u32 n=rd32(p);
        views=rd32(p);
        for(u32 i=0;i<views;i++){
            auto h=rd32(p),w=rd32(p),r=rd32(p)+2;
            auto q=p,dict=p+w,idx=dict+h*r,v=idx+2*n;
            p=v+n;
            if(!v[s])continue;
            auto t=rd16(dict+r*rd16(idx+2*s));
            if(!q[t])continue;
            k+=q[t]*v[s]>=13770;
            a[m++]={dict,idx,v,r,2+(t-1)/8,7-(t-1)%8,q[t],v[s],i&1};
        }
    }
    Votes get(u32 j)const{
        Votes b;
        for(u32 t=0;t<m;t++){
            const Channel& c=a[t];
            u32 w=c.q*std::min(c.v,u32(c.conf[j]));
            if(!w)continue;
            u32 off=rd16(c.location+2*j)*c.stride+c.offset;
            b.weight[c.fold]+=w;
            b.yes[c.fold]+=w*((c.dict[off]>>c.shift)&1);
        }
        return b;
    }
};
struct Cell {
    u32 tag,done,t1,t2,w1,w2;
    // Return smallest lag for a threshold crossing, -1 if no crossing.
    int accept(u32 query,u32 t,u32 w,u32 window){
        if(w==ONE)return 0;
        if(tag!=query){
            tag=query;t1=t;t2=0;w1=w;w2=0;return -1;
        }
        if(t-t1<=window){
            if(w+w1>=ONE)return int(t-t1);
            if(t-t2<=window && w+w1+w2>=ONE)return int(t-t2);
        }
        w2=w1;w1=w;t2=t1;t1=t;
        return -1;
    }
};
static_assert(sizeof(Cell)==24);
struct History{
    // [first crossing lag 0,1,2-3][first rejecting B index-1,4 for none][target label]
    u32 count[3][5][2]={};
    void observe(const Votes& z,int lag){
        for(int a=0;a<2;a++){
            int b=1-a;
            if(z.weight[b]<13770)continue; // uncertain target, not an automatic negative
            bool target=100*z.yes[b]>=53*z.weight[b];
            int block=0;
            while(block<4 && (z.weight[a]<13770 || 100*z.yes[a]>=B[block+1]*z.weight[a]))block++;
            ++count[std::min(2,lag)][block][target];
        }
    }
    // Positive gain is reduction of the asymmetric cost relative to (M=0,B=0).
    // A fold vote counts as one unit. Delayed spread into a negative and
    // suppressing a correct synchronous spike each cost three ordinary mistakes.
    int select(u8& win,u8& bias,const int* cost,u64* meta)const{
        int gs[3][5]={};
        u32 n=0;
        for(int lag=0;lag<3;lag++){
            for(int b=0;b<5;b++){
                const u32* row=count[lag][b];
                n+=row[0]+row[1];
                if(lag==0)gs[0][b]=int(row[0])-cost[0]*int(row[1]);
                else gs[lag][b]=int(row[1])-cost[1]*int(row[0]);
            }
        }
        meta[0]+=n;
        meta[1]+=(n>0);
        int best=0;
        win=0;bias=0;
        int scores[3]={};
        for(int j=0;j<5;j++){scores[1]+=gs[1][j];scores[2]+=gs[2][j];}
        for(int j=0;j<5;j++){
            int penalty=j?cost[2]+j-1:0;
            int score=scores[0]-penalty;
            for(int m=0;m<3;m++){
                if(m)score+=scores[m]-(m==1?cost[3]:1);
                if(score>best){best=score;win=M[m];bias=B[j];}
            }
            scores[0]+=gs[0][j];scores[1]-=gs[1][j];scores[2]-=gs[2][j];
        }
        return best;
    }
};
inline bool decide(const Observer& z,u32 seed,u32 l,const u32* ids,u32 n,
                   const float* stats,const u8* trust,const double* par,u32* info){
    const u32 k=z.k;
    const u32 g=u32(stats[2*seed]);
    const double u=stats[2*seed+1];
    info[6]=k;
    if(k<3||(g>3*l&&16*g>n)||(l==1&&u<.75))return false;
    u32 count=0;
    for(u32 i=0;i<l;i++)count+=ids[i]==seed||z.get(ids[i]).pass();
    info[7]=count;
    if(l==1&&g>1)return true;
    if(g>3*l ? (u>=.90 && k*3>=2*z.views) :
        ((2*count<l&&u>=.80)||(2*g>=3*l&&u>=.85)))return true;
    if(3*count<2*l&&u>=.80)return true;
    if(4*trust[seed]>=3*255&&u>=.90&&5*g>=6*l&&g<=3*l)return true;
    double x[8]={std::log((l+1.)/n),std::log((g+1.)/n),double(l==1),double(count)/l,
                double(count)/g,k/15.,u,std::abs(std::log((g+1.)/(l+1.)))};
    double a=par[8];
    for(int j=0;j<8;j++)a+=x[j]*par[j];
    return a>=0;
}
} // namespace

extern "C" int learn(const u32* core,const u8* table,const u32* probes,
                     u32 num,u32 eval,u32 budget,const int* costs,u8* model,u64* meta){
    Graph G(core);
    const u32 n=G.n;
    std::vector<History> history(n);
    std::vector<Cell> cells(n);
    std::vector<u32> pending(n);
    for(u32 p=0;p<num+eval;p++){
        if(p==num){
            for(u32 j=0;j<n;j++)meta[2]+=history[j].select(model[j],model[n+j],costs,meta);
        }
        u32 seed=probes[p],query=p+1;
        const Observer z(table,seed);
        if(z.k<2)continue;
        if(p<num)meta[3]++;
        else meta[4]++;
        pending[0]=seed;cells[seed].done=query;
        u32 a=0,b=1,t=0;
        // Probing is independent of test annotations and test click positions.
        // Replay M=3 to collect delayed candidates absent from the same-tick graph.
        while(a<b && a<budget){
            u32 stop=std::min(b,budget);++t;
            for(;a<stop;a++){
                u32 i=pending[a];
                for(auto h=G.row[i];h<G.row[i+1];h++){
                    u32 code=G.edge[h],j=code>>12,w=code&4095;
                    Cell& c=cells[j];
                    if(c.done==query)continue;
                    int lag=c.accept(query,t,w,3);
                    if(lag<0)continue;
                    c.done=query;pending[b++]=j;
                    Votes votes=z.get(j);
                    if(p<num){
                        history[j].observe(votes,lag);
                        meta[5+lag]++;
                    }else{
                        // Score on held-out probe sources for this surrogate only.
                        // Frozen arrivals, not an end-to-end IOU.
                        for(int f=0;f<2;f++){
                            if(votes.weight[1-f]<13770)continue;
                            bool y=100*votes.yes[1-f]>=53*votes.weight[1-f];
                            bool keep=lag<=model[j] && (votes.weight[f]<13770 ||
                                       100*votes.yes[f]>=model[n+j]*votes.weight[f]);
                            ++meta[9 + (lag>0)*4 + int(y)*2 + keep];
                        }
                    }
                }
            }
        }
        meta[p<num?17:18]+=(b>budget);
    }
    return 0;
}

// mode 0 learned, 1 only time, 2 only stop, 3 fixed synchronous, 4 infinite carry,
// 5 fixed lag 1, 6 fixed lag 3, 7 unconditioned local graph with learned times only.
// 8 guarded: only the synchronous support can broadcast on the local route.
// 9 consensus: local newcomers must pass the full relay vote. They may emit.
//   A first-pass member keeps T1 local inhibition. Relay never changes.
// 10 scale: use T1 on relay and on local Jaccard >= 1/2. Otherwise, preserve
//    the first synchronous set exactly. No extra vote-table scan or fit.
extern "C" u64 temporal(const u32* core,const u32* relay,const u8* table,
    const float* stats,const u8* trust,const double* params,const u8* model,
    u32 seed,u32 first,u32 mode,Cell* cells,u32* ids,u32* ends,u32* info){
    Graph A(core),R(relay);
    const Observer z(table,seed);
    u64 reads=0;
    for(int stage=0;stage<2;++stage){
        bool second=stage&&info[1];
        Graph g=second?R:A;
        const bool guarded=stage && mode==8 && !second;
        u32 query=first+stage;
        u32 a=0,b=1,t=0,delayed=0,stopped=0,seen=0,n1=0,n2=0;
        ids[0]=seed;cells[seed].done=query;
        while(a<b){
            const u32 stop=b;
            ends[t++]=stop;
            for(;a<stop;a++){
                const u32 i=ids[a];
                // The charge buffer is dead after a firing. Its second slot
                // now records whether this newly selected cell may broadcast.
                if(guarded && i!=seed && cells[i].w2==0)continue;
                const u32 last=g.row[i+1];
                reads+=last-g.row[i];
                for(auto h=g.row[i];h<last;h++){
                    u32 code=g.edge[h],j=code>>12,w=code&4095;
                    Cell& c=cells[j];
                    if(c.done==query)continue;
                    u32 win=0;
                    if(stage){
                        if(mode==0 || mode==1 || mode==7 || mode==8 || mode==9 || mode==10)win=model[j];
                        else if(mode==4)win=0xffffffffu;
                        else if(mode==5)win=1;
                        else if(mode==6)win=3;
                    }
                    int lag=c.accept(query,t,w,win);
                    if(lag<0)continue;
                    if(guarded)c.w2=(c.done==first);
                    const bool newcomer=stage && mode==9 && c.done!=first;
                    c.done=query;
                    if(second || newcomer){
                        ++seen;
                        if(!z.get(j).pass()){++stopped;continue;}
                    }else if(stage && (mode==0 || mode==2 || mode==8 || mode==9 || mode==10) && model[g.n+j]>0){
                        ++seen;
                        if(!z.get(j).allow(model[g.n+j])){++stopped;continue;}
                    }
                    ids[b++]=j;
                    delayed+=(lag>0);
                    n1+=(lag==1);
                    n2+=(lag>1);
                }
            }
        }
        info[0]=t;info[3]=delayed;info[4]=stopped;info[5]=seen;info[8]=n1;info[9]=n2;
        if(!stage){
            info[2]=b;info[10]=t;
            info[1]=(mode!=7)&&decide(z,seed,b,ids,A.n,stats,trust,params,info);
            if(!info[1] && mode==3)break;
            if(!info[1] && mode==10){
                // decide() stores a=0 on an early return. The source is included
                // in every measured intersection, so zero means unmeasured.
                const u32 a=info[7], estimate=u32(stats[2*seed]);
                const u32 union_size=std::max(b,b+estimate-a);
                if(!a || 2*a<union_size)break;
            }
        }
    }
    return reads;
}
