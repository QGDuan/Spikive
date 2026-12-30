// Parallel training episodes. Only the independent sources can run concurrently.
// One private sparse list of histogram *increments* per thread. No shared cell
// state, no atomics in the firing loop. A single deterministic integer-count
// reduction preserves FP32 +1 semantics, including a non-zero starting history.
#include "../../gsn-adaptive/code/temporal.cpp"
#include <omp.h>
#include <array>
#include <limits>
#include <new>
namespace {
constexpr int cuts[]={0,1,25,40,53,67,80};
struct Workspace {
    std::vector<Cell> cell;
    std::vector<u32> queue,delta;
    std::array<u64,8> stats;
    u32 epoch=0;
    void start(u32 n){
        stats.fill(0);delta.clear();
        if(cell.size()<n){cell.resize(n);queue.resize(n);}
    }
    void run(const Graph&G,const u8 *table,u32 s,u32 budget){
        Observer z(table,s);
        if(z.k<2)return;
        if(++epoch==0){
            std::fill(cell.begin(),cell.end(),Cell{});
            epoch=1;
        }
        ++stats[0];queue[0]=s;cell[s].done=epoch;
        u32 a=0,b=1,t=0;
        while(a<b&&a<budget){
            const u32 end=std::min(b,budget);++t;
            for(;a<end;++a){
                u32 i=queue[a];
                for(u32 h=G.row[i];h<G.row[i+1];++h){
                    const u32 code=G.edge[h],j=code>>12,w=code&4095;
                    Cell& c=cell[j];if(c.done==epoch)continue;
                    int lag=c.accept(epoch,t,w,3);if(lag<0)continue;
                    c.done=epoch;queue[b++]=j;
                    ++stats[1+lag];
                    auto v=z.get(j);
                    if(v.weight[0]<13770 || v.weight[1]<13770)continue;
                    for(int f=0;f<2;++f){
                        int g=1-f;
                        bool y=2*v.yes[g]>=v.weight[g];
                        int r=0;
                        while(r<6&&100*v.yes[f]>=cuts[r+1]*v.weight[f])++r;
                        delta.push_back(((j*3+std::min(2,lag))*7+r)*2+int(y));
                        ++stats[5+y];
                    }
                }
            }
        }
        stats[7]+=(b>budget);
    }
};
}
extern "C" int episodes_omp(const u32 *graph,const u8 *table,const u32 *seed,
              u32 num,u32 budget,float *hist,u64 *stats,int requested){
    Graph G(graph);
    if(!num || !budget || !G.n || G.n>(1u<<20) || requested<1 || requested>32)return -1;
    for(u32 i=0;i<num;++i)if(seed[i]>=G.n)return -2;
    int team=std::min<int>(requested,num),used=0;
    // Reuse scratch across the iterations of this trainer. Each calling host
    // thread owns its team, including when a caller uses ctypes without the GIL.
    static thread_local std::vector<Workspace> bank;
    if(bank.size()<size_t(team))bank.resize(team);
    Workspace* const slots=bank.data();
    #pragma omp parallel num_threads(team) if(team>1)
    {
        int id=omp_get_thread_num();
        if(id==0)used=omp_get_num_threads();
        Workspace& scratch=slots[id];
        scratch.start(G.n);
        #pragma omp for schedule(dynamic,1)
        for(u32 k=0;k<num;++k)scratch.run(G,table,seed[k],budget);
    }
    for(int id=0;id<used;++id){
        const auto& x=slots[id];
        for(u32 i:x.delta)hist[i]+=1.f;
        for(int f=0;f<8;++f)stats[f]+=x.stats[f];
    }
    return used;
}
