// Use the same coincidence detector and teacher codec as the previous graph.
// History indices are [GS, first arrival lag class, max admissible bias, label].
#include "../../gsn-adaptive/code/temporal.cpp"
constexpr int candidates[]={0,1,25,40,53,67,80};
extern "C" void episodes(const u32 *graph,const u8 *table,const u32 *seed,
              u32 num, u32 budget, float *hist, u64 *stats){
    Graph G(graph);
    std::vector<Cell> cell(G.n);
    std::vector<u32> queue(G.n);
    for(u32 k=0;k<num;++k){
        u32 q=k+1,s=seed[k];
        Observer z(table,s);
        if(z.k<2)continue;
        ++stats[0];queue[0]=s;cell[s].done=q;
        u32 a=0,b=1,t=0;
        while(a<b&&a<budget){
            u32 end=std::min(b,budget);++t;
            for(;a<end;++a){
                u32 i=queue[a];
                for(u32 h=G.row[i];h<G.row[i+1];++h){
                    u32 code=G.edge[h],j=code>>12,w=code&4095;
                    Cell& c=cell[j]; if(c.done==q)continue;
                    int lag=c.accept(q,t,w,3); if(lag<0)continue;
                    c.done=q;queue[b++]=j;
                    ++stats[1+lag];
                    auto v=z.get(j);
                    // One half of training cameras provides the receiver input.
                    // The other half independently supplies the target.
                    if(v.weight[0]<13770 || v.weight[1]<13770) continue;
                    for(int f=0;f<2;++f){
                        int g=1-f;
                        bool y=2*v.yes[g]>=v.weight[g];
                        int r=0;
                        while(r<6&&100*v.yes[f]>=candidates[r+1]*v.weight[f])++r;
                        int idx=((j*3+std::min(2,lag))*7+r)*2+int(y);
                        hist[idx]+=1.f;
                        ++stats[5+y];
                    }
                }
            }
        }
        stats[7]+=(b>budget);
    }
}
