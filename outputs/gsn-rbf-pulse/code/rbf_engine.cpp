// Only non-negative synaptic currents. Each neuron fires at most once.
// Append as soon as the same-wave sum crosses threshold, then visit NEXT wave.
#include <cstdint>
struct Cell { uint32_t fired, tick, sum; };
template<bool carry> static uint64_t run(const uint32_t* row,const uint32_t* edges,
    uint32_t s, uint32_t query, uint32_t tick, Cell* c, uint32_t* ids, uint32_t* ends, uint32_t* waves) {
    if(carry)++tick;
    uint32_t a=0,b=1,h=1;
    ids[0]=s; ends[0]=1; c[s].fired=query;
    uint64_t reads=0;
    while(a<b) {
        const uint32_t end=b;
        if(!carry)++tick;
        for(;a<end;a++) {
            const uint32_t src=ids[a],stop=row[src+1];
            reads+=stop-row[src];
            for(uint32_t k=row[src];k<stop;++k) {
                const uint32_t z=edges[k],j=z>>12,w=z&4095;
                Cell& r=c[j];
                if (r.fired==query) continue;
                if (w<4095) {
                    const uint32_t v=(r.tick==tick?r.sum:0)+w;
                    if(v<4095){r.tick=tick;r.sum=v;continue;}
                }
                r.fired=query;
                ids[b++]=j;
            }
        }
        if (b>end) ends[h++]=b;
    }
    *waves=h;
    return reads;
}

extern "C" uint64_t decode(const uint32_t* row,const uint32_t* edge,uint32_t seed,uint32_t stamp,uint32_t tick,Cell* c,uint32_t* ids,uint32_t* ends,uint32_t* waves){return run<false>(row,edge,seed,stamp,tick,c,ids,ends,waves);}

extern "C" uint64_t persist(const uint32_t* row,const uint32_t* edge,uint32_t seed,uint32_t stamp,uint32_t tick,Cell* c,uint32_t* ids,uint32_t* ends,uint32_t* waves){return run<true>(row,edge,seed,stamp,tick,c,ids,ends,waves);}
