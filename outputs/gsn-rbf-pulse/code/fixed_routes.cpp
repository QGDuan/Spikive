// Independent replay, deliberately simple. The gate and the set of permitted
// receivers have already been frozen for the exercise. No production timings.
#include <cstdint>
#include <vector>
extern "C" uint64_t replay(uint32_t n, const uint32_t* rows, const uint32_t* edges,
    const uint8_t* admitted, uint32_t seed, unsigned mode,
    int* ids, int* ends, int* waves) {
    std::vector<uint32_t> charge(n), last(n);
    std::vector<bool> fired(n);
    uint32_t a=0,b=1,tick=0;
    uint64_t reads=0;
    ids[0]=seed;
    fired[seed]=true;
    while(a<b){
        const auto stop=b;
        ends[tick++]=stop;
        for(;a<stop;++a){
            uint32_t i=ids[a];reads+=rows[i+1]-rows[i];
            for(uint32_t k=rows[i];k<rows[i+1];++k){
                const auto j=edges[k]>>12, w=edges[k]&4095;
                if(!admitted[j] || fired[j] || (mode==2 && w<4095))continue;
                if(mode!=1 && last[j]!=tick)charge[j]=0;
                last[j]=tick;
                charge[j]+=w;
                if(charge[j]>=4095){
                    ids[b++]=j;
                    fired[j]=true;
                }
            }
        }
    }
    *waves=tick;
    return reads;
}
