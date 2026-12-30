// 20-bit destination + 12-bit code. A single coincident wave, no leak.
// The node accepts a strong event, three weak events, or a compatible weak pair.
#include <cstdint>
struct Cell { int tag, tick, first; };
extern "C" long long decode(const int* row,const uint32_t* edge,int seed,Cell* cells,
                            int stamp,int* ids,int* ends,int* waves){
    int last=1, first=0, t=0;
    long long reads=0;
    cells[seed].tag=stamp; ids[0]=seed; ends[0]=1;
    while(first<last){
        const int stop=last;
        for(;first<stop;++first){
            const int j=ids[first];
            reads+=row[j+1]-row[j];
            for(int k=row[j];k<row[j+1];++k){
                const uint32_t a=edge[k];
                const int i=a>>12, c=a&4095;
                auto& v=cells[i];
                if(v.tag==stamp)continue;
                if(c!=4095){
                    if(v.tag!=-stamp||v.tick!=t){
                        v.tag=-stamp; v.tick=t; v.first=c;
                        continue;
                    }
                    if(v.first+c<4094){
                        v.first=4095; // A third weak event must fire.
                        continue;
                    }
                }
                v.tag=stamp;
                ids[last++]=i;
            }
        }
        if(last>stop)ends[++t]=last;
    }
    *waves=t+1;
    return reads;
}
