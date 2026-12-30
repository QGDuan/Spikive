// Decoder for a single branch. No hop cap or hand-written size gate.
// bits 0,1,2 enable lag, local veto and relay veto respectively.
#include "../../gsn-adaptive/code/temporal.cpp"
extern "C" u64 branch(const u32 *packed,const u8* table,const u8* model,
        u32 seed,u32 query,u32 remote,u32 bits,Cell* cells,u32* ids,u32* ends,u32* info){
    Graph G(packed);
    const Observer z(table,seed);
    u32 a=0,b=1,t=0,delayed=0,stopped=0,seen=0,n1=0,n2=0,changed=0;
    u64 reads=0;
    ids[0]=seed;cells[seed].done=query;
    while(a<b){
        const u32 stop=b;
        ends[t++]=stop;
        for(;a<stop;a++){
            const u32 i=ids[a],last=G.row[i+1];
            reads+=last-G.row[i];
            for(auto h=G.row[i];h<last;h++){
                u32 code=G.edge[h],j=code>>12,w=code&4095;
                Cell& c=cells[j];
                if(c.done==query)continue;
                int lag=c.accept(query,t,w,bits&1?model[j]:0);
                if(lag<0)continue;
                // Once observer evidence rejects a receiver, another arrival
                // from this seed cannot change that same evidence.
                c.done=query;
                if(remote){
                    ++seen;
                    auto votes=z.get(j);
                    u32 k=(bits&4)?model[2*G.n+j]:53;
                    u32 yes=votes.yes[0]+votes.yes[1],total=votes.weight[0]+votes.weight[1];
                    bool fire=(yes>=13770&&100*yes>=k*total);
                    changed+=fire!=votes.pass();
                    if(!fire){++stopped;continue;}
                }else if((bits&2)&&model[G.n+j]){
                    ++seen;
                    if(!z.get(j).allow(model[G.n+j])){++stopped;continue;}
                }
                ids[b++]=j;delayed+=lag>0;n1+=lag==1;n2+=lag>1;
            }
        }
    }
    info[0]=t;info[1]=remote;info[3]=delayed;info[4]=stopped;info[5]=seen;
    info[6]=z.k;info[8]=n1;info[9]=n2;info[11]=changed;
    return reads;
}
