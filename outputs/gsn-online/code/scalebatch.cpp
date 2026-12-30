// Use the exact same kernels. Separate namespace because both decoders define Cell.
#include "batch5.cpp"
namespace relative_scale {
#include "scale5.cpp"
}
constexpr size_t META=24;
extern "C" int scalebatch5(
        const u32* local,const u32* remote,const u8* table,
        const u8* model,const u8* trust,const double* weights,
        const int32_t* seeds,const u32* labels,const float* strengths,
        int m,int k,int workers,
        Cell* joint,relative_scale::Cell* conditional,u32* ends,
        u32* stamp,u32* out,u64* meta,double* evidence) {
    const u32 n=local[0];
    const u8* p=table;
    if(!n||remote[0]!=n||rd32(p)!=n||rd32(p)!=u32(k)||k<1||k>32||
       m<1||workers<1||workers>8)return -1;
    for(int i=0;i<m;++i)if(seeds[i]<-1||seeds[i]>=int(n))return -2;
    int used=1;
    const int team=std::min(m,workers);
    #pragma omp parallel num_threads(team) if(team>1)
    {
        const int rank=omp_get_thread_num();
        if(rank==0)used=omp_get_num_threads();
        const size_t off=size_t(rank)*n;
        Cell* c=joint+off;
        relative_scale::Cell* d=conditional+off;
        u32* wave=ends+off;
        u32& q=stamp[size_t(rank)*16];
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<m;++i){
            u64* row=meta+size_t(i)*META;
            std::fill(row,row+META,0);
            if(seeds[i]==-1)continue;
            if(q>std::numeric_limits<u32>::max()-3) {
                std::memset(c,0,size_t(n)*sizeof(Cell));
                std::memset(d,0,size_t(n)*sizeof(relative_scale::Cell));q=0;
            }
            const u32 s=seeds[i];
            // Local and relay IDs are kept in disjoint slots before the readout.
            u32* left=out+size_t(i)*2*n;
            u32* right=left+n;
            u32 li[12]={},ri[12]={};
            const auto left_reads=branch(local,table,model,s,++q,0,7,c,left,wave,li);
            const u32 l=wave[li[0]-1];
            const auto right_reads=branch(remote,table,model,s,++q,1,7,c,right,wave,ri);
            const u32 r=wave[ri[0]-1];
            const bool relay=choose(weights,trust,s,left,l,right,r,row[14]);
            const u32* info=relay?ri:li;
            std::copy(info,info+12,row);
            row[12]=relay?r:l;
            row[13]=left_reads+right_reads;
            row[15]=rank;
            const u32* base=relay?right:left;
            // Overwrite only the losing slot. The two paths still have separate state.
            u32* other=relay?left:right;
            const u32* keys=labels+size_t(i)*k;
            const float* gain=strengths+size_t(i)*k;
            row[16]=relative_scale::spread5(table,keys,gain,remote,model,d,s,++q,
                                           other,row+17,model+2*n,nullptr);
            double* v=evidence+size_t(i)*4*k;
            std::fill(v,v+4*k,0.);
            relative_scale::measure5(table,keys,base,u32(row[12]),v,v+k);
            relative_scale::measure5(table,keys,other,u32(row[16]),v+2*k,v+3*k);
        }
    }
    return used;
}
