// Parallelize independent queries, not the waves inside any one query.
// branch() is the production V5 kernel compiled verbatim in this translation unit.
#include "pulse5.cpp"
#include <omp.h>
#include <limits>

namespace {
constexpr size_t K=16;
inline u64 trust_sum(const u8* trust,const u32* set,u32 count) {
    u64 result=0;
    for(u32 i=0;i<count;++i)result+=trust[set[i]];
    return result;
}
// Mirror Router.features in route5.py exactly. On roundoff-sensitive margins
// return a flag so the original NumPy implementation breaks the tie itself.
inline bool choose(const double* p,const u8* trust,u32 s,
                   const u32* a,u32 l,const u32* b,u32 r,u64& borderline) {
    const double x[4] = {
        std::log1p(double(l))-std::log1p(double(r)),
        1./std::sqrt(double(l))-1./std::sqrt(double(r)),
        (double(trust[s])-double(trust_sum(trust,a,l))/l)/255.,
        (double(trust[s])-double(trust_sum(trust,b,r))/r)/255.
    };
    double sum=0.,scale=1.+std::abs(p[4]);
    for(unsigned j=0;j<4;++j){const double t=p[j]*x[j];sum+=t;scale+=std::abs(t);}
    sum+=p[4];
    borderline=std::abs(sum)<=64.*std::numeric_limits<double>::epsilon()*scale;
    return sum>0.;
}
}
extern "C" int batch5(const u32* local,const u32* remote,const u8* table,
       const u8* model,const u8* trust,const double* weights,const int32_t* seeds,
       int m,int workers,Cell* arena,u32* scratch,u32* counters,
       u32* out,u64* meta) {
    const u32 n=local[0];
    if(!n||n!=remote[0]||workers<1||m<1)return -1;
    for(int i=0;i<m;++i)if(seeds[i]<-1||seeds[i]>=int(n))return -2;
    int used=1;
    const int count=std::min(m,workers);
    #pragma omp parallel num_threads(count) if(count>1)
    {
        const int rank=omp_get_thread_num();
        if(rank==0)used=omp_get_num_threads();
        Cell* cells=arena+size_t(rank)*n;
        u32* left=scratch+size_t(rank)*2*n;
        u32* le=left+n;
        u32& q=counters[rank*K];
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<m;++i){
            u64* row=meta+i*K;
            if(seeds[i]<0){std::fill(row,row+K,0);continue;}
            const u32 s=seeds[i];
            if(q>std::numeric_limits<u32>::max()-2){
                std::memset(cells,0,size_t(n)*sizeof(Cell));q=0;
            }
            // Independent generation stamps for the two complete forwards.
            u32* right=out+size_t(i)*2*n;
            u32* re=right+n;
            u32 li[12]={},ri[12]={};
            const u64 rl=branch(local,table,model,s,++q,0,7,cells,left,le,li);
            const u64 rr=branch(remote,table,model,s,++q,1,7,cells,right,re,ri);
            const u32 nl=le[li[0]-1],nr=re[ri[0]-1];
            const bool pick=choose(weights,trust,s,left,nl,right,nr,row[14]);
            if(!pick){
                std::memcpy(right,left,nl*sizeof(u32));
                std::memcpy(re,le,li[0]*sizeof(u32));
            }
            const u32* info=pick?ri:li;
            std::copy(info,info+12,row);
            row[12]=pick?nr:nl;row[13]=rl+rr;row[15]=rank;
        }
    }
    return used;
}
