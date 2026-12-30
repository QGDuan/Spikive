// Exactly the discrete Network._run rule. Scratch storage is reusable and cleared on demand.
#include <cmath>
#include <cstdint>
#include <algorithm>
struct State {
    double u, incoming;
    int32_t seen, last, fired, unused;
};
extern "C" long long propagate(int n, const int* row, const int* dst, const float* W,
    const float* B,double decay,int seed,int hops,State* cells,int stamp,
    int* active,int* waveEnd,int* touched,int* ticks) {
    int size=1, first=0, t=0;
    long long reads=0;
    active[0]=seed;
    cells[seed].fired=stamp;
    waveEnd[0]=1;
    while(first<size && (hops<0 || t<hops)) {
        ++t;
        int count=0;
        const int end=size;
        for(int r=first;r<end;++r){
            int j=active[r];
            reads+=row[j+1]-row[j];
            for(int e=row[j];e<row[j+1];++e){
                int i=dst[e];
                State &v=cells[i];
                if(v.fired==stamp)continue;
                if(v.seen!=stamp || v.last!=t){
                    touched[count++]=i;
                    v.u=(v.seen==stamp) ? v.u*std::pow(decay,t-v.last) : 0.;
                    v.incoming=0.;
                    v.seen=stamp;
                    v.last=t;
                }
                v.incoming+=double(W[e]);
            }
        }
        for(int k=0;k<count;++k){
            int i=touched[k];
            State &v=cells[i];
            v.u+=v.incoming;
            if(v.u+double(B[i])>=0.){
                v.fired=stamp;
                active[size++]=i;
            }
        }
        first=end;
        if(first==size){ --t; break; }
        waveEnd[t]=size;
    }
    *ticks=t;
    return reads;
}

// Binary case. Keep only traversable outgoing edges in source-major CSR.
extern "C" long long spread(const int* row, const int* dst, int seed, int* seen, int stamp,
    int* active, int* waveEnd, int* ticks) {
    int size=1, first=0, t=0;
    long long reads=0;
    active[0]=seed;
    seen[seed]=stamp;
    waveEnd[0]=1;
    while (first<size) {
        const int end=size;
        for(int k=first;k<end;++k) {
            const int j=active[k];
            reads+=row[j+1]-row[j];
            for(int e=row[j];e<row[j+1];++e){
                const int i=dst[e];
                if(seen[i]!=stamp){
                    seen[i]=stamp;
                    active[size++]=i;
                }
            }
        }
        if(end<size) waveEnd[++t]=size;
        first=end;
    }
    *ticks=t;
    return reads;
}
