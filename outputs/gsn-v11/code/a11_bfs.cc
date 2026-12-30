// Label-free reachability bound. Edges carry a binary admissibility flag.
// Only the lower angular cutoff is needed; all amplitudes are relaxed.
#include <algorithm>
#include <vector>
static double cosine(const float* f,int i,int j){
    double s=0;
    for(int k=0;k<32;k++)s+=double(f[i*32+k])*double(f[j*32+k]);
    return s;
}
extern "C" void pass(const float* f,int n,const int* a,double T,unsigned char* p){
    for(int i=0;i<n;i++)for(int k=12*i;k<12*i+12;k++)p[k]=cosine(f,i,a[k])>=T;
}
extern "C" int reachable(int seed,int n,const int* ptr,const int* col,const float* f,double L,int* q){
    std::vector<unsigned char> seen(n,0);seen[seed]=1;q[0]=seed;
    int tail=1;
    for(int h=0;h<tail;h++){
        int i=q[h];
        for(int k=ptr[i];k<ptr[i+1];k++){
            int j=col[k];if(seen[j])continue;
            seen[j]=1;
            if(L<0 || cosine(f,seed,j)>=L)q[tail++]=j;
        }
    }
    std::sort(q,q+tail);
    return tail;
}
