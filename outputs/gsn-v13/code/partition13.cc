// Learn graph segments at the scale which best reproduces each cell's own firing field.
// Leaves are individual Gaussians. Internal nodes come from a geometric merge tree.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cassert>
using namespace std;
static uint32_t random32(uint32_t &r){r^=r<<13;r^=r>>17;r^=r<<5;return r;}
struct Row{ float i,j,n,vol,out,length,cost,strength,cut,border;};
extern "C" int estimate13(int n,int l,const Row* tree,const uint8_t* W,const uint16_t* c,float* stab,int32_t* dst,float* weight){
 int m=n+l;vector<int> start(m,-1),order(n),size(m,1);
 vector<double> a(m),b(m),sum(m),square(m);
 vector<int> count(2048,0);for(int i=0;i<n;i++)count[c[i]]++;
 vector<double> first(2048,0),second(2048,0);
 for(int i=0;i<2048;i++)for(int j=0;j<2048;j++){
   double w=W[2048*i+j]/255.;
   first[i]+=w*count[j];second[i]+=w*w*count[j];
 }
 for(int i=0;i<n;i++){
   a[i]=first[c[i]];b[i]=second[c[i]];sum[i]=square[i]=(c[i]>0);
 }
 int k=0;
 for(int i=m-1;i>=0;i--){
   if(start[i]==-1){start[i]=k;k+=i<n?1:(int)tree[i-n].n;}
   if(i>=n){
     auto &p=tree[i-n];int u=p.i,v=p.j;
     start[u]=start[i];start[v]=start[i]+(u<n?1:(int)tree[u-n].n);
   }else order[start[i]]=i;
 }
 if(k!=n)return 1;
 for(int i=n;i<m;i++){
    const Row &p=tree[i-n];int u=p.i,v=p.j;
    int h=size[u],g=size[v];size[i]=h+g;
    if(size[i]!=(int)p.n)return 2;
    a[i]=a[u]+a[v];b[i]=b[u]+b[v];
    double total=double(h)*g;
    int ns=min(256.,total); uint32_t rng=1234529u*(i+5);
    double z=0,zz=0;
    for(int q=0;q<ns;q++){
        int x=(total<=256?q/g:random32(rng)%h),y=(total<=256?q%g:random32(rng)%g);
        int X=c[order[start[u]+x]],Y=c[order[start[v]+y]];
        double s=W[2048*X+Y]/255.,d=W[2048*Y+X]/255.;
        z+=s+d;zz+=s*s+d*d;
    }
    sum[i]=sum[u]+sum[v]+z*total/ns;
    square[i]=square[u]+square[v]+zz*total/ns;
 }
 for(int mode=0;mode<4;mode++){
   vector<double> best(m);vector<int> where(m);
   for(int i=0;i<m;i++){
      double sz=size[i],q=sz*sz;
      // Dice with full self-stimulation, cosine agreement, or reciprocal squared response.
      double f=mode==0?2*sum[i]/(q+b[i]):mode==1?2*square[i]/(q+b[i]):
        mode==2?sum[i]/sqrt(q*max(b[i],1.)):2*sum[i]/(q+a[i]);
      f=min(1.,f);double value=sz*f;
      where[i]=i;
      if(i>=n){
         int x=tree[i-n].i,y=tree[i-n].j;
         if(best[x]+best[y]>value){value=best[x]+best[y];where[i]=-1;}
      }
      best[i]=value;
   }
   int ns=0;
   for(int i=m-1;i>=0;i--){
     if(i>=n&&where[i]>=0){where[(int)tree[i-n].i]=where[(int)tree[i-n].j]=where[i];}
     if(i<n){int j=where[i];dst[mode*n+i]=j;weight[mode*n+i]=best[j]/size[j];}
   }
 }
 for(int i=0;i<n;i++)stab[i]=b[i];
 return 0;
}
