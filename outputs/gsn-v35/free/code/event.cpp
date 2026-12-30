// Synchronous single-spike cells. Delay firing to end of tick, irrespective of sender order.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
extern "C" void pulse(int n,int width,int k,int seed,const int*dst,const float*weights,
 const float*b,const float*amp,float gain,float rho,int upper,int terminal,unsigned char*fire,int*stat){
 std::vector<float> M(n,0),now(n,0);
 std::vector<int> prev(n,-1),tick(n,-1),front={seed},next,scan;
 std::vector<unsigned char> blocked(n,0);
 fire[seed]=1;
 int t=0,stop=0,cross=0,vis=1,overflow=0,pushes=0;
 while(!front.empty()){
  ++t; scan.clear();next.clear();
  for(int a:front)for(int e=width*a;e<width*a+k;e++){
   const int j=dst[e];
   if(fire[j]||blocked[j]||weights[e]<=0||amp[a]<=0)continue;
   if(prev[j]<0&&tick[j]<0)vis++;
   if(upper&&b[j]+gain<0){blocked[j]=1;stop++;continue;}
   if(tick[j]!=t){now[j]=0;tick[j]=t;scan.push_back(j);}
   now[j]+=weights[e]*amp[a];pushes++;
  }
  for(int j:scan){
   if(prev[j]>=0) M[j]*=std::pow(rho,float(t-prev[j]));
   M[j]+=now[j];prev[j]=t;
   if(b[j]+gain*M[j]/(1+M[j])>=0){
    cross+=b[j]+gain*now[j]/(1+now[j])<0;
    fire[j]=1;next.push_back(j);
   }
  }
  front.swap(next);
 }
 // Only optional diagnostic, never counted as a spike.
 if(terminal)for(int j=0;j<n;j++)if(!fire[j]&&prev[j]>0&&b[j]+gain>=0){overflow++;fire[j]=1;}
 stat[0]=t;stat[1]=stop;stat[2]=cross;stat[3]=vis;stat[4]=overflow;stat[5]=pushes;
}
