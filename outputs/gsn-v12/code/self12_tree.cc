// Frozen local descriptors only. Agglomerate mutual best contacts, recording every transition.
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
#include <cassert>
#include <cstdio>
#include <cstdint>
using namespace std;
constexpr int D=35;
struct Edge {int j;float w;};
struct Node {float x[D];float len; int size; float bound; float vol;};
struct Out {float a,b,size,vol,bound,flen,distance,score,cut,edge;};
float sq(float a){return a*a;}
extern "C" int make_tree(int n, const float* f,const int* idx,const float* w, Out* out, float ccol,float cfeat, float rho,float geom,int ward,int knn) {
 vector<Node> nodes(n);
 vector<int> row(n+1),ptr;
 for(int i=0;i<n;i++){
   Node &a=nodes[i];
   a.size=1;a.vol=a.bound=0;a.len=0;
   copy(f+i*D,f+(i+1)*D,a.x);
   for(int d=0;d<32;d++)a.len+=sq(a.x[d]);
   a.len=sqrt(max(1.e-9f,a.len));
   for(int k=i*knn;k<(i+1)*knn;k++){
     if(w[k]<=0)continue;
     int j=idx[k];row[i+1]++;row[j+1]++;
   }
 }
 partial_sum(row.begin(),row.end(),row.begin());
 vector<Edge> graph(row.back());ptr=row;
 for(int i=0;i<n;i++)for(int k=i*knn;k<(i+1)*knn;k++){
   int j=idx[k];float v=w[k];
   if(v<=0)continue;
   graph[ptr[i]++]={j,v};graph[ptr[j]++]={i,v};
   nodes[i].vol+=v;nodes[j].vol+=v;
 }
 for(int i=0;i<n;i++){
   Node &a=nodes[i];a.bound=a.vol;
   out[i]={-1,-1,1,a.vol,a.bound,a.len,0,0,0,0};
 }
 vector<int> key(n);iota(key.begin(),key.end(),0);
 int count=n;
 for(int level=0;level<10000;level++){
   int m=(int)nodes.size();if(m<2)break;
   // Compact duplicated arcs and recompute the boundary. Stable order by first occurrence.
   vector<int> seen(m,-1);vector<float> scale(m,0);
   int p=0;
   for(int i=0;i<m;i++){
     int start=row[i];row[i]=p;
     float vol=0;
     for(int k=start;k<row[i+1];k++){
       auto e=graph[k];if(e.j==i)continue;
       if(seen[e.j]<row[i]){seen[e.j]=p;graph[p++]=e;}
       else graph[seen[e.j]].w+=e.w;
       vol+=e.w;
     }
     auto &a=nodes[i];a.bound=vol;out[key[i]].bound=vol;
     scale[i]=powf(max(1.e-12f,vol),rho*.5f)*powf(float(a.size),.5f*(1-rho));
   }
   row[m]=p;graph.resize(p);if(!p)break;
   vector<int> best(m,-1),remap(m,-1);vector<float> strength(m,-1),distance(m),weight(m),total(m);
   for(int i=0;i<m;i++){
     auto &a=nodes[i];
     for(int k=row[i];k<row[i+1];k++){
       auto [j,x]=graph[k];if(j>=i)continue;
       auto &b=nodes[j];
       float s=0,c=0;
       for(int d=0;d<32;d++)s+=sq(a.x[d]-b.x[d]);
       for(int d=32;d<D;d++)c+=sq(a.x[d]-b.x[d]);
       float ratio=(float(a.size)*b.size)/(a.size+b.size+.0f);
       float cost=.5f*(s*cfeat+c*ccol);
       if(ward)cost*=powf(max(1.f,ratio),.25f);
       float cut=x/max(1.e-20f,scale[i]*scale[j]);
       float sim=powf(max(cut,1.e-20f),geom)*expf(-min(45.f,cost));
       if(sim>strength[i]){best[i]=j;strength[i]=sim;distance[i]=cost;weight[i]=x;total[i]=cut;}
       if(sim>strength[j]){best[j]=i;strength[j]=sim;distance[j]=cost;weight[j]=x;total[j]=cut;}
     }
   }
   vector<Node> buf;vector<int> map;
   buf.reserve(m);map.reserve(m);
   for(int i=0;i<m;i++){
     if(remap[i]>=0)continue;
     int j=best[i],z=buf.size();
     remap[i]=z;
     if(j<0||best[j]!=i){
       buf.push_back(nodes[i]);map.push_back(key[i]);continue;
     }
     assert(j>i);remap[j]=z;
     const auto &a=nodes[i],&b=nodes[j];auto &h=buf.emplace_back();
     h.size=a.size+b.size;h.vol=a.vol+b.vol;h.bound=a.bound+b.bound-2*weight[i];h.len=0;
     for(int d=0;d<D;d++) h.x[d]=(a.x[d]*a.size+b.x[d]*b.size)/h.size;
     for(int d=0;d<32;d++)h.len+=sq(h.x[d]);
     h.len=sqrt(max(1.e-9f,h.len));
     out[count]={float(key[i]),float(key[j]),float(h.size),h.vol,h.bound,h.len,distance[i],strength[i],total[i],weight[i]};map.push_back(count++);
   }
   int nm=(int)buf.size(); assert(nm<m);
   if(getenv("TREE_LOG")&&(level<24||level%50==0))fprintf(stderr,"%d %d %d %d\n",level,m,p,nm);
   vector<int> r(nm+1);
   for(int i=0;i<m;i++)r[remap[i]+1]+=row[i+1]-row[i];
   partial_sum(r.begin(),r.end(),r.begin());
   ptr=r;vector<Edge> g(r.back());
   for(int i=0;i<m;i++)for(int k=row[i];k<row[i+1];k++){
     auto e=graph[k];g[ptr[remap[i]]++]={remap[e.j],e.w};
   }
   graph.swap(g);row.swap(r);key.swap(map);nodes.swap(buf);
 }
 return count;
}
// Projected multiview contact. Each observation contributes overlap with its 3x3 neighborhood.
extern "C" void projgraph(int n,int v,int k,const uint16_t *xy, const float *peak, int* idx, float* w){
 const int side=1024,stride=side*side;
 vector<int> front(stride*v,-1);
 vector<float> sum(n,.000001f);
 for(int c=0;c<v;c++){
  int *projected=front.data()+c*stride;
  for(int i=0;i<n;i++){
   int p=c*n+i;float q=peak[p];
   if(q==0)continue;
   sum[i]+=q;
   int u=xy[2*p]/2+2+(xy[2*p+1]/2+2)*side;
   int j=projected[u];
   if(j<0||peak[c*n+j]<q)projected[u]=i;
  }
 }
 vector<float> value(n,0);
 vector<int> dest;
 const int step[]={0,-1,1,-side,side,1+side,1-side,-1+side,-1-side,-2,+2,-2*side,2*side};
 for(int i=0;i<n;i++){
  dest.clear();
  for(int c=0;c<v;c++){
   int p=c*n+i;if(peak[p]<=0)continue;
   int u=xy[2*p]/2+2+(xy[2*p+1]/2+2)*side;
   auto *map=front.data()+c*stride+u;
   for(int a=0;a<13;a++){
    int j=map[step[a]];if(j<0||i==j)continue;
    if(value[j]==0)dest.push_back(j);
    float b=a==0?1:(a<5?.67f:a<9?.45f:.20f);
    value[j]+=b*sqrtf(peak[p]*peak[c*n+j]);
   }
  }
  for(int j:dest)value[j]/=sqrtf(sum[i]*sum[j]);
  if((int)dest.size()>k)nth_element(dest.begin(),dest.begin()+k,dest.end(),[&](int a,int b){return value[a]>value[b];});
  for(int t=0;t<k;t++){
   int j=t<(int)dest.size()?dest[t]:i;
   idx[i*k+t]=j;w[i*k+t]=value[j];
  }
  for(int j:dest)value[j]=0;
 }
}
// Restrict the dendrogram by effective size. Pure components are further divided at their natural merges.
extern "C" int micro(int n,int count,Out*tree,float cap,int*codes) {
  int m=n+count;
  vector<int> p(m,-1);
  for(int i=0;i<count;i++)if(tree[i].size<=cap){p[int(tree[i].a)]=p[int(tree[i].b)]=i+n;}
  vector<int> seen(m,0);
  int k=0;
  for(int i=n+count;i-->0;){
    if(p[i]>=0)p[i]=p[p[i]];else p[i]=i;
    if(i>=n)continue;
    if(seen[p[i]]==0)seen[p[i]]=++k;
    codes[i]=seen[p[i]]-1;
  }
  return k;
}
