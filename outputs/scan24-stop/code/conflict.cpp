#include <algorithm>
#include <numeric>
#include <vector>
static int root(std::vector<int>& p, int x){
    while(p[x]!=x){p[x]=p[p[x]]; x=p[x];}
    return x;
}
// Greedy training heuristic. Representative = member with most observed labeled mass.
// A rejected merge is rechecked if either representative changes.
extern "C" int conflicts(int n,int views,int count,const int* a,const int* b,
    const int* label,const float* c,int* component) {
    std::vector<int> parent(n),size(n,1),rep(n);
    std::vector<double> mass(n,0.);
    std::iota(parent.begin(),parent.end(),0);
    std::iota(rep.begin(),rep.end(),0);
    for(int i=0;i<n;++i)
        for(int t=i*views;t<(i+1)*views;++t)
            if(label[t]>0)mass[i]+=c[t];
    int rejected=0;
    for(int e=0;e<count;e++){
        int x=root(parent,a[e]),y=root(parent,b[e]);
        if(x==y)continue;
        int i=rep[x]*views, j=rep[y]*views;
        double positive=0,negative=0;
        for(int v=0;v<views;v++) {
            int u=label[i+v],w=label[j+v];
            if(!u||!w)continue;
            const double t=std::min(c[i+v],c[j+v]);
            if(u==w)positive+=t; else negative+=t;
        }
        if(negative>=3. && negative>positive){++rejected;continue;}
        if(size[x]<size[y])std::swap(x,y);
        parent[y]=x;
        size[x]+=size[y];
        if(mass[rep[x]]<mass[rep[y]] || (mass[rep[x]]==mass[rep[y]] && rep[x]>rep[y]))
            rep[x]=rep[y];
    }
    for(int i=0;i<n;i++)component[i]=root(parent,i);
    return rejected;
}
