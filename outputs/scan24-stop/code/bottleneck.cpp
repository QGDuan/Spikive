#include <queue>
#include <algorithm>
#include <utility>
// Widest path from one source on a directed graph with capacities in [-1,1].
extern "C" void bottleneck(int n,const int* row,const int* dst,const float* w,
                           int seed,float* value,int* parent){
    std::fill(value,value+n,-2.f);
    std::fill(parent,parent+n,-1);
    std::priority_queue<std::pair<float,int>> Q;
    value[seed]=1.f;
    Q.push({1.f,seed});
    while(!Q.empty()){
        const auto [x,j]=Q.top();
        Q.pop();
        if (x<value[j]) continue;
        for (int k=row[j];k<row[j+1];++k) {
            const int i=dst[k];
            const float y=std::min(x,w[k]);
            if(y>value[i]){
                value[i]=y;
                parent[i]=k;
                Q.push({y,i});
            }
        }
    }
}
