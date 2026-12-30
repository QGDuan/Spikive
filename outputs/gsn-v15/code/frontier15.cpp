// Pixel contribution prefix accounting. Use actual FHGS compositing weights, including occlusion.
// Total foreground from active IDs can only grow as extra neurons fire.
#include "hits.cpp"
extern "C" int index_hits(int n,int npix,long long nHit,const Hit* hits,int32_t* start,int32_t* end,double* full){
    std::fill(start,start+n,-1);
    std::fill(end,end+n,-1);
    std::fill(full,full+npix,0.);
    int prev=-1;
    for(int k=0;k<nHit;++k){
        const auto &e=hits[k];
        if(e.index<0||e.index>=n||e.pixel<0||e.pixel>=npix||!(e.weight>=0&&e.weight<=1))return 1;
        if(e.index!=prev){
            if(start[e.index]>=0)return 2;
            start[e.index]=k;prev=e.index;
        }
        end[e.index]=k+1;
        full[e.pixel]+=e.weight;
    }
    return 0;
}
extern "C" int census(int n,int npix,const Hit* hits,const int32_t* start,const int32_t* end,const double* full,
 const uint8_t* gt,const int32_t* ids,const int32_t* ends,int L,const int32_t* stop,int B,const int32_t* wait,int W,
 int32_t* trajectory,int32_t* totals){
    std::vector<double> a(npix),b(npix),w(npix);
    int tp=0,fp=0,k=0;
    for(int z=0;z<L;++z){
        while(k<ends[z]){
            int id=ids[k++];if(id<0||id>=n)return 1;
            for(int h=start[id];h<end[id];h++){
                const auto&e=hits[h];double& val=a[e.pixel];
                if(val<.5 && val+e.weight>=.5){if(gt[e.pixel])tp++;else fp++;}
                val+=e.weight;
            }
        }
        trajectory[2*z]=tp;trajectory[2*z+1]=fp;
    }
    auto add=[&](const int32_t*list,int count,std::vector<double>&v){
        for(int j=0;j<count;++j){
            int i=list[j]; if(i<0||i>=n)return false;
            for(int h=start[i];h<end[i];h++){auto&e=hits[h];v[e.pixel]+=e.weight;}
        }
        return true;
    };
    if(!add(stop,B,b)||!add(wait,W,w))return 2;
    for(int i=0;i<npix;++i){
        int fg=gt[i]!=0;
        if(a[i]>=.5)continue;
        bool sb=a[i]+b[i]>=.5,sw=a[i]+w[i]>=.5,sbw=a[i]+w[i]+b[i]>=.5;
        if(sb)totals[6+!fg]++;
        if(sw)totals[8+!fg]++;
        if(sbw)totals[10+!fg]++;
        if(!fg)continue;
        if(full[i]<.5)totals[0]++;
        else if(!sbw)totals[1]++;
        else if(sb&&sw)totals[2]++;
        else if(sb)totals[3]++;
        else if(sw)totals[4]++;
        else totals[5]++;
    }
    return 0;
}
