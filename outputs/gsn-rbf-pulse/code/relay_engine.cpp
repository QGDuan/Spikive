// Sparse seed inhibition. No enumeration of all receivers. No cached test prompts.
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <cmath>
struct Info {
    const uint8_t* row; const uint8_t* ix; const uint8_t* conf;
    int stride,offset,bit,quality,visibility;
};
static int le16(const uint8_t* a){return a[0]|a[1]<<8;}
static int le32(const uint8_t*& a){int t;std::memcpy(&t,a,4);a+=4;return t;}
struct Cell {uint32_t fired,tick,sum,query;int y;};
extern "C" uint64_t relay(const uint8_t* buf,const uint32_t* row,const uint32_t* edge,
    uint32_t s,uint32_t query,uint32_t tick,Cell* cells,const uint32_t* local,uint32_t l,
    uint32_t* ids,uint32_t* ends,int* meta,const double* params,const float* stats,int opts,int threshold,const uint8_t* trust) {
    const int n=le32(buf),views=le32(buf);
    if(views>32)return UINT64_MAX;
    int m=0,k=0,lookups=0;
    Info table[32];
    for(int t=0;t<views;t++){
        int h=le32(buf),w=le32(buf),stride=le32(buf)+2;
        auto q=buf;auto row=q+w;auto ix=row+h*stride;auto conf=ix+2*n;
        buf=conf+n;
        if(!conf[s])continue;
        int p=le16(row+stride*le16(ix+2*s));
        if(!q[p])continue;
        k+=conf[s]*q[p]>=13770;
        table[m++]={row,ix,conf,stride,2+(p-1)/8,7-(p-1)%8,q[p],conf[s]};
    }
    int g=(int)stats[2*s];double u=stats[2*s+1];
    auto approved=[&](uint32_t j)->bool{
        if(j==s)return true;
        Cell& c=cells[j];
        if(c.query!=query){
            ++lookups;
            int total=0,hit=0;
            for(int i=0;i<m;i++){
                const Info& a=table[i];
                int wt=a.quality*std::min<int>(a.visibility,a.conf[j]);
                int o=le16(a.ix+j*2)*a.stride+a.offset;
                total+=wt;
                hit+=wt*((a.row[o]>>a.bit)&1);
            }
            c.y=(hit>=13770 && 100*hit>=threshold*total);
            c.query=query;
        }
        return c.y;
    };
    uint32_t count=0,b=1,h=1;
    bool active=false;
    bool guard=(g>3*l&&16*g>n)||(l==1&&u<.75);
    if(k>=3 && !guard){
        for(uint32_t i=0;i<l;i++)count+=approved(local[i]);
        if(l==1 && g>1)active=true;
        else if(g>3*l)active=(u>=.90&&k*3>=2*views);
        else active=(2*count<l&&u>=.80)||(2*g>=3*l&&u>=.85);
        if((opts&4) && 3*count<2*l && u>=.80)active=true;
        if((opts&8) && 4*trust[s]>=3*255 && u>=.90 && 5*g>=6*l && g<=3*l)active=true;
        if(!(opts&2)){
            double x[8]={std::log((l+1.)/n),std::log((g+1.)/n),double(l==1),double(count)/l,
                double(count)/g,k/15.,u,std::abs(std::log((g+1.)/(l+1.)))};
            double z=params[8];
            for(int i=0;i<8;i++)z+=x[i]*params[i];
            if(z>=0)active=true;
        }
    }
    if(opts&1)active=true;
    meta[0]=0;meta[1]=count;meta[2]=k;meta[3]=lookups;
    if(!active)return 0;
    uint64_t reads=0;
    uint32_t a=0;
    ids[0]=s;ends[0]=1;cells[s].fired=query;
    while(a<b){
        const uint32_t stop=b;
        ++tick;
        for(;a<stop;a++){
            auto i=ids[a],e=row[i+1];
            reads+=e-row[i];
            for(uint32_t t=row[i];t<e;t++){
                uint32_t z=edge[t],j=z>>12,w=z&4095;
                Cell &c=cells[j];
                if(c.fired==query)continue;
                if(w<4095){
                    uint32_t sum=(c.tick==tick?c.sum:0)+w;
                    if(sum<4095){c.sum=sum;c.tick=tick;continue;}
                }
                c.fired=query;
                if(!approved(j))continue;
                ids[b++]=j;
            }
        }
        if(b>stop)ends[h++]=b;
    }
    meta[0]=h;meta[3]=lookups;
    return reads;
}
