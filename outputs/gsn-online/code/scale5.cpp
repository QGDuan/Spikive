// Scale-conditioned receiving gate for a precomputed sparse 3D synapse graph.
// No pixel data, scene names or labels enter either function.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
namespace {
using u8=uint8_t; using u16=uint16_t; using u32=uint32_t; using u64=uint64_t;
inline u32 get32(const u8*&p){u32 x;std::memcpy(&x,p,4);p+=4;return x;}
inline u32 get16(const u8*p){return p[0]+256u*p[1];}
struct View {
    const u8 *quality,*dict,*loc,*confidence;
    u32 columns,rows,stride;
    void read(const u8*& p,u32 n) {
        rows=get32(p);columns=get32(p);stride=get32(p)+2;
        quality=p;dict=p+columns;loc=dict+rows*stride;confidence=loc+2*n;p=confidence+n;
    }
    u32 key(u32 i)const{return get16(loc+2*i);}
    bool hit(u32 r,u32 k)const {return (dict[r*stride+2+((k-1)>>3)]>>(7-((k-1)&7))) & 1;}
};
struct Query {
    View view[32]; u32 label[32];
    float w[32];u32 n,m;
    Query(const u8* data,const u32* labels,const float* alpha){
        n=get32(data);u32 cameras=get32(data);m=0;
        for(u32 v=0;v<cameras;v++){
            view[m].read(data,n);if(alpha[v]<=0||labels[v]==0)continue;
            label[m]=labels[v];w[m]=alpha[v];++m;
        }
    }
    bool accepts(u32 i,u32 threshold)const{
        float yes=0,total=0;
        for(u32 v=0;v<m;v++){
            auto& cam=view[v];
            if(!cam.confidence[i])continue;
            float e=w[v]*cam.confidence[i];
            total+=e;if(cam.hit(cam.key(i),label[v]))yes+=e;
        }
        // A half-view of background mass is a common shrinkage prior.
        return yes*100.f>threshold*(total+.5f);
    }
};
struct Cell {
    u32 tag,done,t1,t2,w1,w2;
    bool fire(u32 id,u32 t,u32 w,u32 memory){
        if(w>=4095)return true;
        if(tag!=id){tag=id;t1=t;t2=0;w1=w;w2=0;return false;}
        if(t-t1<=memory && (w+w1>=4095 || (t-t2<=memory && w+w1+w2>=4095)))return true;
        t2=t1;t1=t;w2=w1;w1=w;return false;
    }
};
static_assert(sizeof(Cell)==24);
}
// Per proposal weighted support count and sum of unit frozen features. Pool
// the dictionary codes once before evaluating masks, not N times K entries.
extern "C" void pool5(const u8* data,const float* f,u32 d,float* pooled) {
    const u32 n=get32(data),k=get32(data),width=d+1;
    for(u32 v=0;v<k;v++){
        View cam;cam.read(data,n);
        std::vector<float> cells(width*cam.rows);
        for(u32 i=0;i<n;i++)if(cam.confidence[i]){
            float* p=cells.data()+width*cam.key(i);
            float c=cam.confidence[i]/255.f;p[d]+=c;
            for(u32 j=0;j<d;j++)p[j]+=c*f[i*d+j];
        }
        for(u32 r=0;r<cam.rows;r++)if(cells[width*r+d]>0){
            const float* p=cells.data()+width*r;
            for(u32 a=1;a<cam.columns;a++)if(cam.hit(r,a)){
                float* dst=pooled+a*width;
                for(u32 j=0;j<width;j++)dst[j]+=p[j];
            }
        }
        pooled+=width*cam.columns;
    }
}
// A conditional pulse cannot reach a disconnected neuron. The independently
// scored, direct lookup reference has no such constraint.
extern "C" u32 spread5(const u8* data,const u32* labels,const float* alpha,
    const u32* graph,const u8* window,Cell* cells,u32 seed,u32 counter,u32* ids,u64* info,
    const u8* threshold,u32* direct){
    Query gate(data,labels,alpha);
    const u32 *row=graph+2,*link=graph+3+gate.n;
    u32 a=0,b=1,t=0; ids[0]=seed;cells[seed].done=counter;
    u64 reads=0,refused=0;
    while(a<b){
        const u32 end=b;++t;
        for(;a<end;a++){
            const u32 i=ids[a],last=row[i+1];reads+=last-row[i];
            for(u32 h=row[i];h<last;h++){
                const u32 e=link[h],j=e>>12;
                Cell& c=cells[j];if(c.done==counter)continue;
                if(!c.fire(counter,t,e&4095,window[j]))continue;
                c.done=counter;
                if(gate.accepts(j,threshold[j]))ids[b++]=j;
                else ++refused;
            }
        }
    }
    info[0]=t;info[1]=reads;info[2]=refused;
    if(direct){
        u32 k=1;direct[0]=seed;
        for(u32 i=0;i<gate.n;i++)if(i!=seed&&gate.accepts(i,threshold[i]))direct[k++]=i;
        info[3]=k;
    }
    return b;
}
// Measured support/union for a branch, weighted by visibility. The teacher
// does not penalize invisible portions of a 3D object.
extern "C" void measure5(const u8* data,const u32* labels,const u32* ids,u32 count,
    double* support,double* inside){
    const u32 n=get32(data),k=get32(data);
    for(u32 v=0;v<k;v++){
        View cam;cam.read(data,n);
        if(!labels[v])continue;
        u64 a=0,b=0;
        for(u32 i=0;i<count;i++){
            u32 j=ids[i],w=cam.confidence[j];if(!w)continue;
            a+=w;if(cam.hit(cam.key(j),labels[v]))b+=w;
        }
        support[v]=a/255.;inside[v]=b/255.;
    }
}
