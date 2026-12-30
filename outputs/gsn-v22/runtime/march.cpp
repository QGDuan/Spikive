// Optional CPU kernel for the frozen U20 wbCentered first stage only.
// Does not own memory, read from disk, train or cache a prompt. The JS
// builder passes a validated CSR graph, typed arrays and a fresh epoch.
#include <node_api.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
using I=uint32_t;
namespace {
constexpr I K=2048;
struct Input {
    napi_env env;
    napi_value args[43];size_t length=43,at=0;
    Input(napi_env e,napi_callback_info x):env(e){
        if(napi_get_cb_info(e,x,&length,args,nullptr,nullptr)!=napi_ok)throw std::runtime_error("input");
    }
    template<class T>T* take(napi_typedarray_type type,size_t need){
        napi_typedarray_type ty;napi_value buffer;size_t len,off;void* ptr=nullptr;
        if(at>=length||napi_get_typedarray_info(env,args[at++],&ty,&len,&ptr,&buffer,&off)!=napi_ok||
           ty!=type||len!=need||(!ptr&&need))throw std::runtime_error("type or size");
        return static_cast<T*>(ptr);
    }
    I* u32(size_t n){return take<I>(napi_uint32_array,n);}
    uint8_t* u8(size_t n){return take<uint8_t>(napi_uint8_array,n);}
    int8_t* s8(size_t n){return take<int8_t>(napi_int8_array,n);}
    int32_t* i32(size_t n){return take<int32_t>(napi_int32_array,n);}
    float* f32(size_t n){return take<float>(napi_float32_array,n);}
    double* f64(size_t n){return take<double>(napi_float64_array,n);}
};
inline void check(bool b){if(!b)throw std::runtime_error("pulse index or model shape");}
inline double dot(const float* f,I a,I b){
    const float *p=f+32*a,*q=f+32*b;
    double sum=0;
    for(I h=0;h<32;h++)sum+=static_cast<double>(p[h])*q[h];
    return std::clamp(sum,-1.,1.);
}
napi_value run(napi_env env,napi_callback_info info){
  try{
    Input inp(env,info);
    auto ints=inp.u32(5);
    const I n=ints[0],seed=ints[1],epoch=ints[2],edges=ints[3],distant=ints[4];
    check(n>0&&n<(1u<<20)&&seed<n&&epoch);
    const auto cfg=inp.f64(4);const double z=cfg[0],noise=cfg[1],cut=cfg[2],threshold=cfg[3];
    auto f=inp.f32(32*n);auto adj=inp.u32(12*n);auto codes=inp.take<uint16_t>(napi_uint16_array,n);
    auto row=inp.u32(n+1);auto graph=inp.u32(edges);auto far=inp.u32(distant);
    auto W=inp.u8(K*K);auto evidence=inp.u8(K*K);auto post=inp.f32(K);
    auto valid=inp.u8(n);auto done=inp.u32(n);auto core=inp.u32(n);
    auto order=inp.i32(n);auto log=inp.i32(n);auto bounds=inp.u32(n+1);
    auto mark=inp.u32(n);auto time=inp.u32(n);auto inbox=inp.u32(n);
    auto pending=inp.u8(n);auto mem=inp.f32(n);
    auto bias=inp.s8(K*K);auto release=inp.s8(K*K);auto baseB=inp.s8(K*K);auto baseG=inp.s8(K*K);
    auto stopmask=inp.u8(K*K);auto jfeat=inp.f32(K);auto soma=inp.f32(n);
    auto w=inp.f64(5);auto read=inp.f64(4);auto gpar=inp.f64(12);auto bpar=inp.f64(10);
    auto ab=inp.f64(K);auto rank=inp.u8(1);auto voltage=inp.f64(n*8);auto stats=inp.u32(14);auto fired=inp.u8(n);
    check(inp.at==inp.length);
    const I seedAddr=codes[seed];check(seedAddr<K);
    const double zz=2*z-1,sensitivity=rank[0]?z:1,decay=w[4],tau=1-z;
    double hi=-std::numeric_limits<double>::infinity(),wi[6];
    for(I k=0;k<6;k++){wi[k]=sensitivity*(gpar[k]+zz*gpar[k+6]);hi=std::max(hi,wi[k]);}
    I a=0,b=1,tick=0,nlog=0,wave=1;
    I blocked=0,invalid=0,stop=0,events=0,same=0,cross=0,recycled=0,maxGap=0;
    order[0]=seed;bounds[0]=1;core[seed]=done[seed]=epoch;
    while(a<b&&b<n){
        const I end=b;tick++;I incoming=0;
        for(;a<end;a++){
            const I src=order[a];check(src<n);
            const I start=row[src],limit=row[src+1];
            check(start<=limit&&limit<=edges);
            const size_t last=size_t(limit)+(src==seed?distant:0);
            for(size_t k=start;k<last;k++){
                const I link=k<limit?graph[k]:far[k-limit],j=link>>12,amp=link&4095;
                check(j<n);
                if(!amp||done[j]==epoch)continue;
                if(k+1==limit&&codes[src]){
                    bool seen=false;
                    for(I h=start;h<k;h++)if((graph[h]>>12)==j&&(graph[h]&4095)){seen=true;break;}
                    if(seen)continue;
                }
                if(!valid[j]){invalid++;blocked++;done[j]=epoch;continue;}
                const I addr=codes[j];check(addr<K);
                double* V=voltage+8*j;events++;
                if(mark[j]!=epoch){
                    check(nlog<n);log[nlog++]=j;mark[j]=epoch;time[j]=tick;
                    const double base=post[addr],cs=dot(f,seed,j);
                    const double q=1/(1+std::exp((threshold-cs)*4/std::max(.05,1-threshold)));
                    const double sc=base*base/(base*base+(1-base)*(1-base)),prob=.75*sc+.25*q;
                    const double lift=(1-2*cut)*(1-2*z)*std::min(1.,2*base);
                    const double prob0=static_cast<float>(prob/(prob+(1-prob)*std::exp(-lift)));
                    if(!mem[j]){
                        double good=1,obs=2;
                        for(I l=0;l<12;l++){
                            const I nb=adj[12*j+l];check(nb<n);
                            const I g=codes[nb];check(g<K);if(!g)continue;
                            good+=std::sqrt(W[addr*K+g]*W[g*K+addr])/255;obs++;
                        }
                        const double h=good/obs;
                        mem[j]=decay*h/(decay*h+(1-decay)*(1-h));
                    }
                    const I ix=seedAddr*K+addr;
                    const double directional=stopmask[ix]?jfeat[addr]*cs:0.;
                    const double dB=tau*(bias[ix]/32.+directional)+(1-tau)*baseB[ix]/32.+soma[j];
                    const double dG=tau*release[ix]/32.+(1-tau)*baseG[ix]/32.;
                    const double u=evidence[ix]/255.,v=evidence[addr*K+seedAddr]/255.;
                    const double z0=w[0]+w[1]*(2*prob0-1)+w[2]*cs+dB;
                    V[0]=z0+sensitivity*(bpar[0]+bpar[1]*zz+bpar[2]*noise+bpar[3]*cs+bpar[4]*(2*u-1)+bpar[5]*(2*v-1)
                          +bpar[6]*dB+bpar[7]*(2*prob0-1)+bpar[8]*cs*zz+bpar[9]*zz*(2*prob0-1))+ab[addr];
                    V[1]=std::max(0.,w[3]+dG);
                    if(V[0]<0&&V[0]+std::max(0.,V[1]+hi)<=0){stop++;done[j]=epoch;blocked++;continue;}
                    std::fill(V+2,V+8,0.);
                }else if(time[j]!=tick){
                    const I gap=tick-time[j];recycled++;maxGap=std::max(maxGap,gap);
                    const double keep=std::pow(double(mem[j]),double(gap));
                    for(I k0=2;k0<5;k0++){V[k0+3]=keep*(V[k0+3]+V[k0]);V[k0]=0;}
                    time[j]=tick;
                }
                const I ch=src==seed?0:(codes[src]==addr?1:2);
                V[2+ch]+=amp/4095.*(1+dot(f,src,j))*.5;
                if(!pending[j]){check(incoming<n);pending[j]=1;inbox[incoming++]=j;}
            }
        }
        for(I l=0;l<incoming;l++){
            const I j=inbox[l];check(j<n);pending[j]=0;
            const double* V=voltage+8*j;
            const double intercept=V[0],gain=V[1];double U=intercept,Q=0,M=0,H=0;
            for(I k=0;k<3;k++){
                const double now=V[k+2],old=V[k+5];
                U+=(intercept+gain+wi[k])*now;Q+=(intercept+gain+wi[k+3])*old;M+=now;H+=old;
            }
            if(M+H>0&&U+Q>=0){
                if(M>0&&U>=0){same++;fired[j]=1;}else{cross++;fired[j]=2;}
                check(b<n);core[j]=done[j]=epoch;order[b++]=j;
            }
        }
        if(b>end){check(wave<n);bounds[wave++]=b;}
    }
    const I before=b;I termStop=0,termWait=0;
    for(I i=0;i<nlog;i++){
        const I j=log[i];check(j<n);
        if(core[j]==epoch)continue;
        double m=1,total=2;
        for(I h=0;h<12;h++){
            const I v=adj[12*j+h];check(v<n);
            if(!valid[v])continue;
            const double strength=(1+dot(f,v,j))*.5;
            if(core[v]==epoch)m+=strength;
            total+=strength;
        }
        const I addr=codes[j];check(addr<K);
        const double direct=evidence[seedAddr*K+addr]/255.;
        if(read[0]+read[1]*(2*direct-1)+read[2]*std::log(m/(total-m))+read[3]*dot(f,seed,j)>=0){
            if(done[j]==epoch)termStop++;else termWait++;
            check(b<n);order[b++]=j;
        }
    }
    if(b>before){check(wave<n+1);bounds[wave++]=b;}
    const I out[14]={b,wave,nlog,same,cross,stop-termStop,nlog-same-cross-stop-termWait,
                      events,recycled,maxGap,invalid,blocked-termStop,termStop,termWait};
    std::copy(out,out+14,stats);napi_value result;napi_get_undefined(env,&result);return result;
  } catch(const std::exception& err){
    napi_throw_type_error(env,nullptr,err.what());return nullptr;
  }
}
napi_value init(napi_env env,napi_value exports){
  napi_value fn;
  if(napi_create_function(env,"walk",NAPI_AUTO_LENGTH,run,nullptr,&fn)!=napi_ok)return nullptr;
  if(napi_set_named_property(env,exports,"walk",fn)!=napi_ok)return nullptr;
  return exports;
}
}
NAPI_MODULE(march21,init)
