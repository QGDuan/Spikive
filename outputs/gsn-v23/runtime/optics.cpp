// Typed-array N-API. All arguments and the per-request integer bounds are checked.
// No weights, stored queries or filesystem use. Double arithmetic with float design rounding.
#include <node_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace {
using I=uint32_t;
using D=double;
constexpr I K=2048,NV=15;
void check(bool value){if(!value)throw std::runtime_error("invalid optical table, rank or field");}
struct Input {
    napi_env env;
    napi_value args[32];size_t n=32,k=0;
    Input(napi_env e,napi_callback_info info):env(e){check(napi_get_cb_info(e,info,&n,args,nullptr,nullptr)==napi_ok);}
    template<class T>T* read(napi_typedarray_type type,size_t len){
      napi_typedarray_type a;napi_value b;size_t count,off;void* p=nullptr;
      check(k<n&&napi_get_typedarray_info(env,args[k++],&a,&count,&p,&b,&off)==napi_ok&&a==type&&len==count&&(!len||p));
      return static_cast<T*>(p);
    }
    I* ui(size_t n){return read<I>(napi_uint32_array,n);}
    uint8_t* u8(size_t n){return read<uint8_t>(napi_uint8_array,n);}
    int32_t* i32(size_t n){return read<int32_t>(napi_int32_array,n);}
    D* f64(size_t n){return read<D>(napi_float64_array,n);}
    float* f32(size_t n){return read<float>(napi_float32_array,n);}
};
inline D sq(D x){return x*x;}
napi_value compute(napi_env e,napi_callback_info info){
  try {
    Input a(e,info);
    const auto pars=a.ui(3);I n=pars[0],seed=pars[1],m=pars[2];check(n&&n<=(1u<<25)&&n>=m&&seed<n);
    auto c=a.read<uint16_t>(napi_uint16_array,n);auto p=a.u8(K*K);auto f=a.f32(32*n);
    auto seen=a.u8((n+7)/8);auto adj=a.ui(12*n);auto tm=a.u8(n);
    const auto v=a.f64(10);D rank=v[0],broad=v[1],mx=v[2],my=v[3],mz=v[4],scale=v[5],size=v[6];
    auto cosine=a.f64(K),pot=a.f64(K),ep=a.f64(K),en=a.f64(K);
    auto xyz=a.f32(3*n);auto mass=a.ui(K);auto active=a.u8(n);auto group=a.ui(K);
    auto root=a.f32(16*n),opt=a.f32(16*n),sum=a.f32(n),freq=a.f32(n);
    auto view=a.f64(NV),coef=a.f64(NV),b=a.f64(40),score=a.f64(m),imp=a.f64(m);
    auto ids=a.i32(m);check(a.k==a.n);
    I src=c[seed];check(src<K&&scale>0);
    D dotView[NV];
    for(I j=0;j<NV;j++)dotView[j]=sqrt(view[j]/std::max(1e-9,v[7]));
    I pos=0;
    for(I j=0;j<(n+7)/8;j++){
      I z=seen[j];
      while(z){
        const I bit=31-__builtin_clz(z),i=j*8+7-bit;z^=1u<<bit;
        check(i<n&&pos<m);
        const I g=c[i],st=tm[i];check(g<K);
        D self=active[i],q=p[src*K+g]/255.,back=p[g*K+src]/255.,sim=0;
        for(I r=0;r<32;r++)sim+=D(f[32*i+r])*D(f[32*seed+r]);
        D near=0,delayed=0,prior=0,local=0,positive=0,negative=0,agr=0,all=0;
        for(I l=0;l<12;l++){
          I h=adj[i*12+l];check(h<n);
          I ch=c[h];if(h==i||!ch)continue;check(ch<K);
          D on=active[h],w=sqrt(p[ch*K+g]*p[g*K+ch])/255.;
          near+=on;delayed+=on&&!tm[h];prior+=tm[h]&&tm[h]!=4;local+=(ch==g)*on;
          positive+=w*on;negative+=w*(1-on);
          D val=opt[16*h+15];agr+=val*on;all+=val;
        }
        D over=0,co=0,mv=0;
        for(I l=0;l<NV;l++){
          over+=D(root[seed*16+l])*root[i*16+l];co+=dotView[l]*root[i*16+l];mv+=coef[l]*opt[i*16+l];
        }
        D d=(sq(xyz[i*3]-mx)+sq(xyz[i*3+1]-my)+sq(xyz[i*3+2]-mz))/scale;
        D cv=tanh((pot[g]+v[8]*ep[g]+v[9]*en[g])*.5);
        D vote=(group[g]-self)/std::max(1.,D(mass[g])-1),nb=near/12,op=(agr+.5)/(all+1);
        D x[40]={1,rank,broad,sim,sim-cosine[g],q,back,sqrt(q*back),cv,
          1/(1+d),log1p(d),nb,prior/12,delayed/12,local/12,positive/12,negative/12,
          (positive+.5)/(positive+negative+1),vote,rank*sim,rank*nb,D(st==2),D(st==3),D(st==4),self,sim*nb,
          size,over,co,freq[i],freq[seed],opt[16*i+15],log1p(sum[i])/8,op,op-nb,sim*over,co*nb,size*sim,size*nb,over*q};
        D s=0;
        for(I l=0;l<40;l++)s+=D(float(x[l]))*b[l];
        check(std::isfinite(s)&&std::isfinite(mv));
        ids[pos]=int32_t(i);score[pos]=s;imp[pos]=mv;pos++;
      }
    }
    check(pos==m);
    napi_value ok;check(napi_get_boolean(e,true,&ok)==napi_ok);return ok;
  }catch(const std::exception&err){napi_throw_error(e,nullptr,err.what());return nullptr;}
}
napi_value rankOrder(napi_env e,napi_callback_info info){
  try{
    Input a(e,info);auto p=a.ui(3);I n=p[0],m=p[1],count=p[2];check(n>=m&&m>=count);
    auto order=a.i32(count);auto score=a.f64(m);auto ids=a.i32(m);auto active=a.u8(n);
    for(I i=0;i<count;i++){
      I j=order[i];check(j<m&&I(ids[j])<n&&std::isfinite(score[j]));
    }
    if(count>1)std::sort(order,order+count,[&](I j,I k){
      if(score[j]!=score[k])return score[j]>score[k];
      if(active[ids[j]]!=active[ids[k]])return active[ids[j]]>active[ids[k]];
      return ids[j]<ids[k];
    });
    napi_value ok;check(napi_get_boolean(e,true,&ok)==napi_ok);return ok;
  }catch(const std::exception&err){napi_throw_error(e,nullptr,err.what());return nullptr;}
}
napi_value init(napi_env e,napi_value exports){
  napi_value x;
  if(napi_create_function(e,"score",NAPI_AUTO_LENGTH,compute,nullptr,&x)!=napi_ok||napi_set_named_property(e,exports,"score",x)!=napi_ok)return nullptr;
  if(napi_create_function(e,"order",NAPI_AUTO_LENGTH,rankOrder,nullptr,&x)!=napi_ok||napi_set_named_property(e,exports,"order",x)!=napi_ok)return nullptr;
  return exports;
}
}
NAPI_MODULE(optics23,init)
