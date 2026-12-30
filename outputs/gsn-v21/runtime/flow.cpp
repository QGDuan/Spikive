// Exact vectorized evaluation of the byte-weighted pulse sums for a single field.
// At current field sizes every product and accumulated count is an exactly
// representable integer (< 2^53). No change to the learned decision function.
#include <node_api.h>
#include <cstdint>
#include <cstddef>
namespace {
constexpr size_t K=2048;
template<typename T>
T* view(napi_env env,napi_value x,napi_typedarray_type expect,size_t count){
    napi_typedarray_type ty;
    napi_value buf;
    size_t n=0,off=0;
    void* src=nullptr;
    if(napi_get_typedarray_info(env,x,&ty,&n,&src,&buf,&off)!=napi_ok||
       n!=count||ty!=expect||src==nullptr)return nullptr;
    return static_cast<T*>(src);
}
napi_value sum(napi_env env,napi_callback_info info){
    size_t n=4;napi_value argv[4];
    if(napi_get_cb_info(env,info,&n,argv,nullptr,nullptr)!=napi_ok||n!=4){
        napi_throw_type_error(env,nullptr,"Expected counts, outgoing, incoming and response arrays");return nullptr;
    }
    auto* __restrict a=view<double>(env,argv[0],napi_float64_array,9*K);
    const auto* p=view<uint8_t>(env,argv[1],napi_uint8_array,K*K);
    const auto* r=view<uint8_t>(env,argv[2],napi_uint8_array,K*K);
    const auto* c=view<uint8_t>(env,argv[3],napi_uint8_array,K*K);
    if(!a||!p||!r||!c){napi_throw_range_error(env,nullptr,"Incorrect shape or representation");return nullptr;}
    // Caller already cleared the destination, and owns non-aliasing buffers.
    for(size_t g=1;g<K;g++){
        const double all=a[g];if(all==0)continue;
        const double early=a[g+K],late=a[g+2*K];
        const size_t z=g*K;
        for(size_t j=1;j<K;j++){
            const double v=p[z+j];
            a[j+4*K]+=early*v;
            a[j+5*K]+=late*v;
            a[j+6*K]+=all*v;
            a[j+7*K]+=all*r[z+j];
            a[j+8*K]+=all*c[z+j];
        }
    }
    napi_value ok;napi_get_undefined(env,&ok);return ok;
}
napi_value init(napi_env env,napi_value exports){
    napi_value f;
    if(napi_create_function(env,"sum",NAPI_AUTO_LENGTH,sum,nullptr,&f)!=napi_ok)return nullptr;
    if(napi_set_named_property(env,exports,"sum",f)!=napi_ok)return nullptr;
    return exports;
}
}
NAPI_MODULE(flow21,init)
