// One ray, exact perspective surfel intersections and the same finite support as hits.cpp.
// Neither a reference ID raster nor any object annotations are supplied to this module.
#include <node_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
using V=std::array<double,3>;
constexpr double nearZ=.2, sigmaCut=3, pixelHalo=2.5;
static inline double dot(const V&a,const V&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static void check(bool pass,const char*msg){if(!pass)throw std::invalid_argument(msg);}
struct Splat {V p,a,b;double opa,cut;uint32_t id;};
struct Plane {V n;double h;};
struct Box {
    V low={INFINITY,INFINITY,INFINITY},high={-INFINITY,-INFINITY,-INFINITY};
    bool excluded(const Plane&q)const{
        double s=q.h;
        for(int k=0;k<3;k++)s+=q.n[k]*(q.n[k]>0?high[k]:low[k]);
        return s < -1e-9;
    }
};
struct Node {Box box;uint32_t start,end,left=0,right=0;};
struct Camera {
    V x,y,z,t;double fx,fy,dx,dy;
    Plane planes[5];
    explicit Camera(const double*v):x{v[0],v[1],v[2]},y{v[3],v[4],v[5]},z{v[6],v[7],v[8]},
      t{v[9],v[10],v[11]},fx(v[12]),fy(v[13]),dx(v[16]+.5-v[14]),dy(v[17]+.5-v[15]){
        for(int k=0;k<18;k++)check(std::isfinite(v[k]),"non-finite camera");
        check(fx>0&&fy>0,"invalid focal length");
        // A projected 3-sigma contour centre either lies in the projected patch
        // or falls back to the projected Gaussian centre. Include both, then
        // expand the pixel cone by 2.5 px, above sqrt(log(255)).
        int n=0;
        for(int i=0;i<2;i++){
            const V&r=i?y:x;
            for(double dir:{-1.,1.}){
                const double a=dir*(i?fy:fx),b=pixelHalo-dir*(i?dy:dx);
                Plane&q=planes[n++];q.h=a*t[i]+b*t[2];
                for(int k=0;k<3;k++)q.n[k]=a*r[k]+b*z[k];
            }
        }
        planes[4]={z,t[2]-nearZ};
    }
};
struct Hit {double z,depth,alpha;uint32_t id;bool filtered;double dz,offset;};
struct Answer {
    int id=-1;
    double weight=0,depth=0,z=0,trans=1,runner=0;
    bool filtered=false;
    uint32_t tested=0,nodes=0,count=0,used=0;
    V p{};
};
struct Tree {
    std::vector<Splat> field;
    std::vector<Node> nodes;
    std::vector<Hit> hits;
    size_t bytes()const{return field.capacity()*sizeof(Splat)+nodes.capacity()*sizeof(Node);}
    void append(Splat s){
        check(std::isfinite(s.opa)&&s.opa>=0&&s.opa<=1,"invalid opacity");
        for(int k=0;k<3;k++)check(std::isfinite(s.p[k])&&std::isfinite(s.a[k])&&std::isfinite(s.b[k]),"invalid geometry");
        if(s.opa<1./255.)return;
        s.cut=std::sqrt(2*std::log(255*s.opa));
        field.push_back(s);
    }
    uint32_t build(uint32_t l,uint32_t h){
        const uint32_t idx=nodes.size();nodes.emplace_back();
        Node a{};a.start=l;a.end=h;
        if(h-l<=12){
            for(uint32_t i=l;i<h;i++){
                const auto&s=field[i];
                for(int k=0;k<3;k++){
                    const double ext=std::max(sigmaCut,s.cut)*std::hypot(s.a[k],s.b[k]);
                    a.box.low[k]=std::min(a.box.low[k],s.p[k]-ext);
                    a.box.high[k]=std::max(a.box.high[k],s.p[k]+ext);
                }
            }
        }else{
            Box bounds;
            for(uint32_t i=l;i<h;i++)for(int k=0;k<3;k++){
                bounds.low[k]=std::min(bounds.low[k],field[i].p[k]);
                bounds.high[k]=std::max(bounds.high[k],field[i].p[k]);
            }
            int axis=0;
            for(int k=1;k<3;k++)if(bounds.high[k]-bounds.low[k]>bounds.high[axis]-bounds.low[axis])axis=k;
            const uint32_t mid=(l+h)/2;
            std::nth_element(field.begin()+l,field.begin()+mid,field.begin()+h,
                [axis](const Splat&a,const Splat&b){return a.p[axis]<b.p[axis];});
            a.left=build(l,mid);a.right=build(mid,h);
            const Box&b=nodes[a.left].box;const Box&c=nodes[a.right].box;
            for(int k=0;k<3;k++){
                a.box.low[k]=std::min(b.low[k],c.low[k]);
                a.box.high[k]=std::max(b.high[k],c.high[k]);
            }
        }
        nodes[idx]=a;return idx;
    }
    void intersect(const Splat&s,const Camera&c,Answer&ans){
        ans.tested++;
        const double z=dot(c.z,s.p)+c.t[2];if(z<=nearZ)return;
        const double x=dot(c.x,s.p)+c.t[0],y=dot(c.y,s.p)+c.t[1];
        const double az=dot(c.z,s.a),bz=dot(c.z,s.b);
        const double ax=c.fx*dot(c.x,s.a),bx=c.fx*dot(c.x,s.b),ay=c.fy*dot(c.y,s.a),by=c.fy*dot(c.y,s.b);
        const double u=c.fx*x,v=c.fy*y;
        const double ka=c.dx*az-ax,kb=c.dx*bz-bx,kc=c.dx*z-u;
        const double la=c.dy*az-ay,lb=c.dy*bz-by,lc=c.dy*z-v;
        const double det=ka*lb-kb*la;
        if(det==0.)return;
        const double a=(kb*lc-kc*lb)/det,b=(kc*la-ka*lc)/det;
        const double depth=z+a*az+b*bz;
        if(depth<nearZ)return;
        const double d=z*z-9*(az*az+bz*bz);
        const double mx=d>0?(u*z-9*(ax*az+bx*bz))/d:u/z;
        const double my=d>0?(v*z-9*(ay*az+by*bz))/d:v/z;
        const double dist3=a*a+b*b,dist2=2*((c.dx-mx)*(c.dx-mx)+(c.dy-my)*(c.dy-my));
        const double rho=std::min(dist3,dist2);
        if(!(rho<=s.cut*s.cut))return;
        hits.push_back({z,depth,std::min(.99,s.opa*std::exp(-.5*rho)),s.id,dist2<dist3,std::hypot(az,bz),std::hypot(c.dx-u/z,c.dy-v/z)});
    }
    void traverse(uint32_t i,const Camera&c,Answer&ans){
        ans.nodes++;const auto&node=nodes[i];
        for(const auto&p:c.planes)if(node.box.excluded(p))return;
        if(node.left){traverse(node.left,c,ans);traverse(node.right,c,ans);}
        else for(uint32_t k=node.start;k<node.end;k++)intersect(field[k],c,ans);
    }
    Answer query(const Camera&c,bool exhaustive){
        Answer a;hits.clear();
        if(exhaustive){for(const auto&s:field)intersect(s,c,a);}
        else if(!field.empty())traverse(0,c,a);
        std::sort(hits.begin(),hits.end(),[](const Hit&x,const Hit&y){return x.z<y.z||(x.z==y.z&&x.id<y.id);});
        a.count=hits.size();
        for(const auto&h:hits){
            const double next=a.trans*(1-h.alpha);
            if(next<.0001){a.trans=0;break;}
            const float w=float(a.trans*h.alpha);
            if(w>a.weight){
                a.runner=a.weight;a.weight=w;a.id=h.id;a.filtered=h.filtered;a.depth=h.depth;a.z=h.z;
            }else a.runner=std::max(a.runner,double(w));
            ++a.used;a.trans=next;
        }
        return a;
    }
};
static void require(napi_status s){check(s==napi_ok,"invalid arguments");}
template<class T> static const T* typed(napi_env e,napi_value v,napi_typedarray_type expected,size_t&n){
    void*b; napi_typedarray_type t;require(napi_get_typedarray_info(e,v,&t,&n,&b,nullptr,nullptr));
    check(t==expected&&b!=nullptr,"typed array mismatch");
    return static_cast<const T*>(b);
}
static napi_value bindTree(napi_env e,napi_callback_info f){
 try{
    size_t count=4;napi_value arg[4];require(napi_get_cb_info(e,f,&count,arg,nullptr,nullptr));
    std::unique_ptr<Tree> data=std::make_unique<Tree>();
    size_t N=0;
    if(count==3){
        size_t a,b;
        const auto*pos=typed<float>(e,arg[0],napi_float32_array,a);
        const auto*axis=typed<float>(e,arg[1],napi_float32_array,b);
        const auto*opacity=typed<uint8_t>(e,arg[2],napi_uint8_array,N);
        check(a==3*N&&b==6*N&&N<=20000000,"bad arrays");
        data->field.reserve(N);
        for(size_t i=0;i<N;i++){
            Splat s{};s.id=i;s.opa=opacity[i]/255.;
            for(int j=0;j<3;j++){s.p[j]=pos[3*i+j];s.a[j]=axis[6*i+j];s.b[j]=axis[6*i+j+3];}
            data->append(s);
        }
    }else{
        check(count==1,"expect web arrays or PLY rows");
        size_t n;const auto*b=typed<uint8_t>(e,arg[0],napi_uint8_array,n);
        check(n%440==0&&n/440<=20000000,"bad PLY layout");N=n/440;
        data->field.reserve(N);
        for(size_t i=0;i<N;i++){
            const auto*p=b+440*i;
            auto get=[p](int j)->double{float value;std::memcpy(&value,p+4*j,4);return value;};
            double w=get(57),x=get(58),y=get(59),z=get(60);
            double norm=std::sqrt(w*w+x*x+y*y+z*z);check(norm>0,"invalid rotation");
            w/=norm;x/=norm;y/=norm;z/=norm;
            double a=std::exp(get(55)),d=std::exp(get(56));
            Splat s{};s.id=i;s.opa=1/(1+std::exp(-get(54)));
            s.p={get(0),get(1),get(2)};
            s.a={a*(1-2*(y*y+z*z)),2*a*(x*y+w*z),2*a*(x*z-w*y)};
            s.b={2*d*(x*y-w*z),d*(1-2*(x*x+z*z)),2*d*(y*z+w*x)};
            data->append(s);
        }
    }
    if(!data->field.empty())data->build(0,data->field.size());
    napi_value answer;int64_t total;
    require(napi_adjust_external_memory(e,static_cast<int64_t>(data->bytes()),&total));
    require(napi_create_external(e,data.get(),[](napi_env env,void*raw,void*){
        Tree*t=static_cast<Tree*>(raw);int64_t m;
        if(env)napi_adjust_external_memory(env,-static_cast<int64_t>(t->bytes()),&m);
        delete t;
    },nullptr,&answer));
    data.release();return answer;
 }catch(const std::exception&err){napi_throw_error(e,nullptr,err.what());return nullptr;}
}
static napi_value cast(napi_env e,napi_callback_info f){
 try{
    size_t count=4;napi_value arg[4];require(napi_get_cb_info(e,f,&count,arg,nullptr,nullptr));check(count==3,"invalid query");
    void*p;require(napi_get_value_external(e,arg[0],&p));check(p!=nullptr,"no geometry");
    size_t n;const double*r=typed<double>(e,arg[1],napi_float64_array,n);check(n==18,"camera requires 18 values");
    bool brute;require(napi_get_value_bool(e,arg[2],&brute));
    Answer a=static_cast<Tree*>(p)->query(Camera(r),brute);
    const double values[]={double(a.id),a.weight,a.runner,a.depth,a.z,double(a.filtered),double(a.count),double(a.used),double(a.tested),double(a.nodes)};
    napi_value result;require(napi_create_array_with_length(e,10,&result));
    for(int i=0;i<10;i++){napi_value v;require(napi_create_double(e,values[i],&v));require(napi_set_element(e,result,i,v));}
    return result;
 }catch(const std::exception&err){napi_throw_error(e,nullptr,err.what());return nullptr;}
}

// Expose the actually composited prefix only. Keep the rasterizer-compatible
// order and finite support. Neither an ID map nor a predicted mask is used.
static napi_value layers(napi_env e,napi_callback_info f){
 try{
    size_t count=3;napi_value arg[3];require(napi_get_cb_info(e,f,&count,arg,nullptr,nullptr));check(count==3,"invalid query");
    void*p;require(napi_get_value_external(e,arg[0],&p));check(p!=nullptr,"no geometry");
    size_t n;const double*r=typed<double>(e,arg[1],napi_float64_array,n);check(n==18,"camera requires 18 values");
    bool brute;require(napi_get_value_bool(e,arg[2],&brute));
    auto t=static_cast<Tree*>(p);
    Answer a=t->query(Camera(r),brute);
    napi_value result,buffer;double *data=nullptr;
    require(napi_create_arraybuffer(e,sizeof(double)*a.used*7,reinterpret_cast<void**>(&data),&buffer));
    require(napi_create_typedarray(e,napi_float64_array,a.used*7,buffer,0,&result));
    double trans=1.;
    for(uint32_t i=0;i<a.used;i++){
        const auto&h=t->hits[i];
        *data++=h.id;*data++=float(trans*h.alpha);*data++=h.filtered?h.z:h.depth;
        *data++=h.z;*data++=h.dz;*data++=h.offset;*data++=h.filtered;
        trans*=1.-h.alpha;
    }
    return result;
 }catch(const std::exception&err){napi_throw_error(e,nullptr,err.what());return nullptr;}
}
NAPI_MODULE_INIT(){
    napi_value trace;require(napi_create_function(env,"layers",6,layers,nullptr,&trace));
    require(napi_set_named_property(env,exports,"layers",trace));
    napi_value build,hit;
    require(napi_create_function(env,"prepare",7,bindTree,nullptr,&build));
    require(napi_create_function(env,"pick",4,cast,nullptr,&hit));
    require(napi_set_named_property(env,exports,"prepare",build));
    require(napi_set_named_property(env,exports,"pick",hit));
    return exports;
}
