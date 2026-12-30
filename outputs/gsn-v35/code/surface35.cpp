// Rendering is shared byte for byte with the existing V5 CPU token generator.
// Accumulate unthresholded transmittance weights before reducing to GS features.
#include "hits.cpp"
#include <limits>

static void sh_rgb(const float* a,const double* centre,double* rgb){
    double x=a[0]-centre[0],y=a[1]-centre[1],z=a[2]-centre[2];
    double norm=std::sqrt(x*x+y*y+z*z);
    if(norm>0){x/=norm;y/=norm;z/=norm;}
    double b[16]={0.28209479177387814,-0.4886025119029199*y,0.4886025119029199*z,-0.4886025119029199*x,
       1.0925484305920792*x*y,-1.0925484305920792*y*z,0.31539156525252005*(2*z*z-x*x-y*y),
       -1.0925484305920792*x*z,0.5462742152960396*(x*x-y*y),
       -0.5900435899266435*y*(3*x*x-y*y),2.890611442640553*x*y*z,-0.4570457994644658*y*(4*z*z-x*x-y*y),
       0.3731763325901154*z*(2*z*z-3*x*x-3*y*y),-0.4570457994644658*x*(4*z*z-x*x-y*y),
       1.445305721320277*z*(x*x-y*y),-0.5900435899266435*x*(x*x-3*y*y)};
    for(int c=0;c<3;c++){
        double f=.5+b[0]*a[6+c];
        for(int k=1;k<=15;k++) f+=b[k]*a[9+15*c+k-1];
        rgb[c]=std::max(0.,f);
    }
}
extern "C" long long accumulate6(const double *data,const int32_t *order,int n,int w,int h,int step,
        double fx,double fy,double cx,double cy,const float* ply,const double* centre,
        const uint8_t* photo, float* mass,float* peak,float* quality, double* summary,uint16_t* xy) {
    const int cols=(w-1-step/2)/step+1,rows=(h-1-step/2)/step+1,p=cols*rows;
    std::vector<int32_t> picked(p,-1);std::vector<float> best(p);
    std::vector<Hit> hits(18LL*p);
    long long k=render(data,order,n,w,h,step,fx,fy,cx,cy,picked.data(),best.data(),hits.data(),hits.size());
    if(k>static_cast<long long>(hits.size())){
        hits.resize(k);
        auto k2=render(data,order,n,w,h,step,fx,fy,cx,cy,picked.data(),best.data(),hits.data(),hits.size());
        if(k!=k2)return -1;
    }
    std::vector<double> rgb(3LL*p),a(p),total(n),fit(n),res(p);
    double c[3]={};int last=-1;
    for(long long j=0;j<k;j++){
        auto e=hits[j];
        if(e.index!=last){last=e.index;sh_rgb(ply+110LL*last,centre,c);}
        total[last]+=e.weight;
        if(e.weight>=peak[last]){xy[2*last]=step*(e.pixel%cols)+step/2;xy[2*last+1]=step*(e.pixel/cols)+step/2;}
        peak[last]=std::max(peak[last],e.weight);
        a[e.pixel]+=e.weight;
        for(int d=0;d<3;d++)rgb[3*e.pixel+d]+=c[d]*e.weight;
    }
    for(int i=0;i<p;i++){
        double v=0;
        for(int d=0;d<3;d++)
            v+=std::abs(std::clamp(rgb[3*i+d],0.,1.)-photo[3*i+d]/255.);
        res[i]=v/3;
        summary[0]+=a[i];
        summary[1]+=a[i]*res[i];
        summary[2]=std::max(summary[2],a[i]);
        summary[3]+=res[i]/p;
    }
    for(long long j=0;j<k;j++){
        auto e=hits[j];
        fit[e.index]+=e.weight*(1.-res[e.pixel]);
    }
    for(int i=0;i<n;i++){
        mass[i]=total[i];
        quality[i]=total[i]>0?fit[i]/total[i]:0;
    }
    return k;
}
