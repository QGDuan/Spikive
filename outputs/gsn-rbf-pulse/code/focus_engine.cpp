#include <cstdint>
#include <cmath>
struct Focus{
    const float* pos;
    const double* c;
    double inv, threshold;
    const float* anchor;
    bool allow(uint32_t j) const{
        double x=double(pos[3*j])-anchor[0],y=double(pos[3*j+1])-anchor[1],z=double(pos[3*j+2])-anchor[2];
        double d=std::sqrt(x*x+y*y+z*z),u=d*inv;
        if(u>=1.65 || d<=1.e-12)return false;
        x/=d;y/=d;z/=d;
        const double Y[]={.28209479177387814,-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x,
            1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),-1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)};
        // The common exp(-u*u/(2*sigma*sigma)) cancels in the normalized kernel.
        // w_b / w_(b-1) = exp((u-.18)*.36/sigma^2) * exp(-.36^2/sigma^2)^(b-1)
        double ratio=std::exp((u-.18)*(.36/(.225*.225))),w=1.,num=0.,den=0.;
        for(int b=0;b<5;b++){
            double v=0.;
            for(int a=0;a<9;a++)v+=Y[a]*c[b*9+a];
            den+=w;num+=w*v;
            w*=ratio;ratio*=0.07730474044329974;
        }
        if(u>1.35){const double t=(1.65-u)/.30;num*=t*t*(3.-2.*t);}
        return num>=threshold*den;
    }
};
struct Node {uint32_t done,tick,u;};
extern "C" uint64_t focus(const uint32_t* row,const uint32_t* edges,
    uint32_t s, uint32_t query, uint32_t tick, Node* c, uint32_t* ids, uint32_t* ends, uint32_t* waves,
    const float* xyz, const double* coeff,double radius,double threshold) {
    const Focus f{xyz,coeff,1./radius,threshold,xyz+3*s};
    uint32_t a=0,b=1,h=1;
    ids[0]=s; ends[0]=1; c[s].done=query;
    uint64_t reads=0;
    while(a<b) {
        const uint32_t end=b;
        ++tick;
        for(;a<end;a++) {
            const uint32_t src=ids[a],stop=row[src+1];
            reads+=stop-row[src];
            for(uint32_t k=row[src];k<stop;++k) {
                const uint32_t z=edges[k],j=z>>12,w=z&4095;
                Node& r=c[j];
                if (r.done==query) continue;
                if (w<4095) {
                    const uint32_t v=(r.tick==tick?r.u:0)+w;
                    if(v<4095){r.tick=tick;r.u=v;continue;}
                }
                r.done=query;
                if(f.allow(j))ids[b++]=j;
            }
        }
        if (b>end) ends[h++]=b;
    }
    *waves=h;
    return reads;
}
