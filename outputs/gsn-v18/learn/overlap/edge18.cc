#include <cstdint>
#include <cmath>
// Every family has at most two surfels. The rows of F are the square-root
// weighted tangent vectors of both surfels and an inter-centre displacement.
extern "C" int edge18(int n,const float* xyz,const double* F,const uint32_t* adj,double* out){
    for(int i=0;i<n;i++){
        auto x=xyz+3*i;
        for(int k=0;k<12;k++){
            auto w=12*i+k;
            auto j=adj[w];
            if(j>=static_cast<unsigned>(n))return 1;
            auto y=xyz+3*j;
            double a=double(y[0])-x[0],b=double(y[1])-x[1],c=double(y[2])-x[2];
            double area=a*a+b*b+c*c;
            auto project=[&](int id) {
                double v=0;
                for(int h=0;h<5;h++){
                    auto f=F+15*id+3*h;
                    double q=a*f[0]+b*f[1]+c*f[2];
                    v+=q*q;
                }
                return v;
            };
            double value=project(i)+project(j);
            if(!(std::isfinite(area)&&std::isfinite(value)))return 2;
            // d^T(C_i+C_j)d uses d before normalization. Multiplying the
            // numerator by area again gives the dimensionless squared gap.
            out[w]=area==0 ? 0 : value>0 ? area*area/value : INFINITY;
        }
    }
    return 0;
}
