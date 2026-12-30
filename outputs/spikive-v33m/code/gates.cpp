// Independent sparse evaluation of unrolled feedforward gates. Inputs fixed for each prompt.
// There is no saturating activation on the forward path. FP64 saturation is a diagnostic only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Arrival { int when, back; double syn; };
static inline double relu(double a) {return a>0?a:0;}
static inline double mul_spike(double a, int bit,double bound) {
    return relu(a-bound*(1-bit))-relu(-a-bound*(1-bit));
}
extern "C" int ff(int n,int seed,const int* graph,const float* weight,const float* bias,const float* amp,
 float G,float rho,float launch,const float* debt,float eta,const int* parent,int* layer,double* diag){
    std::vector<int> last(n,0),start(n,-1),touch,active(1,seed);
    std::vector<Arrival> terms;
    std::vector<double> decay{1.};
    double bound=0;
    for(int j=0;j<n;++j)bound=std::max(bound,std::abs(double(bias[j])));
    bound=n*(bound+std::abs(launch)+G+eta+1.);
    double penalty=0,margin=1e100,diff=0,checks=0,ops=0;
    int num=0,tick=0;
    layer[seed]=0;
    while(!active.empty()){
        ++tick;if(tick>n)return -1;
        decay.push_back(decay.back()*rho);
        touch.clear();num+=int(active.size());
        for(int u:active){
            penalty+=debt[u];
            for(int a=16*u;a<16*(u+1);a++){
                int i=graph[a];
                if(layer[i]<tick || weight[a]<=0 || amp[u]<=0)continue;
                if(last[i]!=tick){touch.push_back(i);last[i]=tick;}
                terms.push_back({tick,start[i],double(amp[u])*double(weight[a])});
                start[i]=int(terms.size()-1);
            }
        }
        active.clear();
        for(int i:touch){
            if(parent&&parent[i]>tick)continue;
            // h0,h1 are affine functions of the previous binary outputs.
            const double b=double(bias[i])+(tick==1?launch:0.);
            const double h0=b*num-eta*penalty,h1=h0+double(G)*num;
            if(std::abs(h1)>bound||mul_spike(h1,0,bound)!=0)return -2;
            double logit=h0,charge=0;
            // Only nonzero spike channels need multiply-add operations.
            for(int j=start[i];j>=0;j=terms[j].back){
                const auto& z=terms[j];
                const double k=decay[tick-z.when]*z.syn;
                logit+=k*mul_spike(h1,1,bound);
                charge+=k;++ops;
            }
            // ReLU ramp, evaluated with clipping to prevent catastrophic cancellation in the tails.
            const double delta=1e-12;
            const double y=relu(1.-relu(-logit)/delta);
            if(y!=0. && y!=1.)return -3;
            if(y){layer[i]=tick;active.push_back(i);}
            ++checks; margin=std::min(margin,std::abs(logit));
            const double control=b-eta*penalty/num+G*charge/(1+charge);
            diff+=(control>=0)!=(y==1.);
        }
    }
    diag[0]=margin;diag[1]=checks;diag[2]=diff;diag[3]=ops;
    return num;
}
