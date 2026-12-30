// Independent observer. This routine never generates spikes. It opens only caller-supplied causal prefixes.
// Full history retained as packets. No dynamic threshold pruning and no recursive membrane state.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>
struct Receipt {int time;double charge;float operational;};
extern "C" int check_exact(int n,int k,const int *dst,const double *w,const double *release,
 const double *B,const double *debt,const int *ids,const int *ticks,const uint8_t *needs,
 const int *whole_ticks,const double *whole_mean,const double *m,double *stat,
 const float* w32,const float* release32,const float* b32,const float* delay32){
 constexpr int absent=0x7fffffff;
 const double G=m[0],rho=m[1],initial=m[2],local=m[3],adapt=m[4],near=1.e-5;
 std::vector<int> spike_t(n,absent),rank(n,-1),slot(n,-1),mark(n,-1);
 std::vector<std::vector<Receipt>> bag;
 std::vector<int> batch;
 if(k<1||ticks[0]!=0||ids[0]<0||ids[0]>=n||needs[0])return -1;
 for(int u=0;u<k;++u){
    int j=ids[u],t=ticks[u];
    if(j<0||j>=n||t<0||t>n||spike_t[j]!=absent)return -2;
    if(u>0&&(t<=0||t<ticks[u-1]||t>ticks[u-1]+1))return -3;
    if(whole_ticks&&whole_ticks[j]>t)return -4;
    spike_t[j]=t;rank[j]=u;
 }
 const float g32=G,launch32=initial,adapt32=adapt;
 std::vector<float> retain(ticks[k-1]+3);
 std::vector<double> exactpow(retain.size());
 for(unsigned age=0;age<retain.size();++age){
    retain[age]=std::pow(float(rho),float(age));
    exactpow[age]=std::pow(rho,int(age));
 }
 double accumulated=0.,cumulative32=0.;
 int cursor=0;
 for(int t=1;cursor<k;++t){
    batch.clear();
    const int prev=cursor;
    while(cursor<k&&ticks[cursor]<t){
        int i=ids[cursor++];
        accumulated+=debt[i];cumulative32+=delay32[i];
        for(int e=16*i;e<16*i+16;e++){
            int j=dst[e];if(j<0||j>=n)return -5;
            if(spike_t[j]<t||release[i]<=0.||w[e]<=0.)continue;
            if(slot[j]<0){slot[j]=int(bag.size());bag.emplace_back();}
            auto &x=bag[slot[j]];
            x.push_back({t,release[i]*w[e],release32[i]*w32[e]});
            if(mark[j]!=t){mark[j]=t;batch.push_back(j);}
            stat[0]++;
        }
    }
    if(prev==cursor)return -6;
    const double ht=accumulated/cursor;
    if(t==1&&std::abs(ht)>1.e-7)return -7;
    double last_rank=-1;
    for(int j:batch){
        const auto &x=bag[slot[j]];
        double all=0.,now=0.;
        float native=0.f,current=0.f;
        int last=x.front().time;
        for(const auto &p:x){
            if(p.time==t)now+=p.charge;
            all+=p.charge*exactpow[t-p.time];
            if(p.time!=last){
               native=(native+current)*retain[p.time-last];
               last=p.time;current=0.f;
            }
            current+=p.operational;
        }
        const double v0=B[j]+(t==1?initial:0.);
        const double u0=v0+G*all/(1.+all);
        const double v=v0-local*debt[j]-adapt*ht;
        const double u=v+G*all/(1.+all);
        const bool fired=spike_t[j]==t;
        if(!(std::isfinite(all)&&std::isfinite(u)&&std::isfinite(ht)))return -8;
        stat[1]++;
        if(whole_ticks&&whole_ticks[j]>t){
            stat[2]++;
            if(u>=0)stat[3]++;
            if(fired)return -9;
            continue;
        }
        const float potential=b32[j]+(t==1?launch32:0.f)-adapt32*float(cumulative32/cursor);
        native+=current;
        const float decision=potential+g32*native/(1.f+native);
        const float single=potential+g32*current/(1.f+current);
        if((decision>=0.f)!=fired){stat[22]++;stat[23]=std::max(stat[23],std::abs(double(decision)));}
        if(fired&&(single<0.f)!=bool(needs[rank[j]]))stat[24]++;
        stat[25]=std::max(stat[25],std::abs(u-double(decision)));
        stat[26]+=std::abs(u-double(decision));
        stat[27]+=std::abs(u)<near;
        stat[4]++;
        if(fired){
            if(rank[j]<=last_rank)return -10;
            last_rank=rank[j];stat[5]++;
        }
        if((u>=0)!=fired){
            stat[6]++;stat[7]+=std::abs(u)>near;stat[8]=std::max(stat[8],std::abs(u));
        }
        if(fired){
            double instantaneous=v+G*now/(1.+now);
            bool history=instantaneous<0;
            if(history)stat[9]++;
            if(history!=bool(needs[rank[j]])){stat[10]++;stat[11]+=std::abs(instantaneous)>near;}
        }
        if(x.front().time<t)stat[12]++;
        if(u<0&&u+local*debt[j]>=0)stat[13]++;
        if(u<0&&u+adapt*ht>=0)stat[14]++;
        if(u<0&&u0>=0)stat[15]++;
        if(whole_ticks){
            const double alternative=u+adapt*(ht-whole_mean[t]);
            if((alternative>=0)!=(u>=0))stat[16]++;
            stat[17]+=ht;stat[18]+=std::abs(ht-whole_mean[t]);
            stat[19]=std::max(stat[19],std::abs(ht-whole_mean[t]));
        }
        if(t==1)stat[20]++;
        if(t>1&&u<0&&u0>=0)stat[21]++;
    }
 }
 if(stat[5]!=k-1)return -11;
 return 0;
}
