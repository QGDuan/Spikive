// CPU reference for normalized Gaussian surfels. Pixels are sampled at integer coordinates.
// Centers are ordered by depth before entering this routine. Never truncate an event list.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
struct Hit { int32_t pixel, index; float alpha, weight; };

extern "C" long long render(const double *data, const int32_t *order, int n,
    int w, int h, int step, double fx, double fy, double cx, double cy,
    int32_t *picked, float *best, Hit *hits, long long capacity) {
    const int offset = step / 2;
    const int cols = (w - 1 - offset) / step + 1, rows = (h - 1 - offset) / step + 1;
    std::vector<double> trans(cols * rows, 1.0);
    long long k = 0;
    for (int p = 0; p < n; ++p) {
        const int id = order[p];
        const double *r = data + 10LL * id;
        const double x=r[0], y=r[1], z=r[2], opa=r[9];
        if (z <= 0.2 || opa < 1.0/255.0) continue;
        // The two rotated and scaled tangent axes a,b and their homogeneous projections.
        const double ax=r[3], ay=r[4], az=r[5], bx=r[6], by=r[7], bz=r[8];
        const double uc = fx*x + cx*z, vc = fy*y + cy*z;
        const double ua = fx*ax + cx*az, va = fy*ay + cy*az;
        const double ub = fx*bx + cx*bz, vb = fy*by + cy*bz;
        const double d = z*z - 9*(az*az + bz*bz);
        const double mx = d>0 ? (uc*z - 9*(ua*az+ub*bz))/d : uc/z;
        const double my = d>0 ? (vc*z - 9*(va*az+vb*bz))/d : vc/z;
        // Bound the full alpha support conservatively in front of the near plane.
        const double cut=std::sqrt(2*std::log(255*opa)), dz=cut*std::hypot(az,bz);
        const double lo=std::max(.2,z-dz), hi=z+dz;
        const double dx=cut*std::hypot(ax,bx), dy=cut*std::hypot(ay,by);
        auto first=[&](double v){return int(std::ceil(std::clamp((v-offset)/step,0.,double(std::max(cols,rows)))));};
        auto last=[&](double v){return int(std::floor(std::clamp((v-offset)/step,-1.,double(std::max(cols,rows)))))+1;};
        const int u0=first(std::min(mx-2.5, cx+fx*std::min((x-dx)/lo,(x-dx)/hi)));
        const int v0=first(std::min(my-2.5, cy+fy*std::min((y-dy)/lo,(y-dy)/hi)));
        const int u1=std::min(cols,last(std::max(mx+2.5, cx+fx*std::max((x+dx)/lo,(x+dx)/hi))));
        const int v1=std::min(rows,last(std::max(my+2.5, cy+fy*std::max((y+dy)/lo,(y+dy)/hi))));
        if (u1<=u0 || v1<=v0) continue;
        for (int v=v0; v<v1; ++v) {
            const double py=offset+step*v;
            const double la=py*az-va, lb=py*bz-vb, lc=py*z-vc;
            for (int u=u0; u<u1; ++u) {
                const int pixel=v*cols+u;
                double &T=trans[pixel];
                if (!T) continue;
                const double px=offset+step*u;
                const double ka=px*az-ua, kb=px*bz-ub, kc=px*z-uc;
                const double det=ka*lb-kb*la;
                if (!det) continue;
                const double s=(kb*lc-kc*lb)/det, t=(kc*la-ka*lc)/det;
                if (z+s*az+t*bz < 0.2) continue;
                const double rho=std::min(s*s+t*t,2*((px-mx)*(px-mx)+(py-my)*(py-my)));
                if (rho > cut*cut) continue;
                const double a=std::min(0.99, opa*std::exp(-rho/2));
                if (T*(1-a)<1.e-4) { T=0; continue; }
                const float weight=float(a*T);
                if (weight>best[pixel]) { picked[pixel]=id; best[pixel]=weight; }
                if (hits && k<capacity) hits[k]=Hit{pixel,id,float(a),weight};
                ++k;
                T*=1-a;
            }
        }
    }
    return k;
}

// Greedy, disjoint version of the same spike process. High positive outflow seeds first.
// Already assigned cells never conduct in subsequent groups. Nodes without contacts stay -1.
extern "C" int partition(int n, const int32_t *row, const int32_t *dst, const float *W,
        const float *B, double leak, int hops, int32_t *label) {
    std::vector<double> power(n), potential(n);
    std::vector<int> tag(n,-1), last(n,-1), order, front, touched, next;
    for (int i=0; i<n; ++i) {
        if (row[i]==row[i+1]) continue;
        order.push_back(i);
        for (int e=row[i]; e<row[i+1]; ++e) power[i]+=std::max(0.f,W[e]);
    }
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return power[i]>power[j];});
    int group=0;
    for (int seed : order) {
        if (label[seed]>=0) continue;
        label[seed]=group;
        front.assign(1,seed);
        for (int t=1; t<=hops && !front.empty(); ++t) {
            touched.clear();
            for (int j : front) for (int e=row[j];e<row[j+1];++e) {
                int i=dst[e];
                if (label[i]>=0) continue;
                if (tag[i]!=group || last[i]!=t) {
                    potential[i]=(tag[i]==group ? potential[i]*std::pow(leak,t-last[i]) : 0);
                    last[i]=t; tag[i]=group;
                    touched.push_back(i);
                }
                potential[i]+=W[e];
            }
            next.clear();
            for (int i : touched) if (potential[i]+B[i]>=0) {
                label[i]=group;
                next.push_back(i);
            }
            front.swap(next);
        }
        ++group;
    }
    return group;
}
