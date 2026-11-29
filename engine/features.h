#pragma once
#include "packing.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace modern {
inline std::array<double,2> ems_fill(const State& st,const Box& b) {
    const Space* best=nullptr;std::tuple<int,double,double,double,double> key;
    for (const auto& e:st.ems) {
        double ex=e[3]-e[0],ey=e[4]-e[1],ez=e[5]-e[2];
        double ox=std::max(e[0]-b.x,0.)+std::max(b.x+b.dx-e[3],0.);
        double oy=std::max(e[1]-b.y,0.)+std::max(b.y+b.dy-e[4],0.);
        if (b.z<e[2]-EPS || b.z+b.dz>e[5]+EPS || ox>EMS_FIT_TOL+EPS || oy>EMS_FIT_TOL+EPS) continue;
        auto k=std::make_tuple(int(ox>EPS || oy>EPS),ex*ey,ex,ey,ez);
        if (!best || k<key) {best=&e;key=k;}
    }
    return best?std::array<double,2>{b.dx/((*best)[3]-(*best)[0]),b.dy/((*best)[4]-(*best)[1])}:std::array<double,2>{0,0};
}
inline double density_feature(double mass,double dx,double dy,double dz) {
    return mass/(dx*dy*dz*1e-9)/DENSITY_SCALE;
}
struct ScoringInput {
    std::size_t ni,nl;
    std::vector<float> candidates;
    std::array<float,30*9> internal{};
    std::array<float,6*7> boxes{};
    ScoringInput(const std::vector<Candidate>& cs,const State& st,const std::vector<Item>& queue,
                 std::size_t i,double ceiling,const Scale& sizes)
        :ni(std::min<std::size_t>(30,st.bodies.size())),
         nl(std::min<std::size_t>(5,queue.size()-i-1)),candidates(cs.size()*19) {
        const auto& current=queue[i];double volume=current.dx*current.dy*current.dz;
        std::size_t same=0;
        for (std::size_t j=i+1;j<std::min(queue.size(),i+11);++j) same+=std::abs(queue[j].dz-current.dz)<=10;
        for (std::size_t j=0;j<cs.size();++j) {
            const auto& c=cs[j];const auto& b=c.box;auto f=candidates.data()+j*19;
            f[0]=float(b.x)/float(L);f[1]=float(b.y)/float(W);f[2]=float(b.z)/float(H);
            f[3]=float(b.dx)/float(L);f[4]=float(b.dy)/float(W);f[5]=float(b.dz)/float(H);
            std::copy(c.f.begin(),c.f.end(),f+6);
            auto fill=ems_fill(st,b);
            f[13]=sizes.high>sizes.low?(volume-sizes.low)/(sizes.high-sizes.low):0;
            f[14]=double(same)/10;f[15]=fill[0];f[16]=fill[1];
            f[17]=current.mass_kg/MASS_SCALE;f[18]=density_feature(current.mass_kg,current.dx,current.dy,current.dz);
        }
        for (std::size_t j=0;j<ni;++j) {
            const auto& b=st.bodies[st.bodies.size()-ni+j];auto f=internal.data()+j*9;
            f[0]=b.x/L;f[1]=b.y/W;f[2]=b.z/H;f[3]=b.dx/L;f[4]=b.dy/W;f[5]=b.dz/H;
            f[6]=double(j+1)/30;f[7]=b.mass_kg/MASS_SCALE;f[8]=density_feature(b.mass_kg,b.dx,b.dy,b.dz);
        }
        for (std::size_t j=0;j<=nl;++j) {
            const auto& b=queue[i+j];auto f=boxes.data()+j*7;
            f[0]=b.dx/L;f[1]=b.dy/W;f[2]=b.dz/H;f[3]=double(j)/5;f[4]=ceiling/H;
            f[5]=b.mass_kg/MASS_SCALE;f[6]=density_feature(b.mass_kg,b.dx,b.dy,b.dz);
        }
    }
};
} 
