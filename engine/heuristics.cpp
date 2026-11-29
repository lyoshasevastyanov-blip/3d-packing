#include "packing.h"
#include <algorithm>
#include <utility>

namespace modern {
namespace {
double largest_rectangle(const std::vector<double>& xs,const std::vector<double>& ys,
                         const std::vector<double>& skyline,double z) {
    std::size_t nx=xs.size()-1,ny=ys.size()-1;
    std::vector<double> heights(nx,0);
    std::vector<std::pair<std::size_t,double>> stack;
    double largest=0;
    for (std::size_t j=0;j<ny;++j) {
        for (std::size_t i=0;i<nx;++i)
            heights[i]=skyline[i*ny+j]<=z+EPS?heights[i]+ys[j+1]-ys[j]:0;
        stack.clear();
        for (std::size_t i=0;i<=nx;++i) {
            double height=i<nx?heights[i]:0;
            std::size_t left=i;
            while (!stack.empty() && stack.back().second>height) {
                auto entry=stack.back();stack.pop_back();left=entry.first;
                largest=std::max(largest,(xs[i]-xs[left])*entry.second);
            }
            if (stack.empty() || stack.back().second<height) stack.emplace_back(left,height);
        }
    }
    return largest;
}
}

double macs_score(const State& state,double ceiling) {
    std::vector<double> xs{0,L},ys{0,W},zs{0,ceiling};
    for (const auto& b:state.bodies) {
        xs.push_back(std::clamp(b.x,0.,L));xs.push_back(std::clamp(b.x+b.dx,0.,L));
        ys.push_back(std::clamp(b.y,0.,W));ys.push_back(std::clamp(b.y+b.dy,0.,W));
        zs.push_back(std::clamp(b.z+b.dz,0.,ceiling));
    }
    auto unique=[](auto& v) {std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());};
    unique(xs);unique(ys);unique(zs);
    std::size_t nx=xs.size()-1,ny=ys.size()-1;
    std::vector<double> skyline(nx*ny,0);
    for (const auto& b:state.bodies) {
        auto index=[](const auto& v,double value) {return std::lower_bound(v.begin(),v.end(),value)-v.begin();};
        auto x0=index(xs,std::clamp(b.x,0.,L)),x1=index(xs,std::clamp(b.x+b.dx,0.,L));
        auto y0=index(ys,std::clamp(b.y,0.,W)),y1=index(ys,std::clamp(b.y+b.dy,0.,W));
        for (auto i=x0;i<x1;++i) for (auto j=y0;j<y1;++j)
            skyline[i*ny+j]=std::max(skyline[i*ny+j],b.z+b.dz);
    }
    double score=0;
    for (std::size_t k=0;k+1<zs.size();++k)
        score+=largest_rectangle(xs,ys,skyline,zs[k])*(zs[k+1]-zs[k]);
    return score;
}
}
