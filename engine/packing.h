#pragma once
#include "settings.h"
#include <vector>
#include <tuple>

namespace modern {
struct Item { double dx,dy,dz; int id; double mass_kg; };
struct Box { double x,y,z,dx,dy,dz; int id=-1; double mass_kg=0; };
using Space=std::array<double,6>;
using Features=std::array<double,7>;
struct Scale { double median=0,low=0,high=0,center_volume=0; };
struct Candidate { Box box; Features f; double score; bool extra_anchor=false; };
struct Config { double support_edge=SUPPORT_EDGE,support_inner=SUPPORT_INNER; bool extra_ems_anchors=EXTRA_EMS_ANCHORS; };
struct State {
    std::vector<Box> bodies;
    std::vector<Space> ems{{0,-OVER,0,L+OVER,W+OVER,H}};
    bool extra_ems_anchors=EXTRA_EMS_ANCHORS;
    std::vector<std::array<double,4>> ems_anchors; // XY bounds only; never split or used for EMS features
    double volume=0,top=0;
    std::size_t placed=0;
    std::array<double,4> corner_volume{};
    std::array<double,4> strip_volume{};
};
struct Base {
    double volume=0,busy=0;
    std::size_t placed=0;
    std::array<double,4> corner_volume{},corner_busy{};
    std::array<double,4> strip_volume{},strip_busy{};
};
Scale scale(const std::vector<Item>&);
double union_area(const std::vector<std::array<double,4>>&);
std::vector<Candidate> candidates(const State&,const Item&,double,const Config&,const Scale&);
void place(State&,const Candidate&);
double busy_volume(const State&,const std::array<double,4>& rect={0,0,L,W});
Base make_base(const State&);
double corner_density(const State&,const Base&);
double strip_density(const State&,const Base&);
double density(const State&,const Base&);
double max_ems_volume(const State&);
double macs_score(const State&,double ceiling);
void cardboard(State&,double);
}
