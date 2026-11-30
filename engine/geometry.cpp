#include "packing.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace modern {
namespace {
using Rect=std::array<double,4>;
double clipped_volume(const Box& b,const Rect& r) {
    return std::max(0.,std::min(b.x+b.dx,r[2])-std::max(b.x,r[0]))*
           std::max(0.,std::min(b.y+b.dy,r[3])-std::max(b.y,r[1]))*b.dz;
}
double clamp(double x,double lo,double hi) { return std::max(lo,std::min(x,hi)); }
double space_volume(const Space& s) { return (s[3]-s[0])*(s[4]-s[1])*(s[5]-s[2]); }
bool overlaps(const Box& b,double x,double y,double dx,double dy) {
    return x<b.x+b.dx-EPS && b.x<x+dx-EPS && y<b.y+b.dy-EPS && b.y<y+dy-EPS;
}
bool covered(const std::vector<Rect>& support,const Rect& r) {
    std::vector<Rect> clipped;
    for (const auto& s:support) {
        Rect t{std::max(s[0],r[0]),std::max(s[1],r[1]),std::min(s[2],r[2]),std::min(s[3],r[3])};
        if (t[2]>t[0] && t[3]>t[1]) clipped.push_back(t);
    }
    return union_area(clipped)>=(r[2]-r[0])*(r[3]-r[1])-EPS;
}
void split(State& st,const Box& b) {
    Space p{b.x,b.y,b.z,b.x+b.dx,b.y+b.dy,b.z+b.dz};
    std::vector<Space> cut;
    cut.reserve(st.ems.size()*2);
    auto add=[&](Space s) {
        if (s[3]-s[0]>=EMS_MIN-EPS && s[4]-s[1]>=EMS_MIN-EPS && s[5]-s[2]>=EMS_MIN-EPS) cut.push_back(s);
    };
    for (const auto& e:st.ems) {
        double x0=std::max(e[0],p[0]),y0=std::max(e[1],p[1]),z0=std::max(e[2],p[2]);
        double x1=std::min(e[3],p[3]),y1=std::min(e[4],p[4]),z1=std::min(e[5],p[5]);
        if (x0>=x1-EPS || y0>=y1-EPS || z0>=z1-EPS) { cut.push_back(e); continue; }
        add({e[0],e[1],e[2],x0,e[4],e[5]});
        add({x1,e[1],e[2],e[3],e[4],e[5]});
        add({e[0],e[1],e[2],e[3],y0,e[5]});
        add({e[0],y1,e[2],e[3],e[4],e[5]});
        add({e[0],e[1],z1,e[3],e[4],e[5]});
    }
    std::stable_sort(cut.begin(),cut.end(),[](const auto& a,const auto& b) {return space_volume(a)>space_volume(b);});
    st.ems.clear();
    std::vector<Rect> anchors;
    std::set<std::array<long long,4>> anchor_keys;
    auto remember=[&](const Rect& r){
        if(anchors.size()>=MAX_EMS_ANCHOR_RECTS)return;
        std::array<long long,4> key{};for(int i=0;i<4;++i)key[i]=std::llround(r[i]*COORD_KEY_SCALE);
        if(anchor_keys.insert(key).second)anchors.push_back(r);
    };
    for (const auto& a:cut) {
        bool contained=false;
        for (const auto& b:st.ems) {
            if (a[0]>=b[0]-EPS && a[1]>=b[1]-EPS && a[2]>=b[2]-EPS &&
                a[3]<=b[3]+EPS && a[4]<=b[4]+EPS && a[5]<=b[5]+EPS) {
                contained=true;
                if(st.extra_ems_anchors && (std::abs(a[0]-b[0])>EPS || std::abs(a[1]-b[1])>EPS || std::abs(a[3]-b[3])>EPS || std::abs(a[4]-b[4])>EPS))remember({a[0],a[1],a[3],a[4]});
                break;
            }
        }
        if (!contained) st.ems.push_back(a);
    }
    if(st.extra_ems_anchors){for(const auto& r:st.ems_anchors)remember(r);st.ems_anchors=std::move(anchors);}
    else st.ems_anchors.clear();
}
} 

Scale scale(const std::vector<Item>& seq) {
    if (seq.empty()) return {};
    std::vector<double> volumes;
    for (const auto& b:seq) volumes.push_back(b.dx*b.dy*b.dz);
    std::sort(volumes.begin(),volumes.end());
    double pos=FIRST_BOX_CENTER_QUANTILE*(volumes.size()-1);auto lo=std::size_t(pos),hi=std::min(lo+1,volumes.size()-1);
    double threshold=volumes[lo]+(volumes[hi]-volumes[lo])*(pos-lo);
    return {volumes[volumes.size()/2],volumes.front(),volumes.back(),threshold};
}
double union_area(const std::vector<Rect>& rs) {
    if (rs.empty()) return 0;
    if (rs.size()==1) return (rs[0][2]-rs[0][0])*(rs[0][3]-rs[0][1]);
    std::vector<double> xs;
    for (const auto& r:rs) {xs.push_back(r[0]);xs.push_back(r[2]);}
    std::sort(xs.begin(),xs.end());
    xs.erase(std::unique(xs.begin(),xs.end()),xs.end());
    double area=0;
    std::vector<std::pair<double,double>> ys;
    for (std::size_t k=1;k<xs.size();++k) {
        ys.clear();
        for (const auto& r:rs) if (r[0]<xs[k]-EPS && r[2]>xs[k-1]+EPS) ys.emplace_back(r[1],r[3]);
        std::sort(ys.begin(),ys.end());
        double length=0,end=-1e100;
        for (const auto& y:ys) {
            if (y.second>end) {length+=y.second-std::max(y.first,end);end=y.second;}
        }
        area+=(xs[k]-xs[k-1])*length;
    }
    return area;
}

std::vector<Candidate> candidates(const State& st,const Item& item,double ceiling,const Config& cfg,const Scale& sizes) {
    std::vector<Candidate> out;
    if (item.dz>ceiling+EPS) return out;
    double volume=item.dx*item.dy*item.dz;
    double perimeter_area=2*(item.dx+item.dy)*item.dz;
    bool centered=st.placed==0 && volume<=sizes.center_volume+EPS;
    
    std::set<std::array<long long,4>> seen;
    auto emit=[&](double x,double y,double dx,double dy,const Space* owner,bool extra){
        const double dz=item.dz;
        if (x<-EPS || y<-OVER-EPS || x+dx>L+OVER+EPS || y+dy>W+OVER+EPS) return;
        if (!seen.insert({std::llround(x*COORD_KEY_SCALE),std::llround(y*COORD_KEY_SCALE),std::llround(dx*COORD_KEY_SCALE),std::llround(dy*COORD_KEY_SCALE)}).second) return;
        double z=0;
        for (const auto& b:st.bodies) if (overlaps(b,x,y,dx,dy)) z=std::max(z,b.z+b.dz);
        if (z+dz>ceiling+EPS) return;
        if(!owner){
            for(const auto& e:st.ems){
                double ox=std::max(e[0]-x,0.)+std::max(x+dx-e[3],0.);
                double oy=std::max(e[1]-y,0.)+std::max(y+dy-e[4],0.);
                if(z>=e[2]-EPS && z+dz<=e[5]+EPS && ox<=EMS_FIT_TOL+EPS && oy<=EMS_FIT_TOL+EPS){owner=&e;break;}
            }
            if(!owner)return;
        }
        double x0=std::max(0.,x),y0=std::max(0.,y),x1=std::min(L,x+dx),y1=std::min(W,y+dy);
        double area=(x1-x0)*(y1-y0);
        if (area<=0) return;
        std::vector<Rect> support;
        double side=0;
        for (const auto& b:st.bodies) {
            double ox=std::min(x+dx,b.x+b.dx)-std::max(x,b.x);
            double oy=std::min(y+dy,b.y+b.dy)-std::max(y,b.y);
            if (z>SUPPORT_GAP+EPS && b.z+b.dz>=z-SUPPORT_GAP-EPS && ox>EPS && oy>EPS) {
                Rect r{std::max(x0,b.x),std::max(y0,b.y),std::min(x1,b.x+b.dx),std::min(y1,b.y+b.dy)};
                if (r[2]>r[0] && r[3]>r[1]) support.push_back(r);
            }
            double oz=std::min(z+dz,b.z+b.dz)-std::max(z,b.z);
            if (oz<=EPS || (ox>EPS && oy>EPS)) continue;
            if (oy>EPS && (std::abs(b.x+b.dx-x)<=EPS || std::abs(b.x-x-dx)<=EPS)) side+=oy*oz;
            else if (ox>EPS && (std::abs(b.y+b.dy-y)<=EPS || std::abs(b.y-y-dy)<=EPS)) side+=ox*oz;
        }
        
        double fraction=z<=SUPPORT_GAP+EPS?1:std::min(union_area(support)/area,1.);
        bool ems_edge=(*owner)[0]<=EPS || (*owner)[1]<=EPS || (*owner)[3]>=L-EPS || (*owner)[4]>=W-EPS;
        double dist=std::min({x,y,L-x-dx,W-y-dy});
        double need=ems_edge && dist<=EDGE_DISTANCE+EPS?cfg.support_edge:cfg.support_inner;
        if (fraction+EPS<need) {
            if (CORNER_PATCH<=0 || x1-x0<CORNER_PATCH-EPS || y1-y0<CORNER_PATCH-EPS) return;
            bool corners=true;
            for (double cx:{x0,x1-CORNER_PATCH}) for (double cy:{y0,y1-CORNER_PATCH})
                corners=corners && covered(support,{cx,cy,cx+CORNER_PATCH,cy+CORNER_PATCH});
            if (!corners) return;
        }
        double wall=((x<=EPS)+(x+dx>=L-EPS))*dy*dz+
                    ((y<=EPS)+(y+dy>=W-EPS))*dx*dz;
        double cx=x+dx/2,cy=y+dy/2;
        Features f{
            std::min(side/perimeter_area,1.),std::min(wall/perimeter_area,1.),
            1-std::max(0.,std::min(cy,W-cy))/(W/2),
            1-std::max(0.,std::min(cx,L-cx))/(L/2),
            z/H,std::clamp(1-area/(dx*dy),0.,1.),fraction
        };
        out.push_back({{x,y,z,dx,dy,dz,item.id,item.mass_kg},f,0,extra});
    };
    for (int turn=0;turn<(item.dx==item.dy?1:2);++turn) {
        double dx=turn?item.dy:item.dx,dy=turn?item.dx:item.dy;
        for (const auto& e:st.ems) {
            if (dx>e[3]-e[0]+EMS_FIT_TOL+EPS || dy>e[4]-e[1]+EMS_FIT_TOL+EPS) continue;
            double xs[3]={e[0],e[3]-dx,0},ys[4]={e[1],e[4]-dy,0,0};
            int nx=2,ny=2;
            if(centered){xs[nx++]=(e[0]+e[3]-dx)/2;ys[ny++]=(e[1]+e[4]-dy)/2;}
            else {
                if(e[3]>L+EPS && L-dx>e[0]+EPS)xs[nx++]=L-dx;
                if(e[1]<-EPS && e[4]-dy>EPS)ys[ny++]=0;
                if(e[4]>W+EPS && W-dy>e[1]+EPS)ys[ny++]=W-dy;
            }
            for (int ix=0;ix<nx;++ix) for (int iy=0;iy<ny;++iy)emit(xs[ix],ys[iy],dx,dy,&e,false);
        }
    }
    if(st.extra_ems_anchors)for(int turn=0;turn<(item.dx==item.dy?1:2);++turn){
        double dx=turn?item.dy:item.dx,dy=turn?item.dx:item.dy;
        for(const auto& r:st.ems_anchors){
            if(dx>r[2]-r[0]+EMS_FIT_TOL+EPS || dy>r[3]-r[1]+EMS_FIT_TOL+EPS)continue;
            for(double x:{r[0],r[2]-dx})for(double y:{r[1],r[3]-dy})emit(x,y,dx,dy,nullptr,true);
        }
    }
    return out;
}

void place(State& st,const Candidate& c) {
    st.bodies.push_back(c.box);
    st.volume+=c.box.dx*c.box.dy*c.box.dz;
    for (std::size_t i=0;i<METRIC_STRIPS.size();++i)
        st.strip_volume[i]+=clipped_volume(c.box,METRIC_STRIPS[i]);
    for (std::size_t i=0;i<CORNER_COLUMNS.size();++i) {
        const auto& r=CORNER_COLUMNS[i];const auto& b=c.box;
        st.corner_volume[i]+=std::max(0.,std::min(b.x+b.dx,r[2])-std::max(b.x,r[0]))*
                           std::max(0.,std::min(b.y+b.dy,r[3])-std::max(b.y,r[1]))*b.dz;
    }
    st.top=std::max(st.top,c.box.z+c.box.dz);
    ++st.placed;
    split(st,c.box);
}
double busy_volume(const State& st,const std::array<double,4>& r) {
    if (st.bodies.empty()) return 0;
    
    std::vector<double> xs{r[0],r[2]},ys{r[1],r[3]};
    for (const auto& b:st.bodies) {
        xs.push_back(clamp(b.x,r[0],r[2]));xs.push_back(clamp(b.x+b.dx,r[0],r[2]));
        ys.push_back(clamp(b.y,r[1],r[3]));ys.push_back(clamp(b.y+b.dy,r[1],r[3]));
    }
    auto unique=[](auto& v) {std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());};
    unique(xs);unique(ys);
    std::size_t ny=ys.size()-1;
    std::vector<double> height((xs.size()-1)*ny,0);
    for (const auto& b:st.bodies) {
        auto index=[](const auto& v,double x) {return std::lower_bound(v.begin(),v.end(),x)-v.begin();};
        auto x0=index(xs,clamp(b.x,r[0],r[2])),x1=index(xs,clamp(b.x+b.dx,r[0],r[2]));
        auto y0=index(ys,clamp(b.y,r[1],r[3])),y1=index(ys,clamp(b.y+b.dy,r[1],r[3]));
        for (auto i=x0;i<x1;++i) for (auto j=y0;j<y1;++j)
            height[i*ny+j]=std::max(height[i*ny+j],b.z+b.dz);
    }
    double volume=0;
    for (std::size_t i=0;i+1<xs.size();++i) for (std::size_t j=0;j<ny;++j)
        volume+=height[i*ny+j]*(xs[i+1]-xs[i])*(ys[j+1]-ys[j]);
    return volume;
}
Base make_base(const State& st) {
    Base base{st.volume,busy_volume(st),st.placed};base.corner_volume=st.corner_volume;
    for (std::size_t i=0;i<CORNER_COLUMNS.size();++i) base.corner_busy[i]=busy_volume(st,CORNER_COLUMNS[i]);
    base.strip_volume=st.strip_volume;
    for (std::size_t i=0;i<METRIC_STRIPS.size();++i) base.strip_busy[i]=busy_volume(st,METRIC_STRIPS[i]);
    return base;
}
double corner_density(const State& st,const Base& base) {
    double sum=0;
    for (std::size_t i=0;i<CORNER_COLUMNS.size();++i) {
        const auto& r=CORNER_COLUMNS[i];double free=(r[2]-r[0])*(r[3]-r[1])*st.top-base.corner_busy[i];
        sum+=free>EPS?(st.corner_volume[i]-base.corner_volume[i])/free:1.;
    }
    return sum/CORNER_COLUMNS.size();
}
double density(const State& st,const Base& base) {
    double free=L*W*st.top-base.busy;
    return free>EPS?(st.volume-base.volume)/free:0;
}
double strip_density(const State& st,const Base& base) {
    double minimum=1;
    for (std::size_t i=0;i<METRIC_STRIPS.size();++i) {
        const auto& r=METRIC_STRIPS[i];
        double free=(r[2]-r[0])*(r[3]-r[1])*st.top-base.strip_busy[i];
        double value=free>EPS?(st.strip_volume[i]-base.strip_volume[i])/free:1.;
        minimum=std::min(minimum,value);
    }
    return minimum;
}
double max_ems_volume(const State& st) {
    double largest=0;
    for (const auto& e:st.ems) {
        double dx=e[3]-e[0],dy=e[4]-e[1];
        double dz=std::max(0.,std::min(e[5],st.top)-e[2]);
        if (dx>=METRIC_EMS_MIN_SIDE && dy>=METRIC_EMS_MIN_SIDE)
            largest=std::max(largest,dx*dy*dz);
    }
    return largest;
}

void cardboard(State& st,double height) {
    std::vector<Box> protruding;
    for (const auto& b:st.bodies) if (b.id>=0 && b.z+b.dz>height+EPS) protruding.push_back(b);
    st.bodies={Box{0,0,0,L,W,height,-1,0}};
    st.bodies.insert(st.bodies.end(),protruding.begin(),protruding.end());
    st.ems.clear();st.ems_anchors.clear();
    if (height<H-EPS) st.ems.push_back({0,-OVER,height,L+OVER,W+OVER,H});
    for (const auto& b:protruding) split(st,b);
}
} 
