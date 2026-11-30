#include "packing.h"
#include "features.h"
#include <memory>

using namespace modern;

struct EngineState {
    State state;
    std::shared_ptr<std::vector<Item>> queue;
    Scale sizes;
    Config config;
};
struct Encoded {
    const float *candidates,*internal,*boxes;
    const double *geometry;
    std::size_t count,internal_count,lookahead_count;
};
thread_local std::unique_ptr<ScoringInput> encoded;
thread_local std::vector<double> geometry,bodies,spaces;

extern "C" {
void engine_settings(double* values) {
    values[0]=L;values[1]=W;values[2]=H;
    values[3]=SUPPORT_EDGE;values[4]=SUPPORT_INNER;
}
EngineState* state_create(const double* rows,std::size_t count,double edge,double inner) {
    auto result=new EngineState;
    result->queue=std::make_shared<std::vector<Item>>();
    for (std::size_t i=0;i<count;++i) {
        auto r=rows+5*i;
        result->queue->push_back({r[0],r[1],r[2],int(r[4]),r[3]});
    }
    result->sizes=scale(*result->queue);
    result->config={edge,inner};
    return result;
}
EngineState* state_clone(const EngineState* source) { return new EngineState(*source); }
void state_delete(EngineState* handle) { delete handle; }
void state_candidates(const EngineState* handle,double ceiling,Encoded* output) {
    const auto& state=handle->state;
    auto pool=candidates(state,(*handle->queue)[state.placed],ceiling,handle->config,handle->sizes);
    encoded=std::make_unique<ScoringInput>(pool,state,*handle->queue,state.placed,ceiling,handle->sizes);
    geometry.clear();
    for (const auto& c:pool) {
        const auto& b=c.box;
        for (double v:{b.x,b.y,b.z,b.dx,b.dy,b.dz}) geometry.push_back(v);
    }
    *output={encoded->candidates.data(),encoded->internal.data(),encoded->boxes.data(),
             geometry.data(),pool.size(),encoded->ni,encoded->nl};
}
void state_place(EngineState* handle,const double* b) {
    const auto& item=(*handle->queue)[handle->state.placed];
    place(handle->state,{{b[0],b[1],b[2],b[3],b[4],b[5],item.id,item.mass_kg},{},0});
}
void state_macs(const EngineState* handle,const double* rows,std::size_t count,double ceiling,double* scores) {
    for (std::size_t i=0;i<count;++i) {
        State trial=handle->state;
        auto b=rows+6*i;
        const auto& item=(*handle->queue)[trial.placed];
        place(trial,{{b[0],b[1],b[2],b[3],b[4],b[5],item.id,item.mass_kg},{},0});
        scores[i]=macs_score(trial,ceiling);
    }
}
void state_base(const EngineState* handle,double* values) {
    auto b=make_base(handle->state);
    values[0]=b.volume;values[1]=b.busy;values[2]=b.placed;
    for (int i=0;i<4;++i) {values[3+i]=b.corner_volume[i];values[7+i]=b.corner_busy[i];}
    for (int i=0;i<4;++i) {values[11+i]=b.strip_volume[i];values[15+i]=b.strip_busy[i];}
}
void state_measure(const EngineState* handle,const double* values,double* output) {
    Base base;base.volume=values[0];base.busy=values[1];base.placed=std::size_t(values[2]);
    for (int i=0;i<4;++i) {base.corner_volume[i]=values[3+i];base.corner_busy[i]=values[7+i];}
    for (int i=0;i<4;++i) {base.strip_volume[i]=values[11+i];base.strip_busy[i]=values[15+i];}
    const auto& s=handle->state;
    output[0]=density(s,base);output[1]=s.placed-base.placed;
    output[2]=corner_density(s,base);output[3]=s.top;output[4]=s.volume;
    output[5]=max_ems_volume(s);
    output[6]=strip_density(s,base);
}
const double* state_bodies(const EngineState* handle,std::size_t* count) {
    bodies.clear();*count=handle->state.bodies.size();
    for (const auto& b:handle->state.bodies)
        for (double v:{b.x,b.y,b.z,b.dx,b.dy,b.dz}) bodies.push_back(v);
    return bodies.data();
}
void state_cardboard(EngineState* handle,double height) { cardboard(handle->state,height); }
const double* state_ems(const EngineState* handle,std::size_t* count) {
    spaces.clear();*count=handle->state.ems.size();
    for (const auto& space:handle->state.ems)
        spaces.insert(spaces.end(),space.begin(),space.end());
    return spaces.data();
}
}
