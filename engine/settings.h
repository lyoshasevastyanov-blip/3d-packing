#pragma once
#include <array>
#include <cstddef>

namespace modern {

inline constexpr double L=1200, W=800, H=2000, OVER=10;

inline constexpr double SUPPORT_EDGE=.55, SUPPORT_INNER=.35;
inline constexpr double EDGE_DISTANCE=100, SUPPORT_GAP=30, CORNER_PATCH=50;
inline constexpr double EMS_MIN=50, EMS_FIT_TOL=10;
inline constexpr double METRIC_EMS_MIN_SIDE=100;
inline constexpr double STRIP_LENGTH=154, STRIP_STEP=(L+OVER-STRIP_LENGTH)/3;
inline constexpr std::array<std::array<double,4>,4> METRIC_STRIPS{{
    {0,-OVER,STRIP_LENGTH,W+OVER}, {STRIP_STEP,-OVER,STRIP_STEP+STRIP_LENGTH,W+OVER},
    {2*STRIP_STEP,-OVER,2*STRIP_STEP+STRIP_LENGTH,W+OVER}, {L+OVER-STRIP_LENGTH,-OVER,L+OVER,W+OVER}
}};
inline constexpr bool EXTRA_EMS_ANCHORS=false; // annotator can override per session
inline constexpr std::size_t MAX_EMS_ANCHOR_RECTS=64;
inline constexpr double FIRST_BOX_CENTER_QUANTILE=.30;

inline constexpr std::array<std::array<double,4>,4> CORNER_COLUMNS{{{0,-10,200,290},{1010,-10,1210,290},{0,510,200,810},{1010,510,1210,810}}};
inline constexpr double MASS_SCALE=50, DENSITY_SCALE=1000;
inline constexpr double EPS=1e-7;
inline constexpr double COORD_KEY_SCALE=1e4;

}
