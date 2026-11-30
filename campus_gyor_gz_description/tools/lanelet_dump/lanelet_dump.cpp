// Render a lanelet2 map with lanelet2_rviz2's MapRenderer and dump the triangles as text
// ("# <layer> <n points>" then one "x y z r g b" line per point). Input of generate_road.py --markers.
#include <clocale>
#include <cstdio>
#include <lanelet2_io/Io.h>
#include "laneletvisualizer/MapRenderer.hpp"
int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: dump map.osm out.txt\n"); return 1; }
  std::setlocale(LC_NUMERIC, "C");
  lanelet::ErrorMessages errors;
  auto map = lanelet::load(argv[1], lanelet::Origin({ 0, 0 }), &errors);
  for (auto& pt : map->pointLayer) {  // same as the node: metric local_x / local_y tags
    pt.x() = pt.attribute("local_x").asDouble().value_or(0.0);
    pt.y() = pt.attribute("local_y").asDouble().value_or(0.0);
  }
  laneviz::Style style;
  const laneviz::MapRenderer r(*map, style);
  auto arr = r.markers("map");
  FILE* f = std::fopen(argv[2], "w");
  for (const auto& m : arr.markers) {
    std::fprintf(f, "# %s %zu\n", m.ns.c_str(), m.points.size());
    for (size_t i = 0; i < m.points.size(); ++i) {
      const auto& c = m.colors.empty() ? m.color : m.colors[i];
      std::fprintf(f, "%.4f %.4f %.4f %.4f %.4f %.4f\n", m.points[i].x, m.points[i].y, m.points[i].z, c.r, c.g, c.b);
    }
  }
  std::fclose(f);
  return 0;
}
