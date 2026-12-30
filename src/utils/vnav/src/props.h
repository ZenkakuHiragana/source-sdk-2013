#pragma once

#include "vnav.h"
#include <string>

namespace vnav {
struct Prop { std::string model; Vec origin, angles; bool bbox; };
std::vector<Prop> readProps(std::span<const Byte> data, unsigned version);
void addProps(Collision& scene, const std::vector<Prop>& props,
              const Input& options);
}
