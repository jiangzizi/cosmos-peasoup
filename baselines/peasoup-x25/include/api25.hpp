#pragma once
#include <cstdint>
#include <vector>
struct Trial25 {
  double n, a, p;
};
struct Peak25 {
  unsigned trial, fold;
  int bin;
  float power;
};
struct Ranges25 {
  int begin[5], end[5];
  float threshold;
};
// Synchronous; returns every above-threshold peak before harmonic distillation.
// False means the caller should take the original route for this DM.
bool search25(const float *series, double dt, float mean, float sigma,
              const std::vector<Trial25> &orbits, Ranges25 range,
              std::vector<Peak25> &peaks);
