#include "training/storage/storage.h"
#include "training/densification/densification.h"
#include "training/densification/statistics_kernels.h"
#include "training/adam.h"
#include "common/cuda.h"
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/arange.h>
#include <algorithm>
#include <cmath>
#include <optional>

namespace instantgs {

using namespace STORAGE;

at::Tensor parameterView(const at::Tensor& tensor, ParameterLayout layout, int64_t gaussian_count)
{
  if (layout == ParameterLayout::ShDc)
    return tensor.slice(1, 0, gaussian_count).t().unsqueeze(1);
  return tensor.slice(layout == ParameterLayout::ShRest ? 1 : 0, 0, gaussian_count);
}

constexpr struct ParameterTensor {
  StorageTensor slot, moments;
  ParameterLayout layout;
  at::Tensor GaussianParameters::*field;
  ADAM::Group adam_group;
} kParameterTensors[] = {
    {kXyz, kXyzMoments, ParameterLayout::RowMajor, &GaussianParameters::xyz, ADAM::kXyz},
    {kDc, kShRest, ParameterLayout::ShDc, &GaussianParameters::dc, ADAM::kDc},
    {kRest, kShRest, ParameterLayout::ShRest, &GaussianParameters::sh_rest, ADAM::kGroups},
    {kOpacity, kOpacityMoments, ParameterLayout::RowMajor, &GaussianParameters::opacity, ADAM::kOpacity},
    {kScale, kScaleMoments, ParameterLayout::RowMajor, &GaussianParameters::scaling, ADAM::kScale},
    {kRotation, kRotationMoments, ParameterLayout::RowMajor, &GaussianParameters::rotation, ADAM::kRotation},
};

constexpr struct MomentTensor {
  StorageTensor moments, exponents;
  MomentGroup group;
} kMomentTensors[] = {
    {kXyzMoments, kXyzExponents, MomentGroup::Xyz},
    {kShRest, kShExponents, MomentGroup::Sh},
    {kOpacityMoments, kOpacityExponents, MomentGroup::Opacity},
    {kScaleMoments, kScaleExponents, MomentGroup::Scale},
    {kRotationMoments, kRotationExponents, MomentGroup::Rotation},
};

constexpr StorageTensor kStatisticTensors[] = {kDensity, kFreqStats, kProbeCount, kProbeLossgrad, kProbeSlot};

bool appearanceStorage(StorageTensor slot)
{
  return slot == kDc || slot == kRest;
}

int64_t storageCapacity(int64_t gaussian_count)
{
  return (gaussian_count + 127) & ~int64_t{127};
}

int64_t exponentBytes(int64_t gaussian_count)
{
  return ADAM::main_groups::recordOffset(wholeExponentBlocks(gaussian_count));
}

at::Tensor adamView(const at::Tensor& tensor, StorageTensor slot, bool exponent, int64_t gaussian_count)
{
  if (slot == kDc)
    return exponent ? tensor.select(0, 0).slice(0, 0, gaussian_count)
        : tensor.slice(0, 0, 1).slice(1, 0, gaussian_count).t();
  if (slot == kRest)
    return (exponent ? tensor : tensor.slice(0, 1)).slice(1, 0, gaussian_count);
  return tensor.slice(0, 0, exponent ? exponentBytes(gaussian_count) : gaussian_count);
}

void bindStorageViews(const StorageTensors& tensors, const std::vector<StorageView>& bindings, int64_t live,
    int64_t probe_slots_used, bool new_capacity = false)
{
  for (const auto& [view, slot, group, dim, adam_state, exponent] : bindings) {
    const auto& tensor = tensors[slot];
    if (new_capacity) {
      const auto empty = adam_state ? adamView(tensor, group, exponent, 0)
          : slot < kDensity ? parameterView(tensor, kParameterTensors[group].layout, 0) : tensor.slice(0, 0, 0);
      view.set_(empty);
    }
    const auto gaussian_count = probeSlotIndexed(slot) ? std::max(live, probe_slots_used) :
        exponent && !appearanceStorage(group) ? exponentBytes(live) : live;
    auto size = view.sizes().vec();
    size[dim] = gaussian_count;
    view.set_(tensor.storage(), view.storage_offset(), size, view.strides());
  }
}

struct StorageCopy {
  StorageTensor slot;
  int64_t dim, gaussian_count, bytes;
  bool zero_tail, packed_sh;
};

std::vector<StorageCopy> planStorageGrowth(const StorageTensors& tensors, int64_t gaussian_count,
    int64_t probe_slots_used)
{
  std::vector<StorageCopy> plan;
  const auto add = [&](StorageTensor slot, int64_t dim, int64_t copied_gaussians, bool zero_tail,
      bool packed_sh = false) {
    plan.push_back({slot, dim, copied_gaussians, static_cast<int64_t>(tensors[slot].nbytes()), zero_tail, packed_sh});
  };
  for (const auto& [slot, moments, layout, field, adam_group] : kParameterTensors) {
    const int64_t dim = appearanceStorage(slot);
    add(slot, dim, slot == kRest ? wholeExponentBlocks(gaussian_count) : gaussian_count, dim == 1, slot == kRest);
  }
  for (const auto slot : kStatisticTensors)
    if (tensors[slot].defined())
      add(slot, 0, probeSlotIndexed(slot) ? probe_slots_used : gaussian_count, true);
  for (const auto& [moments, exponents, group] : kMomentTensors) {
    const bool sh = group == MomentGroup::Sh;
    add(moments, sh, gaussian_count, sh);
    add(exponents, sh, sh ? wholeExponentBlocks(gaussian_count) : exponentBytes(gaussian_count), sh);
  }
  std::stable_sort(plan.begin(), plan.end(),
      [](const StorageCopy& a, const StorageCopy& b) { return a.bytes > b.bytes; });
  return plan;
}

using Allocation = std::pair<std::vector<int64_t>, at::ScalarType>;

struct TrainingStorageLayout {
  std::array<Allocation, kStorageTensorCount> tensors;
  std::vector<std::pair<ScratchKey, StorageTensor>> scratches;

  TrainingStorageLayout(int64_t capacity, bool probes, RetainedStatistics statistics)
  {
    tensors[kXyz] = {{capacity, 3}, kParamDtype};
    tensors[kDc] = {{3, capacity}, kParamDtype};
    tensors[kRest] = {{kShRestRows, capacity}, kShRestValueDtype};
    tensors[kOpacity] = {{capacity, 1}, kParamDtype};
    tensors[kScale] = {{capacity, 3}, kParamDtype};
    tensors[kRotation] = {{capacity, 4}, kParamDtype};
    if (statistics.densification)
      tensors[kDensity] = {{capacity, kDensificationStatsWords}, at::kInt};
    if (statistics.structure)
      tensors[kFreqStats] = {{capacity, kFreqStatsWords}, at::kInt};
    if (probes) {
      tensors[kProbeCount] = {{capacity, kProbeCells}, at::kInt};
      tensors[kProbeLossgrad] = {{capacity, kProbeCells}, at::kFloat};
      tensors[kProbeSlot] = {{capacity}, at::kInt};
    }
    const auto scratch = [&](StorageTensor slot, int64_t dim, StorageTensor state_tensor = kStorageTensorCount) {
      const auto& [shape, dtype] = tensors[slot];
      auto key = scratchKey(shape, dtype, dim, state_tensor);
      if (std::none_of(scratches.begin(), scratches.end(), [&](const auto& entry) { return entry.first == key; }))
        scratches.emplace_back(std::move(key), slot);
    };
    for (const auto& [slot, moments, layout, field, adam_group] : kParameterTensors) {
      scratch(slot, appearanceStorage(slot));
      if (slot == kRest)
        continue;
      if (slot == kDc) {
        tensors[kShRest] = {{ADAM::sh_rest::kStatePlanes, capacity}, kAdamRgbDtype};
        tensors[kShExponents] = {{ADAM::sh_rest::kExponentPlanes, capacity}, kAdamExponentDtype};
      } else {
        tensors[moments] = {tensors[slot].first, kAdamElementDtype};
        tensors[moments + 1] = {{exponentBytes(capacity)}, kAdamExponentDtype};
      }
    }
    for (const auto slot : kStatisticTensors)
      if (!tensors[slot].first.empty() && !probeSlotIndexed(slot))
        scratch(slot, 0);
    for (const auto& [moments, exponents, group] : kMomentTensors) {
      const bool sh = group == MomentGroup::Sh;
      scratch(moments, sh, sh ? kStorageTensorCount : moments);
      scratch(exponents, sh, sh ? kStorageTensorCount : exponents);
    }
  }
};

const GatherGroups& TrainingStorage::gather(RetainedStatistics retain)
{
  auto [cached, inserted] = gather_groups.try_emplace(std::make_pair(retain.structure, retain.densification));
  auto& [groups, waves] = cached->second;
  if (!inserted)
    return cached->second;
  std::map<ScratchKey, size_t> indices;
  const auto add = [&](StorageTensor slot, int64_t dim, std::variant<GatherMode, GatherAdamField> field,
                       StorageTensor state_tensor = kStorageTensorCount) {
    auto key = scratchKey(tensors[slot], dim, state_tensor);
    const auto [index, inserted] = indices.try_emplace(key, groups.size());
    if (inserted)
      groups.push_back({std::move(key), {}});
    auto& tensors_of_group = groups[index->second].tensors;
    tensors_of_group.push_back({slot, dim, std::move(field)});
    waves = std::max(waves, tensors_of_group.size());
  };
  for (const auto& [slot, moments, layout, field, adam_group] : kParameterTensors)
    add(slot, appearanceStorage(slot), slot == kRest ? GatherMode::ShRest : GatherMode::Copy);
  for (const auto slot : kStatisticTensors) {
    if (!(slot == kDensity ? retain.densification : retain.structure) || !tensors[slot].defined() ||
        probeSlotIndexed(slot))
      continue;
    const auto mode = slot == kFreqStats ? GatherMode::ZeroResetGaussians
                      : slot == kDensity ? GatherMode::ResetGradientWindow
                                         : GatherMode::Copy;
    add(slot, 0, mode);
  }
  for (const auto& [moments, exponents, group] : kMomentTensors) {
    const bool sh = group == MomentGroup::Sh;
    add(moments, sh, GatherAdamField{group, true}, sh ? kStorageTensorCount : moments);
    add(exponents, sh, GatherAdamField{group, false}, sh ? kStorageTensorCount : exponents);
  }
  return cached->second;
}

int64_t growStorage(TrainingStorage& storage, int64_t old_capacity, int64_t need, int64_t gaussian_count,
    int64_t probe_slots_used)
{
  at::NoGradGuard no_grad;
  const auto new_capacity = storageCapacity(std::max(old_capacity + old_capacity / 2, need));
  const auto plan = planStorageGrowth(storage.tensors, gaussian_count, probe_slots_used);
  storage.scratch.clear();
  for (const auto& binding : storage.bindings)
    binding.view.set_();
  storage.adam.invalidateGaussians();
  for (const auto& [slot, dim, copied_gaussians, bytes, zero_tail, packed_sh] : plan) {
    const auto source = storage.tensors[slot];
    auto shape = source.sizes().vec();
    shape[dim] = shape[dim] * new_capacity / old_capacity;
    const auto destination = at::empty(shape, source.options());
    storage.tensors[slot] = destination;
    if (packed_sh)
      CopyShRestBlocksCUDA(source, destination, copied_gaussians);
    else
      CopyStorageRangeCUDA(source, destination, dim, copied_gaussians, zero_tail);
  }
  bindStorageViews(storage.tensors, storage.bindings, gaussian_count, probe_slots_used, true);
  return new_capacity;
}

void rebindGaussians(TrainingStorage& storage, int64_t live, int64_t probe_slots_used)
{
  bindStorageViews(storage.tensors, storage.bindings, live, probe_slots_used);
  storage.adam.invalidateGaussians();
}

TrainingGaussians trainingGaussians(TrainingStorage& storage)
{
  return {storage, storage.raster_bindings, storage.adam, storage.gaussian_count, storage.probes};
}

void releaseParameterScratch(TrainingStorage& storage)
{
  for (const auto& [slot, moments, layout, field, adam_group] : kParameterTensors)
    storage.scratch.erase(scratchKey(storage.tensors[slot], appearanceStorage(slot)));
}

std::pair<std::vector<at::Tensor>,
    std::vector<int64_t>> momentTensors(const StorageTensors& tensors, int64_t coefficients)
{
  std::vector<at::Tensor> moment_views;
  std::vector<int64_t> dims;
  for (const auto& [moments, exponents, group] : kMomentTensors) {
    const bool sh = group == MomentGroup::Sh;
    moment_views.push_back(sh ? tensors[moments].slice(0, 0, ADAM::sh_rest::statePlanes(coefficients))
        : tensors[moments]);
    dims.push_back(sh ? 1 : 0);
  }
  return {std::move(moment_views), std::move(dims)};
}

GatherRequest historyGatherRequest(TrainingStorage& storage, RetainedStatistics retain, int64_t coefficients,
    int64_t iteration)
{
  const auto& [groups, waves] = storage.gather(retain);
  return {.groups = &groups, .waves = waves, .skip_moments = false, .adam_coefficients = coefficients,
          .parameter_coefficients = coefficients, .moment_reset = false,
          .rounding_step = static_cast<unsigned int>(iteration)};
}

void rebindDensityGaussians(TrainingStorage& storage, int64_t live)
{
  rebindGaussians(storage, live, storage.probe_slots_used);
  storage.gaussian_count = live;
}

using Bounds = std::pair<std::vector<double>, std::vector<double>>;

std::optional<Bounds> exactBounds(const at::Tensor& columns)
{
  const auto points = columns.accessor<float, 2>();
  std::vector<double> low(3), high(3);
  for (int64_t axis = 0; axis < 3; ++axis) {
    float min = points[axis][0], max = min;
    bool negative_zero = false, positive_zero = false;
    for (int64_t point = 0; point < points.size(1); ++point) {
      const float value = points[axis][point];
      if (std::isnan(value))
        return std::nullopt;
      min = std::min(min, value);
      max = std::max(max, value);
      if (value == 0) {
        negative_zero |= std::signbit(value);
        positive_zero |= !std::signbit(value);
      }
    }
    if ((min == 0 || max == 0) && negative_zero && positive_zero)
      return std::nullopt;
    low[axis] = min;
    high[axis] = max;
  }
  return Bounds{std::move(low), std::move(high)};
}

Bounds initialBounds(const at::Tensor& xyz_storage, int64_t gaussian_count, const at::Tensor& points)
{
  if (auto bounds = exactBounds(points))
    return std::move(*bounds);
  auto xyz = xyz_storage.slice(0, 0, gaussian_count);
  auto to_vector = [](const at::Tensor& values) {
    auto host = values.cpu().to(at::kDouble).contiguous();
    const auto* data = host.const_data_ptr<double>();
    return std::vector<double>(data, data + host.numel());
  };
  auto minimum = to_vector(std::get<0>(xyz.min(0)));
  auto maximum = to_vector(std::get<0>(xyz.max(0)));
  return std::make_pair(std::move(minimum), std::move(maximum));
}

void appendBoxGaussians(TrainingStorage& storage, int64_t coefficients, const at::Tensor& points, bool probes)
{
  constexpr int64_t kBoxGrid = 16;
  constexpr double kBoxOpacity = 0.05;
  auto& gaussian_count = storage.gaussian_count;
  auto& capacity = storage.capacity;
  auto& probe_slots_used = storage.probe_slots_used;
  const auto [low, high] = initialBounds(storage.tensors[kXyz], gaussian_count, points);
  const auto added = bboxFaceCells(kBoxGrid);
  const auto live = gaussian_count + added;
  if (live > capacity)
    capacity = growStorage(storage, capacity, live, gaussian_count, probe_slots_used);
  auto& tensors = storage.tensors;
  AppendBboxFacesCUDA(tensors[kXyz], tensors[kDc], tensors[kRest], tensors[kScale], tensors[kRotation],
      tensors[kOpacity],
                           gaussian_count, low, high, kBoxGrid, kBoxOpacity);
  std::vector<at::Tensor> statistics;
  for (const auto slot : {kFreqStats, kDensity})
    if (tensors[slot].defined())
      statistics.push_back(tensors[slot]);
  ZeroGaussianRangeCUDA(statistics, std::vector<int64_t>(statistics.size(), 0), gaussian_count, live);
  if (probes) {
    auto slots = storage.tensors[kProbeSlot].slice(0, gaussian_count, live);
    AssignProbeSlotsCUDA(slots, probe_slots_used);
    probe_slots_used += added;
  }
  rebindGaussians(storage, live, probe_slots_used);
  const auto [moments, dims] = momentTensors(storage.tensors, coefficients);
  ZeroGaussianRangeCUDA(moments, dims, gaussian_count, live);
  gaussian_count = live;
}

void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces, const at::Tensor& points)
{
  at::NoGradGuard no_grad;
  const auto coefficients = shRestCoefficients(degree);
  if (sample_bbox_faces)
    appendBoxGaussians(storage, coefficients, points, storage.probes);
  const RetainedStatistics statistics{.structure = storage.tensors[kFreqStats].defined(),
                                      .densification = storage.tensors[kDensity].defined()};
  GatherInitialGaussiansCUDA(storage.gaussian_count, storage,
      historyGatherRequest(storage, statistics, coefficients, 0));
  rebindDensityGaussians(storage, storage.gaussian_count);
}

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, const StorageSettings& settings,
    RetainedStatistics statistics, int64_t initial_capacity, const std::vector<double>& xyz_lr,
    const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr)
{
  const auto gaussian_count = model.xyz.size(0);
  const bool probes = statistics.structure && settings.probe_split_ratio_threshold > 0.0;
  constexpr double kCapacityGrowth = 1.5;
  const auto capacity =
      storageCapacity(std::max(initial_capacity, static_cast<int64_t>(std::ceil(kCapacityGrowth * gaussian_count))));
  TrainingStorageLayout layout(capacity, probes, statistics);
  at::NoGradGuard no_grad;
  const auto& xyz = model.xyz;
  // Adam registration refers to the bindings inside this owner.
  auto owner = std::make_shared<TrainingStorage>();
  auto& storage = *owner;
  storage.opacity = model.opacity;
  storage.gaussian_count = gaussian_count;
  storage.capacity = capacity;
  storage.probe_slots_used = gaussian_count;
  storage.probes = probes;
  auto& tensors = storage.tensors;
  auto& raster = storage.raster_bindings;
  raster.parameters = model;
  const auto allocate = [&](StorageTensor slot, bool zero) {
    const auto& [shape, dtype] = layout.tensors[slot];
    const auto options = xyz.options().dtype(dtype);
    return zero ? at::zeros(shape, options) : at::empty(shape, options);
  };
  for (const auto& [slot, moments, layout, field, adam_group] : kParameterTensors) {
    const auto& parameter = model.*field;
    const auto& tensor = tensors[slot] = allocate(slot, slot != kRest);
    const auto view = parameterView(tensor, layout, gaussian_count);
    if (slot == kRest)
      CopyShRestBlocksCUDA(parameter, tensor, wholeExponentBlocks(gaussian_count));
    else
      view.copy_(parameter);
    parameter.set_(view);
    storage.bindings.push_back({parameter, slot, slot, slot == kRest, false, false});
  }

  const std::array statistic_views{&raster.statistics.densification_statistics, &raster.statistics.freq_stats,
    &raster.statistics.probe_count, &raster.statistics.probe_lossgrad_sum, &raster.statistics.probe_slot};
  std::vector<at::Tensor> zero_tensors;
  std::vector<StorageView> statistics_bindings;
  for (const auto slot : kStatisticTensors) {
    if (slot == kProbeSlot || layout.tensors[slot].first.empty())
      continue;
    tensors[slot] = allocate(slot, false);
    zero_tensors.push_back(tensors[slot]);
    auto& view = *statistic_views[slot - kDensity];
    view = tensors[slot].slice(0, 0, gaussian_count).detach();
    statistics_bindings.push_back({view, slot, slot, 0, false, false});
  }
  ZeroTensorsCUDA(zero_tensors);
  if (probes) {
    auto& slots = tensors[kProbeSlot] = allocate(kProbeSlot, true);
    auto live = slots.slice(0, 0, gaussian_count);
    at::arange_out(live, gaussian_count);
    auto& view = raster.statistics.probe_slot = live.detach();
    statistics_bindings.push_back({view, kProbeSlot, kProbeSlot, 0, false, false});
  }
  storage.empty_indices = at::empty({0}, xyz.options().dtype(at::kLong));

  for (const auto& moment : kMomentTensors) {
    tensors[moment.moments] = allocate(moment.moments, true);
    tensors[moment.exponents] = allocate(moment.exponents, true);
  }
  for (const auto& [key, slot] : layout.scratches)
    storage.scratch.emplace(key, allocate(slot, key.dim == 1));

  auto& main = raster.adam;
  auto& adam = storage.adam;
  adam.beta1 = settings.adam_beta1;
  adam.beta2 = settings.adam_beta2;
  adam.eps = settings.adam_eps;
  adam.bindLearningRates(xyz_lr, settings.feature_lr, settings.feature_rest_lr,
                           settings.opacity_lr, scaling_lr, rotation_lr);
  for (const auto slot : {kXyz, kDc, kOpacity, kScale, kRotation, kRest}) {
    const auto& parameter = kParameterTensors[slot];
    const auto group = parameter.adam_group;
    const auto& tensor = model.*parameter.field;
    const auto bind = [&](StorageTensor storage_tensor, bool exponent) {
      auto view = adamView(tensors[storage_tensor], slot, exponent, gaussian_count).detach();
      storage.bindings.push_back({view, storage_tensor, slot, slot == kRest, true, exponent});
      return view;
    };
    auto moments = bind(parameter.moments, false);
    auto exponents = bind(static_cast<StorageTensor>(parameter.moments + 1), true);
    if (slot == kRest) {
      raster.sh = {tensor, moments, exponents};
      continue;
    }
    main.parameters[group] = tensor;
    main.moments[group] = moments;
    main.exponents[group] = exponents;
  }
  storage.bindings.insert(storage.bindings.end(), statistics_bindings.begin(), statistics_bindings.end());
  return owner;
}

}
