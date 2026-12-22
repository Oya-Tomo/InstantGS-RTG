#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/TensorIndexing.h>
#include <ATen/TensorOperators.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/where.h>
#include <ATen/ops/ldexp.h>
#include "training/knn.h"
#include <ATen/ops/constant_pad_nd.h>
#include <algorithm>
#include <limits>
#include <pybind11/numpy.h>
#include "training/storage/storage.h"
#include "common/cuda.h"
#include "training/storage/storage_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace instantgs {

// Each SH coefficient stores interleaved red and green sh_rest followed by a separate blue plane.
std::pair<at::Tensor, at::Tensor> shRestViews(const at::Tensor& sh_rest, int64_t gaussian_count)
{
  const auto stride = sh_rest.stride(0), offset = sh_rest.storage_offset();
  auto red_green = sh_rest.as_strided({kShRestCoefficients, gaussian_count, 2}, {3 * stride, 2, 1}, offset);
  auto blue = sh_rest.as_strided({kShRestCoefficients, gaussian_count}, {3 * stride, 1}, offset + 2 * stride);
  return {red_green.transpose(1, 2), blue};
}

at::Tensor shRestBlocks(const at::Tensor& sh_rest)
{
  return sh_rest.as_strided({sh_rest.size(0), wholeExponentBlocks(sh_rest.size(1))}, sh_rest.strides(),
      sh_rest.storage_offset());
}

constexpr int kShPaddedExponentWords = kShRestExponentRows * kShExponentWordsPerPlane;

at::Tensor shRestExponents(const at::Tensor& sh_rest)
{
  const auto blocks = wholeExponentBlocks(sh_rest.size(1)) / kExponentBlockGaussians;
  auto exponents = shRestBlocks(sh_rest).slice(0, kShRestValues)
      .reshape({kShRestExponentRows, blocks, kShExponentWordsPerPlane, kShExponentWordBytes})
      .slice(-1, 0, kShChannels).transpose(0, 1);
  return exponents.reshape({blocks, kShPaddedExponentWords * kShChannels}).slice(1, 0, kShRestValues).t();
}

void setShRestExponents(const at::Tensor& sh_rest, const at::Tensor& exponents)
{
  auto words = at::zeros({exponents.size(1), kShPaddedExponentWords, kShExponentWordBytes}, sh_rest.options());
  words.slice(1, 0, kShRestCoefficients).slice(2, 0, kShChannels)
      .copy_(exponents.t().reshape({-1, kShRestCoefficients, kShChannels}));
  sh_rest.slice(0, kShRestValues).copy_(words.view({-1, kShRestExponentRows, kExponentBlockGaussians})
      .transpose(0, 1).reshape({kShRestExponentRows, -1}));
}

void storeShRestValues(const at::Tensor& sh_rest, const at::Tensor& values)
{
  const auto [red_green, blue] = shRestViews(sh_rest, values.size(1));
  const auto rgb = values.unflatten(0, {kShRestCoefficients, 3});
  red_green.copy_(rgb.slice(1, 0, 2));
  blue.copy_(rgb.select(1, 2));
}

at::Tensor shRestPlanesFromPly(const at::Tensor& columns)
{
  return columns.t().unflatten(0, {3, kShRestCoefficients}).transpose(0, 1).flatten(0, 1);
}

at::Tensor quantizeShRestPlanes(const at::Tensor& values)
{
  const auto gaussian_count = values.size(1);
  const auto padded = wholeExponentBlocks(gaussian_count);
  auto blocks = at::constant_pad_nd(values.to(at::kFloat), {0, padded - gaussian_count}, 0)
                    .view({kShRestValues, -1, kExponentBlockGaussians});
  const auto bits = blocks.abs().amax({2}).view(at::kInt);
  const auto biased_exponent = bits.bitwise_right_shift(kFloatExponentShift);
  const auto exponent = at::where(bits.bitwise_and(kFloatMantissaMask).le(kShRestExponentMantissaCutoff),
      biased_exponent - (kFloatExponentBias + kShRestSmallMantissaShift),
      biased_exponent - (kFloatExponentBias + kShRestLargeMantissaShift))
      .clamp_min(ADAM::e4m3::kMinBlockExponent);
  auto sh_rest = at::empty({kShRestRows, padded}, values.options().dtype(at::kChar));
  const auto rounded = at::ldexp(blocks, -exponent.unsqueeze(2)).round().view({kShRestValues, -1}).to(at::kChar);
  storeShRestValues(sh_rest, rounded);
  setShRestExponents(sh_rest, exponent);
  return sh_rest;
}

at::Tensor shRestFromPly(const at::Tensor& columns, const at::Tensor& exponents)
{
  const auto gaussian_count = columns.size(0);
  auto sh_rest = at::zeros({kShRestRows, wholeExponentBlocks(gaussian_count)}, columns.options());
  storeShRestValues(sh_rest, shRestPlanesFromPly(columns));
  setShRestExponents(sh_rest, shRestPlanesFromPly(exponents));
  return sh_rest;
}

void writeShRestPly(const at::Tensor& sh_rest, const at::Tensor& columns)
{
  const auto [red_green, blue] = shRestViews(sh_rest, sh_rest.size(1));
  const auto output = columns.view({columns.size(0), 3, kShRestCoefficients});
  output.slice(1, 0, 2).copy_(red_green.permute({2, 1, 0}));
  output.select(1, 2).copy_(blue.t());
}

at::Tensor shRestPlyExponents(const at::Tensor& sh_rest)
{
  return shRestExponents(sh_rest).unflatten(0, {kShRestCoefficients, 3}).transpose(0, 1).flatten(0, 1).t();
}

std::pair<at::Tensor, at::Tensor> packModelPly(const GaussianParameters& parameters, int64_t vertex_width)
{
  const auto& [xyz, opacity, scaling, rotation, dc, rest] = parameters;
  const auto gaussian_count = xyz.size(0);
  auto vertex = at::empty({gaussian_count, vertex_width}, xyz.options().dtype(at::kByte));
  int64_t start = 0;
  auto append = [&](const at::Tensor& values) {
    auto bytes = values.detach().contiguous().view(at::kByte);
    vertex.slice(1, start, start + bytes.size(1)).copy_(bytes);
    start += bytes.size(1);
  };
  append(xyz);
  append(dc.flatten(1));
  writeShRestPly(rest.detach(), vertex.slice(1, start, start + kShRestValues).view(at::kChar));
  start += kShRestValues;
  append(opacity);
  append(scaling);
  append(rotation);
  return {vertex.cpu(), shRestPlyExponents(rest.detach()).contiguous().cpu()};
}

using PlyColumns = std::pair<std::vector<int64_t>, at::ScalarType>;

std::vector<at::Tensor> unpackPlyProperties(const py::array& records, const std::vector<PlyColumns>& properties)
{
  const auto table = at::from_blob(const_cast<void*>(records.data()), {records.size(), records.itemsize()},
                                     at::TensorOptions().dtype(at::kByte)).cuda();
  std::vector<at::Tensor> values;
  values.reserve(properties.size());
  for (const auto& [columns, dtype] : properties) {
    auto index = at::tensor(columns, table.options().dtype(at::kLong));
    values.push_back(table.index({at::indexing::Slice(), index}).view(dtype));
  }
  return values;
}


static at::Tensor meanSquaredNeighborDistance(const at::Tensor& points)
{
  const int point_count = points.size(0);
  const auto xyz = points.contiguous();
  auto distances = at::empty({point_count}, xyz.options());
  at::Tensor scratch;
  const auto scratch_options = xyz.options().dtype(at::kByte);
  const auto allocate_scratch = [&](size_t bytes) {
    scratch = at::empty({static_cast<int64_t>(bytes)}, scratch_options);
    return static_cast<char*>(scratch.data_ptr());
  };
  SimpleKNN::knn(point_count, reinterpret_cast<const float3*>(xyz.data_ptr<float>()), distances.data_ptr<float>(),
                allocate_scratch, c10::cuda::getCurrentCUDAStream());
  return distances;
}

GaussianParameters pointCloudParameters(const at::Tensor& host_points, const at::Tensor& host_colors,
    double opacity, double sh_c0)
{
  const auto gaussian_count = host_points.size(0);
  if (gaussian_count < 4)
    throw py::value_error("point count must be at least 4, got " + std::to_string(gaussian_count));
  py::gil_scoped_release release;
  auto fused_point_cloud = host_points.cuda();
  auto colors = host_colors.cuda();
  const auto dist2 = meanSquaredNeighborDistance(fused_point_cloud);
  auto [dc, sh_rest, scales, rots, opacities] = STORAGE::CreateFromPcdCUDA(colors, dist2, 1e-7, opacity, sh_c0);
  return {fused_point_cloud, opacities, scales, rots,
      parameterView(dc, ParameterLayout::ShDc, gaussian_count).detach(),
          parameterView(sh_rest, ParameterLayout::ShRest, gaussian_count).detach()};
}

GaussianParameters plyParameters(const at::Tensor& xyz, const at::Tensor& dc, const at::Tensor& rest,
    const at::Tensor& opacity, const at::Tensor& scaling, const at::Tensor& rotation,
    const std::optional<at::Tensor>& exponents)
{
  const auto gaussian_count = xyz.size(0);
  auto dc_storage = at::zeros({3, wholeExponentBlocks(gaussian_count)}, dc.options().dtype(kParamDtype));
  dc_storage.slice(1, 0, gaussian_count).copy_(dc.reshape({-1, 3}).t());
  auto sh_rest = exponents ? shRestFromPly(rest, *exponents) : quantizeShRestPlanes(shRestPlanesFromPly(rest));
  const auto parameter = [](const at::Tensor& tensor) { return tensor.detach().to(kParamDtype).contiguous(); };
  return {parameter(xyz), parameter(opacity), parameter(scaling), parameter(rotation),
          parameterView(dc_storage, ParameterLayout::ShDc, gaussian_count).detach(),
          parameterView(sh_rest, ParameterLayout::ShRest, gaussian_count).detach()};
}

GaussianParameters loadModelPly(const py::array& vertex, const std::vector<PlyColumns>& properties,
                                const std::optional<py::array>& records, const std::vector<int64_t>& offsets,
                                const std::string& path, const std::string& exponent_name)
{
  TORCH_CHECK(properties.size() == 6, "Gaussian property groups must be 6, got ", properties.size());
  std::optional<at::Tensor> exponents;
  if (records) {
    const int64_t blocks = wholeExponentBlocks(vertex.size()) / kExponentBlockGaussians;
    if (records->size() != blocks)
      throw py::value_error(c10::str(path, ": ", exponent_name, " count must be ", blocks, ", got ", records->size()));
    const auto* values = static_cast<const int8_t*>(records->data());
    int minimum = std::numeric_limits<int8_t>::max();
    for (const auto offset : offsets)
      TORCH_CHECK(offset >= 0 && offset < records->itemsize(), "exponent offset must be in [0, ", records->itemsize(),
                  "), got ", offset);
    for (int64_t block = 0; block < blocks; ++block) {
      for (const auto offset : offsets)
        minimum = std::min(minimum, static_cast<int>(values[offset]));
      values += records->itemsize();
    }
    if (minimum < ADAM::e4m3::kMinBlockExponent)
      throw py::value_error(c10::str(path, ": ", exponent_name, " values must be at least ",
                                     ADAM::e4m3::kMinBlockExponent, ", got ", minimum));
    exponents = unpackPlyProperties(*records, {{offsets, at::kChar}}).front();
  }
  auto columns = unpackPlyProperties(vertex, properties);
  return plyParameters(columns[0], columns[1], columns[2], columns[3], columns[4], columns[5], exponents);
}

at::Tensor features(const GaussianParameters& p, bool include_dc)
{
  const c10::cuda::CUDAGuard guard(p.xyz.device());
  const auto gaussian_count = p.xyz.size(0);
  auto out = at::empty({gaussian_count, kShRestCoefficients + int(include_dc), 3}, p.xyz.options());
  if (gaussian_count)
    STORAGE::readFeatures(p.sh_rest.data_ptr<int8_t>(), p.sh_rest.stride(0),
        include_dc ? p.dc.data_ptr<float>() : nullptr, p.dc.stride(2), gaussian_count, out.data_ptr<float>(),
        c10::cuda::getCurrentCUDAStream());
  return out;
}

at::Tensor covariance(const GaussianParameters& p, float modifier)
{
  const c10::cuda::CUDAGuard guard(p.xyz.device());
  const auto gaussian_count = p.xyz.size(0);
  auto out = at::empty({gaussian_count, 6}, p.xyz.options());
  if (gaussian_count)
    STORAGE::readCovariance(p.scaling.data_ptr<float>(), p.rotation.data_ptr<float>(), modifier, gaussian_count,
        out.data_ptr<float>(), c10::cuda::getCurrentCUDAStream());
  return out;
}

void bindModelParameters(py::module_& gaussian_model)
{
  gaussian_model.def("pack_model_ply", &packModelPly);
  gaussian_model.def("load_model_ply", &loadModelPly);
  gaussian_model.def("features", &features, py::arg("parameters"), py::kw_only(), py::arg("include_dc"));
  gaussian_model.def("covariance", &covariance);
  gaussian_model.def("point_cloud_parameters", &pointCloudParameters, py::arg("points"), py::arg("colors"),
                py::kw_only(), py::arg("opacity"), py::arg("sh_c0"));
}

}
