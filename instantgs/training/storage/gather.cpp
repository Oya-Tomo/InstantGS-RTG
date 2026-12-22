#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include "training/adam.h"
#include "training/storage/storage.h"
#include "common/cuda.h"

namespace STORAGE
{
namespace
{
unsigned int commonChunkBytes(const unsigned long long* values, const int count)
{
	for (unsigned int c = 16; c > 1; c >>= 1)
		if (std::all_of(values, values + count, [c](unsigned long long v) { return v % c == 0; })) return c;
	return 1;
}

unsigned int elementChunkBytes(const void* a, const void* b, const unsigned int element_bytes)
{
	const unsigned long long values[] = {reinterpret_cast<uintptr_t>(a), reinterpret_cast<uintptr_t>(b), element_bytes};
	return commonChunkBytes(values, 3);
}

long long zeroWindowsFor(const long long bytes, const unsigned int align)
{
	return bytes > 0 ? zeroWindowCount(bytes, 16ll - align) : 0;
}

void checkFieldElements(const long long elements, const char* what)
{
	TORCH_CHECK(elements <= std::numeric_limits<int>::max(), what, ": field elements must be at most ",
		std::numeric_limits<int>::max(), ", got ", elements);
}

template <typename Plan, typename Describe, typename Launch>
void launchFieldWaves(const size_t count, const int threads, const Describe& describe, const Launch& launch)
{
	size_t base = 0;
	do
	{
		Plan plan{};
		long long blocks = 0;
		const size_t stop = std::min(count, base + std::extent<decltype(Plan::fields)>::value);
		for (size_t i = base; i < stop; ++i)
		{
			auto& field = plan.fields[plan.count++];
			const long long items = describe(field, i);
			field.block_begin = static_cast<decltype(field.block_begin)>(blocks);
			blocks += blocksFor(items, threads);
		}
		launch(plan, blocks, base == 0);
		base = stop;
	} while (base < count);
}

// Bytes per Gaussian along axis 0, or per element of each plane along axis 1.
struct StorageGeometry { long long planes, element_bytes; };
StorageGeometry storageGeometry(const at::Tensor& t, const int64_t gaussian_dim)
{
	long long element_bytes = t.element_size();
	for (int64_t k = gaussian_dim + 1; k < t.dim(); ++k) element_bytes *= t.size(k);
	return {gaussian_dim == 0 ? 1 : t.size(0), element_bytes};
}

unsigned int describeZeroGaussianRangeField(
	ZeroGaussianRangeField& f, const at::Tensor& t, const int64_t gaussian_dim, const unsigned int appended)
{
	f.dst = static_cast<unsigned char*>(t.data_ptr());
	f.gaussian_capacity = static_cast<unsigned int>(t.size(gaussian_dim));
	const auto [planes, element_bytes] = storageGeometry(t, gaussian_dim);
	f.element_bytes = static_cast<unsigned int>(element_bytes);
	const unsigned int align = elementChunkBytes(f.dst, f.dst, f.element_bytes);
	const long long windows = zeroWindowsFor(static_cast<long long>(appended) * element_bytes, align);
	const long long total = windows * planes;
	checkFieldElements(total, "zero_gaussian_range");
	f.range_windows = divisor(static_cast<unsigned int>(windows));
	f.total = static_cast<unsigned int>(total);
	return f.total;
}

unsigned int describeIndexedGaussianField(IndexedGaussianField& f, const at::Tensor& src, const at::Tensor& dst,
	const int64_t gaussian_dim, const unsigned int targets, const char* what)
{
	const int elem = static_cast<int>(src.element_size());
	f.src = static_cast<const unsigned char*>(src.data_ptr());
	f.dst = static_cast<unsigned char*>(dst.data_ptr());
	f.gaussian_dim = static_cast<int>(gaussian_dim);
	f.src_gaussians = static_cast<unsigned int>(src.size(gaussian_dim));
	f.dst_gaussians = static_cast<unsigned int>(dst.size(gaussian_dim));
	const StorageGeometry geometry = storageGeometry(src, gaussian_dim);
	f.outer = static_cast<unsigned int>(geometry.planes);
	f.element_bytes = static_cast<unsigned int>(geometry.element_bytes);
	long long total = 0;
	if (gaussian_dim == 0)
	{
		f.chunk = elementChunkBytes(f.src, f.dst, f.element_bytes);
		f.chunks_per_gaussian = divisor(f.element_bytes / f.chunk);
		total = static_cast<long long>(targets) * f.chunks_per_gaussian.d;
	}
	else
	{
		f.chunk = static_cast<unsigned int>(elem);
		f.chunks_per_gaussian = divisor(1u);
		total = static_cast<long long>(targets) * f.outer;
	}
	checkFieldElements(total, what);
	f.total = static_cast<unsigned int>(total);
	return f.total;
}

struct ShAdamGatherPair
{
	const at::Tensor *src_state, *dst_state, *src_exponents, *dst_exponents;
	bool moment_reset;
};

unsigned int describeShAdamField(MomentResetField &f, const ShAdamGatherPair &p, const unsigned int m)
{
	const at::Tensor &src_state = *p.src_state, &dst_state = *p.dst_state;
	f.src = static_cast<const unsigned char*>(src_state.data_ptr());
	f.dst = static_cast<unsigned char*>(dst_state.data_ptr());
	f.gaussian_dim = 1;
	f.src_gaussians = static_cast<unsigned int>(src_state.size(1));
	f.dst_gaussians = static_cast<unsigned int>(dst_state.size(1));
	f.outer = static_cast<unsigned int>(src_state.size(0));
	f.element_bytes = 4u;
	f.chunk = 4u;
	f.chunks_per_gaussian = divisor(1u);
	f.mode = p.moment_reset ? GatherMode::ZeroResetGaussians : GatherMode::Copy;
	f.total = wholeExponentBlocks(m);
	return f.total;
}

template <bool SH_ADAM>
void gatherGaussiansWave(const std::vector<GatherCopy>& copies, size_t begin, size_t end,
	const at::Tensor& indices, const ShRestSourceMap& sh_rest_sources,
	const ShAdamGatherPair* sh_adam, unsigned int sh_rest_coefficients, unsigned int rounding_step)
{
	const long long m64 = indices.numel();
	const unsigned int m = static_cast<unsigned int>(m64);
	do
	{
		typename GatherPlanOf<SH_ADAM>::type plan{};
		long long blocks = 0;
		const size_t stop = std::min(end, begin + kMaxFields - SH_ADAM);
		for (size_t i = begin; i < stop; ++i)
		{
			auto& field = plan.fields[plan.count++];
			const auto& [tensors, gaussian_dim, mode] = copies[i];
			describeIndexedGaussianField(field, tensors.first, tensors.second, gaussian_dim, m, "gather_gaussians");
			field.mode = mode;
			if (mode == GatherMode::ShRest)
			{
				field.total = wholeExponentBlocks(m);
				field.sh_rest_coefficients = sh_rest_coefficients;
			}
			field.block_begin = static_cast<unsigned int>(blocks);
			blocks += blocksFor(static_cast<long long>(field.total), kGatherGaussiansThreads);
		}
		if constexpr (SH_ADAM)
		{
			plan.sh_adam_field = plan.count;
			auto& field = plan.fields[plan.count++];
			const unsigned int total = describeShAdamField(field, *sh_adam, m);
			field.block_begin = static_cast<unsigned int>(blocks);
			blocks += blocksFor(static_cast<long long>(total), kGatherGaussiansThreads);
			plan.sh_adam_src_exponents = sh_adam->src_exponents->data_ptr<STORAGE::AdamExponent>();
			plan.sh_adam_dst_exponents = sh_adam->dst_exponents->data_ptr<STORAGE::AdamExponent>();
		}
		if (blocks > 0)
			gatherGaussians(plan, int64Data(indices), m, sh_rest_sources, rounding_step,
				static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
		begin = stop;
		if constexpr (SH_ADAM)
			break;
	} while (begin < end);
	if constexpr (SH_ADAM)
		if (begin < end)
			gatherGaussiansWave<false>(copies, begin, end, indices, sh_rest_sources, nullptr, sh_rest_coefficients,
				rounding_step);
}

void gatherGaussianAdamStatesWave(const std::vector<const GatherState*> &pairs, const bool moment_reset,
	const at::Tensor &gaussians, unsigned int rounding_step)
{
	if (pairs.empty())
		return;
	const long long m = gaussians.numel();
	AdamGatherPlan plan{};
	const long long warps = wholeExponentBlocks(m) / kExponentBlockGaussians;
	const long long blocks_per_pair = blocksFor(warps, kGatherAdamWarps);
	for (size_t i = 0; i < pairs.size(); ++i)
	{
		const auto& [src, dst] = pairs[i]->moments;
		const auto& [src_e, dst_e] = pairs[i]->exponents;
		const int64_t c = src.numel() / src.size(0);
		AdamGatherPair &pair = plan.fields[i];
		pair.src_words = reinterpret_cast<const std::make_unsigned_t<STORAGE::AdamElementWord>*>(src.data_ptr());
		pair.src_exponents = static_cast<const STORAGE::AdamExponent*>(src_e.data_ptr());
		pair.dst_words = reinterpret_cast<std::make_unsigned_t<STORAGE::AdamElementWord>*>(dst.data_ptr());
		pair.dst_exponents = static_cast<STORAGE::AdamExponent*>(dst_e.data_ptr());
		pair.components = static_cast<int>(c);
		pair.moment_reset = moment_reset ? 1 : 0;
		pair.block_begin = static_cast<unsigned int>(i * blocks_per_pair);
	}
	plan.count = static_cast<int>(pairs.size());
	const long long blocks = blocks_per_pair * (long long)pairs.size();
	gatherGaussianAdamStates(plan, int64Data(gaussians), static_cast<unsigned int>(m),
		rounding_step, static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

template <bool CEILING>
void launchOpacityUpdateAndZeroMoments(at::Tensor &opacity, const double value,
	const std::vector<at::Tensor> &moment_tensors, const std::vector<int64_t> &gaussian_dims, at::Tensor *slot)
{
	const long long n = opacity.numel();
	const bool has_slot = slot != nullptr && slot->numel() > 0;
	const unsigned int value_blocks = CEILING || value != 1.0
		? static_cast<unsigned int>(blocksFor(n, kOpacityUpdateThreads)) : 0u;
	launchFieldWaves<ZeroGaussianRangePlan>(moment_tensors.size(), kOpacityUpdateThreads,
		[&](ZeroGaussianRangeField& field, const size_t i) {
			return describeZeroGaussianRangeField(field, moment_tensors[i], gaussian_dims[i], static_cast<unsigned int>(n));
		}, [&](const ZeroGaussianRangePlan& plan, const long long zero_blocks, const bool first) {
			const unsigned int values = first ? value_blocks : 0u;
			const long long blocks = values + zero_blocks;
			if (blocks > 0)
				updateOpacityAndZeroMoments(CEILING, plan, values, opacity.data_ptr<STORAGE::Parameter>(),
					static_cast<float>(value), static_cast<unsigned int>(n), has_slot ? slot->data_ptr<int>() : nullptr,
					static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
		});
}
}

void ZeroTensorsCUDA(const std::vector<at::Tensor> &tensors)
{
	ZeroPlan plan{};
	plan.count = static_cast<int>(tensors.size());
	long long block_begin = 0;
	for (size_t i = 0; i < tensors.size(); ++i)
	{
		const auto &tensor = tensors[i];
		const auto words = static_cast<long long>(tensor.nbytes() / sizeof(unsigned int));
		plan.fields[i] = {static_cast<unsigned int*>(tensor.data_ptr()), words, block_begin};
		block_begin += blocksFor(zeroWindows16(reinterpret_cast<uintptr_t>(tensor.data_ptr()), words),
			kZeroTensorThreads);
	}
	if (block_begin > 0)
		zeroTensors(plan, static_cast<unsigned int>(block_begin), c10::cuda::getCurrentCUDAStream());
}

void ZeroGaussianRangeCUDA(const std::vector<at::Tensor> &tensors, const std::vector<int64_t> &gaussian_dims,
	const int64_t append_begin, const int64_t append_end)
{
	const unsigned int appended = static_cast<unsigned int>(append_end - append_begin);
	launchFieldWaves<ZeroGaussianRangePlan>(tensors.size(), kZeroGaussianRangeThreads,
		[&](ZeroGaussianRangeField& field, const size_t i) {
			return describeZeroGaussianRangeField(field, tensors[i], gaussian_dims[i], appended);
		}, [&](const ZeroGaussianRangePlan& plan, const long long blocks, bool) {
			if (blocks > 0)
				zeroGaussianRange(plan, static_cast<unsigned int>(append_begin), appended,
					static_cast<unsigned int>(blocks),
					c10::cuda::getCurrentCUDAStream());
		});
}

void GatherGaussiansMappedCUDA(const GatherArgs& gather, const at::Tensor &indices,
	const ShRestSourceMap &sh_rest_sources)
{
	at::Tensor gaussians = indices;
	if (gather.moment_reset)
	{
		gaussians = at::empty_like(indices);
		const unsigned int m = static_cast<unsigned int>(indices.numel());
		encodeMomentResetIndices(int64Data(indices), gather.moment_reset_mask.data_ptr<bool>(),
			static_cast<unsigned int>(gather.moment_reset_from), m,
			reinterpret_cast<long long*>(gaussians.data_ptr<int64_t>()),
			c10::cuda::getCurrentCUDAStream());
	}
	for (const auto& [copies, states] : gather.waves)
	{
		ShAdamGatherPair sh_adam{};
		std::vector<const GatherState*> adam_pairs;
		for (const auto& state : states)
		{
			const auto& [group, moments, exponents] = state;
			if (group == MomentGroup::Sh)
				sh_adam = {&moments.first, &moments.second, &exponents.first, &exponents.second, gather.moment_reset};
			else
				adam_pairs.push_back(&state);
		}
		if (sh_adam.src_state)
			gatherGaussiansWave<true>(copies, 0, copies.size(), gaussians, sh_rest_sources,
				&sh_adam, static_cast<unsigned int>(gather.sh_rest_coefficients), gather.rounding_step);
		else
			gatherGaussiansWave<false>(copies, 0, copies.size(), gaussians, sh_rest_sources,
				nullptr, static_cast<unsigned int>(gather.sh_rest_coefficients), gather.rounding_step);
		gatherGaussianAdamStatesWave(adam_pairs, gather.moment_reset, gaussians, gather.rounding_step);
	}
}

namespace
{
void copyStoragePlanes(const unsigned char* src, unsigned char* dst, const long long planes,
	const unsigned long long src_plane_bytes, const unsigned long long dst_plane_bytes,
	const unsigned long long copy_bytes, const unsigned long long dst_bytes)
{
	CopyStorageRangeField f{};
	f.src = src;
	f.dst = dst;
	f.src_plane_bytes = src_plane_bytes;
	f.dst_plane_bytes = dst_plane_bytes;
	f.copy_bytes = copy_bytes;
	const unsigned long long aligns[] = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(f.src)),
		static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(f.dst)), f.src_plane_bytes, f.dst_plane_bytes};
	f.chunk = commonChunkBytes(aligns, 4);
	const long long elements = static_cast<long long>((dst_bytes + f.chunk - 1) / f.chunk);
	const long long total = planes * elements;
	checkFieldElements(total, "copy_storage_range");
	f.plane_elements = divisor(static_cast<unsigned int>(elements));
	f.total = static_cast<unsigned int>(total);
	const long long blocks = blocksFor(total, kCopyStorageThreads);
	if (blocks > 0)
		copyStorageRange(f, static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}
}

void CopyStorageRangeCUDA(const at::Tensor &source, const at::Tensor &destination, const int64_t gaussian_dim,
	const int64_t elements, const bool zero_tail)
{
	const auto [planes, element_bytes] = storageGeometry(source, gaussian_dim);
	const auto src_plane_bytes = static_cast<unsigned long long>(source.size(gaussian_dim) * element_bytes);
	const auto dst_plane_bytes = static_cast<unsigned long long>(destination.size(gaussian_dim) * element_bytes);
	const auto copy_bytes = static_cast<unsigned long long>(elements * element_bytes);
	copyStoragePlanes(static_cast<const unsigned char*>(source.data_ptr()),
		static_cast<unsigned char*>(destination.data_ptr()), planes, src_plane_bytes, dst_plane_bytes, copy_bytes,
		zero_tail ? dst_plane_bytes : copy_bytes);
}

void CopyShRestBlocksCUDA(const at::Tensor &source, const at::Tensor &destination, const int64_t gaussian_count)
{
	const auto* src = static_cast<const unsigned char*>(source.data_ptr());
	auto* dst = static_cast<unsigned char*>(destination.data_ptr());
	const auto src_stride = static_cast<unsigned long long>(source.stride(0));
	const auto dst_stride = static_cast<unsigned long long>(destination.stride(0));
	const auto copied = static_cast<unsigned long long>(gaussian_count);
	copyStoragePlanes(src, dst, kShRestCoefficients, 3 * src_stride, 3 * dst_stride, 2 * copied, 2 * dst_stride);
	copyStoragePlanes(src + 2 * src_stride, dst + 2 * dst_stride, kShRestCoefficients, 3 * src_stride, 3 * dst_stride,
		copied, dst_stride);
	copyStoragePlanes(src + kShRestValues * src_stride, dst + kShRestValues * dst_stride, kShRestExponentRows,
		src_stride, dst_stride, copied, dst_stride);
}

void CompactProbeTensorsCUDA(const std::vector<at::Tensor> &sources, const std::vector<at::Tensor> &destinations,
	at::Tensor &slot, const int64_t n)
{
	const unsigned int gather_blocks = static_cast<unsigned int>(blocksFor(n, kCompactProbeThreads));
	CompactProbeTensorsPlan plan{};
	long long tail_blocks = 0;
	const long long tail_slots = destinations.front().size(0) - n;
	for (size_t i = 0; i < sources.size(); ++i)
	{
		const at::Tensor& src = sources[i];
		const at::Tensor& dst = destinations[i];
		auto& field = plan.fields[i];
		const long long element_bytes = dst.numel() / dst.size(0) * dst.element_size();
		field.src = static_cast<const unsigned char*>(src.data_ptr());
		field.dst = static_cast<unsigned char*>(dst.data_ptr());
		field.element_bytes = static_cast<unsigned int>(element_bytes);
		field.chunk = elementChunkBytes(field.src, field.dst, field.element_bytes);
		const auto tail = reinterpret_cast<uintptr_t>(field.dst) + static_cast<uintptr_t>(n * element_bytes);
		const unsigned long long tail_align[] = {static_cast<unsigned long long>(tail)};
		const auto windows = zeroWindowsFor(tail_slots * element_bytes, commonChunkBytes(tail_align, 1));
		checkFieldElements(windows, "compact_probe_tensors");
		field.total = static_cast<unsigned int>(windows);
		field.block_begin = static_cast<unsigned int>(tail_blocks);
		tail_blocks += blocksFor(windows, kCompactProbeThreads);
	}
	plan.count = sources.size();
	const long long blocks = gather_blocks + tail_blocks;
	compactProbeTensors(plan, slot.data_ptr<int>(), static_cast<unsigned int>(n),
		static_cast<unsigned int>(tail_slots), gather_blocks,
		static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

void DecayOpacityCUDA(at::Tensor &opacity, const double decay, const std::vector<at::Tensor> &moment_tensors,
	const std::vector<int64_t> &gaussian_dims)
{
	launchOpacityUpdateAndZeroMoments<false>(opacity, decay, moment_tensors, gaussian_dims, nullptr);
}

void ResetOpacityCUDA(at::Tensor &opacity, const double ceiling,
	const std::vector<at::Tensor> &moment_tensors, const std::vector<int64_t> &gaussian_dims, at::Tensor &slot)
{
	launchOpacityUpdateAndZeroMoments<true>(opacity, ceiling, moment_tensors, gaussian_dims, &slot);
}

void AssignProbeSlotsCUDA(at::Tensor &slots, const int64_t first)
{
	const int64_t count = slots.numel();
	assignProbeSlots(slots.data_ptr<int>(), static_cast<int>(first), static_cast<unsigned int>(count),
		c10::cuda::getCurrentCUDAStream());
}

InitialAttributes CreateFromPcdCUDA(
	const at::Tensor &colors, const at::Tensor &dist2, const double min_dist2, const double opacity,
	const double sh_c0)
{
	const int64_t n = dist2.numel();
	const int64_t gaussian_count = wholeExponentBlocks(n);
	const auto options = colors.options().dtype(kParamDtype);
	at::Tensor features_dc = at::empty({3, gaussian_count}, options);
	at::Tensor sh_rest = at::empty({kShRestRows, gaussian_count}, options.dtype(at::kChar));
	at::Tensor scales = at::empty({n, 3}, options);
	at::Tensor rots = at::empty({n, 4}, options);
	at::Tensor opacity_logits = at::empty({n, 1}, options);
	createFromPcd(colors.data_ptr<float>(), dist2.data_ptr<float>(), static_cast<unsigned int>(n),
		static_cast<unsigned int>(gaussian_count), static_cast<float>(min_dist2), static_cast<float>(opacity),
		1.0f / static_cast<float>(sh_c0), features_dc.data_ptr<float>(), sh_rest.data_ptr<int8_t>(),
		scales.data_ptr<float>(), rots.data_ptr<float>(), opacity_logits.data_ptr<float>(),
		c10::cuda::getCurrentCUDAStream());
	return {features_dc, sh_rest, scales, rots, opacity_logits};
}

void AppendBboxFacesCUDA(at::Tensor &xyz, at::Tensor &features_dc, at::Tensor &sh_rest,
	at::Tensor &scaling, at::Tensor &rotation, at::Tensor &opacity, const int64_t start,
	const std::vector<double> &low, const std::vector<double> &high, const int64_t grid, const double opacity_value)
{
	const int64_t capacity = xyz.size(0);
	const int64_t end = wholeExponentBlocks(start + bboxFaceCells(grid));
	BboxFaceGaussians gaussians{xyz.data_ptr<float>(), features_dc.data_ptr<float>(), sh_rest.data_ptr<int8_t>(),
		scaling.data_ptr<float>(), rotation.data_ptr<float>(), opacity.data_ptr<float>(), capacity, start, end,
		wholeExponentBlocks(start)};
	const auto bound = [](const std::vector<double> &v) {
		return make_float3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])); };
	appendBboxFaces(gaussians, bound(low), bound(high), static_cast<int>(grid), static_cast<float>(opacity_value),
		c10::cuda::getCurrentCUDAStream());
}

ScratchKey scratchKey(std::vector<int64_t> shape, at::ScalarType dtype, int64_t dim, StorageTensor state_tensor)
{
	shape.erase(shape.begin() + dim);
	return {std::move(shape), dtype, dim, state_tensor};
}

ScratchKey scratchKey(const at::Tensor& tensor, int64_t dim, StorageTensor state_tensor)
{
	return scratchKey(tensor.sizes().vec(), tensor.scalar_type(), dim, state_tensor);
}

namespace
{
at::Tensor zerosLike(const at::Tensor& source)
{
	const auto zeros = at::empty(source.sizes(), source.options());
	ZeroTensorsCUDA({zeros});
	return zeros;
}

at::Tensor storageScratch(const ScratchTensors& scratch, const ScratchKey& key, const at::Tensor& source, int64_t dim)
{
	const auto buffer = scratch.find(key);
	if (buffer != scratch.end() && buffer->second.size(dim) >= source.size(dim))
		return buffer->second;
	return dim == 1 ? zerosLike(source) : at::empty(source.sizes(), source.options());
}
}

PreparedGather prepareGather(const instantgs::TrainingStorage& storage, const GatherRequest& request,
	const bool reblock_only)
{
	std::vector<GatherWave> waves(request.waves);
	PreparedGather plan;
	plan.rotation.reserve(request.groups->size());
	for (const auto& [scratch_key, tensors] : *request.groups)
	{
		GatherRotation rotation{scratch_key, {}, {}};
		size_t wave_index = 0;
		at::Tensor previous;
		for (const auto& slot : tensors)
		{
			auto& wave = waves[wave_index++];
			const auto* mode = std::get_if<GatherMode>(&slot.field);
			if (reblock_only && mode && (*mode == GatherMode::Copy || *mode == GatherMode::ZeroResetGaussians))
				continue;
			const auto& tensor = storage.tensors[slot.tensor];
			auto source = tensor;
			if (!previous.defined())
			{
				rotation.first = storageScratch(storage.scratch, scratch_key, source, slot.gaussian_dim);
				previous = rotation.first;
				rotation.tensors.reserve(tensors.size());
			}
			auto destination = previous;
			if (mode)
			{
				const auto copy_mode = request.moment_reset || *mode == GatherMode::ShRest ? *mode : GatherMode::Copy;
				wave.copies.push_back({{std::move(source), std::move(destination)}, slot.gaussian_dim, copy_mode});
			}
			else if (!request.skip_moments)
			{
				const auto& [group, moments] = std::get<GatherAdamField>(slot.field);
				if (group == MomentGroup::Sh && moments)
				{
					source = source.slice(0, 0, ADAM::sh_rest::statePlanes(request.adam_coefficients));
					destination = destination.slice(0, 0, ADAM::sh_rest::statePlanes(request.adam_coefficients));
				}
				auto state = std::find_if(wave.states.begin(), wave.states.end(),
					[&](const GatherState& entry) { return entry.group == group; });
				auto& pair = state == wave.states.end() ? wave.states.emplace_back(GatherState{group, {}, {}}) : *state;
				auto& pair_tensors = moments ? pair.moments : pair.exponents;
				pair_tensors = {std::move(source), std::move(destination)};
			}
			rotation.tensors.push_back({slot.tensor, tensor});
			previous = tensor;
		}
		if (!rotation.tensors.empty())
			plan.rotation.push_back(std::move(rotation));
	}
	plan.args = {.waves = std::move(waves), .sh_rest_coefficients = request.parameter_coefficients,
		.rounding_step = request.rounding_step, .moment_reset = request.moment_reset,
		.moment_reset_mask = request.moment_reset_mask,
		.moment_reset_from = request.moment_reset_from};
	return plan;
}

void gatherGaussians(instantgs::TrainingStorage& storage, PreparedGather gather, const at::Tensor& indices,
	const ShRestSourceMap& sh_rest_sources)
{
	GatherGaussiansMappedCUDA(gather.args, indices, sh_rest_sources);
	for (const auto& [key, first, tensors] : gather.rotation)
	{
		auto previous = first;
		for (const auto& [slot, source] : tensors)
		{
			storage.tensors[slot] = std::move(previous);
			previous = source;
		}
		storage.scratch[key] = std::move(previous);
	}
}

void compactProbeTensors(instantgs::TrainingStorage& storage, int64_t gaussian_count)
{
	std::vector<const StorageView*> compacted;
	std::vector<at::Tensor> sources, destinations;
	for (const auto& binding : storage.bindings)
	{
		if (!probeSlotIndexed(binding.tensor))
			continue;
		const auto& tensor = storage.tensors[binding.tensor];
		compacted.push_back(&binding);
		sources.push_back(tensor);
		destinations.push_back(at::empty_like(tensor));
	}
	CompactProbeTensorsCUDA(sources, destinations, storage.tensors[kProbeSlot], gaussian_count);
	for (size_t i = 0; i < compacted.size(); ++i)
	{
		const auto& binding = *compacted[i];
		storage.tensors[binding.tensor] = destinations[i];
		binding.view.set_(destinations[i].slice(0, 0, gaussian_count));
	}
}

}
