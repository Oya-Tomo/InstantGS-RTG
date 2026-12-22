#pragma once

#include "common/quantization.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// Pack PLY f_rest [P, 3, 15] for ShRestReader. Each channel and coefficient
// shares one exponent per block, chosen to fit the largest magnitude in int8.
inline std::vector<signed char> quantizeShRestPlanes(const float* f_rest, size_t P, size_t N) {
    std::vector<signed char> codes((size_t)kShRestRows * N, 0);
    constexpr int coefficients = kShRestValues / 3;
    for (size_t row0 = 0; row0 < N; row0 += kExponentBlockGaussians) {
        for (int j = 0; j < coefficients; ++j)
            for (int k = 0; k < 3; ++k) {
                const size_t end = std::min(P, row0 + kExponentBlockGaussians);
                const float* source = f_rest + k * coefficients + j;   // row p at p * kShRestValues
                float amax = 0.0f;
                for (size_t p = row0; p < end; ++p) amax = std::max(amax, std::fabs(source[p * kShRestValues]));
                uint32_t bits;
                std::memcpy(&bits, &amax, sizeof(bits));
                const int s = std::max(-126, (int)(bits >> 23) - ((bits & 0x7FFFFFu) <= 0x7E0000u ? 133 : 132));
                // ShRestReader loads one RG pair per vertex, then blue from the third plane.
                const bool paired = k < 2;
                signed char* channel = codes.data() + 3 * j * N + (paired ? k : k * N);
                for (size_t p = row0; p < end; ++p)
                    channel[paired ? 2 * p : p]
                        = (signed char)std::nearbyint(std::ldexp(source[p * kShRestValues], -s));
                codes[shExponentWordOffset(j, (long long)N, (long long)row0) + (size_t)kShRestValues * N + k]
                    = (signed char)s;
            }
    }
    return codes;
}
