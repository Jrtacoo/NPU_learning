#pragma once
#include "host_utils.h"
#include <cstring>

namespace lesson {
template<class T>
inline void Upload(const demo::DeviceBuffer& buffer, const std::vector<T>& src)
{
    if (src.size() * sizeof(T) != buffer.bytes) throw std::runtime_error("H2D size mismatch");
    ACL_CHECK(aclrtMemcpy(buffer.data, buffer.bytes, src.data(), buffer.bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

// 用确定性的二进制小数构造样例。量化后回写 Host，CPU 参考使用相同的输入。
inline std::vector<float> Values(uint32_t count, uint32_t seed)
{
    std::vector<float> v(count);
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (static_cast<int>(seed >> 24) - 128) / 128.0f;
    }
    return v;
}

inline void Upload16(const demo::DeviceBuffer& dst, std::vector<float>& input, bool bf16 = false)
{
    std::vector<uint16_t> raw(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &input[i], sizeof(u));
            raw[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            u = static_cast<uint32_t>(raw[i]) << 16;
            std::memcpy(&input[i], &u, sizeof(u));
        } else {
            const aclFloat16 h = aclFloatToFloat16(input[i]);
            static_assert(sizeof(h) == sizeof(uint16_t));
            std::memcpy(&raw[i], &h, sizeof(h));
            input[i] = aclFloat16ToFloat(h);
        }
    }
    Upload(dst, raw);
}

// 无分块、无页表的单查询参考。K/V 是按时间排列的连续 [length,D]。
inline void ReferenceRow(const float* q, const float* k, const float* v, float* y,
                         uint32_t length, uint32_t dim)
{
    std::vector<double> scores(length);
    for (uint32_t i = 0; i < length; ++i) {
        double dot = 0;
        for (uint32_t j = 0; j < dim; ++j) dot += double(q[j]) * k[i * dim + j];
        scores[i] = dot / std::sqrt(double(dim));
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (double& x : scores) {
        x = std::exp(x - maximum);
        sum += x;
    }
    for (uint32_t j = 0; j < dim; ++j) {
        double acc = 0;
        for (uint32_t i = 0; i < length; ++i) acc += scores[i] * v[i * dim + j];
        y[j] = static_cast<float>(acc / sum);
    }
}
} // namespace lesson
