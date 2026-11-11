#pragma once

#include "acl/acl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace demo {
inline void CheckAcl(aclError code, const char* expr, const char* file, int line)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(expr) + " failed, ACL code=" +
            std::to_string(code) + " at " + file + ":" + std::to_string(line));
    }
}
#define ACL_CHECK(expr) ::demo::CheckAcl((expr), #expr, __FILE__, __LINE__)

// 声明顺序：先 Runtime，再 DeviceBuffer；析构时先释放内存，再释放运行时。
class Runtime {
public:
    aclrtStream stream = nullptr;
    Runtime()
    {
        if (const char* value = std::getenv("DEVICE_ID")) {
            size_t used = 0;
            device_ = std::stoi(value, &used);
            if (used != std::string(value).size() || device_ < 0)
                throw std::runtime_error("DEVICE_ID must be a nonnegative integer");
        }
        ACL_CHECK(aclInit(nullptr));
        try {
            ACL_CHECK(aclrtSetDevice(device_));
            selected_ = true;
            ACL_CHECK(aclrtCreateStream(&stream));
        } catch (...) {
            if (selected_) aclrtResetDevice(device_);
            aclFinalize();
            throw;
        }
    }
    ~Runtime()
    {
        if (stream) { aclrtSynchronizeStream(stream); aclrtDestroyStream(stream); }
        if (selected_) aclrtResetDevice(device_);
        aclFinalize();
    }
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
private:
    int32_t device_ = 0;  // 容器内的逻辑设备号，不是宿主机物理卡号。
    bool selected_ = false;
};

class DeviceBuffer {
public:
    uint8_t* data = nullptr;
    const size_t bytes;
    explicit DeviceBuffer(size_t size) : bytes(size)
    {
        ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&data), bytes,
                              ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~DeviceBuffer() { if (data) aclrtFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void Upload(const std::vector<float>& values)
    {
        if (values.size() * sizeof(float) != bytes)
            throw std::runtime_error("Upload size mismatch");
        ACL_CHECK(aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    std::vector<float> Download() const
    {
        std::vector<float> values(bytes / sizeof(float));
        ACL_CHECK(aclrtMemcpy(values.data(), bytes, data, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        return values;
    }
};

constexpr uint32_t kBlocks = 8;
constexpr uint32_t kTile = 1024;
inline uint32_t PaddedLength(uint32_t n) { return ((n + kTile - 1) / kTile) * kTile; }
inline std::vector<float> Input(uint32_t n, uint32_t padded)
{
    std::vector<float> values(padded, 0.0f);
    for (uint32_t i = 0; i < n; ++i)
        values[i] = static_cast<float>(static_cast<int>((i * 17u) % 101u) - 50) / 16.0f;
    return values;
}

inline bool Verify(const char* name, const std::vector<float>& actual,
                   const std::vector<float>& expected, uint32_t count,
                   double atol = 2e-5, double rtol = 2e-5)
{
    if (actual.size() < count || expected.size() < count)
        throw std::runtime_error("Verify size mismatch");
    uint32_t failures = 0;
    double maxError = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        const double a = actual[i], e = expected[i];
        const double error = std::abs(a - e);
        if (std::isfinite(error)) maxError = std::max(maxError, error);
        if (!std::isfinite(a) || !std::isfinite(e) || error > atol + rtol * std::abs(e)) {
            if (failures < 3) std::printf("  mismatch[%u]: got=%g expected=%g\n", i, a, e);
            ++failures;
        }
    }
    std::printf("%s: %s, count=%u, max_abs_error=%.8g, failures=%u\n",
                name, failures ? "FAIL" : "PASS", count, maxError, failures);
    return failures == 0;
}

// Host 墙钟计时：包含 launch 和最后的同步，不含 H2D/D2H；不是纯设备执行时间。
template<class Launch>
double Benchmark(aclrtStream stream, Launch launch, int iterations = 50)
{
    for (int i = 0; i < 5; ++i) launch();
    ACL_CHECK(aclrtSynchronizeStream(stream));
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) launch();
    ACL_CHECK(aclrtSynchronizeStream(stream));
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count() / iterations;
}
} // namespace demo
