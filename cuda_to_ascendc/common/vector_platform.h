#pragma once
#include "host_utils.h"
#include "tiling/platform/platform_ascendc.h"

namespace demo {
// 创建 Runtime、选中设备后再查询平台。调用方只需提供独立任务数和每核 UB 预算。
struct VectorPlatform {
    uint32_t cores;
    uint64_t ubBytes = 0;

    VectorPlatform()
    {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (!platform) throw std::runtime_error("Cannot query the Ascend platform");
        cores = platform->GetCoreNumAiv();
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
        if (!cores || !ubBytes) throw std::runtime_error("Invalid AIV count or UB capacity");
        std::printf("AIV=%u, UB/core=%llu bytes\n", cores, static_cast<unsigned long long>(ubBytes));
    }

    uint32_t Blocks(uint32_t tasks, uint64_t dataBytes) const
    {
        // 留出管理和对齐余量。超出预算的形状必须重新分块。
        if (!tasks || dataBytes + 4096 > ubBytes)
            throw std::runtime_error("Empty task or per-core UB budget exceeded");
        return std::min(cores, tasks);
    }
};
} // namespace demo
