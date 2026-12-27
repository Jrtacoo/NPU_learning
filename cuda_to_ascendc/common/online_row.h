#pragma once
#include "device_utils.h"

namespace lesson {
using namespace AscendC;

__aicore__ inline float ScalarResult(TPipe& pipe, LocalTensor<float> result)
{
    SyncPipelines<HardEvent::V_S>(pipe);
    const float x = result.GetValue(0);
    SyncPipelines<HardEvent::S_V>(pipe);
    return x;
}

// scores 已经乘过 1/sqrt(D)。原地生成未归一化权重，返回缩放旧分子的 alpha。
// count 必须大于 0。局部最大值上升时，分子和分母都必须换到新基准。
__aicore__ inline float OnlineRow(TPipe& pipe, LocalTensor<float> scores, uint32_t count,
                                  LocalTensor<float> work, LocalTensor<float> result,
                                  bool first, float& maximum, float& sum)
{
    ReduceMax(result, scores, work, count, false);
    const float peak = ScalarResult(pipe, result);
    float alpha = 1.0f;
    if (first) {
        maximum = peak;
        sum = 0.0f;
        alpha = 0.0f;
    } else if (peak > maximum) {
        Duplicate(result, maximum - peak, 8);
        PipeBarrier<PIPE_V>();
        Exp(result, result, 8);
        alpha = ScalarResult(pipe, result);
        maximum = peak;
    }
    Adds(scores, scores, -maximum, count);
    PipeBarrier<PIPE_V>();
    Exp(scores, scores, count);
    PipeBarrier<PIPE_V>();
    ReduceSum(result, scores, work, count);
    sum = sum * alpha + ScalarResult(pipe, result);
    return alpha;
}
} // namespace lesson
