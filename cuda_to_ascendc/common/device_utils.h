#pragma once
#include "kernel_operator.h"

// GetValue 走 Scalar 流水，ReduceSum/ReduceMax 走 Vector 流水。
// PIPE_V 只能解决 Vector 内部依赖；Vector -> Scalar 要使用 V_S 事件。
template<AscendC::HardEvent event>
__aicore__ inline void SyncPipelines(AscendC::TPipe& pipe)
{
    const auto id = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}
