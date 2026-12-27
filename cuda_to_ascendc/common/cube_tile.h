#pragma once
#include "kernel_operator.h"

// 910B，两个操作数均为 16 位。08 Step B 和 09 的两个 GEMM 共享显式 Cube 数据通路。
namespace lesson {
using namespace AscendC;

template<class T, int M, int N, int K, bool WithBias>
class CubeTile {
    static_assert(M % 16 == 0 && N % 16 == 0 && K % 16 == 0);
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(a1_, 1, M * K * sizeof(T));
        pipe.InitBuffer(b1_, 1, K * N * sizeof(T));
        pipe.InitBuffer(a2_, 1, M * K * sizeof(T));
        pipe.InitBuffer(b2_, 1, K * N * sizeof(T));
        pipe.InitBuffer(co1_, 1, M * N * sizeof(float));
        if constexpr (WithBias) {
            pipe.InitBuffer(c1_, 1, N * sizeof(float));
            pipe.InitBuffer(c2_, 1, N * sizeof(float));
        }
    }

    // 输入 GM 视图已经偏移至当前输出块。depth 是完整 K 维，K 是一次 Mmad 的长度。
    // B 为 [depth, ldb]，转置时直接读取 [N, ldb]，无需在 GM 中生成 K^T。
    __aicore__ inline void Run(GlobalTensor<T> a, GlobalTensor<T> b, GlobalTensor<float> c,
                              uint32_t depth, uint32_t lda, uint32_t ldb, uint32_t ldc,
                              bool transposeB, GlobalTensor<float> bias)
    {
        auto acc = co1_.AllocTensor<float>();
        if constexpr (WithBias) LoadBias(bias);
        for (uint32_t k = 0; k < depth; k += K) {
            auto a1 = a1_.AllocTensor<T>();
            auto b1 = b1_.AllocTensor<T>();
            Pack(a1, a[k], M, K, lda);
            if (transposeB) Pack(b1, b[k], N, K, ldb);
            else Pack(b1, b[k * ldb], K, N, ldb);
            a1_.EnQue(a1);
            b1_.EnQue(b1);
            a1 = a1_.DeQue<T>();
            b1 = b1_.DeQue<T>();
            auto a2 = a2_.AllocTensor<T>();
            auto b2 = b2_.AllocTensor<T>();
            // L1 NZ -> L0A ZZ 和 L0B ZN。起始偏移以元素计，srcStride 以分形计。
            Reorder(a2, a1, M / 16, K / 16, false);
            if (transposeB) {
                // B 在 GM 已按 [N,K] 存放，NZ 排布正好是 [K1,N1,N0,K0]。
                LoadData2DParams p;
                p.repeatTimes = (K / 16) * (N / 16);
                p.srcStride = 1;
                p.dstGap = 0;
                p.ifTranspose = false;
                LoadData(b2, b1, p);
            } else {
                Reorder(b2, b1, K / 16, N / 16, true);
            }
            a2_.EnQue(a2);
            b2_.EnQue(b2);
            a1_.FreeTensor(a1);
            b1_.FreeTensor(b1);

            a2 = a2_.DeQue<T>();
            b2 = b2_.DeQue<T>();
            MmadParams p;
            p.m = M;
            p.n = N;
            p.k = K;
            p.cmatrixInitVal = (k == 0 && !WithBias);
            if constexpr (WithBias) {
                if (k == 0) {
                    auto bt = c2_.DeQue<float>();
                    Mmad(acc, a2, b2, bt, p);  // 首块只加一次 bias
                    c2_.FreeTensor(bt);
                } else {
                    Mmad(acc, a2, b2, p);      // 保留 L0C 的部分和
                }
            } else {
                Mmad(acc, a2, b2, p);
            }
            a2_.FreeTensor(a2);
            b2_.FreeTensor(b2);
        }
        co1_.EnQue(acc);
        acc = co1_.DeQue<float>();
        FixpipeParamsV220 fix;
        fix.mSize = M;
        fix.nSize = N;
        fix.srcStride = M;
        fix.dstStride = ldc;
        fix.ndNum = 1;
        fix.srcNdStride = 0;
        fix.dstNdStride = 0;
        Fixpipe(c, acc, fix);
        co1_.FreeTensor(acc);
    }

private:
    __aicore__ inline void Pack(LocalTensor<T> dst, GlobalTensor<T> src, uint16_t rows,
                               uint16_t cols, uint16_t stride)
    {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = cols;
        p.srcDValue = stride;
        p.dstNzC0Stride = rows;
        p.dstNzNStride = 1;
        p.srcNdMatrixStride = 0;
        p.dstNzMatrixStride = 0;
        DataCopy(dst, src, p);
    }

    __aicore__ inline void Reorder(LocalTensor<T> dst, LocalTensor<T> src, uint16_t rows16,
                                  uint16_t cols16, bool transpose)
    {
        LoadData2DParams p;
        p.srcStride = rows16;
        p.repeatTimes = cols16;
        p.dstGap = 0;
        p.ifTranspose = transpose;
        for (uint32_t i = 0; i < rows16; ++i)
            LoadData(dst[i * cols16 * 256], src[i * 256], p);
    }

    __aicore__ inline void LoadBias(GlobalTensor<float> bias)
    {
        auto l1 = c1_.AllocTensor<float>();
        DataCopy(l1, bias, N);
        c1_.EnQue(l1);
        l1 = c1_.DeQue<float>();
        auto bt = c2_.AllocTensor<float>();
        DataCopyParams p{1, static_cast<uint16_t>(N * sizeof(float) / 64), 0, 0};
        DataCopy(bt, l1, p);  // C1 -> C2 的 blockLen 单位是 64 B
        c2_.EnQue(bt);
        c1_.FreeTensor(l1);
    }

    TQue<TPosition::A1, 1> a1_;
    TQue<TPosition::B1, 1> b1_;
    TQue<TPosition::A2, 1> a2_;
    TQue<TPosition::B2, 1> b2_;
    TQue<TPosition::CO1, 1> co1_;
    TQue<TPosition::C1, 1> c1_;
    TQue<TPosition::C2, 1> c2_;
};
} // namespace lesson
