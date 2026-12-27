# 从分块矩阵乘到 Prefill 和 Decode

这三例以 910B（`dav-2201`）为目标，分别演示矩阵乘、混合核协作和分页访存。三个程序各自准备输入与 CPU 参考值，便于单独调试。09 的输出没有直接接入 10 的缓存。

```bash
cd /home/ma-user/work/NPU_learning/cuda_to_ascendc
bash build_and_run.sh matmul_bias
bash build_and_run.sh flash_prefill
bash build_and_run.sh paged_decode
```

无 NPU 时可以运行 `python tests/check_layouts.py`。它只需要 Python 标准库，检查索引和流水依赖模型。真实硬件的编译、同步和数值结果见[验收记录](VALIDATION.md)。

## 08 · 同一个 GEMM，两种实现

打开 [matmul_bias.asc](08_matmul/matmul_bias.asc)，先看 `CheckGemm`。A、B 都按行连续存放，分别为 `[256,128]` 和 `[128,384]`。输入精度一起切换为 FP16 或 BF16，累加、Bias 和输出均为 FP32。

```text
C[m,n] = bias[n] + Σ A[m,k] * B[k,n]
```

每次启动前用 NaN 填充输出。CPU 先按实际输入类型舍入，再用 double 累加。对同一份数据做 2 种高阶迭代和 4 种底层分块或排布的比较。

### Step A · 从 Host Tiling 追到核内迭代

1. `MakePlan` 通过 `matmul_tiling::MultiCoreMatmulTiling` 描述 GM 中的 ND 格式、原始形状、Bias 和基础分块。观察返回的 `singleCoreM/N` 与 `baseM/N/K`。前者划分一次逻辑任务负责的输出矩形，后者决定内部矩阵块大小。
2. `SetDim(2)` 为高阶 Matmul 配置两个客户端，启动一个 1:2 MIX 组。依据返回的 `usedCoreNum` 选择有效客户端。Host 按 `GetLibApiWorkSpaceSize()` 申请系统空间，传入带 `__kfc_workspace__` 的参数。设备端用 `REGIST_MATMUL_OBJ` 注册对象。工程为此额外链接 `register`、`m` 和 `dl`。
3. 设本核输出从第 m 行第 n 列开始，则 A、B、Bias、C 的元素偏移分别为 `m*K`、`n`、`n`、`m*N+n`。调用 `SetOrgShape` 保留原始行跨度，`SetTail` 限定本核有效范围。当前只接受沿 M/N 划分的方案。
4. `IterateAll(y)` 输出本核完整矩形。循环 `Iterate()` 可逐块调用 `GetTensorC(y)`，默认非连续写模式会计算内部偏移，调用者始终传本核的同一个基地址。

可对照官方 [normal_matmul](https://gitcode.com/cann/asc-devkit/tree/v8.5.0/examples/00_introduction/02_matmul/normal_matmul) 和 [matmul_leakyrelu](https://gitcode.com/cann/asc-devkit/tree/v8.5.0/examples/00_introduction/03_matmulleakyrelu) 示例。

### Step B · 手动追踪一个输出块

看 [cube_tile.h](common/cube_tile.h) 的 `Run`。一个纯 Cube 任务循环领取若干个输出块，每块独立沿 K 轴累加。示例的 M、N、K 须分别为对应块长的整数倍，分组 Swizzle 还要求 M 方向的块数为偶数。

```text
A (GM ND) ─→ A1 (L1 NZ) ─→ A2 (L0A ZZ) ─┐
B (GM ND) ─→ B1 (L1 NZ) ─→ B2 (L0B ZN) ─┼→ Mmad → CO1 (L0C FP32) → Fixpipe → C (GM ND)
bias (GM) ─→ C1 (L1)    ─→ C2 (BT)      ─┘ 仅首个 K 块
```

- **GM → L1**。对 16 位矩阵，把连续的 16 列作为一组。设紧密分块有 R 行，则 `(r,c)` 在 L1 中的元素偏移是 `((c/16)*R+r)*16+c%16`，其中除法取整。例子中 R 为 64 时，`(0,16)` 的偏移为 1024。GM 中的行跨度仍由原矩阵给出。
- **L1 → L0**。`LoadData` 每次以 16×16 分形为单位。A 跳读列组，B 还需要块内转置。09 计算 QKᵀ 时，K 本来就按 `[token,D]` 存放。搬入 NZ 后顺序已符合转置右矩阵的 L0B 需求，因此可以连续加载。
- **L0C → GM**。首轮用 C2 中的 Bias 初始化。后续各轮令 `cmatrixInitVal=false` 复用 L0C 部分和。所有 K 块完成后只写回一次。Fixpipe 的 `srcStride` 取输出块高度，`dstStride` 取完整矩阵的列数。

以下是底层实现每次加载的缓冲大小，A1 与 A2 各占一份 A，B1 与 B2 各占一份 B。表中省略 Bias 和管理开销。

| baseM × baseN × baseK | 每份 A | 每份 B | L0C | K=128 的 Mmad 次数/输出块 |
|---|---:|---:|---:|---:|
| 64 × 64 × 64 | 8 KiB | 8 KiB | 16 KiB | 2 |
| 32 × 64 × 32 | 2 KiB | 4 KiB | 8 KiB | 4 |
| 64 × 128 × 32 | 4 KiB | 8 KiB | 32 KiB | 4 |

增大 baseM 让相同的 B 元素服务更多行，增大 baseN 让 A 元素服务更多列。增大 baseK 会减少循环和搬运指令数，也会占用更多 L1 和 L0A/B。当前手写路径每轮搬一对块，L0C 跨 K 轮保留。进阶实验可把多个 K 块提前放进 L1，再分批送入 L0。

### Swizzle 与 L2 实验

以两行三列输出块为例，格中数字是逻辑任务顺序。左侧行优先，右侧每两行分组。

```text
0 1 2       0 2 4
3 4 5       1 3 5
```

相邻任务从共享 A 行块变为更容易共享 B 列块。实际调度、其他任务和缓存容量都会影响命中率。

```bash
bash build_and_run.sh matmul_bias profile
```

常规验证通过后，脚本用 [msprof 的 L2Cache 指标](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/devaids/profiling/atlasprofiling_16_0011.html) 分别采集两次。固定 FP16、M=N=4096、K=2048、64³ 分块、相同核数和输入，只改变排布。每次预热 5 次、计时 10 次，末尾按每个输出块抽查一个元素。在 `profiler_output/matmul_*/{row,grouped}/` 下的 `op_summary_*.csv` 中对比同一核函数计时段的 L2 读命中率和任务耗时，另看程序输出的 Host 墙钟时间。不要把命中率升高直接换算成加速比。

## 09 · 1 AIC + 2 AIV 的 FlashAttention Prefill

打开 [flash_prefill.asc](09_flash_prefill/flash_prefill.asc)。输入为连续的 `[heads,S,64]` FP16 Q、K、V，batch 固定为 1，输出为 FP32。每个 1:2 组负责 64 行 Q，两个 AIV 各处理 32 行。S 须为 64 的倍数，`heads*S/64` 不能超过可用组数。示例测两个头、S 为 64/128/192/320，分别开启和关闭因果掩码。没有 dropout、反向传播或变长尾块。

**从 05 的 m 和 l 加上分子 acc**。每次只处理当前 K/V 块。令 s 为经过缩放和可见性筛选的分数，旧状态的三个量按同一个新最大值更新。

```text
s     = Q @ Kᵀ / 8
m'    = max(m, max(s))
alpha = exp(m - m')          首块直接取 0
P     = exp(s - m')
l'    = alpha * l + sum(P)
acc'  = alpha * acc + P @ V
Y     = acc / l              只在最后归一化
```

- **AIC** 用 08 的基础指令路径执行 QKᵀ 和 PV，输出均为 FP32。高阶 Matmul 内部也可能使用跨核标志，因此 09 使用独立的手写 Cube 路径。
- **AIV** 用 [OnlineRow](common/online_row.h) 在 FP32 中更新最大值、指数和，保留两份 alpha。分母在转换前求和，供第二次矩阵乘的 P 转为 FP16，存在量化误差。因果模式跳过未来整块，对角块只处理各行的可见前缀，剩余权重清零。
- **GM 中转**。每组给 scores、P、PV 各留两块 64×64 缓冲，总量为 `2*64*64*(4+2+4) = 81920 B`。m、l、alpha 和累积分子留在 AIV 侧。无需把整个 S×S 矩阵写回 GM。

当有 3 个 KV 块时，各条流水的逻辑次序如下。实际重叠取决于指令耗时。

```text
AIC       QK0 → QK1 → PV0 → QK2 → PV1 → PV2
每个 AIV   P0  → P1  → 合0 → P2  → 合1 → 合2
```

| 信号 ID | 发送方 | 接收方与条件 |
|---|---|---|
| 0、1 | AIC 的 PIPE_FIX 完成 QK | 两个 AIV 可读分数 |
| 2、3 | AIV 的 PIPE_MTE3 写入 P | 两个 AIV 都提交后，AIC 可读 P |
| 4、5 | AIC 的 PIPE_FIX 完成 PV | 两个 AIV 可将该块合入分子 |

每组 ID 由 `i % 2` 选槽。[CrossCoreSetFlag 模式 2](https://www.hiascend.com/doc_center/source/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0273.html) 负责组内 AIC 和两个 AIV 之间的依赖。观察第 2 块复用第 0 块的槽位时，AIC 已等到 P0，两个 AIV 在写 P2 前都已经合入 PV0。末轮只消费最后一块 PV，防止漏掉最后一项。

## 10 · 方向 A，PagedAttention Decode

打开 [paged_decode.asc](10_paged_decode/paged_decode.asc)。每个请求只有一条新 query，按 `(batch, queryHead)` 分配 AIV 任务。程序使用 FP32，缓存为只读，默认已包含本次可见的全部 token。这里重点观察地址和尾页，未实现 KV 写入或分页分配器。

| 数据 | 形状 |
|---|---|
| Q 和输出 | `[B,Hq,64]` |
| K、V 页池 | `[physicalPages,Hkv,16,64]` |
| block_tables | `[B,maxPages]`，元素为物理页号 |
| lengths | `[B]`，每个有效长度至少为 1 |

假设请求 b 需要读第 17 个 token（下标 16），先查 `block_tables[b,1]` 得到物理页号 p，再用 `kvHead = queryHead / (Hq/Hkv)` 选择 KV 头，起点是 `(p*Hkv + kvHead)*16*64`。同一页内的所有有效行可连续搬运。最后一页按剩余长度搬，未用的页表槽和无效 token 不参与计算。

每页先算 QK 点积，再按 09 的在线更新累积 P 和 V 的加权和。测试把同一批逻辑 KV 分别放到连续页和打散页，空位放入大干扰值，CPU 参考直接读取分页前的逻辑序列。上下文长度覆盖 1、15、16、17、31、48、65、129，头数覆盖 MHA 4:4、GQA 8:2 和 MQA 8:1。传入自定义页表时，应在 Host 验证有效页号范围、有效长度以及 Hq 是否为 Hkv 的整数倍。
