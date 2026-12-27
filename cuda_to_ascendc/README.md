# 从 CUDA 到 Ascend C：十个算子直调示例

前四例对照 [Jrtacoo/cuda_example](https://github.com/Jrtacoo/cuda_example) 的练习。阶段 1（05～07）在此基础上练习长行在线归约、残差融合和旋转位置编码。

**[阶段 2～4 学习笔记](CUBE_AND_ATTENTION.md)** 从 08 的高阶 Matmul 和手写 Cube 分块出发，沿着 09 的混合核 Prefill 到 10 的分页 KV Decode，练习一次完整的注意力计算过程。

目标环境：单卡 `ascend-snt9b1`、aarch64、CANN 8.5.2、PyTorch 2.7.1，JupyterLab 终端工作目录 `/home/ma-user/work`。示例采用独立 `.asc` 可执行程序，不依赖 PyTorch 扩展，也不需要安装算子包。

**验证状态** 见 [VALIDATION.md](VALIDATION.md)。当前已做 CPU 侧检查，尚待目标机验证 CANN 8.5.2 编译、设备正确性和性能。各程序默认将 NPU 输出与 CPU 参考值比较，失败时返回非零退出码。

## 1. 建议阅读顺序

| 文件 | 对应 CUDA 示例或前置练习 | 学习重点 |
| --- | --- | --- |
| `01_vector_affine/vector_affine.asc` | `demos/cuda_demo.cu` | `x=x*0.999+1.0001`；多核分块、GM/UB、TQue、向量指令 |
| `02_reduce_sum/reduce_sum.asc` | `Reduction/reduction_demo.cu`、`Reduction/reduction.cu` | ReduceSum、标量/向量同步、两阶段全局归约 |
| `03_fusion/fused_affine_relu.asc` | `fusion/fusion_demo.cu` | 用 affine+ReLU 演示三次 launch 与一次融合 launch 的差别 |
| `04_softmax/row_softmax.asc` | `flashattention/flash_attention.cu` | 稳定 Softmax、ReduceMax/ReduceSum、FlashAttention 前置知识 |
| [05_online_softmax](05_online_softmax/online_softmax.asc) | 04 逐行 Softmax | 任意列宽、因果掩码、FP16/BF16 与在线归约 |
| [06_fused_rmsnorm](06_fused_rmsnorm/fused_rmsnorm.asc) | 02 归约 + 03 融合 | Residual Add + RMSNorm、UB 复用、动态分核、带宽分析 |
| [07_rope](07_rope/rope.asc) | 01 向量变换 + 03 融合 | 4D 索引、Gather、两种旋转布局、频率表复用 |
| [08_matmul](08_matmul/matmul_bias.asc) | `Matumui_tiled/tile_mine.cu` | FP16/BF16、FP32 累加、Bias、高阶 API、Mmad 和 Swizzle |
| [09_flash_prefill](09_flash_prefill/flash_prefill.asc) | 05 + 08 | 1 AIC + 2 AIV、因果掩码、双槽 GM Workspace、跨核同步 |
| [10_paged_decode](10_paged_decode/paged_decode.asc) | 05 + 09 | 方向 A，KV 页表寻址、MHA/GQA/MQA、末页处理 |

`common/host_utils.h` 提供 ACL 错误检查、运行时/设备内存释放、数值校验和计时；`common/device_utils.h` 封装同一核内部的流水事件。每个 `.asc` 文件都同时包含 kernel 和 `main()`。

## 2. 在你的 JupyterLab 环境运行

上传目录后，在 **JupyterLab Terminal** 执行。假设你的仓库位于下面的位置；如果克隆在其他目录，请修改路径。

```bash
cd /home/ma-user/work/NPU_learning/cuda_to_ascendc
npu-smi info
bash build_and_run.sh all
```

脚本优先使用当前环境中的 `bisheng`，必要时尝试常见 CANN 环境脚本；默认逻辑设备号为 0。`ascend-snt9b1` 是云规格名，默认按 910B / Atlas A2 的 `dav-2201` 架构编译，请结合 `npu-smi info` 核对实际硬件，不把云规格字符串直接传给编译器。

单独运行、只构建和指定设备：

```bash
bash build_and_run.sh vector_affine
bash build_and_run.sh reduce_sum
bash build_and_run.sh fused_affine_relu
bash build_and_run.sh row_softmax
bash build_and_run.sh online_softmax
bash build_and_run.sh fused_rmsnorm
bash build_and_run.sh rope
bash build_and_run.sh matmul_bias
bash build_and_run.sh flash_prefill
bash build_and_run.sh paged_decode
bash build_and_run.sh all build-only
DEVICE_ID=0 BUILD_JOBS=4 bash build_and_run.sh all
```

成功时各项输出 `PASS`，完整测试使用 CTest 汇总十个程序。查看每个程序的完整输出：

```bash
cd build
ctest -V -j 1
```

若找不到 `bisheng` 或 `ASCConfig.cmake`，先定位镜像实际安装路径。常见配置二选一，**只使用存在且对应 CANN 8.5.2 的路径**：

```bash
# 传统 ascend-toolkit 布局
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 或 cann 布局
export ASCEND_INSTALL_PATH=/usr/local/Ascend/cann
source "$ASCEND_INSTALL_PATH/bin/setenv.bash"
```

再次执行脚本。自定义安装路径可以用 `ASCEND_INSTALL_PATH`，非标准 CMake 包路径可以手动传 `-DASC_DIR=实际包含ASCConfig.cmake的目录`：

```bash
cmake -S . -B build -DNPU_ARCH=dav-2201
cmake --build build --parallel 4
./build/vector_affine
```

如果镜像没有开发编译器，需要带 CANN 开发工具的环境；PyTorch 能运行不代表 `.asc` 编译器一定齐全。本目录不自动安装或升级 CANN。

## 3. CUDA 概念如何迁移

| CUDA 里的概念 | 本组 Ascend C 示例里的做法 | 注意 |
| --- | --- | --- |
| `blockIdx.x` | `GetBlockIdx()` | 负责一个核任务的数据分片；不是 CUDA 线程块的完全等价物 |
| `gridDim.x` | `GetBlockNum()` | 01～04 主核函数固定启动 8 个向量核任务，05～07 和 10 动态分配 AIV，08～09 另有纯 Cube 和 MIX 启动方式 |
| `threadIdx.x` / warp | 本例没有对应线程索引 | `Muls/Adds/Exp` 一次作用于一段 LocalTensor |
| global memory | GM / `GlobalTensor` | 存放核外输入输出 |
| shared memory 分块思想 | UB / `LocalTensor` | 可以类比分块复用，但 UB 不是 CUDA shared memory 的一一映射 |
| cooperative load / store | `DataCopy` + TQue | 显式搬运；队列协调搬运和计算 |
| `__syncthreads()` | 按依赖使用队列、PipeBarrier、事件 | 没有一个通用的一一替代；本例事件都只在核内生效 |
| shuffle/block reduction | `ReduceSum/ReduceMax` | 归约 LocalTensor；不自动归约其他核 |
| `cudaMalloc/cudaMemcpy` | `aclrtMalloc/aclrtMemcpy` | 本例使用同步 H2D/D2H，kernel 异步提交 |
| CUDA stream | `aclrtStream` | 同流有序；两阶段归约利用这一点 |
| `<<<grid,block,shared,stream>>>` | `<<<blockDim,nullptr,stream>>>` | 第二项不是 CUDA 线程数；这里无需该配置，传 nullptr |

队列写法的基本流程：`AllocTensor -> DataCopy -> EnQue -> DeQue -> Compute -> EnQue -> DeQue -> DataCopy -> FreeTensor`。队列深度 2 为缓冲交替提供空间，但不等于已经证明搬运/计算完全重叠；实际重叠需要分析设备时间线。

## 4. 每个例子的边界与实验

### 01：向量迭代

- 默认 tile 为 1024 个 float，输入/输出双缓冲合计 16 KiB UB（不含框架开销）。
- Host 将输入分配、补零到完整 tile，kernel 只读写实际分配的 padded 区域，最终只校验前 n 个元素。
- 补齐元素经过迭代后不一定是零，因此必须按逻辑长度截取输出。
- 测试长度 1、1023、1024、1025、262157；重复次数 0、1、17、200。
- 正整数长度是本例契约；空输入应由 Host 直接返回，不启动此内核。
- 可尝试把 tile 改为 256/512/2048，观察搬运粒度和 UB 用量，而不是寻找 CUDA 的 threads-per-block 参数。

### 02：两阶段归约

第一阶段：8 个核按 tile 循环，各自生成一个部分和。第二阶段：1 个核读取这些部分和再求和。

每个部分和占 8 个 float：`[sum,0,0,0,0,0,0,0]`。这样 GM 起始地址与搬运长度都是 32 字节对齐，第二阶段可以直接归约全部 64 个元素。没有工作的核也写零，不能留下未初始化槽位。输入补齐必须是零，否则会改变求和结果。

`ReduceSum -> GetValue` 使用 `V_S` 事件；读取后复用结果空间使用 `S_V`；标量写出的结果搬回 GM 使用 `S_MTE3`。`PipeBarrier<PIPE_V>()` 不能替代这些跨流水依赖，也不能同步其他核。

测试普通正负数、全 1 和交替正负数，包括输入少于核数及最后一个 tile 不满的情况。CPU 用 double 累加；NPU 使用 float，不承诺所有输入与 CPU 逐位相同。当前长度上限受 uint32_t 索引和分配容量限制，示例没有实现大于 4G 元素的通用算子。

### 03：融合

公式是 `y=max(alpha*x+beta,0)`。相比你的 LayerNorm+GELU，这个例子先隔离“减少 launch 和中间 GM 访问”的作用。

- split：三个 kernel，理论每个 padded 元素共读写 6 次 float，即 24 字节。
- fused：一个 kernel，理论每个 padded 元素读写 2 次 float，即 8 字节。
- 两个版本使用同一份输入、参数和分块，输出分别与 CPU 及彼此比较。
- 预热 5 次，计时 50 次，计时区间排除 H2D/D2H。
- 输出是 **Host 墙钟平均时间，包含 launch 和同步开销**，不是纯设备 kernel 时间；逻辑流量也不是实测 HBM 流量。不保证得到三倍加速。

可以接着实现 bias+GELU，再结合归约例子实现 LayerNorm。需要精确归因时用目标环境中的 msprof 采集时间线；先用 `msprof --help` 核对当前版本支持的参数。

### 04：稳定 Softmax

实现 `exp(x-max(x))/sum(exp(x-max(x)))`，每个核处理若干完整行。当前契约：float32、连续行布局、`rows>0`、`cols` 是 8 的倍数且 `8<=cols<=2048`，输入均为有限值。不支持 NaN/Inf、mask、非连续 stride 或超长行分块。

测试 3/19 行与 8/64/768/1024/2048 列，覆盖常量行、±1000 的平移和极端峰值；除逐元素误差外，也检查概率范围和每行和接近 1。

这里不对任意列数自动补零：Softmax 的 padding 不能当普通零参与分母。扩展非对齐列数时需要正确的搬运和 mask，例如补为负无穷并只输出有效列。

### 05～07 共同的 Host Tiling

先创建 `demo::Runtime` 选定设备，再由 [vector_platform.h](common/vector_platform.h) 通过 [PlatformAscendCManager](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_1039.html) 查询 AIV 数和每核 UB 容量。新目标额外链接 `tiling_api`、`platform`。启动数取独立任务数与可用 AIV 数的较小者。Host 校验每核 UB 数据预算并额外预留 4 KiB，超限会报错。三个算例都要求维度为正、内存连续、元素数不超过 `INT32_MAX`，默认演示有限数值。

### 05：长行 Online Softmax

从 `OnlineSoftmax::Process` 看两遍扫描。与 04 对照，行宽不再决定 UB 大小。每次最多加载 1024 列，每核数据区为两块 16 位输入输出、两块 FP32 计算空间和 32 B 标量暂存，共 12320 B。GM 采用紧密的 `[rows, cols]` 布局。[DataCopyPad](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0265.html) 的搬运长度按字节给出，`Cast` 和归约按有效元素个数计算。

1. 第一遍只读可见前缀。设当前块为 `u`，令 `m' = max(m, max(u))`，更新 `l' = l * exp(m - m') + sum(exp(u - m'))`。首块从自己的最大值开始。旧项的缩放只在新最大值上升时计算。
2. 第二遍重读有效列，按最终的 `exp(x - m) / l` 写出。部分被遮挡的块先填 `-inf`，再把可见前缀转为 FP32。整块不可见时直接写零。结果转回与输入一致的 FP16 或 BF16。
3. `SoftmaxShape{rows, cols, causal, queryStart}` 中，开启因果掩码时第 `r` 行保留 `c <= queryStart + r`。普通下三角取 0，带历史 KV 的查询片段可指定非零起点。没有全掩码行，暂不支持任意稀疏掩码。

建议跟踪 `{9, 4099, 1, 1021}` 的前三行。可见长度分别为 1022、1023、1024，第 4 行首次跨块。再看 131071 列用例，单行 16 位输入就有近 256 KiB。Host 从实际量化值生成 double 参考，同时检查掩码位置严格为零、概率范围和行和。

### 06：Residual Add + RMSNorm

输入为 FP32 的 `x, residual [rows,width]` 和 `gamma [width]`。先求 `z = x + residual`，仅输出 `y = z * rsqrt(mean(z²) + 1e-5) * gamma`。示例支持 1～8192 列且整行工作集需放入 UB，平方和须在 FP32 可表示范围内。

- **拆分版** 依次启动 `AddOnly` 和 `NormOnly`。**融合版** 启动一次 `AddNorm`，先在输出缓冲中生成 z，再原地归一化。两者均每核加载一次 gamma。融合每个元素省去一次 FP32 中间结果写入和一次读回，共 8 B 逻辑 GM 流量。
- **UB 规划** 令 `stride` 为宽度向上对齐到 8，`work` 为 `ceil(width / 64)` 向上对齐到 8。融合版的四个队列加上分片的 TBuf 共 `4 * (5 * stride + work + 8)` 字节。宽度 4096 时为 82208 B。归约结束后，平方项开头 32 B 复用为 [Rsqrt](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0030.html) 输入，再用一次 Newton 迭代细化并广播。
- **校验** 对照拆分、融合和 CPU 三份结果，包含全零残差和、近零输入、非对齐尾部及跨核多行。常规计时使用 Host 墙钟，排除 H2D/D2H。

#### 用 msprof 比较 HBM

在空闲的目标卡上执行以下命令。需要 CANN 的 `msprof`、Python 3 以及系统采样权限。若已知设备标称 HBM 总带宽，先将十进制 GB/s 数值写入环境变量 `HBM_PEAK_GBPS`。未设置时只报告读写带宽，利用率显示 N/A。

```bash
bash build_and_run.sh fused_rmsnorm profile
```

脚本先运行常规正确性测试，通过后在两个进程中分别采集 split 和 fused。两次均使用 `[4096,4096]`、5 次预热和 3000 次计时迭代。采集目录位于 `profiler_output/rmsnorm_*/{split,fused}/`。可用 `python3 06_fused_rmsnorm/profile_hbm.py --report <本次采集目录> --peak-gbps <峰值>` 重新汇总。

[采集选项](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/devaids/profiling/atlasprofiling_16_0012.html) 启用 100 Hz 设备采样。脚本按 [hbm_*.csv 字段](https://www.hiascend.com/doc_center/source/en/canncommercial/850/devaids/profiling/atlasprofiling_16_0084.html) 汇总各编号访存单元，跳过 Average 行。利用率为 `(读 GB/s + 写 GB/s) / 峰值 GB/s`。采样窗口包含初始化、拷贝、预热及其他设备活动。请结合耗时判断效果，减少访存也可能降低带宽占用。若设备或权限不支持导出该 CSV，脚本会报错并保留采集目录。

### 07：RoPE

FP32 连续 `[B,S,H,D]`，旋转全部 D 维，要求 `D % 8 == 0` 且 `D <= 2048`。令 `p = positionStart + s`，第 j 对的角度为 `p * 10000^(-2j/D)`。Host 将 cos 和带正负号的 sin 展开为两张 `[S,D]` 表。

- `interleaved=1` 将 `(2j,2j+1)` 配对，`interleaved=0` 将 `(j,j+D/2)` 配对。以 D=8 为例，前者的伙伴下标为 `[1,0,3,2,5,4,7,6]`，后者为 `[4,5,6,7,0,1,2,3]`。传给 [Gather](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0092.html) 前要乘以每个元素的字节数。
- 长序列按位置分工，同一任务跨 batch 和 head 复用一行频率表。短序列再把 `B*H` 个向量分组，余数分给前几组。每个向量的 GM 起点为 `((b*S+s)*H+h)*D`。每核数据区共 `24*D` 字节。
- CPU 逐对计算二维旋转，同时检查每个 head 的平方范数守恒。可对照 `S=1, positionStart=4096` 的解码用例和 `S=131` 的长序列用例。

## 5. 从 Cube 到推理

08～10 的公式、矩阵布局、Workspace、流水时序、运行限制和 L2 采集方法见 [学习笔记](CUBE_AND_ATTENTION.md)。无 NPU 时可运行 `python tests/check_layouts.py` 检查分形索引、Swizzle 覆盖、双槽依赖和页表映射。

后续可尝试给 09 增加尾块、变长批次和 GQA，或给 10 增加共享前缀。已有的 CUDA `fusion/` 和 `demos/streams_demo.cu` 也可以继续迁移到 LayerNorm + GELU 和多 stream 示例。

## 6. 提交到仓库

在目标仓库根目录检查、暂存这个新增目录后，由你提交：

```bash
git status --short
git add cuda_to_ascendc/
git diff --cached --stat
git commit -m "添加 CUDA 对照 Ascend C 学习示例"
git push origin HEAD
```

目录内 `.gitignore` 已排除 build 和性能分析输出。以上提交命令是供你执行的步骤，本交付没有向远程仓库提交代码。

## 参考与版本

- CUDA 源仓库读取版本：见 `VALIDATION.md`。
- NPU 源仓库读取版本：见 `VALIDATION.md`。
- [官方 asc-devkit v8.5.0](https://gitcode.com/cann/asc-devkit/tree/v8.5.0)：`examples/00_introduction/00_helloworld`、`examples/00_introduction/01_add/basic_api_tque_add`，以及 `docs/api/context/ReduceSum.md`、`ReduceMax.md`、`SetFlag-WaitFlag(ISASI).md`。

本组示例为教学实现，未给出未经设备测量的性能结果。
