# 从 CUDA 到 Ascend C：四个算子直调示例

根据 [Jrtacoo/cuda_example](https://github.com/Jrtacoo/cuda_example) 的现有练习整理，作为 [Jrtacoo/NPU_learning](https://github.com/Jrtacoo/NPU_learning) 的新增目录。建议整个 `cuda_to_ascendc/` 放在 NPU_learning 根目录，与 `ascendc_hello/`、`add_custom/` 并列。

目标环境：单卡 `ascend-snt9b1`、aarch64、CANN 8.5.2、PyTorch 2.7.1，JupyterLab 终端工作目录 `/home/ma-user/work`。示例采用独立 `.asc` 可执行程序，不依赖 PyTorch 扩展，也不需要安装算子包。

**验证状态：这些文件尚未在你的 NPU 或 CANN 8.5.2 上编译运行。** 已参考官方 asc-devkit **v8.5.0** 的编译入口与基础 API，进行源码检查和 CPU 侧分块/数学模型检查；8.5.2 的编译兼容性、设备执行正确性与性能仍以你在目标环境运行的结果为准。模型检查不是 Ascend C 仿真。程序包含实际 NPU 结果与 CPU 参考值的比较，失败会返回非零退出码。

## 1. 建议阅读顺序

| 新文件 | 对应你的 CUDA 示例 | 学习重点 |
| --- | --- | --- |
| `01_vector_affine/vector_affine.asc` | `demos/cuda_demo.cu` | `x=x*0.999+1.0001`；多核分块、GM/UB、TQue、向量指令 |
| `02_reduce_sum/reduce_sum.asc` | `Reduction/reduction_demo.cu`、`Reduction/reduction.cu` | ReduceSum、标量/向量同步、两阶段全局归约 |
| `03_fusion/fused_affine_relu.asc` | `fusion/fusion_demo.cu` | 用 affine+ReLU 演示三次 launch 与一次融合 launch 的差别 |
| `04_softmax/row_softmax.asc` | `flashattention/flash_attention.cu` | 稳定 Softmax、ReduceMax/ReduceSum、FlashAttention 前置知识 |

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
bash build_and_run.sh all build-only
DEVICE_ID=0 BUILD_JOBS=4 bash build_and_run.sh all
```

成功时各项输出 `PASS`，完整测试使用 CTest 汇总四个程序。查看每个程序的完整输出：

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
| `gridDim.x` | `GetBlockNum()` | 本例启动 8 个向量核任务，不等于设备物理总核数 |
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

## 5. 接着迁移你已有的进阶练习

1. **`Matumui_tiled/` → 分块 Matmul**：保留 M/N/K 分块思路，重新学习 GM→L1→L0A/L0B→L0C 的路径及 ND/NZ 格式。不要照搬 `threadIdx` 的逐线程加载方案。
2. **`Matmul_tensor_core/` → Cube / Matmul 高阶 API**：先跑 CANN 对应版本的官方 Matmul 示例，理解 Host tiling、workspace、数据格式与迭代接口；再做 tile 大小实验。本次四个算子只使用向量计算，没有把向量实现称为 Cube GEMM。
3. **`fusion/` → LayerNorm+GELU**：先做 mean/variance 两次归约，再融合 normalize、gamma/beta 和激活，逐步与 CPU 对比。
4. **`flashattention/` → online softmax + QK/PV**：先沿 K/V 分块维护 m/l/acc，验证更新公式，再引入 Cube 矩阵乘和 Cube/Vector 协作。完整 FlashAttention 是后续独立练习。
5. **`demos/streams_demo.cu` → 多 stream**：在当前同步搬运版本正确后，再引入 `aclrtMallocHost`、异步拷贝及多 stream；不要把队列双缓冲与 Host 多 stream 当成同一层机制。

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
