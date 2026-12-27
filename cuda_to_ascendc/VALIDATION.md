# 检查记录

## 2026-12-27 · 阶段 2～4（08～10）

核对了 [asc-devkit v8.5.0](https://gitcode.com/cann/asc-devkit/tree/v8.5.0) 的 Matmul、Cube 数据搬运、Mmad、Fixpipe、GetBlockIdx 和模式 2 核间同步接口。目标环境仍为 CANN 8.5.2。

- 可重复运行 `python tests/check_layouts.py`。四项设计检查均通过，包括分形寻址、不同 AIC 数下的 Swizzle 全覆盖、1/2/3/5/16/32 块的核间进度交错、连续逻辑索引到物理页的映射。
- 在仓库外使用临时 C++17 CPU 实现替代硬件指令和运行时，把三个源文件副本的核函数启动改成 CPU 调用。分别模拟 20 AIC + 40 AIV 和 24 AIC + 48 AIV，每组 26 项数值比较通过。08 共 12 项，09 共 8 项，10 共 6 项。
- 08 的高阶部分用模拟 tiling 和矩阵乘检查了 Host 调用逻辑与分片，底层部分按 16×16 分形模拟 ND→NZ、LoadData、Mmad 和 Fixpipe。09 每个组用三个 CPU 线程和带计数的条件变量执行两条流水，检查完成后没有未消费的信号。10 检查了 1～129 token 的混合长度、两种页序和三种头映射。
- 上述替代实现只用于本次逻辑检查。真实 CANN 编译链接、硬件内部时序、设备内存可见性、L2 命中率、加速比和 NPU 上的 CTest 仍待目标机验证。没有执行大矩阵性能采样。

## 2026-12-27 · 阶段 1（05～07）

在 Windows 上将三个新增文件的临时副本改用顺序 CPU 调用，用临时 C++17 实现替代 ACL、队列、搬运和向量指令。保留算子的分块、分核、索引、归约递推和 Host 参考比较逻辑。临时测试还检查了 GM/UB 访问边界、队列申请与释放顺序。该过程没有使用 CANN 编译器或官方仿真器。

| 测试 | 模拟 1、40、48 个 AIV 时，每种配置的结果 |
| --- | --- |
| Online Softmax | 10 组形状 × 2 种精度均通过，含最大 131071 列、因果起点跨块、精确遮零和行和 |
| Residual Add + RMSNorm | 7 种宽度 × 3 组比较均通过，含 1、1025、4096、8192 列 |
| RoPE | 4 组形状 × 2 种布局均通过，同时检查各 head 范数 |

Git Bash 的 `bash -n build_and_run.sh` 通过。用合成 `hbm_*.csv` 检查了分单元汇总、跳过 Average、带宽单位和利用率计算，以及缺失 CSV、只有 Average 和非法峰值时的报错。合成数据仅用于验证脚本。

仍待实机验证的项目包括 CANN 8.5.2 编译和链接、异步流水同步、低精度转换、硬件归约误差、NPU 上的 CTest 测试及 msprof 带宽采样。尚无设备性能结论。

## 2026-11-11 · 初始四例（01～04）

### 输入依据

| 仓库 | 读取版本 |
| --- | --- |
| `Jrtacoo/cuda_example` | `64f98645bdb06bc8c4aa3189b3d928603d8245dd` |
| `Jrtacoo/NPU_learning` | `a87b7b838b2a6dfc89c4ae03c847a14f50a28727` |
| 官方 `cann/asc-devkit` | `v8.5.0` / `cc982f3abd7628a2ba3ef61063a0c220c9340c53` |

用户提供的目标环境为 CANN 8.5.2；官方参考版本为同系列 8.5.0，不宣称已验证两个版本完全兼容。

### 已完成

- 阅读两个用户仓库现有代码，按向量计算、归约、融合和 Softmax 建立对应练习。
- 核对官方 8.5.0 的 ASC CMake 工程入口、队列用法、ReduceSum/ReduceMax 和流水事件接口。
- 检查 4102 种逻辑长度的分块数学模型：全部 tile 覆盖一次、无核间重叠、地址及长度满足 32 字节对齐、访问不超过 padded 分配区间。
- 在 CPU/NumPy 上检查两阶段归约模型的 18 个输入、向量迭代模型的 20 个输入组合、融合数学模型的 4 种长度、稳定 Softmax 模型的 10 种矩阵形状。
- 检查源文件 UTF-8 编码、LF 换行、相对头文件路径和四个程序的入口。
- 每个程序均包含真实设备输出的 CPU 参考比较；融合例子额外比较 split/fused，Softmax 额外检查概率范围和行和。ACL 错误和数值错误会产生非零退出码。

上述 CPU 模型检查验证分块设计和公式，不执行 `.asc` 文件，不验证 Ascend C 指令的硬件语义、同步或编译兼容性。

## 目标机验收

```bash
cd /home/ma-user/work/NPU_learning/cuda_to_ascendc
bash build_and_run.sh all
# 按需单独采集 06 和 08
bash build_and_run.sh fused_rmsnorm profile
bash build_and_run.sh matmul_bias profile
```

成功标准为构建成功，CTest 的十个测试全部通过，各程序打印的数值比较为 PASS。若失败，请保留最早出现的编译错误或 ACL 错误码，再核对实际 CANN 环境路径、设备架构与可见逻辑设备号。
