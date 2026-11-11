# 检查记录

生成日期：2026-11-11。

## 输入依据

| 仓库 | 读取版本 |
| --- | --- |
| `Jrtacoo/cuda_example` | `64f98645bdb06bc8c4aa3189b3d928603d8245dd` |
| `Jrtacoo/NPU_learning` | `a87b7b838b2a6dfc89c4ae03c847a14f50a28727` |
| 官方 `cann/asc-devkit` | `v8.5.0` / `cc982f3abd7628a2ba3ef61063a0c220c9340c53` |

用户提供的目标环境为 CANN 8.5.2；官方参考版本为同系列 8.5.0，不宣称已验证两个版本完全兼容。

## 已完成

- 阅读两个用户仓库现有代码，按向量计算、归约、融合和 Softmax 建立对应练习。
- 核对官方 8.5.0 的 ASC CMake 工程入口、队列用法、ReduceSum/ReduceMax 和流水事件接口。
- 检查 4102 种逻辑长度的分块数学模型：全部 tile 覆盖一次、无核间重叠、地址及长度满足 32 字节对齐、访问不超过 padded 分配区间。
- 在 CPU/NumPy 上检查两阶段归约模型的 18 个输入、向量迭代模型的 20 个输入组合、融合数学模型的 4 种长度、稳定 Softmax 模型的 10 种矩阵形状。
- 检查源文件 UTF-8 编码、LF 换行、相对头文件路径和四个程序的入口。
- 每个程序均包含真实设备输出的 CPU 参考比较；融合例子额外比较 split/fused，Softmax 额外检查概率范围和行和。ACL 错误和数值错误会产生非零退出码。

上述 CPU 模型检查验证分块设计和公式，不执行 `.asc` 文件，不验证 Ascend C 指令的硬件语义、同步或编译兼容性。

## 尚未完成

- 当前交付环境是 Windows，无目标 CANN 编译器与 NPU，因此未执行 bisheng 编译、Ascend C 仿真和 NPU 运行。
- 本机 Git Bash 无法启动，因此未完成 `bash -n` 的脚本语法检查；已人工检查脚本。
- 未进行设备性能测量；不提供加速比或带宽数字作为实测结论。

目标机验收命令：

```bash
cd /home/ma-user/work/NPU_learning/cuda_to_ascendc
bash build_and_run.sh all
```

成功标准：构建成功，CTest 的四个测试全部通过；各程序打印的数值比较为 PASS。若失败，请保留最早出现的编译错误或 ACL 错误码，再核对实际 CANN 环境路径、设备架构与可见逻辑设备号。
