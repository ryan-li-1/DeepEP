# Smooth INT8 固定核数实验

单卡独立提取 EP16 shared Smooth INT8 的两遍向量计算、缩放、取整和本地写回。
输入为 BF16 `[B,H]`、共享 FP32 smooth `[1,H]`，指定 AIV block 数。
源码见 [kernel.cpp](source/kernel.cpp)，测试入口见 [bench.py](source/bench.py)。

不依赖 DeepEP Python 包、SHMEM 或 URMA，不初始化通信，不修改或安装 DeepEP wheel。
独立 CMake 只构建本实验，目标架构为 Ascend950（`dav-3510`）。

| 模式 | 操作 | 输出 |
| --- | --- | --- |
| `full`（默认） | 双输入槽、两遍 VF、V→S→V、16 个输出槽和每 4 槽退役；逐 token 写回 | UINT8 `[B,H+32]`，含 INT8、FP32 scale、28 字节零 padding |
| `vector` | 每个有效 block 的 smooth/分区首行只加载一次；在 UB 内重复原量化 count 次，最后写一个 packet | 只写分区首行；其余行保持原值 |
| `memory` | smooth 每个有效 block 加载一次；每 token 读 2H 字节、写 H+32 字节，不量化 | 原 BF16 行的 H+32 字节前缀 |

三者采用连续均衡分区，支持 B=0..512 和 1..56 AIV block；
B=0 是 no-op，B 小于核数时空 block 提前返回。物理核映射未采集。
默认编译 H=3840/4096/7168/8192，可用 `QUANT_HIDDEN_SIZES` 指定 32..8192 的 32 倍数。

## 构建与运行

先加载已有 CANN 环境，并使用已有包含 PyTorch/torch_npu 的 Python。
以下命令可从仓库内任意目录运行，不新建容器或 Python 环境：

```bash
quant_dir="$(git rev-parse --show-toplevel)/experiments/smooth_quant_microbench"
bash "$quant_dir/source/build.sh" "$quant_dir/build"

# 同进程、同输入、同输出 buffer，单组交替对比 12/56 AIV 与三种模式。
python "$quant_dir/source/bench.py" \
  --library "$quant_dir/build/libsmooth_quant.so" \
  --batch 512 --hidden 4096 --num-cores 12 56 \
  --mode full vector memory --input-pattern repeated \
  --iters 20 --launches-per-sample 50 --profile

# 单独做边界与位模式校验。
python "$quant_dir/source/bench.py" \
  --library "$quant_dir/build/libsmooth_quant.so" \
  --batch 512 --hidden 4096 --num-cores 1 12 56 \
  --mode full vector memory --self-check --verify-only
```

原接口 `launch_smooth_quant` 保留为 full 包装；
`launch_smooth_quant_mode` 的模式编号为 0/1/2。旧库可跑 full，
请求 vector/memory 时必须重编。

## 校验与计时

默认 `repeated` 把同一个非零随机 BF16 token 复制到所有行，使 full/vector
每次量化处理相同数值。也可选 `random/mixed/zero/ties`；
vector 始终重复各分区首行，mixed 中的零行会改变计算分支。

先用 CPU 参考逐字节校验整个输出 arena，覆盖 INT8、scale 位模式、
padding、vector 未写行、memory 原始前缀和前后保护行。
`--self-check` 额外覆盖 B=0/1/3/33/65/512。

所有 `(cores, mode)` 配置共用一次分配的 x/smooth/packed，先在非默认 stream
捕获 NPUGraph，再在默认 stream 用 NPU Event 测量 replay。每轮所有配置各采一次，
轮换首个配置；不清 L2/ICache，不剔除慢样本。Event 时间除以每个 graph 的启动数，
包含 graph 内任务间隔，不等于纯 kernel duration。

`--profile` 在全部未打点样本结束后分别采集原生 `torch_npu.profiler`。
kernel 名为 `smooth_quant_kernel`、`smooth_quant_vector_kernel`、
`smooth_quant_memory_kernel`；查看其 Duration 和 PipeUtilization。
没有自建计时、hook 或逐 token 插桩。

每次新建独立 `results` 目录，保存命令、输入模式、库/源码 hash、分区与逻辑 GM 字节量、
正确性记录、逐次 samples、summary 和 status。

vector 仍包含首读/末写及 Scalar 同步；memory 的 buffer 退役方式与 full 不同。
两者是诊断探针，不能直接相减得到精确阶段耗时。重复 replay 不清 Cache，
逻辑 GM 字节量不等于实际 HBM 流量；须结合原生管线占用判断瓶颈。

当前已确认旧 full 版本在 H4096 的 108 个组合通过设备正确性；
新增 vector/memory 尚未完成 CANN 编译和设备校验，graph 修正也未完成设备验证。
本地通过的分区、ABI 和模拟 NPU 调度检查不作为设备正确性或性能证据。
