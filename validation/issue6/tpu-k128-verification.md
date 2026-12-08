# TPU v4 单序列 FFN 的 K128 供数核查

LLaMA3-70B 整模采用 3 片 TPU、每层 TP1、batch=1、初始 KV 4,096、两步 Decode。自动分块为 gate、up 选择 K256/N512，为 down 选择 K512/N512，三者都从 HBM 直接读入 VMEM。K128 实验只改变下一片操作数从 VMEM 送到 MXU 的顺序。初次记录的模拟器源码指纹为 `4531dc767007`。[整模与逐算子对照](tpu-joint-decode.md#k128-供数敏感性实验)

## 块内提前供数与跨块等待

一个 TensorCore 每片处理 128 个 K 位置、512 个输出列。INT8 激活占 128 B，权重占 65,536 B。按四个 MXU 均分输出列，每个 MXU 对应 16,384 B 权重，激活按 TensorCore 计一次。65,664 B 表示一个在途片段的逻辑载荷，实际实现可以分次送入各 MXU。现有模型没有单列 MXU 接收端的物理字节容量。

工程假设 VMEM 读写共用 1,024 B/拍，搬运启动开销为零。一次片段供数需要 65 拍，普通片段的 MXU 执行窗口为 128 拍。以 gate 第一块为例，周期从零起算，区间左闭右开。

| 操作 | 周期区间 |
| --- | --- |
| HBM 将第一个 K256 输入块送入 VMEM | [0, 230) |
| VMEM 送第一片 K128 到 MXU | [230, 295) |
| MXU 执行第一片 | [295, 423) |
| VMEM 送第二片 K128 到 MXU | [295, 360) |
| MXU 执行第二片，含此次计入末片的 254 拍填排 | [423, 805) |

下表为每层每个 TensorCore 执行一次 FFN 算子的结果。两列 K128 都保留原有的 HBM 预取、INT32 部分和读写、共享 VMEM 端口、总乘加量和总填排拍数。只有“允许提前”一列允许块内下一片与当前 MXU 执行重叠。

| 算子 | 默认整块供数（拍） | K128 允许提前（拍） | K128 等当前片结束才供数（拍） | 允许提前时块内边界 | 允许提前时跨原始 K 块的等待 |
| --- | ---: | ---: | ---: | --- | --- |
| gate、up（各自） | 362,152 | 337,568 | 448,728 | 896 次，均为 0 拍 | 28 次各 69 拍，840 次各 108 拍 |
| down | 352,032 | 382,344 | 497,424 | 1,344 次，均为 0 拍 | 8 次各 84 拍，432 次各 338 拍 |

边界等待从上一片 MXU 完成到下一片 MXU 启动计量，统计限于同一输出块。跨原始 K 块时仍有输入搬运、部分和写回及读取等依赖。down 的原 K 块比 gate 大，按现行顺序拆开后，整体计算与搬运交集减少 28,968 拍，传输服务的向上取整多出 1,344 拍，两项合计慢 30,312 拍。

## 有效带宽的翻转点

固定 HBM 和其余 VMEM 服务，只限制操作数入口的有效速率。沿用零启动开销、整片就绪才计算、填排计入末片的规则，独占入口且上一片可计算 128 拍时，下一片准时到达要求 `65,664 / 128 = 513 B/拍`。独立事件回放得到以下结果。

| 操作数有效带宽（B/拍） | 一片供数（拍） | 每个块内边界的等待（拍） |
| ---: | ---: | ---: |
| 1,024 | 65 | 0 |
| 513 | 128 | 0 |
| 512 | 129 | 1 |
| 256 | 257 | 129 |

在 1,024 B/拍下，65 拍搬运在 128 拍普通计算窗口内有 63 拍余量。真实的端口仲裁、发射延迟和数据排布会影响这一余量。独立回放逐项核对了五种整模方案中三个 FFN 节点的服务周期、计算与搬运的交集及各类逻辑字节。按 80 层折回整模的时延与含网回放一致，误差小于每步 `1e-8` ms。两种填排归属分别对账。

## v4 的权重暂存证据

Google 的 v4 论文给出每个 TensorCore 的四个 128 × 128 MXU。官方 `libtpu 0.0.40` 的 Pufferfish standard 配置块也记录了四个 MXU 和 1,050 MHz。本次按工程来源台账核对了官方 Linux x86-64 cp314 wheel 的 SHA-256 和 v4 配置块的 MD5。从同一 wheel 的 ELF 符号表定位 `PufferfishTarget::MatrixStagingRegisterCount()`，文件偏移 `0x1d4949e0` 的完整函数为 `b8 01 00 00 00 c3`，即返回常数 **1**。这个数表示 v4 后端可选择的矩阵暂存寄存器数；函数没有返回字节容量、槽位释放时间或每拍可接收的字节数。[TPU v4 论文 §2.2](https://arxiv.org/pdf/2304.01433) · [官方软件包](https://pypi.org/project/libtpu/0.0.40/) · [来源台账](../../calibration/parameter_source_audit.json)

公开的 v4 指令索引列有针对四个 MXU 的 INT8 权重推送指令 `vmatpush.byte.8x128.s8`。在 tpuasm 归档的 128 × 128 BF16 矩阵乘指令清单中，逐包统计得到 4 个同时包含 VMEM 向量加载和权重推送的指令包，0 个同时包含推送和矩阵乘发射的指令包。一个指令包描述发射组合，已经发射的矩阵乘还可以继续执行；仅靠该清单无法计算 FFN 的 INT8 重叠拍数。[v4 指令索引](https://ayaka14732.github.io/tpuasm/references/tpu_v4_tc_isa.html) · [固定版本的 BF16 指令清单](https://github.com/ayaka14732/tpuasm/blob/38e37a2fb2340e91e8409369481bf7b1cb51dbe2/examples/pallas/tpu_v4_tc/matmul.tpuasm#L922-L980)

Pallas 的公开接口为每个 MXU 指定 RHS 暂存槽，规定上一份 RHS 由 MXU 接收后才能再次向同一槽推送。按接口描述，INT8 的 RHS 逻辑块边长等于 MXU 列数，与这里每个 MXU 对应的 128 × 128 权重块形状相符。所查 JAX 版本的显式 MXU 测试在 v4 上会跳过，无法据此确认这个接口在 v4 上按项目的速率运行，也不能据此给额外的 128 B 激活指定物理暂存位置。[Pallas RHS 接口](https://docs.jax.dev/en/latest/_autosummary/jax.pallas.tpu.matmul_push_rhs.html) · [JAX 测试的代际条件](https://github.com/jax-ml/jax/blob/02af431acab82c64f9834c39b7b3d74bd5e04dbc/tests/pallas/tpu_pallas_test.py#L6707-L6712)

要把 65 拍认定为 v4 实测值，需要 v4 上同形状的 INT8 可执行程序及计时。应预先将输入放入 VMEM，核对矩阵乘指令、填充后的布局和实际发射顺序，对照允许提前推送和显式等待上一片完成的两个版本。测试时同步设备、分离编译和 HBM 搬入时间，并在有计数器或跟踪信息时核对 MXU 等待及端口冲突。单个整模总时延无法单独识别这些量。

## 复核入口

从干净检出运行以下命令。第一条生成原生基线、五种 FFN 方案，以及冻结分块与重新选块的填排规则对照。第二条用独立时间线和重新执行的原生整模基线逐步核对五种方案。第三条复验缺项、时延平移、缓存错配和报告损坏的拒绝路径。

```powershell
python validation/issue6/generate_tpu_ffn.py --output results/issue6/ffn-review/ffn-feed.json
python validation/issue6/verify_tpu_k128.py --full-report results/issue6/ffn-review/ffn-feed.json --output results/issue6/ffn-review/k128.json
python -m unittest discover -s validation/issue6 -p test_review_evidence.py -v
```

在工程根目录运行 `python validation/issue6/verify_tpu_k128.py` 可复算端口互斥、时间线和两类边界的等待直方图。提供 `--full-report <同源码指纹的ffn-feed.json>` 可逐项复核该次整模结果。正式结果采用默认调度的 **106.679 ms/步**。仅 gate 和 up 开启提前供数得到的 **102.933 ms/步** 为条件性结果。[核查脚本](verify_tpu_k128.py)

下载来源台账指定的 wheel 后，运行 `python validation/issue6/verify_tpu_staging.py <wheel路径>` 可复核 SHA-256、目标符号、文件偏移、机器码和返回值。脚本以只读方式解析归档，可在没有 TPU 的主机运行。[软件配置复核脚本](verify_tpu_staging.py)
