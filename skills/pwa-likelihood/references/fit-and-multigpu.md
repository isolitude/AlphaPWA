# 拟合驱动与多 GPU / 多进程

驱动：`agent/likelihood/fit.py`（`python -m agent.likelihood.fit`）。
likelihood 侧不知道设备和进程数，只提供四个纯函数；放设备、分片、chief 的选择
全在驱动里。

## 1. 命令与输出

```bash
$PY -m agent.likelihood.fit <case_dir> [--impl <likelihood.py>] [--basis cartesian|helicity_cascade]
      [--n-data N] [--n-mc N] [--x0 x.npy] [--method Newton-CG] [--maxiter N] [--xtol 1e-8]
      [--out DIR] [--check-only] [--no-check-shard] [--json]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--n-data` / `--n-mc` | 0 = 全部 | 超总数截断 |
| `--basis` | `cartesian` | 两个基是两套坐标，`x0` 不能混用 |
| `--x0` | `impl.initial_args` | `.npy`，归一化坐标 |
| `--method` | `Newton-CG` | 需要 Hessian-向量积；`--hessp` 由 jax 出 |
| `--out` | `<case>/fit/<basis>` | 结果目录 |
| `--check-only` | — | 只 load/编译/求一次 `L`（+ 分片对拍），不优化 |

输出：`x.npy`、`errors.npy`、`hessian.npy`、`result.json`。

```json
{"case": "...", "basis": "cartesian", "method": "Newton-CG",
 "success": true, "status": 0, "nit": 37,
 "L_start": ..., "L_final": ..., "seconds": ...,
 "devices": 2, "processes": 1, "n_free": 86,
 "paths": ["couplings...", ...], "x": [...], "errors": [...]}
```

误差来自 Hessian 的 `pinv`：整体模长与整体相位是两个**精确零方向**（规范冗余），
Hessian 奇异是常态，不是 bug。

## 2. 单机多卡：自动分片

`place_data` 的规则（`fit.py`）：

* 键前缀 `data_` / `mc_` / `truth_` 是逐事例数组；同一前缀下所有数组共有的
  那个长度 = 该 role 的事例数；
* 事例轴取**最后一个**等于该长度的轴（前面是 dplex/道轴），沿它 `PartitionSpec`
  分片；
* 事例数不能被设备数整除 → **整份复制**（数值不变，但每张卡都重算整份）。
  把"复制了哪些键"**打日志**，别让它静默发生。代价随算子变化：KK+ππ 模型里
  8 个 data 张量复制只值 **6%**（`nll` 7.0→6.6 ms），因为 data 项远小于 MC 项；
  真正吃时间的是 MC，先保证 `n_mc` 能被卡数整除。要做 A/B 就手动 cut 到整除
  （`n - n % ndev`）再量，见 `legacy-fit-object-port.md` 第 4 节第 3 条。
* 其余键（`scale_*`、`prior_*`）复制到每张卡。

单进程多卡默认先做 **分片对拍**（`--no-check-shard` 关）：

* 在 `x0` 与 `x1` 两点比较 1 卡 vs N 卡的 `L` 与整条 `grad`，相对差 ≤ 1e-12；
* 还要求 HLO 里出现 `all-reduce`、且至少一个数组真的被 `sharded` ——
  闭包常量写法数值也可能对，但整份数据在一张卡上算，这一条会抓住；
* 不通过且不是 `--check-only` 时**拒绝拟合**。

```bash
$PY -m agent.likelihood.fit cases/<case> --check-only --json
# {"L_x0":…, "devices":2, "processes":1, "shard_check":{"ok":true, "n_sharded":…, "all_reduce":true}}
```

`load_data` 在 CPU 设备上执行（`jax.default_device(cpu)`），避免先把全量数据
落到 GPU0；这与 `load_data` 必须返回 numpy 是同一个约定。

## 3. 多进程（多节点）

每节点一个进程，环境变量

```
JAX_COORDINATOR_ADDRESS=192.168.1.10:1234
JAX_NUM_PROCESSES=4
JAX_PROCESS_ID=0..3
```

协议：只有 chief（process 0）跑 `scipy.optimize.minimize`；其余进程循环接收
广播请求（objective / gradient / hessian-product / stop）并执行同一份 JAX 计算。
collectives 两端严格一一对应，CG 子迭代次数变化不会死锁。

```bash
# 每个节点各跑一条（镜像/挂载按你们的环境）
docker run --rm --gpus all --privileged --network=host \
  -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_IB_HCA=… -e NCCL_IB_GID_INDEX=3 \
  -e JAX_COORDINATOR_ADDRESS=192.168.1.10:1234 \
  -e JAX_NUM_PROCESSES=4 -e JAX_PROCESS_ID=0 \
  -v $PWD:/workspace/work -w /workspace/work jax-nccl:latest \
  python -m agent.likelihood.fit cases/<case>
```

⚠️ 仓库的 `docker/run_fit_multinode.sh` 是给「analysis workdir + `run/fit_script.py`」
设计的：它只把 `--workdir` 同步到 `/workspace/work`，跑
`<workdir>/<container.script>`。要跑本驱动，把 `container.script` 指向一个
调用 `agent.likelihood.fit` 的包装脚本（或把 `--workdir` 指到仓库根），
否则模块 import 不到。

节点配置（`docker/node_config_example.toml`）：

```toml
[header]
IP = "192.168.1.13"; PORT = 12345; Username = "nvidia"
IB_IF = "rocep1s0f1,rocepP2s0f1"      # NCCL_IB_HCA

[[worker]]
IP = "192.168.1.12"; Username = "nvidia"; IB_IF = "…"

[container]
image = "jax:latest"; container = "alphapwa-fit"
script = "run/fit_script.py"
env = ["NCCL_DEBUG=VERSION", "…"]
```

### 3.1 每个 `jit` 调用都是 collective —— 包括核对与计时

分片数据上的 `jit_nll / jit_grad / jit_hvp` 里有 all-reduce，所以 **chief 侧任何
额外求值都必须先广播请求**：有限差分、benchmark、调试打印、中途 diagnostics，
一个都不能漏。并且必须"**发一个请求 → 立刻算这个点**"；先连发两个请求再算两个点，
chief 和 worker 会进入不同的 jit，collective 次序错位。

症状很迷惑：**GPU0 利用率 100%、其余卡 0%，日志停在最后一条 INFO 不动**
（不是 OOM、也不是"慢"）。在登录节点用
`srun --jobid=<id> --overlap --ntasks=1 nvidia-smi --query-gpu=utilization.gpu --format=csv`
一看便知。

### 3.2 纯以太网（无 IB/RoCE）的多节点

很多集群没有 InfiniBand，只有普通以太网。这种环境下有三处**默认配置会直接
失败**，且报错信息不会指向真正的原因：

| 症状 | 原因 | 处理 |
|---|---|---|
| `NCCL ... No space left on device (28)`，`shared memory segment /dev/shm/nccl-*` | 容器 `/dev/shm` 默认只有 **64 MB** | `--shm-size=8g`（宿主机 `df -h /dev/shm` 通常几十 GB，容器内不是） |
| `Failed to add memset node to a CUDA graph: CUDA_ERROR_INVALID_VALUE` | CUDA graph（command buffer）与跨节点 all-reduce 不兼容 | `-e XLA_FLAGS=--xla_gpu_enable_command_buffer=` |
| 两进程互等、协调器连不上 | 启动顺序反了：worker 先起、chief 还没监听 | **先起 chief**，确认 `ss -ltn \| grep <port>` 有监听，再起 worker |

关于 `XLA_FLAGS`：**`--xla_gpu_graph_level` 这个 flag 不存在**，写了会直接
`Unknown flag in XLA_FLAGS` 崩掉。要关 CUDA graph 用的是
`--xla_gpu_enable_command_buffer=`（等号后留空 = 关闭）。

完整的最小可用命令（以太网，每节点 1 进程 1 卡）：

```bash
# ---- 节点 A（chief）----
docker run --rm --gpus all --privileged --network=host --shm-size=8g \
  -e XLA_FLAGS="--xla_gpu_enable_command_buffer=" \
  -e JAX_COORDINATOR_ADDRESS=<A_ip>:12355 \
  -e JAX_NUM_PROCESSES=2 -e JAX_PROCESS_ID=0 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NCCL_SOCKET_IFNAME=<A_网卡> -e JAX_ENABLE_X64=1 \
  -v $PWD:/workspace/work -w /workspace/work \
  <image> python -m agent.likelihood.fit cases/<case> --no-check-shard

# ---- 节点 B（worker）：等 A 的 12355 监听后再起 ----
#   同上，但 JAX_PROCESS_ID=1、NCCL_SOCKET_IFNAME=<B_网卡>
```

`NCCL_SOCKET_IFNAME` 两边要各自写**本机**对外那块网卡（用
`ip -o -4 addr show` 核对），写错的表现是 NCCL 长时间重试后超时。

**纯以太网没有 PXN / GPU Direct RDMA**，会看到
`ibvwrap.cc ... lib wrapper not initialized` 的 NCCL WARN —— 这是"IB 存在但不可用、
已回退到 TCP socket"，不是错误。带宽按 1 Gbps 量级估算，不要套 IB 的数。

#### 怎么确认真的在跨节点跑，而不是静默退化

三件事一起看，缺一不可：

1. 每个 rank 打印的 `platform` 必须是 `gpu`（`jax.devices()[0].platform`）——
   只看 `len(jax.devices())` 会被"静默回退 CPU"骗过。
2. 两边的 `global_device_count` 相同且等于 `JAX_NUM_PROCESSES`。
3. 编译产物的 HLO 里能搜到 `all-reduce`。**没有 all-reduce 就是没通信**，
   此时"结果一致"毫无意义。

#### 多进程下取数组：两个静默陷阱

调试/落盘时需要把设备上的数组转成 numpy。多进程下 **`np.asarray(x)` 会直接抛错**，
而"只拼本地 shard"会**静默给出半长数组**（例如梯度 22 个分量只拿到 11 个）。
正确做法按布局分三支：

```python
def to_np(x):
    from jax.experimental.multihost_utils import process_allgather
    try:
        return np.asarray(x)                      # 单进程
    except Exception:
        pass
    if x.ndim == 0:
        return np.asarray(float(x.addressable_shards[0].data.reshape(-1)[0]))
    if x.is_fully_replicated:                     # 复制布局：本地就是全量
        return np.asarray(x.addressable_shards[0].data)
    g = np.asarray(process_allgather(x, tiled=True))   # 分片：注意 tiled=True
    return g                                      # 形状已等于 x.shape
```

两个易错点：`process_allgather(..., tiled=True)` **已经返回全局数组**，不要再按
"每进程一份"去拆（会退化成一堆标量）；不带 `tiled=True` 时才需要沿分片轴拼接。

自检办法（最省事的一条）：拿到数组后核对**长度是否等于参数个数**。梯度的长度必须
是 `n_free`；如果只有一半，就是踩了"只拼本地 shard"。这个检查比看数值更早发现问题，
因为半长数组的数值本身看起来完全正常。

#### worker 中途挂掉时会发生什么

**不要假设它会"干净失败"。** 实测（硬杀 worker 容器）：

* worker 退出码 137（SIGKILL），属预期；
* chief 先抛 `JaxRuntimeError: FAILED_PRECONDITION: NcclCommunicator aborted`，
  **但进程不退出**，卡住数十秒后才以 **SIGSEGV（rc=139）** 结束；
* chief 日志里**看不到 worker 的 Python 栈**（硬杀时对端没机会发送）；
* 不会走 STOP 超时那条路径（worker 死时 chief 通常正在 all-reduce 里）；
* 也不保证留下可用的 `result.json`。

所以编排脚本必须自己在**外部**加超时与看门狗，不能指望驱动返回结构化错误。
判定日志时注意两个假信号：`Traceback` 出现不代表 worker 的栈回传了（那是
chief 自己的栈，看**帧路径是不是本机**）；`OP_STOP` 出现在日志里也不代表超时
（异常栈里会把那一行源码打出来）。

### 3.3 放多进程数据：不要用会做全局比对的 helper

单进程里把 numpy 放上设备很随意，多进程下不能照搬。**`jax.device_put` 配
`MultihostSharding`，或 `multihost_utils.host_local_array_to_global_array`，会调用
`assert_equal` 把整份数组在进程间 gather 一遍**——数组到十几 GB 时这一步本身就把
最重的负载做了一次，而且失败信息极具误导性：

```
AssertionError: <class 'numpy.ndarray'> passed to device_put is not the same on each process
```

即使两边 **sha256 完全相同**也会报这句（比较的是 gather 后的表示，不是字节）。

正确写法是每个 rank 只传自己那份本地分片：

```python
def place_local(arr, mesh, process_index, num_processes):
    """每个 rank 只放自己那份，避免 assert_equal 的全量 gather。"""
    local = np.ascontiguousarray(np.split(arr, num_processes, axis=0)[process_index])
    return jax.make_array_from_process_local_data(
        NamedSharding(mesh, PartitionSpec("event")), local)
```

配套的两条：

* **分片数不能被进程数整除时，先报错，别让它静默退化成整份复制。** 复制在单卡
  规模下可能只亏时间（见 §2 的实测比例），但在接近显存上限的负载上会直接 OOM，
  而且 OOM 发生在很后面，容易被误判成"显存不够"。在 `--check-only` 阶段就断言
  `n % n_dev == 0`，报错信息里直接说清要换哪个数。
* 多卡想共用**同一份输入**做对比时，让基数同时是**所有**目标设备数的倍数。
  2 卡要偶数、3 卡要 3 的倍数 → 取 6 的倍数；`n_data` 和 `n_mc` 都要满足，
  只满足一个照样退化。

### 3.4 性能测量：四个会让你得出错误结论的坑

多节点测出来的数**经常不是算法或网络的性质**，而是环境与口径的性质。按以下顺序
排除，任何一条没排除都不要写进结论。前三条是物理归因，第四条是脚本自身。

**一、先确认共享集群上没人在用这些卡。** 这是最容易被忽略、影响最大的一条。
别的用户起一个训练任务，同一配置的耗时能被抬高**约一倍**（实测：同一模型、
同一输入，103.8 ms → 213.2 ms），足以把"接近线性的加速比"压成"1.4×"左右，
然后被错误地归因成带宽瓶颈。

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

测前测后各记一次，把 `utilization` 与占用进程写进记录。发现有人在跑就**等**，
不要抢。事后排查时 `ps -o lstart= -p <pid>` 能给出对方作业的启动时间，对照自己
日志的时间戳即可判断哪批数据被污染。

**二、别把固定开销归因给带宽——先算载荷。** 稳态迭代里跨节点传的不是事例数组
（事例只在初始化时加载一次），而是 `n_free` 个参数的标量归约。86 个参数 =
**688 字节**，1 Gbps 网一秒能传一亿多字节，差六个数量级。所以"跨节点慢"在小
规模上几乎总是**固定启动/同步延迟**，与带宽无关：

* 判据：固定开销 ≈ `t_N - t_1/N`。若它在不同事例数下基本不变，就是固定成本；
  若它随事例数线性增长，才轮到带宽或数据搬运。
* 想让加速比接近 N，就要让单次计算时间远大于这个固定成本。实测一个 3 卡布局
  从 6000 事例的 0.95× 到约两千万事例的 2.96×，跨度三个数量级。小规模下分布式
  为负是正常现象，别包装成"实现问题"。

**三、显存要报两个口径，且它不随规模单调。** XLA 分配器统计
（`peak_bytes_in_use`）与整卡 NVML `memory.used` 是两个数，前者漏掉 CUDA
context 与其他进程，后者才接近"卡还剩多少"。用容器外 20 ms 采样的 NVML，不要
用进程内自采样（采不到峰值）。另外**整卡峰值对规模非单调**：规模变大时 XLA 会换
重算/复用策略，实测出现过规模更大反而峰值更低的情况。所以：

* 别用"显存 ÷ 事例数"外推别的规模；
* 找容量上限要**实测扫**，二分定位 OOM 点；
* OOM 时记下**分配失败的字节数**，能区分"真不够"与"碎片"——换
  `TF_GPU_ALLOCATOR=cuda_malloc_async` 仍 OOM 就不是碎片问题。

**四、扫描脚本自身最容易出错的四处**（都会静默产出错误结论）：

* **输出目录名要含全部自变量**。只按 `layout` 命名，循环里每换一个规模就覆盖上
  一轮，最后只剩最后一组，而日志看起来完全正常。
* **基数和重复次数别相乘两次**。`--n-mc 900000 --tile 6` 是 900000×6，不是
  900000。想扫 900000 就固定基数、只改 tile。
* **仓库根探测**。放在仓库根的脚本用 `$(dirname $0)/../..` 会指到仓库外，判断
  一句 `[ -f ./agent/likelihood/fit.py ]` 再决定更稳。

### 3.5 跨节点收益里混着"卡数"和"拓扑"两个变量

2+1（两个节点）对比同机双卡时，**同时**变了卡数和拓扑。想分离必须加同卡数拓扑点
（如 1+1 跨节点 vs 同机双卡），否则只能报"该配置"的整体收益，不能说成网络代价。
报告里要写清每节点的卡数分布。

## 4. 没有多卡时怎么验证分片

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu \
  $PY -m agent.likelihood.fit cases/<case> --check-only --json
```

应当在 `shard_check.ok = true`、`n_sharded > 0`、`all_reduce = true`。
（`XLA_FLAGS` 必须在 import jax 之前生效，即放在环境变量里。）

## 5. 单卡 / 多卡性能注意

* 逐事例路径（含浮动线形）下 `dplex` 已经是实测最优路径；若全部质量与宽度固定，可通过 `--impl` 接入 $M$ 矩阵（Gram）+ Data 预融合 `complex128` 快速路径（见 `references/gram-matrix-accel.md`），把 MC 侧压缩为 $O(M^2)$ 常数开销。
* `Newton-CG` 每步要一次 `hessp`；`--method L-BFGS-B` 可省，但收敛慢。
* 全量 mc（百万级）时，分片是主要手段；事例数不能被设备数整除时会退化成
  复制，尽量让 `n_mc` 能被卡数整除。
* 驱动把 `x` 用 `NamedSharding(P())` 复制到每卡；`data_*` 才分片。

### 5.1 怎么量才算数

* **算子级、分开量**：`nll` / `grad` / `hvp` 各自 warmup 一次，再跑 N 次取
  中位数。混在一起量只能得到"一次迭代"，看不出瓶颈。
* **编译单列**：首次调用含 XLA 编译（几十秒到几分钟），别混进稳态。
  多进程时每个 rank 各编一份，墙钟取最慢的那个，不是 N 倍。
* **强扩展效率随算子变小而下降**：同一模型 4 卡，`hvp` 85%、`grad` 75%、
  `nll` 66%。这是每次调用的固定开销（请求广播、all-reduce 延迟、每卡数组变小），
  不是带宽；数据量大一个数量级会更接近 4×。别拿小算子的 66% 去否定分片。
* **不要跨语义比墙钟**：旧式"每卡一个独立拟合、各看 1/N 数据"和"1 个拟合看全量"
  不是一回事。要么比同一份似然的单次求值，要么比同一份数据的端到端收敛，
  外加每卡显存。
* 完整方法与被移植项目的实测数字：`legacy-fit-object-port.md` §5。

## 6. 排错

| 现象 | 原因 |
|---|---|
| `load_data 必须返回 numpy 数组` | 生成代码在 `load_data` 里用了 `jnp.asarray` |
| `分片结果与单卡不一致，拒绝拟合` | 分片沿错轴、`N % n_dev`、漏了前缀、或数值本身依赖单卡顺序 |
| `all_reduce=false` | 数据被闭包捕获 / 在 `load_data` 里就做了归约 |
| 多进程卡住 | 各进程的 collective 次序不一致（通常是某进程提前 return 或异常） |
| **GPU0 100%、其余卡 0%、日志停在最后一条 INFO** | chief 侧有一次 jit 没走 dispatch（有限差分/计时/调试路径最容易漏），见 §3.1 |
| `processes=N devices=N` 但慢 100 倍 | JAX **静默回退 CPU**：某 rank 的 `CUDA_VISIBLE_DEVICES` 指向不存在的卡（节点 `gres` 与实际卡数不符）。日志里有 `Falling back to cpu`；再查 `jax.devices()[0].platform`，别只看个数 |
| `L(x0)` 是 `nan` | `I` 有 0、log(0)；用 `tiny` 截断，或检查传播子极点 |
| 结果与 `--check-only` 的 `L_x0` 不同 | `--n-data/--n-mc` 或 `--basis` 与 check 时不一致 |
| `ndarray passed to device_put is not the same on each process`，但两边 sha256 相同 | 用了会做跨进程全量比对的 helper（`assert_equal`），见 §3.3；改用 `make_array_from_process_local_data` |
| 大样本上 `Out of memory while trying to allocate N GiB`，N 远大于预期 | 事例数不能被设备数整除 → 整份复制。先在 `--check-only` 断言整除，见 §3.3 |
| 同一配置两次跑差近一倍 | 共享集群上别人在用卡，见 §3.4 第一条；测前测后各记一次 `nvidia-smi` |
| 跨节点"带宽饱和"、加速比卡在某个值 | 先算跨节点载荷（通常只有 `n_free` 个 double），量级对不上就不是带宽，见 §3.4 第二条 |
| 显存峰值随规模非单调 | XLA 在小/大规模换重算策略；别外推，实测扫，见 §3.4 第三条 |
| 扫描结果只剩最后一组 | 输出目录名没含全部自变量，被后一轮覆盖，见 §3.4 第四条 |
