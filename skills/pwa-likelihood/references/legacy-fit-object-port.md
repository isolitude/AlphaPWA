# 把旧版 `fit_object_*.py` 移植成原生 JAX 多进程

适用：拿到一份 **pwacg（PWA 代码生成器）** 写出来的 `fit_object_*.py` —— 典型特征是
`multiprocessing.Process` + `Process_Initializer_Generator` + `device_put(...)` +
「每张卡跑一个独立拟合」—— 要改成「**一个拟合用满所有卡**」的原生 JAX 形式。

## 1. 五处必须改的地方

| 旧 | 新 | 为什么 |
|---|---|---|
| 数据 `array_split` 成片，每进程一份 | 全量数据 + `Mesh("event")` + `NamedSharding(P("event"))` | 一个拟合用满所有卡 |
| `self.data_*` 闭包捕获 | 作 `jit` 的**显式参数** `data["data_*"]` | 闭包常量会被编进 jaxpr，mesh 下退化成"每卡一份副本"，分片白做 |
| `thread_likelihood` 手工拼 data/mc/grad/hvp | 对一个标量 `nll` 做 `grad` / `jvp(grad)` | 数学恒等；跨卡归约交给 XLA all-reduce |
| 每张卡各自 `scipy.optimize.minimize` | 只有 chief 跑 minimize，其余进程 `serve_optimizer_requests` | 一次拟合 |
| `step_function`（先验/lasso）写在每个分片里再求和 | 只加一次 | 否则先验被乘上分片数 |

chief/worker 协议：`multihost_utils.broadcast_one_to_all` 广播
`{op, x, vector}`，worker 收到后执行同一个 `jit_nll/jit_grad/jit_hvp`。
`OP_STOP` 退出；`sync_global_devices` 在进入服务循环前对齐。

## 2. 别手抄公式：用生成器 + 逆变换断言

写一个一次性生成器，而不是手工把几千行的物理搬一遍：

1. 用 `ast` 从 reference 里抠出 `PWAFunc` 的每个方法（`__init__` / `jit_request` /
   手工 `hvp_*` 丢弃，其余全留）；
2. 只做机械替换 `self.data_foo` → `data["data_foo"]`（likelihood 方法签名多一个 `data`）；
3. **断言逆变换能逐字还原 reference 原文**，再做长度/下标检查
   （槽位总数、自由参数个数、下标不越界、物理里用到的 `data` 键 ⊆ 数据键表）。

这样物理公式一个字都不用手工重打，改模板也不会污染物理；换模型时重新生成即可。
生成一次、入库一次，之后只改模板。

## 3. 验证阶梯（按顺序，别跳）

| 级 | 检查 | 判据 |
|---|---|---|
| 0 | 生成器 `--check` | 逆变换逐字一致；槽位/下标/数据键齐全 |
| 1 | CPU 合成数据跑一次 `check-only` | `nll` 有限、`grad` 有限、`hvp` 形状对 |
| 2 | 有限差分 vs autodiff | 相对偏差 ≤ 1e-8（实测可到 1e-10） |
| 3 | 1 卡 vs N 卡分片 | `nll` / `grad` 完全相同 |
| 4 | 2 进程 `jax.distributed`（CPU/Gloo） | 与单进程同值，协议正常退出 |
| 5 | 集群 N 卡 `--check-only` + FD | 同上；同时记编译/单算子耗时 |
| 6 | 正式拟合 | 收敛、误差有限、结果与已知值同量级 |

## 4. 坑（都是实测踩过的）

1. **每一个 `jit` 调用都是 collective。** 分片数据上的 `jit_nll` 里有 all-reduce，
   所以 chief 侧任何额外求值（有限差分、benchmark、调试打印）都必须先
   `dispatch(OP_OBJECTIVE/OP_GRADIENT, ...)` 让 worker 一起算，并且必须
   **发一个请求 → 立刻算这个点**。写成"先发两个请求再算两个点"会让 chief 和
   worker 进入不同的 jit，collective 次序错位 → 死锁。
   **症状：GPU0 利用率 100%、其余 0%，日志停在最后一条 INFO 再也不动。**
2. **CPU fallback 是静默的。** 节点 `gres` 报 4 张卡、`nvidia-smi -L` 只有 3 张时，
   第 4 个 task 的 `CUDA_VISIBLE_DEVICES=3` 会让 `cuInit` 失败，JAX 打一条
   `Falling back to cpu` 就继续跑；此时 `len(jax.devices())` 仍是 4（其实是 4 个
   **CPU** 设备），"processes=4 devices=4" 看着完全正常，只是慢 100 倍。
   检查 `jax.devices()[0].platform == "gpu"`，并在启动日志里打印每个 rank 的
   platform。作业脚本按 `nvidia-smi -L` 的实际卡数收缩进程数。
3. **事例数不能被卡数整除 → 静默复制。** 把复制了哪些数组打出来
   （`warning: N/M arrays are REPLICATED (...)`）。代价按算子不同：双道合并拟合里
   8 个 data 张量复制只值 **6%**（`nll` 7.0→6.6 ms），因为 data 项远小于 MC 项；
   不要一看到复制就以为是大问题，先量。
4. **旧代码的 `array_split` 分片不等长会炸。** `onp.array(list_of_slices)` 要求
   各片形状一致；`data_slices` 必须整除**所有**要切的事例数。KK=23109、ππ=37144
   互质 ⇒ 旧版只能 `data_slices=1` ⇒ 单进程全量 ⇒ 16 GB 卡上编译 grad 直接 OOM。
   移植前先算 gcd；这也是"旧版多卡路径不可用"的常见原因。
5. **合并两个道时先验会加两次。** 共享共振（f0(1710)、f0(2100)、f2(2150)）的质量/
   宽度 Gaussian 在 KK 和 ππ 的 `step_function` 里各写一遍，等效 σ 缩小 √2。保真
   移植可以保留，但要在文档里写明；要改就只在一个道里加。
6. **权重文件可能根本没进似然。** 参考实现里 `weight_*.npy` 被读入、`device_put`、
   甚至塞进 data pack，但 `data_likelihood` 里压根没用（非加权拟合）。照抄前先
   grep 权重变量是否出现在似然表达式里；加权/非加权决定 `N` 用原始事例数还是
   有效事例数（如 23109 vs 21181.6），两者结果不可直接比。
7. **硬编码常数。** `N*log(sum_mc/925000)`、truth 只取前 150000 条 —— 换 MC 样本
   或改事例数就静默偏。做成环境变量 + 启动时打日志。
8. **参数槽位是手工常量。** `ARGS_LIST` / `FLOAT_LIST` / `theta_index` / 名字表
   必须同步；生成器里检查长度、唯一性、`max(FLOAT_LIST) < len(ARGS_LIST)`，
   并把"物理用到的数据键 ⊆ 数据键表"也断言掉。

## 5. 性能对比怎么做才算数

* **算子级**：warmup 一次，再跑 N 次取中位数；把 `nll` / `grad` / `hvp` 分开量。
* **编译单列**：首次调用含 XLA 编译（几十秒到几分钟），别混进稳态。
* **强扩展效率随算子变小而下降**：同一个模型 4 卡，`hvp` 85%、`grad` 75%、
  `nll` 66%。这是每次调用的固定开销（请求广播、all-reduce 延迟、每卡数组变小），
  不是带宽；数据量大一个数量级会更接近 4×。
* **不要跨语义比墙钟**：旧版 4 进程 = 4 个各看 1/4 数据的**独立拟合**，
  新版 4 卡 = **1 个**全量拟合。"每轮耗时"看着差不多，产出的东西不一样。
  要比就比：同一份似然单次求值、同一份数据的端到端收敛、以及每卡显存。
* 量级参考（V100-16GB，199 自由参数的双道合并）：单卡 `nll` ~19 ms / `grad` ~70 ms /
  `hvp` ~144 ms，4 卡 ~7 / 23 / 42 ms；显存 14.4 GiB（单卡，贴 16 GB 上限）
  → 5.1 GiB/卡；编译 ~100 s。
