---
name: pwa-likelihood
description: >-
  AlphaPWA 的端到端似然流水线与加速实践——选道、写 spec/case.toml、从四动量构建张量缓存、协变张量与级联螺度
  双内核振幅公式校验、用自带 agent 或手写生成 per-case likelihood.py、质量宽度全部固定时用 M 矩阵（Gram）
  与 Data 预融合加速、跑数值验证与 JAX 拟合、配置单机多卡/多进程多节点（含纯以太网跨节点）、并与 tf-pwa 保持数值一致。
  当任务涉及 AlphaPWA 的 case、张量缓存振幅校验、似然实现、固定线形 M 矩阵加速或 tf-pwa 对拍时使用；
  纯 engine 底层开发不需要。
whenToUse: 当任务涉及 AlphaPWA 的 case、张量缓存内核振幅公式校验（协变 vs 级联螺度）、似然、固定线形 M 矩阵加速或 tf-pwa 对拍（agent/likelihood、agent/tensor 等）时先读本 skill；纯 engine 底层开发不需要。
---

# AlphaPWA 似然流水线

一个 **case = 一个末态**。同一末态下的所有共振族（多份 spec）在**同一个**
likelihood 里相干求和。工具都在 `agent/`（随包发布），示例 case 在
`analyses/fit_examples/cases/`。

**所有命令的 cwd 都是仓库根 `AlphaPWA/`。** 只有一处例外会标注。

路径约定：`agent/`、`analyses/`、`docker/` 开头的路径都相对**仓库根**；
`references/*.md` 相对**本 `SKILL.md` 所在目录**。

## 0. 环境（先做，30 秒）

```bash
cd AlphaPWA
export PY="env PYTHONPATH=$PWD python"                          # 或指向已装 jax 的虚拟环境 python
export PWA_CASES_ROOT=$PWD/analyses/fit_examples/cases          # 按名字找 case 的工具要它
$PY -c "import jax; print(jax.__version__, jax.devices())"
```

* 确保所用 Python 环境已安装 `pyproject.toml` 中的 `runtime` 依赖（`jax`、`numpy`、`scipy`、`toml` 等）。
* `agent.cli` 会构造 openai client：若 shell 的 `NO_PROXY` 含 `[::1]`，httpx 会抛
  `Invalid port: ':1]'`。跑 cli 前 `unset NO_PROXY no_proxy HTTP(S)_PROXY ALL_PROXY`。
* 不设 `JAX_ENABLE_X64` 也行——生成代码自己 `jax.config.update("jax_enable_x64", True)`。

## 1. 流水线与每步的判据

| # | 步骤 | 命令（cwd = AlphaPWA） | 产物 | 通过判据 |
|---|---|---|---|---|
| 1 | 选道 + 写 spec | `$PY -m agent.tensor check <spec.toml>` | spec | 校验通过（拓扑/量子数/道表） |
| 2 | 写 `case.toml` | 手写 | 族、传播子、冻结/先验 | `build` 读得动 |
| 3 | 构建缓存 | `$PY -m agent.likelihood.build.case build <case>` | 四动量、张量、参数表、`fit_start` | 见 `index.toml`、`logs/build.log` |
| 4 | 生成 likelihood | 自带 agent，或手写（见 §4） | `cases/<case>/likelihood.py` | `verify_impl` PASS（60/60；单基 38；样板 61） |
| 5 | 拟合 | `$PY -m agent.likelihood.fit <case> --basis …` | `fit/<basis>/result.json` | `--check-only` 有限、分片对拍 OK |
| 6 | 多卡/多节点 | 见 §6 | 同一份 `result.json` | 分片前后 `L`/`grad` 一致 |
| 7 | 与 tf-pwa 对齐 | 见 §7 | 对拍记录 | 同一批事例、同一组耦合下 `ΔL ≤ 1e-8`（逐位 1e-12） |

**顺序不能跳**：道表决定张量行序，行序错了后面全是静默错误；`fit_start` 的
`[scale]` 决定耦合坐标，likelihood 里再自己算一遍就会换模型。

## 2. 选道（决定一切的一步）

三条硬约束，按顺序检查：

1. **末态**：`[input].keys` 的顺序 = npz 的键 = 张量的道轴顺序 = 耦合名。
   定了就不能改。
2. **树**：只支持两体衰变；顶层和每个中间节点的 `daughters` 写全。
3. **量子数**：宇称守恒 `P_a = P_b P_c (-1)^l`，角动量三角
   `|l-s| ≤ J_a ≤ l+s`，`s ∈ [|J_b-J_c|, J_b+J_c]`。

给了所有粒子的 `parity` 和 `J` 时，spec 会**自动枚举** `(l,s)`（上限
`[chain].l_max`）。**显式 `[[channel]]` 必须与枚举结果逐项一致**，否则直接报错
（`[chain].check_channels = false` 可关，用于子集）。

需要显式道表的典型情况（详见 `references/channels-and-config.md`）：

| 情况 | 怎么写 |
|---|---|
| 置换族/旁观者交换（同一共振、两种配对） | 每条一个 `[[channel]]`，用 `tree = {…}` 写镜像树 |
| 一条道内部要逐节点 `(l,s)` | `ls = { 节点 = [[l,s]], … }`（helicity_cascade 用） |
| 辐射链（(l,s) 不是完备标签） | 按 `radiative_rank` 或 tex 道表给条数，`check_channels` 另设 |
| 两个衰变道共用耦合（tf-pwa `var_equal`） | `[[family]] tie = { 跟随道 = "领头道" }` |

**表象能力边界**（选错会在 emit 时失败或静默算错）：

| basis | 适用 | 限制 |
|---|---|---|
| `cartesian`（kernel `covariant`） | 有手写协变道函数 `agent/tensor/chains/<chain>/<channel>.py` 的链 | 没有道函数就 `LookupError`；置换族通常没有 |
| `helicity_cascade` | 通用，任意树深、逐节点 `(l,s)`、`W^n`；设 `formalism = "jacob_wick"` 支持半整数自旋、开外自旋与 $0^-$ 母粒子 | 产物是复数（dplex 两实数）；`jacob_wick` 输出 `<chain>_spin.npy` + `.npy.json`，在 `load_data` 中按简报投影展平为 `(n_ch, N, K)` |
| `omega` | 旧内核 | 树深 ≤ 2 且**所有道共用同一棵树**，否则静默错（spec 会拒绝） |

新 case 默认出 `cartesian` + `helicity_cascade` 两份；同一顶点约定下两者只差逐道常数 $k_a$，
是用两套独立实现快速排查振幅公式 bug 的最强自检（含固定质量点回归区分“实现 bug”与
“母系投影/依赖运动学换基 $\mathsf N(\xi)$”的方法，详见 `references/covariant-vs-helicity-check.md`）。

## 3. 配置：spec 与 `case.toml`

* **spec**（`agent/tensor/specs/*.toml` 或 `<case>/specs/`）：`[chain]` +
  `[input]` + `[particles.*]` + `[[channel]]` + `[[basis]]`。
  字段表见 `references/channels-and-config.md` §3。
* **case.toml**（人手写，生成器只读不写）：`[case]`（可选 `polarization = "ee_transverse" | "unpolarized"` 或 `mother_spins = [...]`）+
  可选 `[[p4]]`（data/mc/truth 各一份文件）+ `[[family]]`。
  字段表与传播子目录见 `references/channels-and-config.md` §4–§5。

`[[family]]` 关键点：

* `spec` 指向一份 spec；**同一个 case 的多个族共享同一批四动量**。
* `propagator` 取 `PROPAGATORS` 里的名字（`BW` / `BWR_tf` / `flatte_tf` /
  `flatte980` / `none` …）；参数名随种类变，`propagator_fixed` 冻结。
* `node` 指定线形用哪个子系统的 s；不写则自动推断（顶层非末态 daughter）。
* 逐道覆盖：`propagators = ["R"]`、`channel_propagators = {道 = [...]}`；
  多级线形用 `[[family.aux_propagator]]`（如 φ 的 BW 再乘一次）。
* `tie`：跟随道没有参数行，归一化因子取领头道的。

## 4. `likelihood.py`：两条路，同一份契约

契约（验证器与拟合驱动都依赖，不能改）：

```python
def load_data(case_dir, basis, n_data=0, n_mc=0) -> dict[str, numpy.ndarray]
def initial_args(case_dir, basis) -> numpy.ndarray
def intensity(args, data, prefix) -> (N_prefix,)
def likelihood(args, data) -> 标量
```

### 4a. 用自带 agent 生成

材料（确定性，不经 LLM）：

```bash
$PY -m agent.likelihood.gen.make_brief <case_dir> --out /tmp/brief.md
$PY -m agent.likelihood.gen.build_materials \
    --cases-root $PWA_CASES_ROOT --out-dir analyses/<analysis>/gen_llm/fragments <case>
$PY -m agent.likelihood.gen.build_materials --check --out-dir …   # 复核 prompt 与模板一致
```

pipeline：`analyses/<analysis>/gen_llm/llm_config_likelihood.toml` 里是
「一个 python stage（`check_prompts`）+ 每 case 一个 agent stage」。跑：

```bash
unset NO_PROXY no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml --check-only
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml --stage generate_<case>
```

agent 的判据就是自己跑 `verify_impl` 直到 PASS，并把输出写进
`cases/<case>/logs/verify.txt`。配置骨架直接抄
`analyses/fit_examples/gen_llm/llm_config_likelihood.toml`。

### 4b. 手写

读三份材料，按样板写：

1. `agent/likelihood/gen/templates/likelihood_requirements.md`（**通用规则**，
   接口/数学/归一化/坑，必须逐条满足）
2. `agent/likelihood/gen/templates/reference/likelihood_reference.py`
   （`psi_phif_4k` 的完整实现，形状与文风照它）
3. `agent/likelihood/gen/make_brief.py` 产出的简报（这个 case 的事实：
   张量路径/形状、参数行、传播子、scale）

规则速记（详细推导见 `references/likelihood.md`）：

* **R1 只读数值**：运行时只读 `.npy/.npz/fit_start.<basis>.toml`；不读
  `case.toml`/`specs/`/`resonances_config.toml`/`index.toml`。
* **R2 用公式函数**：`dplex.BW`、`propagators.*`，不要自己 `evaluate("BW")`。
* **R3 只属于这个 case**：不 import 别的 case。
* 振幅：先逐道乘线形，再逐族对道相干求和，最后族间相干：
  `I(e) = Σ_k |Σ_R Σ_i g_i·scale_R[i]·f_i·W_i|²`。经典 `1-- → 标量` 取横向槽位
  （cartesian `(0,1)`；helicity `(0,2)`）；`jacob_wick` 开自旋 / `0-` / 半整数案例按简报 §7 投影母粒子轴并展平为 `K` 列。
* `g_i·scale` 的 `scale` 来自 `fit_start.<basis>.toml` 的 `[scale]`，
  **不要自己算 1/mean|T|、不要换 x0**。
* `n_data=0`/`n_mc=0` = 全部；超过总数截断。单文件切分：
  `data = t[:, :n_data]`，`mc = t[:, n-n_mc:]`（**不是**尾段拼接）。
* 复数用 dplex（两个实数）；`propagators.*` 返回原生复数，转一下。
* x64 显式 `jax.config.update`。
* 罚项按简报**写死**：开就写，关就完全不写。

### 4c. 验证（唯一判据）

```bash
$PY -m agent.likelihood.verify.verify_impl \
    cases/<case>/likelihood.py cases/<case>
# 单基快速：--basis cartesian | --against <参考.py>（现场比，不读 baseline） | --tol 1e-12
```

失败先看 `logs/verify.txt` 的第一条 FAIL：`A.base x0 L/grad` 是坐标/归一化，
`B.self grad vs FD` 是实现，`K.contract` 是接口（numpy/分片/事例轴），
`rules` 是 R1/R2/R3。

### 4d. 固定线形加速：Gram / $M$ 矩阵快速路径

仅当**全部质量、宽度与线形参数完全冻结**（有任一线形参数浮动则**严禁**使用）时，总振幅仅线性依赖 $M$ 个独立复耦合 $g \in \mathbb{C}^M$。可将 MC 积分压缩为常量 $M \times M$ 厄米半正定 Gram 矩阵，彻底解耦 $N_{\mathrm{MC}}$：

* **流式构建 $M$ 后即释放 MC**：在 `load_data` 中按批将 MC 基振幅（共轭镜像树 `tie` 必须先各自乘 `scale`、各自不变量线形与张量，再相干累加进同一独立列）展平为 $(KB, M)$，累加 $R^\top R + I^\top I$ 与 $R^\top I - I^\top R$ 后除以 `n_mc`（不是 `K * n_mc`），对称化打包为 `gram_c`（`complex128`），随即 `del` 全部 MC 原始数组。
* **Data 侧预融合 `complex128`（推荐）**：同步预乘固定线形并合并为连续数组 `data_chi_c`（`(N_data, K, M)`），在 `likelihood` 中化为单次 `data_chi_c @ g` 与 `jnp.real(jnp.vdot(g, data["gram_c"] @ g))`（注意必须用 `jnp.vdot` 而非 `jnp.dot`），`jax.grad` 与 `HVP` 自动穿过。
* **键名与校验边界**：`gram_c` **不能以 `mc_` 开头**（否则触发 `place_data` 按事例轴切分/报错）。保留标准 `<case>/likelihood.py` 过 `verify_impl`；加速版另存为 `<case>/likelihood_gram.py`，先通过多点（含非零相位）`L / grad / HVP` 相对误差 `< 1e-12` 与矩阵厄米/正定等价门禁，再用 `python -m agent.likelihood.fit <case> --impl <case>/likelihood_gram.py` 运行。完整公式、源码模板与排错表见 `references/gram-matrix-accel.md`。

## 5. 拟合

```bash
$PY -m agent.likelihood.fit cases/<case> --basis cartesian \
    --n-data 10000 --n-mc 1200000 --maxiter 200          # 0 = 全部（默认）
$PY -m agent.likelihood.fit cases/<case> --check-only    # 只编译+求值+分片对拍
```

输出：`<case>/fit/<basis>/{x.npy, errors.npy, hessian.npy, result.json}`。
`result.json` 里有 `L_start/L_final/nit/n_free/devices/success`、与 `paths` 一一对应的
`x`/`errors`（Hessian 用 `pinv`，模长与整体相位两个零方向是常态）。

## 6. 多 GPU / 多进程

* **单机多卡**：直接跑 `fit`，JAX 看到几张卡就用几张；驱动按**事例轴**分片
  （`data_*`/`mc_*`/`truth_*`），其余数组复制。多卡单进程默认先做
  `shard_check`（2 卡 vs 1 卡），不一致拒绝拟合；`--no-check-shard` 跳过。
* **多进程多节点**：每节点一个进程，环境变量
  `JAX_COORDINATOR_ADDRESS`、`JAX_NUM_PROCESSES`、`JAX_PROCESS_ID`；
  只有 chief 跑 SciPy，其余进程服务 objective/grad/hessp。
* **chief 侧任何 `jit` 求值都要走 dispatch**：分片数据上的 `nll/grad/hvp` 含
  all-reduce，漏一次（有限差分、计时、调试打印）就 collective 错位死锁——
  症状是 **GPU0 100%、其余卡 0%、日志停在最后一条 INFO**。见
  `references/fit-and-multigpu.md` §3.1。
* **整除与 CPU 回退**：事例数不能被卡数整除 → 静默复制（先打日志、先量：本仓库
  实测只值 6%）；`jax.devices()` 个数对**不代表**在用 GPU——某 rank 的
  `CUDA_VISIBLE_DEVICES` 无效时会静默回退 CPU，看 `platform` 别看个数。
* **CPU 模拟 2 卡**：
  `XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu $PY …`
* **docker**：`docker/README.md` 提供了单机/多节点模板及部署说明；
  `docker/run_fit_multinode.sh --workdir <dir> --config <node_config.toml>` 是同步/编排脚本
  （挂 `/workspace/work`，跑 `<workdir>/<container.script>`）。要跑 `agent.likelihood.fit`，
  把 `script` 指向一个调用该模块的包装脚本，或按 `docker/README.md` 模板逐节点启动容器。
* 环境：`XLA_PYTHON_CLIENT_PREALLOCATE=false`、`JAX_ENABLE_X64=1`、NCCL 变量见
  `docker/node_config_example.toml`。
* **纯以太网多节点**（无 IB/RoCE）：三处默认配置会直接失败——容器 `/dev/shm`
  只有 64 MB（要 `--shm-size=8g`）、CUDA graph 与跨节点 all-reduce 不兼容
  （要 `XLA_FLAGS=--xla_gpu_enable_command_buffer=`，注意
  `--xla_gpu_graph_level` 是**不存在**的 flag）、worker 不能先于 chief 启动。
  确认真的在跨节点跑要看 `platform == "gpu"` + `global_device_count` +
  HLO 里有 `all-reduce` 三条一起，缺一不可。多进程下取数组时
  `np.asarray` 会抛错、而"只拼本地 shard"会**静默给半长数组**。
  **worker 崩溃不是干净失败**：chief 卡数十秒后 SIGSEGV(rc=139)，拿不到 worker
  的栈，也不留 `result.json`，编排侧必须自己加超时。详见
  `references/fit-and-multigpu.md` §3.2。
* **放多进程数据别用会全量比对的 helper**：`device_put` + `MultihostSharding`、
  `host_local_array_to_global_array` 内部会 `assert_equal` 跨进程 gather 整份数组，
  十几 GB 时既慢又报**误导性**错误（两边 sha256 相同也说 "not the same on each
  process"）。用 `make_array_from_process_local_data` 每 rank 只传本地分片。
  整除要在 `--check-only` 就断言，别让复制静默发生、最后以 OOM 的形式暴露。
  见 §3.3。
* **性能测量的四个坑**（不排除就不要写结论）：① 共享集群上别人在用卡，同一
  配置能差一倍，测前测后各记一次 `nvidia-smi`；② "跨节点慢"先算载荷——稳态
  迭代只传 `n_free` 个参数（86 个 = 688 字节），量级对不上就不是带宽，是固定
  启动/同步开销（固定开销 ≈ `t_N - t_1/N`，基本不随事例数变）；③ 显存报
  XLA 分配器 + 整卡 NVML 两个口径，且**峰值对规模非单调**，找上限要实测扫、
  二分定位 OOM；④ 扫描脚本的输出目录名必须含全部自变量（否则被覆盖）、基数与
  tile 别相乘两次。见 §3.4。
* **跨节点收益混着卡数**：2+1 同时变了卡数与拓扑，要分离得加同卡数点（1+1）。
  见 §3.5。

详见 `references/fit-and-multigpu.md`。把**现成的** `fit_object_*.py`（pwacg 生成的
multiprocessing 版）改造成这套写法，见 `references/legacy-fit-object-port.md`。

## 7. 与 tf-pwa 保持一致

"一致"指：**同一批事例、同一组耦合**下，振幅（逐道）与似然（含梯度）相同到
数值精度；不是"看起来差不多"。

必查清单（详见 `references/tfpwa-parity.md`）：

| 项 | tf-pwa | 本仓库 |
|---|---|---|
| 四动量 | `phasespace.generate_phsp`，输出 `(E,x,y,z)` | `layout = "x,y,z,E"`，`gen_phsp_tfpwa.py` 换序 |
| 跑动宽度 | `BWR` + Blatt-Weisskopf `B'_l`，`Particle.d = 3.0` | `propagators.BWR_tf` / `BWR_tf_s2`，`static = {l, d, m1, m2}` |
| Flatté | `amp/flatte.py`，阈值下解析延拓 | `propagators.flatte_tf`（不是 `flatte980`） |
| W^n（Chung Eq.64） | `add_covariant_term` + barrier | `[[basis]] wn = true`（helicity_cascade）；协变由 `ε·p_母` 隐含 |
| 共用耦合 | `var_equal` | `[[family]] tie` |
| 归一化 | 张量逐道缩放，耦合吸收 | `fit_start[scale]`，likelihood 只乘不改算 |
| 初态动量 | 逐事例 | `[chain] psi_from = "event"`（真实样本默认 static 会差 1e-9） |

⚠️ **tf-pwa 有一个已知 bug**：`HelicityDecay.get_barrier_factor2` 里 n 的判据写成
`l - J + outs[0].J + outs[0].J`，第二项应为 `outs[1].J`。只在
`barrier + add_covariant_term` 同时开时触发，误差不能吸收进耦合。对拍前需将
tf-pwa 中 `tf_pwa/amp/core.py` 对应行改为 `outs[1].J`，或按 Chung
Eq.64 自己算（详见 `references/tfpwa-parity.md` §4）。

**对拍步骤**：

1. 固定同一批事例（前缀切片，不重抽）。
2. 把 tf-pwa 的耦合换算到本 case 坐标（`g = c/σ · κ/sc`）。
3. 逐道比 `|T|`（或 `I`），再比 `L` 与整条 `grad`。
4. 判定：逐道 ≤ 1e-12；`ΔL` ≤ 1e-8（不同实现）；同一实现两基 ≤ 1e-12。
5. 记录写进 `cases/<case>/logs/`，不要只贴结论。

## 8. 排错索引

| 现象 | 先查 |
|---|---|
| `verify_impl` 的 `A.base x0 L` 差很多 | `fit_start[scale]`、`n_data/n_mc` 切分、横向槽位 |
| `grad vs FD` 失败 | `|A|²` 写成 `Re(A)²`、线形乘在求和之后、缺 `g` 的 scale |
| `K.contract` 失败 | `load_data` 返回 jnp、事例轴不对、0 当空 |
| `emit` 报 `LookupError` | 该 chain 没有手写协变道函数；改用 `helicity_cascade` |
| 张量形状对但数不对 | 道表顺序、`tree` 镜像、`ls` 逐节点 |
| 协变与级联螺度逐道标定残差大 | 先查 `EPS_A`/四动量序/$W^n$/位垒半径；若单质量点联合回归残差 $\sim 10^{-14}$ 但随质量漂移，多为不同协变顶点约定间的换基 $\mathsf N(\xi)$（如母系投影），见 `references/covariant-vs-helicity-check.md` |
| 拟合起点 `L` 巨大但能下降 | 归一化没做/做重、`coupling_init`（量级差大用 `balanced`） |
| 多卡结果与单卡不同 | 分片沿错轴、`N % n_dev`、数组没加 `data_/mc_` 前缀 |
| GPU0 100%、其余 0%、日志不动 | chief 侧有一次 `jit` 没走 dispatch（FD/计时/调试路径），collective 错位 |
| `devices=N` 但慢 100 倍 | 静默回退 CPU：查 `jax.devices()[0].platform` 和日志里的 `Falling back to cpu` |
| `not the same on each process`，但两边 sha256 相同 | 放数据用了会跨进程全量比对的 helper；改 `make_array_from_process_local_data`（fit-and-multigpu §3.3） |
| 大样本 OOM，失败字节数远大于该规模应有值 | 事例数不能被设备数整除 → 整份复制；在 `--check-only` 断言整除（§3.3） |
| 同一配置两次跑差近一倍 | 共享集群上别人在用卡；测前测后各记一次 `nvidia-smi`（§3.4） |
| 加速比卡住、疑似"带宽饱和" | 先算跨节点载荷（通常只有 `n_free` 个 double），量级不符就不是带宽（§3.4） |
| 显存峰值随规模非单调 | XLA 换重算策略所致；别外推，实测扫并二分定位 OOM（§3.4） |
| 与 tf-pwa 差 1e-3 | K* 的 `|q|²` 用了常数 m_φ（要 `s2` 逐事例） |
| 与 tf-pwa 差 1e-9 | `psi_from`、`free_params` 精度（`%.17g`）、`d=3.0` |
| 浮动线形用固定 $M$ 矩阵跑“收敛” | 只要线形参数未冻结，固定 $M$ 矩阵就是静默错梯度；立刻切回逐事例 `likelihood.py` |
| `gram` 路径纯实点对、加相位立刻错 / 差 `N_data·log K` | 用了 `jnp.dot` 未取左共轭（要 `jnp.vdot`）；构造 $M$ 时误除了 `K * n_mc`（应除 `n_mc`） |
| `gram` 版在 `fit.py` 报共同轴错误 | Gram 矩阵键名以 `mc_` 开头被误当成逐事例数组（改用 `gram_c`） |

## 9. 参考文件

* `references/channels-and-config.md` — 选道、spec/case.toml 全字段、传播子表
* `references/build-cache.md` — 四动量格式、`case.py build` 各环、产物与检查
* `references/covariant-vs-helicity-check.md` — 协变张量 vs 级联螺度跨表象自检、固定质量点换基诊断、$\psi\to\phi f_2$ 母系投影与五道换基参考推导（张量缓存内核开发排错用）
* `references/likelihood.md` — 接口契约、数学、dplex、验证器、agent pipeline
* `references/gram-matrix-accel.md` — 质量宽度固定时的 $M$ 矩阵（Gram）+ Data 预融合加速、流式构建、契约适配与等价性门禁
* `references/fit-and-multigpu.md` — 拟合驱动、分片、多进程协议、docker、性能口径
* `references/legacy-fit-object-port.md` — 把旧版 multiprocessing `fit_object_*.py`
  移植成原生 JAX 多进程：五处改法、生成器+逆变换断言、验证阶梯、坑、性能对比
* `references/tfpwa-parity.md` — 约定映射、W^n、已知 bug、对拍配方

权威长文（按需再读，别一次全读）：

* `agent/likelihood/docs/design.md`（为什么分层；§8.6 的坑）
* `agent/likelihood/docs/math.md`（似然数学，每条等式都有数值核对）
* `analyses/fit_examples/README.md`（六个 case 的说明与验证入口）
* `documentation/tensor_cache_generation.md`（tensor 缓存框架）
