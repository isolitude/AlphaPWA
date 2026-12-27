# 选道与配置（spec / case.toml）

## 1. 物理上的选择顺序

1. **末态**（`[input].keys`）：粒子的种类与**顺序**。顺序进入三处，任何一处改了
   都要重做：npz 的键 → 张量 cache 的道轴 → `couplings.<族>.<道>.*` 的名字。
2. **树**：母粒子 → 共振 + 旁观者 → ……，只支持两体。叶子的集合必须等于
   `[input].keys`（顺序可不同，spec 会校验）。
3. **量子数**：每个粒子写 `J`、`mass`、`parity`（`eta`）；中间节点写 `l`
   （省略时取宇称允许的最小值），顶层节点的 `l` 来自道表。

对节点 `a → b + c`：

```
s ∈ [|J_b - J_c|, J_b + J_c]          两子自旋合成
|l - s| ≤ J_a ≤ l + s                 角动量三角
P_a = P_b · P_c · (-1)^l              宇称守恒
```

这三条同时满足的 `(l,s)` 才是允许的道。

## 2. 自动枚举 vs 显式道表

* 所有粒子都有 `parity` 且给了 `J`：spec 自动枚举 `(l,s)`，上限 `l_max`。
* 写了 `[[channel]]`：**逐项与枚举结果比对**（顺序可不同），不一致报错
  「缺 … / 多 …」。这是为了防止「漏道/多道/(l,s) 标错」静默错位。
* 只想做子集（先做 f0 族两条）：`[chain] check_channels = false`，并在注释里
  写清楚为什么。
* 辐射链：`(l,s)` 不是完备标签，条数由 `radiative_rank(J)` 或 tex 道表决定，
  `check_channels = "per_yz"` 走 `[chain].jpc` 的 tex 道表校验。

## 3. spec 字段表

```toml
[chain]
name   = "ex2_kkpi0_kstar"     # 产物模块名/目录名
top    = "psi2s"               # 顶层母粒子
output = "../generated/…"      # 产物目录（相对 spec 文件）；默认 generated
l_max  = 4                     # 自动枚举的 l 上限（≤ 6）
suffix = ""                    # 产物文件名后缀（f0 族常用 "0"）
check_channels = true          # 显式道表与枚举交叉检查；false / "per_yz"
psi_from = "static"            # "event" = 用逐事例 Σp 当母粒子动量
jpc    = "2-+"                 # 仅 check_channels="per_yz" 需要

[input]
keys   = ["Kp1", "Km2", "Pi0"] # npz 键，同时是道轴顺序
layout = "x,y,z,E"             # tf-pwa 原生是 E,x,y,z，这里统一成 x,y,z,E

[particles.psi2s]
J = 1
mass = 3.686
parity = -1
daughters = ["kstar", "Km2"]
l = 1                          # 非顶层节点；省略则由宇称取最小
```

`[[channel]]`：

| 键 | 说明 |
|---|---|
| `name` | 道名；进入张量行序与参数名，**改了等于换 case** |
| `l`, `s` | 顶层节点的轨道角动量与总自旋 |
| `family` | 把若干道合成一个“族”，产物共用一个后缀（如 f0 的 `Omega0.npy`） |
| `note` | 写进产物注释 |
| `ls` | `{节点 = [[l,s], …]}`，**只给 helicity_cascade 用**；逐节点覆盖 |
| `tree` | `{节点 = ["d1","d2"]}`，镜像树（置换族/旁观者交换） |
| `index`, `yz` | 仅 `per_yz` 辐射道表用 |

`[[basis]]`：

```toml
[[basis]]
name   = "cartesian"           # 产物子目录名
kernel = "covariant"

[[basis]]
name   = "helicity_cascade"
kernel = "helicity_cascade"
wn     = true                  # 旧 chung 模式乘 Chung Eq.64 的 W^n；默认 false
# 或启用 Jacob–Wick（支持半整数自旋、开外自旋、0- 母粒子与固定螺旋度分析器，要求 wn=false）：
# formalism          = "jacob_wick"
# add_covariant_term = false   # 整数自旋 LS 顶点可设 true，同时开启 Chung f 与 W^n
```

## 4. `case.toml` 字段表

```toml
[case]
name = "psi_kkpi0"
title = "ψ(2S)→K⁺K⁻π⁰：…"
n_events = 20000               # 单文件布局下 tf-pwa 造多少事例
seed = 2
coupling_scale = 0.1           # 耦合初值量级
coupling_init = "uniform"      # "balanced"：按张量量级配平（差 8 个数量级时用）
# 初态极化（可选，二选一；缺省时 1-- 为 ee_transverse，其余为 unpolarized）：
# polarization = "ee_transverse"   # 或 "unpolarized"
# mother_spins = [-1, 1]           # 显式指定保留的母粒子自旋投影槽位

# 可选：多来源四动量（data / mc / truth 各一份文件）
[[p4]]
role = "data"
file = "data/momenta_data.npz"
n = 10000
seed = 101

[[p4]]
role = "mc"
file = "data/momenta_mc.npz"
n = 1200000
seed = 102

[[family]]
name = "ex2_kstar"             # 族名 = 参数前缀，改了就换坐标
spec = "ex2_kkpi0_kstar"       # 带不带 .toml 都行
node = "kstar"                 # 线形用哪个子系统的 s（省略则自动推断）
propagator = "BW"              # PROPAGATORS 里的名字
mass = 0.892
width = 0.051
resonance = "Kstar_892"        # 只给人看，生成器不读

propagator_fixed = { mass = true, width = true }   # 冻结
propagator_free  = { mass = false }                # 显式放开（覆盖默认）
static = { l = 1, d = 3.0, m1 = 0.493677, m2 = 0.493677 }  # 不进拟合向量
s2 = "phi"                     # BWR_tf_s2 要的第二个逐事例不变量节点
propagators = ["R"]            # 该族逐道默认乘哪些传播子
channel_propagators = { "u_kstar_23" = ["R_alt"] }
tie = { "u_kstar_23" = "u_kstar_13" }              # 跟随道共用领头道耦合
prior_center = { mass = 0.98 }                     # 先验中心（归一化坐标）
prior_sigma  = { mass = 0.05 }                     # 先验 σ（缺省用 error）
```

多级线形（一个族乘两个传播子，如 `b1 → φπ, φ → KK`）：

```toml
[[family.aux_propagator]]
id   = "phi"
type = "BW"
node = "phi"
mass = 1.019461
width = 0.0042
fixed = { mass = true, width = true }   # aux 用 fixed，主传播子用 propagator_fixed
```

顶层 `[case]` 还可写生成期开关（`make_brief` 读，`build` 不读）：
`fraction_penalty`、`fraction_target`、`prior_penalty`。开了就必须在
likelihood 里实现，关了就一行都不要写。

## 5. 传播子目录（`agent/likelihood/formulas/propagators.py`）

| 名字 | 参数 | 静态参数 | 第二个 s |
|---|---|---|---|
| `none` | — | — | — |
| `BW` | mass, width | — | — |
| `BW_relativity` | mass, width | — | — |
| `flatte980` | mass, g_pipi, rg | — | — |
| `flatte1270` | mass, width | — | — |
| `flatte500` | mass, b1…b5 | — | — |
| `BWR_tf` | mass, width | l, d, m1, m2 | — |
| `BWR_tf_s2` | mass, width | l, d, m1_ref, m2 | ✅ `s2` |
| `flatte_tf` | mass, g_pipi, g_kk | m_pi, m_k | — |

参数默认进入拟合向量；`propagator_fixed` 里标 `true` 的冻结。参数的物理区间在
`PARAM_RANGES`（优化器的 box 约束），不在表里的种类没有静态参数。

## 6. `tie`（共用耦合）的规则

`tie = { "跟随道" = "领头道" }`：

* 跟随道在 `free_params.toml` 里**没有参数行**；
* 振幅里它乘领头道的耦合；
* 归一化因子 `[scale]` 也用领头道的（不是自己的 `1/mean|T|`）；
* 两棵树的相对权重靠这个常数保持，各用各的 = 换了一个模型，`x0 identical`
  会失败。

## 7. 能力矩阵（选表象）

| basis | 产物 | 能出什么 | 限制 |
|---|---|---|---|
| `cartesian` / kernel `covariant` | 实张量 | 有手写 `chains/<chain>/<channel>.py` 的链 | 缺函数 = `LookupError`；置换族通常没有 |
| `helicity_cascade` | 复张量（dplex） | 任意树深、逐节点 `(l,s)`、`W^n`；`formalism = "jacob_wick"` 支持半整数自旋、开外自旋与 $0^-$ 母粒子 | 没有 omega 的“同树”限制；`jacob_wick` 要求带自旋/中间态粒子有正质量且每波每顶点单一 `(l,s)` |
| `helicity` / kernel `helicity` | 复张量 | `EPS_A ∘ covariant` | 与 cartesian 同源，不算独立实现 |
| `omega` | 复张量 | 旧内核 | 树深 ≤ 2 且所有道同一棵树；违反时 spec 直接拒绝 |

两份**独立**实现（cartesian 与 helicity_cascade）只应差逐道实常数；这是跨表象
对拍的基础。

## 8. 命名与顺序的后果

* 道名是张量 cache 的行序；`params/free_params.toml` 的 `arg_index` 按道表顺序
  分配。改道名/顺序 → 已有的 `fit_start`、baseline、拟合结果全部作废。
* 族名是参数前缀 `couplings.<族>.<道>`；`tie` 与 `[scale]` 都按道名索引。
* 同一末态下多个族必须放进**同一个 case**（相干求和）；分成多个 case 等于
  假设它们不干涉。

## 9. 看例子

| 想学什么 | 看 |
|---|---|
| 最简三体、置换族 | `analyses/fit_examples/cases/psi_kkpi0/specs/ex2_kkpi0_kstar.toml` |
| 四体、多族、三层树 | `cases/psi_kkpipi/specs/ex3_b1pi.toml` |
| 复刻 tf-pwa、W^n、tie、s2 | 在 spec 中设 `[[basis]] wn = true`，在 `case.toml` 设 `tie` 与 `s2` |
| 罚项怎么写 | `cases/psi_kkpipi/case.toml`、`cases/psi_phif_4k/case.toml` |
| 辐射链（例 7/8） | `agent/tensor/specs/` 与 `agent/tensor/spec.py` 的 `ETA_PI_PI_CHANNELS` |
