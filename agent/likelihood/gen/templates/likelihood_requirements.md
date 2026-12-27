# 写一份 per-case likelihood 的通用要求

> 这份文件对**每个 case** 都成立。case 特有的事实与坑在
> `cases/<case>/notes/*.md`，那部分**不能**从本文推导。
>
> 样板：`agent/likelihood/gen/templates/reference/likelihood_reference.py`
> （`psi_phif_4k` 的实现）。
> 照它的**形状与文风**写：模块级纯函数、显式、直白，注释解释"为什么这样写"。

---

## 1. 接口（验证器与拟合驱动都依赖它，不能改）

```python
def load_data(case_dir, basis, n_data=0, n_mc=0) -> dict[str, numpy.ndarray]
def initial_args(case_dir, basis) -> numpy.ndarray       # 只含自由参数
def intensity(args, data, prefix) -> (N_prefix,)         # prefix = "data_" / "mc_"
def likelihood(args, data) -> 标量
```

* **没有类**。`data` 是 `likelihood` 的**参数**，不是闭包里的常量 ——
  拟合驱动（`python -m agent.likelihood.fit`）把它沿事例轴分片到多张卡，
  `sum/mean` 由 XLA 编成跨设备归约。闭包捕获的数组不会分片执行（实测
  jax 0.11：没有 all-reduce，整份数据在一张卡上算）。
* `load_data` 只返回 **numpy 数组**（不要 `jnp.asarray`）：放设备、分片、复制
  是驱动的事。
* `args` 的顺序与 `params/fit_start.<basis>.toml` 的 `[[free]]` 一致；
  `initial_args` 就是那份文件里的 `value`。固定参数不进 `args`，写成常数。

## 2. `data` 的键

| 键 | 内容 | 驱动怎么放 |
|---|---|---|
| `data_*` | data 那批事例的逐事例数组 | 沿事例轴分片 |
| `mc_*` | mc 那批 | 沿事例轴分片 |
| `truth_*` | truth 那批（只有份额要用 truth 时才有） | 沿事例轴分片 |
| 其余（`scale_<族>`、`prior_center`…） | 常数 | 复制到每张卡 |

* 同一前缀下的所有数组必须有一个**共同的事例轴长度**（驱动据此找事例轴）。
  事例轴放在后面：实张量 `(n_ch, N, K)`，复张量（dplex）`(2, n_ch, N, K)`，
  逐事例标量 `(N,)`（经典 `1-- → 标量末态` 时 `K = 2`；Jacob–Wick 开自旋时 `K`
  是投影母粒子槽位与全部末态开自旋轴展平后的宽度，见简报 §7）。
* `N_data` 从数组形状取（`intensity(args, data, "data_").shape[0]`），
  不要另存一个 Python 整数 —— 形状在 jit 里是静态的，分片下也是全局长度。

## 3. 三条规则（`design.md` §5）

| 规则 | 含义 | 违反的样子 |
|---|---|---|
| **R1 只读数值** | 运行时只读张量 `.npy`、四动量 `.npz`、`params/fit_start.<basis>.toml`；不读 `case.toml` / `specs/` / `resonances_config.toml` / `tensors/index.toml` | `if cfg["propagator"] == "BW":` |
| **R2 用公式函数** | `BW(m, Γ, s)`、`propagators.flatte980(...)` 直接调用 | `evaluate("BW", params, s)` |
| **R3 只属于这一个 case** | 不 import 别的 case | `from ..psi_kkpipi.likelihood import ...` |

R1 的判据是 AST 扫描**真的读文件的地方**（注释里提到文件名是允许的）。
开关（罚项开不开、权重多少）是**生成时**的决定：开就写进代码，不开就不写。

## 4. 必写的数学

```
V_i(e,k) = [Π_{j∈props(i)} f_j(s_j(e))] · W_i(e,k)     # 先逐道乘线形
A_R(e,k) = Σ_{i∈R} (g_i · scale_R[i]) · V_i(e,k)       # 逐族，道相干
A(e,k)   = Σ_R A_R(e,k)                                # 族间相干
I(e)     = Σ_{k∈active} |A(e,k)|²                      # 经典 1-- 横向槽位，或投影展平后的全部 K 槽位
L        = -Σ_{e∈data} log I(e) + N_data · log(⟨I⟩_mc)
```

`BW(m, Γ, s) = 1/((m² − s) − i·mΓ)`，`s` 是**不变质量的平方**。

⚠️ **先乘线形、再对道求和**，顺序不能反（`agent/likelihood/docs/math.md` §2）。
⚠️ 是 `|A|²` 而不是 `Re(A)²` —— 后者在纯实耦合时测不出来，有虚部时立刻错。
⚠️ **逐族写，不要把同线形的族 `stack` 成一组**。实测不更快（dplex 下批量
einsum 多一个 `(2, n, c, e)` 的中间量，+100%），而且份额对分组敏感（§9.1）。

## 5. 逐道归一化：因子在 `fit_start` 的 `[scale]` 里

```toml
# params/fit_start.<basis>.toml（构建期由参考实现写出）
[scale]
ex8_phif0_980 = [0.0123, 0.0456]        # 逐道一个实数
```

* 振幅里乘在**耦合**上：`g_i · scale_R[i]`。张量保持原样（同一份张量可以被
  多个族共用，不用复制）。
* **不要自己算** `1/mean|T|`，也**不要换算** `x0`：`fit_start` 的 `value`
  已经是同一套坐标（与基准逐位相同）。
* 共用耦合的跟随道：`[scale]` 里它的因子已经取成领头道的，照表用。
* **归一化就是全部**。不要乘跨表象标定常数、不要读 `tensors/index.toml` ——
  那是 cache 构建期的事（`agent/likelihood/docs/math.md` §4.1）。

## 6. 三个从公式推不出来的数值约定

写错了**代码照样跑**，只是数是错的。

1. **`n_data=0` / `n_mc=0` 表示"用全部事例"**，不是"用零个"；**超过总数时
   截断到总数**：

   ```python
   n_data = int(min(n_data or n, n))
   n_mc   = int(min(n_mc   or n, n))
   ```

   写成"0 就是空"在 2000 事例的基准下完全测不出来，全量跑时 `I_data` 是长度
   0 的数组、`L` 直接 nan。不截断时切片 `t[:, :20000]` 在只有 5000 事例时
   **不报错**、静默给 5000 个，而 `N_data` 若另存成 20000 就让 `L` 差 7 倍
   （这也是 §2 要求 `N_data` 从形状取的原因）。
2. **外自旋投影与展平（槽位宽度 `K`）**：
   * 经典 `1-- → 标量末态`（无 `.npy.json` sidecar）：`cartesian` 取 `(0,1)` = (x,y)；`helicity_cascade` 取 `(0,2)` = (λ=+1,−1)（`K = 2`）。
   * Jacob–Wick 开自旋 / `0-` / 半整数自旋（`<chain>_spin.npy`）：按简报 §7 对母粒子轴 `axis=2` 切片（如 `unpolarized` 全留、`ee_transverse` 取 `[0, 2]`），再把剩余外自旋轴 `reshape(n_ch, m, K)` 展平到末尾一维。
   * ⚠️ **在 `load_data` 里就完成切片与展平**：

   ```python
   keep = [0, 2] if basis == "helicity_cascade" else [0, 1]  # 经典 1-- 示例；开自旋照简报 §7 写死
   t = t[:, sl][:, :, keep].reshape(t.shape[0], -1, K)       # 不是先算 3 列再 amp[:, keep]
   ```

   写成"einsum 照 3 列算、最后取 2 列"数学上完全对，**但白算 1/3**，XLA 不会
   替你收窄。实测（`psi_phif_4k`，10k data + 120 万 mc，2×RTX 3090）step
   124.3 → 83.5 ms，`L`/`grad` 逐位相同。
3. **x64 必须显式打开**：`jax.config.update("jax_enable_x64", True)`。
   只设 `JAX_ENABLE_X64` 环境变量可能被静默降级成 float32。

## 7. 数据切分（两代布局，看简报 §2）

### 7.1 单份四动量（`data/momenta.npz`，事例数 `n`）

```
data_*  = t[:, :n_data]
mc_*    = t[:, n - n_mc:]        # ⚠️ 不是 [:n_data+n_mc] 的尾巴
truth_* = mc 的前 n_truth 个     # 只有份额用 truth 时才需要
```

两者用的是**不同事例**。这个坑很阴：`I_data` 仍然对，只有 `I_mc` 差一个量级。

### 7.2 多来源（data / mc / truth 各一个四动量文件）

简报 §2 列出了每个 role 的四动量文件、张量 cache 路径与事例数。**照抄成写死的
路径**；不要在运行时读 `index.toml`。

* 每个 role 用**自己那份文件**的事例数（`0` = 这个 role 全部）；
* 逐事例的 `s(e)` 要从**该 role 自己的**四动量文件算；
* 三个 role 共用同一套 `[scale]`。

## 8. 复数表示

用 `agent.likelihood.formulas.dplex`（复数 = 两个实数沿 axis 0 堆叠）：

```python
from agent.likelihood.formulas.dplex import BW, dabs, dconstruct, deinsum, deinsum_ord
from agent.likelihood.formulas import propagators      # flatté / tf-pwa 线形（返回原生复数）
```

* `dconstruct(re, im)` / `dabs(z)`（=|z|²）/ `deinsum`（复×复）/ `deinsum_ord`（实×复）。
* 复张量在 `load_data` 里就转成 dplex：`np.stack([t.real, t.imag])`。
* `propagators.*` 返回原生复数，用 `dconstruct(f.real, f.imag)` 转一下。
* 不要 `from base_functions import ...` —— 那个模块 import 时会 `os.chdir`。

> 性能：dplex 前向比原生复数快 1.3–2.8 倍，反向慢 15–50%。这里选 dplex，
> 与样板一致。

## 9. 罚项（开不开、权重多少，按简报 §7 **写死**）

```
L = -Σ_{e∈data} log I(e) + N_data·log⟨I⟩_mc [+ C_frac] [+ C_prior]
```

简报说开着的项**必须**写进 `likelihood`（关掉等于换了一个模型）；说关着的
**不要写**，也不要留"权重为 0 时返回 0"的分支。

### 9.1 `C_frac` 份额罚项

```
C_frac = w_frac · (f_total − target)²
f_total = Σ_R F_R / D
D   = Σ_{e,k} | Σ_R A_R(e,k) |²      ← 先相干求和，再取模平方
F_R = Σ_{e,k} | A_R(e,k)     |²      ← 每族各自取模方，**不**相干
```

⚠️ **分母相干、分子不相干**是定义如此 —— 所以 `Σ_R f_R` 不必等于 1（目标值取
1.1 的原因）。不要"先算份额再归一"。

⚠️ **份额对"分组"敏感，主似然不敏感。** 把几个族合成一组、组内先相干求和再
取模方，会多出干涉项。**严格按简报 §3 的族划分算**。

⚠️ **用哪批事例**：简报 §7 写明（`mc_` / `data_` / `truth_`），照抄。用 mc 时
复用主似然已经算好的逐族振幅，不要再算一遍。

### 9.2 `C_prior` 高斯先验

```
C_prior = w_prior · Σ_r (x_r − c_r)² / (2σ_r²)    只对有中心的自由参数
```

⚠️ **中心 `c_r` 不是初值。** 中心与 σ 都在 `fit_start` 的 `[[free]]` 里
（`prior_center`、`error`，已是归一化坐标）。写成"中心 = 初值"时 `x = x0`
处这一项恒为 0 —— 一个实现了但从不参与计算的约束。

⚠️ **没有 `prior_center` 的位不加先验**，`error <= 0` 也跳过。在 `load_data`
里做成两个常数数组（中心、权重 `1/σ²`，无先验的位权重为 0），不要拿 `inf`
当哨兵：`inf·0` 会出 `nan`。

## 10. 验证

```bash
# cwd = 仓库根
python -m agent.likelihood.verify.verify_impl <case_dir>/likelihood.py <case_dir>
```

看到 `RESULT: PASS` 才算完。失败时按这个表定位：

| 检查 | 失败时的典型原因 |
|---|---|
| `x0 identical` | `initial_args` 没读 `fit_start.<basis>.toml`，或读错了表象 → **先修这个** |
| `L`、整条 `grad`（1e-12）| 传播子乘错道 / `s` 配对错 / 少一个族 / 丢掉虚部 / `scale` 乘错道 |
| `Σ I_data`、`⟨I⟩_mc` | mc 段切错（用了 `[:n_data+n_mc]` 的后半段） |
| `default n_data/n_mc` | `n_data=0` 没被当成"全部事例" |
| `grad vs FD` | 梯度不是这个标量函数的导数 |
| `theta sensitivity` | 取了 `Re(A)²` 而不是 `|A|²` |
| `magnitude/phase zero-dir` | `N_data` 用错（写成 `n_mc`），或归一化项漏了 |
| `K.contract load_data numpy only` | `load_data` 里用了 `jnp.asarray` |
| `K.contract event axes` / `n_data clamps` | 同一前缀的数组事例数不一致；越界没截断 |
| `K.contract 2-device shard == 1` | 数据藏在闭包/全局里而不是 `data` 参数；某个逐事例数组没带前缀 |
| `D.calib not applied` | 引用了 `calibration*` 或读了 `tensors/index.toml` |
| `rules no ...` | 读了不允许的文件 |
| `rules not a copy` | 产物与参考实现结构相同（`cp` / 改注释式抄写） |

**不要**为了让检查通过而改验证器、改基准、或硬编码数字。
`rule not a copy` 与数值判据是配套的：抄参考实现能让所有数值检查通过，
但那就把"能生成"这个命题偷换成了"参考实现存在"。
