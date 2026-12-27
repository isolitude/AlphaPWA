# `likelihood.py`：契约、数学、生成与验证

## 1. 接口（验证器与拟合驱动都依赖）

```python
def load_data(case_dir, basis, n_data=0, n_mc=0) -> dict[str, numpy.ndarray]
def initial_args(case_dir, basis) -> numpy.ndarray       # 只含自由参数
def intensity(args, data, prefix) -> (N_prefix,)          # prefix = "data_" / "mc_"
def likelihood(args, data) -> 标量
```

* **没有类**。`data` 是 `likelihood` 的参数，不是闭包常量 —— 驱动要沿事例轴
  分片，闭包捕获的数组在 jax 0.11 上不会分片（没有 all-reduce）。
* `load_data` 只返回 **numpy**（放设备是驱动的事）。
* `args` 顺序 = `fit_start.<basis>.toml` 的 `[[free]]` 顺序；`initial_args`
  就是那份文件的 `value`。固定参数不进 `args`，写成常数。
* `intensity` 只给验证器用；驱动只用 `likelihood`。

`data` 的键：

| 前缀 | 内容 | 驱动怎么放 |
|---|---|---|
| `data_*` / `mc_*` / `truth_*` | 逐事例数组 | 沿事例轴分片 |
| 其余（`scale_<族>`、`prior_center`…） | 常数 | 复制到每张卡 |

同一前缀下共有一个事例轴，长度是**全局**事例数；事例轴放后面：
实张量 `(n_ch, N, K)`，复张量 dplex `(2, n_ch, N, K)`，逐事例标量 `(N,)`
（经典 `1-- → 标量末态` 时 `K = 2`；`jacob_wick` 开自旋时 `K` 为投影后母粒子槽位与全部末态开自旋轴展平宽度，见简报 §7）。
`N_data` 从形状取，不要另存整数（分片后形状仍是全局长度，整数会被当成单卡）。

## 2. 数学（必须逐条对上）

```
V_i(e,k) = [Π_{j∈props(i)} f_j(s_j(e))] · W_i(e,k)      # 先逐道乘线形
A_R(e,k) = Σ_{i∈R} (g_i · scale_R[i]) · V_i(e,k)        # 逐族，道相干
A(e,k)   = Σ_R A_R(e,k)                                 # 族间相干
I(e)     = Σ_{k∈active} |A(e,k)|²                       # 经典横向槽位，或投影展平后的全部 K 槽位
L        = -Σ_{e∈data} log I(e) + N_data · log(⟨I⟩_mc)
```

`BW(m,Γ,s) = 1/((m²−s) − i·mΓ)`，`s` 是**不变质量的平方**。

顺序不能反：**先乘线形，再对道求和**（`agent/likelihood/docs/math.md` §2）。
`I` 必须是 `|A|²` 而不是 `Re(A)²`——纯实耦合时两者相等，这个 bug 会被掩盖。

## 3. 坐标与归一化（`fit_start`）

* `fit_start.<basis>.toml`：`[[free]].value` 是**归一化坐标**下的起点，
  `[scale]` 是逐族逐道的实数，振幅里乘在耦合上：`g_i · scale_R[i]`。
* **不要**自己算 `1/mean|T|`，**不要**换算 `x0`，**不要**读 `index.toml`
  的标定常数。张量保持原样，同一份张量可被多个族共用。
* 共用耦合的跟随道：`[scale]` 里已经是领头道的因子，照表用。
* `x0` 的核对靠验证器的 `A.base x0 identical`——差一个因子会立刻失败。

## 4. 数据切分

单文件（`data/momenta.npz`，共 `n`）：

```
data_*  = t[:, :n_data]
mc_*    = t[:, n - n_mc:]        # 不是 [:n_data+n_mc] 的尾巴
truth_* = mc 的前 n_truth 个      # 只有份额用 truth 时
```

`n_data=0` / `n_mc=0` 表示**全部**；超过总数截断：

```python
n_data = int(min(n_data or n, n))
n_mc   = int(min(n_mc   or n, n))
```

多来源（`[[p4]]`）：每个 role 用自己的文件、自己的事例数、自己的 `s(e)`；
三个 role 共用同一套 `[scale]`。缓存路径从简报照抄成写死的路径。

## 5. 复数表示：dplex

```python
from agent.likelihood.formulas.dplex import BW, dabs, dconstruct, deinsum, deinsum_ord
from agent.likelihood.formulas import propagators
```

* 复数 = 两个实数沿 axis 0：`dconstruct(re, im)`；`dabs` = `|z|²`。
* 复张量在 `load_data` 里就 `np.stack([t.real, t.imag])`。
* `propagators.*` 返回原生复数，用 `dconstruct(f.real, f.imag)` 转。
* `deinsum`（复×复）走 4 个实数 einsum；`deinsum_ord`（实×复）走 2 个 ——
  所以**实张量不要补成 `[T, 0]`** 再用 `deinsum`，那是白扔一半。
* 不要 `from base_functions import …`：那个模块 import 时会 `os.chdir`。
* 适用边界：`dplex` 是**逐事例与浮动线形**的标准路径；若模型**全部质量、宽度与线形参数固定**且需在大样本/多起点上极致提速，可另建 `--impl` 使用的 Gram（$M$）矩阵 + Data 预融合原生 `complex128` 路径，消除 $O(N_{\mathrm{MC}})$ 循环并压缩编译与单步耗时（见 `references/gram-matrix-accel.md`）。

## 6. 三个从公式推不出来的约定

1. **`0` = 全部**，不是“空”；超总数截断。
2. **外自旋投影与展平**：经典 `1-- → 标量` 时 `cartesian` 取 `(0,1)`=(x,y)、`helicity_cascade` 取
   `(0,2)`=(λ=+1,−1)；`jacob_wick` 开自旋 / `0-` / 半整数案例按简报 §7 切片母粒子轴并 `reshape(n_ch, m, K)`。
   在 `load_data` 里**先切片展平**再算，不要“算 3 列再取 2 列”（白算 1/3，XLA 不会收窄）。
3. **x64 显式打开**：`jax.config.update("jax_enable_x64", True)`；只设环境变量
   可能被静默降成 float32。

## 7. 罚项（按简报写死）

```
L = -Σ log I(e) + N_data·log⟨I⟩_mc [+ C_frac] [+ C_prior]
```

* `C_frac = w_frac · (f_total − target)²`，
  `f_total = Σ_R F_R / D`；`D = Σ_{e,k} |Σ_R A_R|²`（**相干**），
  `F_R = Σ_{e,k} |A_R|²`（**逐族不相干**）。用哪批事例按简报。
* `C_prior = w_prior · Σ_r (x_r − c_r)²/(2σ_r²)`，只对有中心的位；
  `c_r` 是 `prior_center`（不是初值），`σ_r` 是 `error`；没有中心/`σ≤0` 的位
  权重为 0，不要用 `inf` 当哨兵（`inf·0 = nan`）。
* 简报说关的项**一行都不要写**，不要留“权重为 0 返回 0”的分支。

## 8. 验证器说什么

```bash
$PY -m agent.likelihood.verify.verify_impl <impl> <case> [--basis …] [--tol 1e-12]
```

| 组 | 查什么 | 失败了说明 |
|---|---|---|
| `rules` | 静态 AST：不读 `case.toml/specs/baseline`、用 jax、无 markdown 围栏、不抄参考、不跨 case import | R1/R2/R3 违反 |
| `A.base` | `n_free`、`x0` 逐位、`L`/整条 `grad`/`I` 和、`x1` 扰动点 | 坐标/归一化/实现错 |
| `B.self` | `grad` vs 有限差分、θ 敏感性 | 梯度错（FD 是最强判据） |
| `C.invar` | 模长/整体相位零方向 | 相位处理错 |
| `D.calib` | 不引用 calibration、不读 `index.toml` | 把构建期常数乘进了似然 |
| `K.contract` | numpy、事例轴、`n=0`=全部、2 设备分片 == 1 设备 | 接口/分片契约 |
| `default slicing` | 不传 n 时用全部 | 切片逻辑 |
| `template in sync` | 样板与 `cases/psi_phif_4k/likelihood.py` 逐字节相同 | 只对样板文件（61/61 的来源） |

计数：60 项通用；只有 cartesian 或只有 helicity 时 38 项；样板文件 61 项。
`RESULT: PASS` 且 `0 failed` 才算过。

## 9. 路线 A：自带 agent 生成

材料是**确定性**的，先把 case 的事实摊平：

```bash
$PY -m agent.likelihood.gen.make_brief <case_dir> --out /tmp/brief.md
$PY -m agent.likelihood.gen.build_materials \
    --cases-root $PWA_CASES_ROOT --out-dir analyses/<analysis>/gen_llm/fragments <case…>
$PY -m agent.likelihood.gen.build_materials --check --out-dir …   # 逐字节复核
```

pipeline 配置（抄 `analyses/fit_examples/gen_llm/llm_config_likelihood.toml`）：

```toml
[ref]
reference_impl = {type="file", path="../../agent/likelihood/gen/templates/reference/likelihood_reference.py"}
design         = {type="file", path="../../agent/likelihood/docs/design.md"}

[stages.check_prompts]                 # python stage，零成本
kind = "python"
handler = {type="file", path=".../gen/handlers/check_prompts_handler.py", function="check_prompts_handler"}
output_type = "json"
output.all = {type="direct"}

[stages.generate_<case>]               # agent stage，每 case 一条
kind = "agent"
system_prompt = {type="file", path="../../agent/likelihood/gen/prompts/likelihood_system.txt"}
prompt        = {type="file", path="gen_llm/fragments/prompt_<case>.md"}
tools = ["read", "write", "shell", "task"]   # 不给 ask_user：非交互
max_turns = 40
cwd = "."; workspace_root = "."
cache = false; on_max_turns = "error"; require_approval = false
output_type = "python"
output.all         = {type="file", path="cases/<case>/likelihood.py"}
output.test_result = {type="file", path="cases/<case>/logs/verify.txt"}
output.transcript  = {type="file", path="gen_llm/llm_logs/generate_<case>_transcript.json"}
```

跑：

```bash
unset NO_PROXY no_proxy HTTP(S)_PROXY ALL_PROXY     # 见 SKILL.md §0
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml --check-only
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml --stage generate_<case>
$PY -m agent.cli -w analyses/<analysis> -c gen_llm/llm_config_likelihood.toml
```

agent 的提示里已经包含简报与「跑 verify_impl 直到 PASS」的要求；`max_turns=40`
是给“读数字→改代码→重跑”留的迭代空间。prompt 由模板渲染，改了模板必须重跑
`build_materials`（`check_prompts` 会拦）。

## 10. 路线 B：手写

按顺序读：

1. `agent/likelihood/gen/templates/likelihood_requirements.md`（通用规则，逐条满足）
2. `agent/likelihood/gen/templates/reference/likelihood_reference.py`（样板，形状/文风照它）
3. 简报（这个 case 的张量路径/形状、参数行、传播子、`[scale]`、罚项开关）

自检清单：

- [ ] 四个函数签名一字不差；没有类、没有全局可变状态
- [ ] `load_data` 全 numpy；事例轴在最后；横向列已切
- [ ] `x0` 与 `fit_start` 逐位（`np.array_equal` 级，不是 allclose）
- [ ] 线形先乘、再求和；`|A|²` 不是 `Re²`
- [ ] `scale` 只乘在耦合上；没有其他归一化
- [ ] 不读任何配置/基准文件；不 import 别的 case
- [ ] 罚项按简报：开就写全，关就完全不写
- [ ] `verify_impl` PASS（两个基都跑）

## 11. 常见失败

| 现象 | 原因 |
|---|---|
| `x0 L` 差 1e-2…1e-1 | 没乘 `scale`、乘了两次、`x0` 自己换算过 |
| `x0 L` 差一个量级 | `mc` 取成 `[:n_data+n_mc]` 的尾巴 |
| `grad vs FD` 失败但 `L` 对 | 用了 `Re(A)²`、先求和后乘线形、`scale` 加在张量上 |
| `K.contract` 失败 | 返回 jnp、事例轴位置、`0` 当空、数组没按前缀命名 |
| `rules no case.toml` 失败 | 运行时读了 `case.toml`（注释里提文件名没事，代码读才算） |
| 数值全对但很慢 | 没切横向列、把实张量补成复数、逐道循环写成大广播 |
| `template in sync` 失败 | 改了样板或 `psi_phif_4k` 只改了一边 |
