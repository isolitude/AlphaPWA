# 协变张量 vs 级联螺度：张量缓存内核的跨表象校验与换基诊断

本文档面向**张量缓存内核开发与排错**（`agent/tensor/`）。
在物理理论上，协变张量与协变级联螺度只需由框架各自正确支持；但在工程实现上，由于两条路径的代数构造完全独立（前者在洛伦兹指标空间缩并轨道张量与自旋投影算符，后者在各两体节点静止系逐层乘 Wigner-$D$ 矩阵与 CG 系数），**用两条路径做逐道复振幅交叉校验，是排查手写协变道函数、节点约定、粒子顺序与相位/位垒 bug 的最快手段**。

---

## 1. 极化基旋转与逐道常数映射判据

两条纯角缓存路径的存储形式分别为：

- **协变张量基**（`cartesian`，`kernels/covariant.py`）：实数三分量 $B^C_{a\mu}(e) = U^\mu_a(e)$（$\mu = x,y,z$，注意保存缓存时必须保留 $z$ 分量，丢掉 $z$ 将无法复现 $\lambda=0$ 行）。
- **级联螺度基**（`helicity_cascade`，`kernels/helicity_cascade.py`）：复数三槽位 $B^H_{a\lambda}(e)$（$\lambda = +1, 0, -1$）。

两者通过初态极化转换矩阵 `EPS_A`（见 `agent/tensor/crosscheck.py`、`kernels/helicity.py`）旋转至同一螺度基：

$$
(B^{\mathrm{rot}}_C)_{a\lambda}(e) = \sum_{\mu=x,y,z} \varepsilon^{(\lambda)}_{\ \mu}\,B^C_{a\mu}(e),
\qquad
\varepsilon^{(\lambda)}_{\ \mu} =
\begin{pmatrix}
+1/\sqrt{2} & -i/\sqrt{2} & 0 \\
0 & 0 & 1 \\
-1/\sqrt{2} & -i/\sqrt{2} & 0
\end{pmatrix}.
$$

### 1.1 单道对齐判据（对角常数缩放）

当自旋槽位、末态粒子顺序、通道相位、位垒半径、$W^n$ 幂次约定完全对齐，且第 $a$ 道对应同一独立 $(L,S)$ 分量时，旋至螺度基后的协变振幅与级联螺度振幅必须**逐事例、逐 $\lambda$ 槽位（$\lambda=+1,0,-1$ 同时成立）**仅差一个与事例无关的非零复常数 $k_a$：

$$
B^H_{a\lambda}(e) = k_a \sum_{\mu=x,y,z} \varepsilon^{(\lambda)}_{\ \mu}\,B^C_{a\mu}(e)
\qquad \Longleftrightarrow \qquad
B_H(e) = B^{\mathrm{rot}}_C(e)\,\mathsf T, \quad \mathsf T = \operatorname{diag}(k_a).
$$

- 通道相位约定一致时，$k_a$ 应为**实常数**（虚部在数值噪声量级 $\le 10^{-14}$；负号仅表示全局 $\pi$ 相位差）。
- 若两侧缓存各自除以 MC 样本平均模长 $\sigma_{C,a}, \sigma_{H,a}$，则有效缩放常数为 $d_a = k_a \sigma_{C,a}/\sigma_{H,a}$，总振幅等价条件 $B_H g_H = B^{\mathrm{rot}}_C g_C$ 对应 $g_{H,a} = g_{C,a}/d_a$。
- 强度恒等式（横向极化 $\lambda=\pm 1$，不含 $z$ 分量）：
  $$\sum_{\lambda=\pm 1}\Bigl|\sum_a g_a R_a \sum_\mu \varepsilon^{(\lambda)}_{\ \mu} B^C_{a\mu}\Bigr|^2 = \sum_{\mu=x,y}\Bigl|\sum_a g_a R_a B^C_{a\mu}\Bigr|^2 = \sum_{\lambda=\pm 1}\Bigl|\sum_a g_a R_a B^H_{a\lambda}\Bigr|^2.$$

### 1.2 实操检验流程与通过阈值

1. **工具入口**：
   - `case.py build` 的 `calibrate` 环会自动反解两基逐道常数并写入 `tensors/index.toml` 的 `calibration_max_rel`：
     ```bash
     $PY -m agent.likelihood.build.case build cases/<case> --only calibrate --force
     ```
   - 协变 vs Omega 离线检验：
     ```bash
     $PY -m agent.tensor verify <spec.toml> --cartesian <dir> --omega <dir>
     ```
   - 独立洛伦兹协变性检验（不依赖螺度内核与 CG 系数）：使用 `agent/tensor/covariance.py` 检验四维流在 boost / rotation 下的变换行为。
2. **三步验收（开发新协变道函数时必做）**：
   - **标定集回归 $k_a$**：在标定样本上对三个 $\lambda$ 槽位同时做复最小二乘回归得到 $k_a$（不要只比模长或只比强度 $|A|^2$，强度会掩盖 $\lambda$ 槽位互换、整体复相位随事例漂移等问题）。
   - **独立留出样本校验**：将标定出的 $k_a$ 固定，在覆盖全不变质量区间的独立样本上计算相对残差。典型双精度残差为 $10^{-15}\text{–}10^{-12}$（宽区间高阶道最差不超过 $\sim 10^{-8}$）；若出现 $10^{-3}\text{–}10^{-1}$ 量级残差，即为结构性错误或约定分歧。
   - **按不变质量分箱查漂移**：将样本按中间态不变质量 $m$ 分箱，分别估计各箱内的 $k_a(m)$。**真正的常数 $k_a$ 不应随 $m$ 漂移**；若 $k_a(m)$ 随不变质量单调变化，说明少了/多了运动学标量因子（常见：$W^n$、位垒半径 $R$、$q^L$ 幂次）或存在不同协变顶点表述间的运动学换基 $\mathsf N(\xi)$。

### 1.3 典型参考标定值（$\psi\to\phi f_0 / \phi f_2 / K^*\pi$ 代表道）

可用于核对常见四体衰变协变道函数是否写对（留出残差中位数 $\sim 10^{-14}$）：

| 分波道 | 所属共振族 | 解析 / 实测 $k_a$ | 备注 |
|---|---|---|---|
| `phif001` | $\psi\to\phi f_0$ $(0,1)$ | $1/\sqrt{12}$ | 残差 $\sim 5\times 10^{-13}$ |
| `phif021` | $\psi\to\phi f_0$ $(2,1)$ | $\sqrt{6}/16$ | 残差 $\sim 8\times 10^{-15}$ |
| `phif201` | $\psi\to\phi f_2$ $(0,1)$ | $\sqrt{30}/80$ | 需使用母系投影版（见 §2） |
| `phif221` | $\psi\to\phi f_2$ $(2,1)$ | $3\sqrt{15}/320$ | 需使用母系投影版（见 §2） |
| `phif222` | $\psi\to\phi f_2$ $(2,2)$ | $-1.15017\times 10^{-3}$ | 投影前后恒等 |
| `u_kst0_l` | $K^*(1830)$ | $1/8$ | 残差 $\sim 1.6\times 10^{-14}$ |
| `u_FF_1` | $K^*(2250)$ | $5/256$ | 残差 $\sim 8.0\times 10^{-15}$ |

---

## 2. 排查“非对角、依赖运动学的换基”与“实现 Bug”

洛伦兹协变性与量子数守恒**不能唯一决定**相互作用顶点的张量写法。当协变道函数与 `helicity_cascade` 无法用对角常数 $k_a$ 对齐时，**先别急着判为代码写错，也不要强行认为只有对齐螺度的协变写法才是“正确”的**——必须区分两类情况：

1. **代码实现 Bug**：缩并指标错、粒子序反、缺失 $W^n$ 或位垒半径 $R$ 不一致、横向投影算符符号错。表现为协变道集合甚至**不能张成**级联螺度所张成的同一角函数空间（多道线性回归残差依然很大，或洛伦兹协变自检失败）。
2. **合法的替代协变表述（依赖运动学的换基 $\mathsf N(\xi)$）**：记与级联螺度对角对齐的协变基为 $B_C$（$B_H = \tilde B^C \mathsf D$），另一套合法协变表述为 $B_P$，若两者张成同一角函数子空间，则存在一般为非对角、且显式依赖运动学不变量 $\xi$ 的换基矩阵 $\mathsf N(\xi)$：
   $$
   B_P(e) = B_C(e)\,\mathsf N(\xi), \qquad
   B_H(e) = \tilde B^P(e)\,\mathsf N^{-1}(\xi)\,\mathsf D.
   $$
   - **诊断测试**：在**固定不变质量点**（固定所有子系统 $p_a^2$，只改变衰变角度）上对同一共振族的多条道做线性回归。若固定质量点处回归残差降至 $\sim 10^{-14}$，但换质量点后系数矩阵变化，说明两组公式**在运动学上都合法且张成同一空间**，只是顶点的非壳/横向投影约定不同。
   - **拟合含义**：只要 $\mathsf N(\xi)$ 随不变质量变化，两组表述在**常耦合假设**下不是等价拟合模型（总振幅相等要求 $g_C(\xi) = \mathsf N(\xi) g_P(\xi)$ 随事例变化），**不能直接把一套常耦合参数迁移到另一套表述中**。

---

## 3. 典型案例：$\psi\to\phi f_2$ 母系投影与 Zou–Bugg 原式的五道换基

开发涉及多高自旋子粒子（如 $V\to V T$）的协变道函数时，最容易遇到“是否把子衰变分析器投影到母粒子静止系”的分歧。以下完整保留 $\psi\to\phi f_2$ 的推导作为基准范例。

### 3.1 母系横向无迹投影仅改变 $(0,1)$ 与 $(2,1)$ 两道

对任意秩 $L$ 的子衰变分析器，定义其母粒子静止系投影提升算符 $\mathbb Q_L(p) \equiv (-1)^L P^{(L)}(p)$（满足幂等性 $\mathbb Q_L \mathbb Q_L = \mathbb Q_L$）：

$$
\hat t^{(L)}_{\mu_1\cdots\mu_L}[p]
= (-1)^L P^{(L)}_{\mu_1\cdots\mu_L\nu_1\cdots\nu_L}(p)\,\tilde t^{(L)\nu_1\cdots\nu_L},
$$

其中低阶投影算符为

$$
P^{(1)\mu}{}_\nu = \Pi^\mu{}_\nu \equiv \delta^\mu_\nu - \frac{p^\mu p_\nu}{p^2},
\qquad
P^{(2)\mu\nu}{}_{\alpha\beta}
= \tfrac12\bigl(\Pi^\mu{}_\alpha\Pi^\nu{}_\beta + \Pi^\mu{}_\beta\Pi^\nu{}_\alpha\bigr)
- \tfrac13\Pi^{\mu\nu}\Pi_{\alpha\beta}.
$$

对 $\psi\to\phi f_2$，记 $\phi$、$f_2$ 的子衰变分析器分别为 $v^\alpha = \tilde t^{(1)\alpha}_{(12)}$（$p_\phi\cdot v = 0$）和 $S^{\beta\gamma} = \tilde t^{(2)\beta\gamma}_{(34)}$（$\tilde g(p_{f_2}){:}S = 0$，$g{:}S = 0$），记投影后为 $\hat v = \Pi(p_\psi) v$、$\hat S = P^{(2)}(p_\psi) S$。

- **Zou–Bugg 原式**（Eur. Phys. J. A 16, 537 (2003), Eqs. (41)–(42)，记作 $P$）：
  $$
  U^\mu_{P,01} = S^{\mu\nu} v_\nu, \qquad
  U^\mu_{P,21} = \mathcal T^{(2)\mu\alpha} S_\alpha{}^\nu v_\nu.
  $$
- **母系投影版**（与 `helicity_cascade` 逐道对角对齐，记作 $C$）：
  $$
  U^\mu_{C,01} = \hat S^{\mu\nu} \hat v_\nu, \qquad
  U^\mu_{C,21} = \mathcal T^{(2)\mu\alpha} \hat S_\alpha{}^\nu \hat v_\nu.
  $$

将 $v, S$ 按母系横向、迹及纵向分量正交分解：

$$
v^\mu = \hat v^\mu + \alpha\,p_\psi^\mu, \qquad
S^{\mu\nu} = \hat S^{\mu\nu} + \tfrac13 T\,\tilde g^{\mu\nu}(p_\psi)
+ p_\psi^\mu a^\nu + p_\psi^\nu a^\mu + \beta\,p_\psi^\mu p_\psi^\nu
\quad (p_\psi\cdot a = 0),
$$

代入 $(2,2)$、$(2,3)$、$(4,3)$ 三道缩并结构（含母系横向轨道张量 $\mathcal T^{(2)}, \mathcal T^{(4)}$ 或与 $p_\psi$ 缩并的 $\epsilon$ 张量），所有纵向分量与母系迹项恒等消去，故后三道在投影前后**严格恒等**（实测差值 $\le 1.3\times 10^{-13}$）：

$$
F_{LS}[\hat S, \hat v] = F_{LS}[S, v], \qquad LS = 22, 23, 43.
$$

投影操作仅剔除了原式 $(0,1)$ 与 $(2,1)$ 四维缩并中混入横向振幅的母系纵向分量与迹分量，从而使全部五道与级联螺度基逐道对角对齐。

### 3.2 五道张成同一角函数空间及解析换基矩阵

在母粒子静止系中，记 $\boldsymbol k = Q\boldsymbol n$、$\boldsymbol l = -Q\boldsymbol n$、$u = p_\psi/m_\psi$、$E_1 = u\cdot k$、$E_2 = u\cdot l$，无量纲参数 $c = Q^2/E_2^2$、$d = Q^2/(E_1 E_2)$，空间分量 $z_i = v^i$、$A_{ij} = S^{ij}$。五个线性无关的宇称守恒空间基为：

$$
\boldsymbol B_1 = A\boldsymbol z,\quad
\boldsymbol B_2 = (\boldsymbol n\cdot\boldsymbol z)A\boldsymbol n,\quad
\boldsymbol B_3 = (\boldsymbol n A\boldsymbol n)\boldsymbol z,\quad
\boldsymbol B_4 = \boldsymbol n(\boldsymbol n A\boldsymbol z),\quad
\boldsymbol B_5 = \boldsymbol n(\boldsymbol n\cdot\boldsymbol z)(\boldsymbol n A\boldsymbol n).
$$

记 $\tau = 4 Q^2 B_2(Q)$、$\rho = 16 Q^4 B_4(Q)$ 及 $D = \operatorname{diag}(1, \tau, m_\psi^2\tau, \tau, \rho)$，按 $(01, 21, 22, 23, 43)$ 次序展开有 $C = B K_C D$、$P = B K_P D$，其中

$$
K_C = \begin{pmatrix}
-1 & -1/3 & -1 & 2/15 & -2/35 \\
0 & 0 & 2 & -2/3 & 2/7 \\
c/3 & c/9 & c-2 & (c-5)/15 & (5-c)/35 \\
0 & 1 & 1 & 4/15 & 2/7 \\
0 & -c/3 & -c & 2c/15 & (c-7)/7
\end{pmatrix},
\qquad
K_P = \begin{pmatrix}
-1 & -1/3 & -1 & 2/15 & -2/35 \\
-d & -d/3 & 2 & -2/3 & 2/7 \\
0 & 0 & c-2 & (c-5)/15 & (5-c)/35 \\
0 & 1 & 1 & 4/15 & 2/7 \\
0 & d & -c & 2c/15 & (c-7)/7
\end{pmatrix}.
$$

两者行列式分别为

$$
\det K_C = -\tfrac29(3-c)^2, \qquad
\det K_P = -\tfrac1{25}(5+2d-c)\,[10+3d-(4+d)c].
$$

在物理开区间 $0 \le c < 1, 0 \le d < 1$ 内两行列式严格非零，故两组五道张成同一五维空间，精确换基矩阵为

$$
P = C\,\mathsf N(\xi), \qquad
\mathsf N(\xi) = D^{-1} K_C^{-1} K_P D, \qquad
\xi = (p_\psi^2, p_\phi^2, p_{f_2}^2).
$$

（已在 4 个质量点 × 37 随机方向 × 全部 $3\times 5$ 自旋态上验证复振幅重构误差 $\le 2.4\times 10^{-15}$。）

---

## 4. 快速排错表（张量内核开发用）

| 现象 | 可能原因 | 排查手段 |
|---|---|---|
| 全部道残差爆炸（$\sim 10^{-1}$） | `EPS_A` 行序/符号错、四动量 `(x,y,z,E)` vs `(E,x,y,z)` 错、度规符号错、`psi_from` 不一致 | 先查 `agent/tensor/covariance.py` 洛伦兹协变性；确认 `T[..., :3]` 含 $z$ 分量 |
| 仅单条或几条道残差大，但 $k_a$ 随不变质量单调漂移 | 缺/多 $W^n$ 因子、位垒半径 $R$ 不对齐、$q^L$ 幂次错、或属于母系投影差异（如 $\psi\to\phi f_2$ 的 $(0,1),(2,1)$） | 固定子系统不变质量只扫角度：若单质量点残差 $\sim 10^{-14}$ 则为运动学因子/换基差异，非角向代数错 |
| 单质量点内单道残差大，但同一共振族多道联合回归残差 $\sim 10^{-14}$ | 协变顶点写法与螺度基相差非对角换基 $\mathsf N(\xi)$ | 检查是否需对子衰变分析器做 $\mathbb Q_L(p_{\text{母}})$ 横向无迹投影，或在 spec 中显式标明约定 |
| 强度 $|A|^2$ 一致，但复振幅残差大 | $\lambda$ 槽位顺序反了（`[+1,0,-1]` vs `[-1,0,+1]`）或存在依赖事例的整体相位 | 逐 $\lambda$ 槽位做复振幅回归，切勿仅比强度 |
| 某条道实部一致但虚部占比非零 | 两端通道相位约定差 $i$（常见于含 Levi-Civita $\epsilon$ 张量的反常宇称道） | 检查是否差常数 $i$；若 $k_a$ 恒为纯虚数且留出残差 $\le 10^{-12}$，属于正常常数相位约定 |
