# 实验 4: 豆腐

机器人拿起, 按压, 夹持一块软固体, 比如豆腐或果冻. 仿真要做到两件事:

1. 弹性响应对: 晃动和回弹.
2. 压坏的那一刻给出信号. 信号之后的断裂不模拟.

软体有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较三个引擎: MuJoCo 4.0.0, Genesis 1.5.0 和 Newton 1.8.0.

两个数值实验, 各对应一份真实数据. 数值实验只和连续体的解比.

| 数值实验 | 对应的真实数据 |
|---|---|
| **自由振动**: 6×5×4 cm 的块, 无重力, 无接触, 以连续体最低弹性模态 (14.4 Hz) 的速度场起振. | **Jello 视频**: Visual Vibration Tomography (Feng et al., CVPR 2022) 用 4000 fps 拍了一个 Jello 方块的晃动. |
| **压球**: 半径 12.7 mm 的刚性球以 2 mm/s 压进 10×10×4 cm 的板, 板底固定, 深 0.25 到 2.5 mm. | **Brookfield**: 仪器厂商 Brookfield 用同样的球, 同样的速度, 把五种市售豆腐压到 7 mm, 给出了峰值力. |

## 1. 模拟方法

| 方法 | 本构 | 时间积分 | 阻尼 | 与刚体的接触 | 自由振动 / Jello 视频 | 压球 / Brookfield |
|---|---|---|---|---|---|---|
| MuJoCo flex, `discrete` | Saint Venant-Kirchhoff, 线性四面体 | backward Euler (线性化) | $\beta K$ | soft contact (`solref`, `solimp`), 整个表面 | ✓ | ✗ |
| MuJoCo flex, Euler | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | ✓ | ✗ |
| MuJoCo flex, `dof="trilinear"` | 同上, 每个单元 8 个节点 | backward Euler (线性化) | $\beta K$ | 同上 | ✓ | ✗ |
| MuJoCo flex, `dof="quadratic"` | 同上, 每个单元 27 个节点 | backward Euler (线性化) | $\beta K$ | 同上 | ✓ | ✗ |
| Genesis FEM, explicit | stable neo-Hookean, 线性四面体 | symplectic Euler | 每步速度乘 $e^{-ch}$ (质量比例) | legacy coupler, 只在顶点 | ✓ | ✓ |
| Genesis FEM, implicit | linear corotated, 线性四面体 | backward Euler | $\beta K$ | SAP coupler, 压力场 | ✓ | ✓ |
| Genesis FEM, IPC coupler (libuipc) | stable neo-Hookean (libuipc 的, 不管 Genesis 里设什么), 线性四面体 | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | IPC 的 log barrier | ✓ | ✓ |
| Genesis MPM | fixed corotated (`MPM.Elastic`), MLS-MPM | symplectic Euler | 没有参数 | legacy coupler, 作用在网格节点上 | ✓ | ✓ |
| Genesis PBD | 沿四面体边的弹簧网络 | 每步 4 次 Jacobi 投影 | 没有参数 | legacy coupler, 把粒子推出球外 | ✓ | ✓ |
| Newton MPM (`SolverImplicitMPM`) | Hencky (对数应变上的 Hooke 定律), 应变在每个格子的三线性场上 (`Q1d`) | 线性化的 backward Euler, 应力和速度一起迭代求解 | Kelvin-Voigt 时间 $d$ (即 $\beta K$) | 在粒子上 (`pic8`), 球是运动学刚体 | ✓ | ✓ |

没试的: Genesis 的 SPH 和 SF, 用于液体和烟, 不合适.

**精度和速度 (Jello 方块).**

用 Jello 视频定参数: 读出视频里所有能分辨的模态的频率和阻尼比, 和连续体的模态一一配对, 拟合出 $E$ = 11.8 kPa 和 Rayleigh 阻尼 $\alpha$ = 1.03 /s, $\beta$ = 2.7×10⁻⁴ s, 频率的 RMS 误差 1.8%, 阻尼比误差 17%.
GT 是这个模型最准的仿真: 二次四面体算出 25 Hz 以下的 7 个模态, 精确叠加; 换一套网格只差 0.11%. 仿真 3 个 sway 周期 (0.375 s), 误差是 100 个物质点的位移和 GT 的相对 L2.
各方法只重整化, 不拟合, 都在同型号的 L40S 上跑 (AWS 的 g6e.xlarge, Newton 在 g6e.4xlarge); MuJoCo 用 MJWarp (float32), MJWarp 不支持 quadratic; Newton 也是 float32.

<p align="center"><img src="results/fig_speed_accuracy.png" alt="精度和速度" width="900"></p>

**结论.**

- 自由振动很准: 重整化以后什么都不拟合, sway 的频率和阻尼就能对上视频.
- 压球的误差几乎全来自网格离散, 压得越深, 网格越细, 误差越小. 力随球心位置变化: 浅压时最多 73%, 压到 7 mm 时变化只有 1% 左右.
- explicit 和 implicit 的误差几乎全来自网格, 时间步长几乎不影响.
- 最推荐 Genesis FEM explicit, 如果一定要用 MuJoCo, 推荐 trilinear. Genesis FEM implicit 慢一些, 但接触建模更好, 阻尼能调两个.
- 不要用 Genesis 的 MPM 和 PBD: MPM 有很多可调的东西会影响结果, 而 Genesis 是最愚蠢的默认模式; PBD Genesis 实现错了 (见第 5 节).
- Newton 的 MPM 是隐式的, 有阻尼参数, 重整化同 FEM implicit, 线性化一步就能给出 $E^\star$ 和 $d^\star$, Jello 的 sway 对上. 但默认值是给颗粒材料的, 用在弹性体上要改好几处 (第 5 节), 而且全是 float32. 压球比连续体硬, 网格细了才接近, 只到 2.5 mm 网格快于实时的 0.01 倍. Jello 方块上最快到约 5.1% 的是 20 格 (2.35 mm), 1 ms, 仿真 1 s 要 17.6 s (0.5 ms 时 5.08%, 要 25.2 s), 是所有方法里误差最小的. 但误差不随网格单调: 12 格 27%, 16 格 20%, 比 10 格的 12% 还差. 校准的是 GT 的 y 向 sway, x 向 sway 和 GT 的差随格数变 (方块的边和网格对不齐, 最外一格填多少每档不同), 误差跟着这个差走: 12 格差 −2.9%, 20 格 −0.2%.

## 2. 重整化

要重整化的参数: 杨氏模量 $E^\star$, 阻尼 ($\zeta^\star$ 或 $\beta^\star$), MuJoCo 接触的时间常数 (`solref`).

### 2.1 MuJoCo flex, `discrete`

**自由振动.** $E^\star = E\,S(\Delta x)\,T(h)$. $S$ 由仿真网格的最低模态算出; 顶点质量相等, 所以 $S - 1$ 随 $\Delta x$ 线性变化. $T(h) = 1 + h\beta\omega^2/2 + h^2\omega^2(2\beta^2\omega^2 - 1)/12$, $\beta^\star = \beta - h + h^2\beta\omega^2/12$, 其中 $\omega = 2\pi \times 14.4$ Hz 是这个模态的角频率. 阻尼只随 $h$ 改. $h$ 大于 $2\beta$ = 4.4 ms 时, 没有任何 $E^\star$ 和 $\beta^\star$ 能给出这个模态.

![MuJoCo discrete](results/fig_flow_mj_discrete.png)

**Jello 视频.** 仿真参数用上面公式算出的 $E^\star$ 和 $\beta^\star$, $S$ 由 Jello 方块自己的网格算出, 什么都不拟合. 视频: [`results/jello.mp4`](results/jello.mp4).

![Jello](results/fig_jello.png)

**压球.** 没有可用的结果, 原因有两个:

- 材料: Saint Venant-Kirchhoff 压到 2.9 mm 以后, 力不随网格收敛, 所以压不到 Brookfield 的 7 mm.
- 接触: 每个接触是一根弹簧, 它的刚度随网格变细按 $\Delta x^3$ 变软, 力取决于 `solref` 而不是 $E$. 要它不变软, `solref` 的时间常数得随网格缩小, 步长也得跟着缩小, 2 mm 网格要 0.18 ms 以下.

### 2.2 MuJoCo flex, Euler

**自由振动.** $E^\star = E\,S(\Delta x)\,T(h)$, $T(h) = 1 - h\beta\omega^2/2 + h^2\omega^2(2\beta^2\omega^2 - 1)/12$, $\beta^\star = \beta + h^2\beta\omega^2/12$. $S$ 与 MuJoCo discrete 相同 (网格和顶点质量相同), 它的 run 画在 2.1 图最右的面板里.

![MuJoCo Euler](results/fig_flow_mj_euler.png)

**Jello 视频.** 公式同上, $h$ = 0.1 ms, 稳定上限是 0.15 ms. 这么小的步长下 $T(h)$ 和 $\beta^\star$ 与 1 和 $\beta$ 只差 $10^{-4}$, 起作用的是 $S$.

![Jello, MuJoCo Euler](results/fig_jello_mj_euler.png)

**压球.** 5 mm 网格, $h$ = 0.045 ms, 每个压深的力都和 MuJoCo discrete 同网格, 同接触的结果相差 0.1% 以内. 用默认接触 (`solref` 时间常数 0.02 s), 力比连续体低 49% 到 70%; 用硬接触 (时间常数 0.002 s, `solimp` 0.99), 高 65% 到 176%. 所以问题同 MuJoCo discrete, 也压不到 Brookfield 的 7 mm. 更细的网格做不了: 显式的 $\beta K$ 阻尼让步长上限随 $\Delta x^2$ 缩小, 3.3 mm 网格竟然要求 0.02 ms 以下, 太慢而不可行.

### 2.3 MuJoCo flex, `dof="trilinear"` 和 `dof="quadratic"`

**自由振动.** 整块用一个单元 (`cellcount` 取 1): trilinear 8 个节点, quadratic 27 个. $E^\star = E\,S\,T(h)$, $T(h)$ 和 $\beta^\star$ 与 MuJoCo discrete (或 Euler) 相同. $S$ 由 MuJoCo 自己的质量矩阵和弹性力的切线解出的模态算出: trilinear 6.23, quadratic 0.693. trilinear 的这个模态形状能表示, 与连续体的重合度是 0.989; $S$ 这么大, 是因为 MuJoCo 把质量都放在 8 个角点上, 动能多算了 9 倍. quadratic 最低的弹性模态对应连续体的第二个模态, 要找的是它的第二个模态.

![MuJoCo trilinear and quadratic](results/fig_flow_mj_trilinear_quadratic.png)

**Jello 视频.** trilinear 的 $E^\star$ = 2.22 $E$, sway 的频率和阻尼都对上, 但 twist 在 5.9 Hz, 视频里是 10.0 到 10.4 Hz: 一个 $E^\star$ 对不上两个模态. quadratic 的 $E^\star$ = 0.929 $E$, sway 对上, twist 在 9.45 Hz. quadratic 在 $h$ = 5 ms 时不稳定: $\beta^\star < -h/2$ 时, backward Euler 会放大 $\omega^2 h(-2\beta^\star - h) > 4$ 的模态.

<p align="center"><img src="results/fig_jello_mj_trilinear.png" alt="Jello, MuJoCo trilinear" width="49%"> <img src="results/fig_jello_mj_quadratic.png" alt="Jello, MuJoCo quadratic" width="49%"></p>

**压球.** 不做, 原因同 MuJoCo discrete: 材料和接触都一样.

### 2.4 Genesis FEM, explicit

**自由振动.** $E^\star = E\,S(\Delta x)\,T(h)$. 质量按体积分配, 所以 $S - 1$ 随 $\Delta x^2$ 变化. $T(h) = 1 + hc/2 + h^2(2c^2 - \omega^2)/12$, 其中 $c = 2\zeta\omega$. $\zeta^\star = \zeta$: 阻尼参数不用随 $h$ 和 $\Delta x$ 改.

![Genesis FEM explicit](results/fig_flow_gs_fem_explicit.png)

**Jello 视频.** 公式同上, $h$ 取稳定上限的一半 (0.24 ms), 阻尼参数 $c = 2\zeta\omega$ 不改. 什么都不拟合.

![Jello, Genesis FEM explicit](results/fig_jello_gs_fem_explicit.png)

**压球.** 接触参数不用随网格改. 每种豆腐的 $E$ 由它的实测力反推 (第 4 节). 压到 7 mm 时, 如果用 $E^\star$, 五种豆腐的力都和实测相差 2% 以内; 如果用反推的 $E$, 高 14%.

<p align="center"><img src="results/fig_indent_gs_fem_explicit.png" alt="Genesis explicit, ball" width="440"></p>

### 2.5 Genesis FEM, implicit

**自由振动.** $E^\star$ 和 $\beta^\star$ 的公式与 MuJoCo discrete 相同, 只是 $S$ 按体积分配的质量算 (与 Genesis FEM explicit 相同), 它的 run 画在 2.5 图最右的面板里.

![Genesis FEM implicit](results/fig_flow_gs_fem_implicit.png)

**Jello 视频.** 公式同上, $h$ = 1 ms. 什么都不拟合.

![Jello, Genesis FEM implicit](results/fig_jello_gs_fem_implicit.png)

**压球.** SAP 的接触是一层压力场, 每压入 1 m 产生 5e8 Pa 的压力. 这层的刚度与 $\Delta x$ 无关, 所以接触参数不用随网格改. 压到 7 mm 时, 如果用 $E^\star$, 五种豆腐的力都和实测相差 1.7%; 如果用反推的 $E$, 高 30%.

<p align="center"><img src="results/fig_indent_gs_fem_implicit.png" alt="Genesis implicit, ball" width="440"></p>

### 2.6 Genesis FEM, IPC coupler

**自由振动.** $E^\star = E\,S(\Delta x)\,T(h)$, $S$ 同 Genesis FEM (质量按体积分配). IPC 没有阻尼参数, 唯一的阻尼是 backward Euler 自带的: 每步把模态乘上 $1/(1 - i\omega h)$, 阻尼比约为 $\omega h/2$, 只由 $h$ 决定. 豆腐的 0.10 要 $h$ = 2.225 ms. Newton 的收敛容差要收紧, 用 Genesis 的默认值, 频率低 $3\times10^{-4}$.

![Genesis FEM, IPC](results/fig_flow_gs_ipc.png)

**Jello 视频.** 视频的阻尼比 0.015 要 $h$ = 0.596 ms; $E^\star$ 由上面的公式算出, 什么都不拟合.

![Jello, Genesis IPC](results/fig_jello_gs_ipc.png)

**压球.** Genesis 的默认值下力不准, 所以改了两处 (见第 5 节): 接触距离 `d_hat` 取 2 μm, 否则球和板之间会留下间隙; Newton 容差收紧, 否则力差 40% 到 60%. 改完以后, 5 mm 网格从 1.5 到 7 mm 都和静力解相差 1% 以内. 浅处的偏差主要来自静力解本身: 接触点取得更密, 0.25 到 0.75 mm 的静力解会变 −5% 到 +7%. 3.333 mm 网格最多差 4.5%, 2.5 mm 网格每个压深都在 1% 以内. 2 mm 网格压深以后只有实时的 0.005 倍, 按截断不做. `d_hat` 从 2 μm 减到 1 μm, 力只变 0.4% 以内. 压到 7 mm 时, 如果用 $E^\star$, 五种豆腐的力都和实测相差 0.1%; 如果用反推的 $E$, 高 29%.

<p align="center"><img src="results/fig_indent_gs_ipc.png" alt="Genesis IPC, ball" width="440"></p>

### 2.7 Genesis MPM

**自由振动.** 空心圈是把 MLS-MPM 的一步在静止处线性化, 再用读 run 的同一种方法读出的频率和阻尼. 阻尼没有参数可调, $\zeta_{\mathrm{MPM}} \approx 8.5\times10^{3}\,\Delta x^4/h$ (s, m).

![MPM](results/fig_flow_mpm.png)

**Jello 视频.** 5 mm 网格, 底部用一层固定的粒子夹住. 阻尼只由 $\Delta x$ 和 $h$ 定, $h$ 取线性化一步的阻尼比正好是视频的 0.015 的那个: 0.116 ms. $E^\star$ = 1.05 $E$, 也由线性化一步算出. 什么都不拟合, sway 对上了.

![Jello, Genesis MPM](results/fig_jello_gs_mpm.png)

**压球.** 连续体的解也按 fixed corotated 算. 接触作用在网格节点上, 所以最多提前一个格子开始. $h$ 取 Genesis 建议的 0.02 $\Delta x$ (s, m). 只有 5 mm 网格快于实时的 0.01 倍 (0.016 倍), 更细的网格按截断不做. 用 $E$ 时力比连续体低 18% 到 69%, 7 mm 处低 52%. MPM 没有静力解, 只和连续体比. 压到 7 mm 时, 如果用 $E^\star$, 五种豆腐的力比实测低 1.7% 到 2.9%; 如果用反推的 $E$, 低 52% 到 53%.

<p align="center"><img src="results/fig_indent_gs_mpm.png" alt="Genesis MPM, ball" width="440"></p>

### 2.8 Genesis PBD

**自由振动.** 空心圈是把 PBD 的一步在静止处线性化后读出的频率和阻尼: $u' = P^4(2u - u_{\mathrm{prev}})$, $P = I - cL$, $c = r/(2 + m\alpha/h^2)$. 其中 $u$ 是位移, $L$ 是单位弹簧网络的刚度矩阵, $r$ = 0.1 是 Genesis 的松弛系数, $m$ 是粒子质量, $\alpha$ 是 compliance. 只有 $h < h_{\max}$ 时才有 $E^\star$; PBD 自带的阻尼比 $\zeta \approx \omega h/2$, 没有参数.

![PBD](results/fig_flow_pbd.png)

**Jello 视频.** PBD 自带的阻尼随 $h$ 变, $h$ 取线性化一步的阻尼比正好是视频的 0.015 的那个: 0.596 ms. 它离上限 0.618 ms 很近, 再大任何 compliance 都到不了 8.01 Hz. compliance 也由线性化一步算出, 相当于 $E^\star$ = 32.5 $E$. 什么都不拟合, sway 对上了. 豆腐的 0.10 超过 PBD 能给的最大阻尼比 0.043, 所以对豆腐不行.

![Jello, Genesis PBD](results/fig_jello_gs_pbd.png)

**压球.** 粒子被推到离球面 particle_size/2 处, 所以球的 geom 半径取 $R$ − particle_size/2, 粒子停在半径 $R$ 的球面上. $h = 0.5\,h_{\max}$, 每条边的 compliance 取 $1/(E\Delta x)$. 力比连续体低 28% 到 83%; 网格变细, 也停在低 63% 左右, 不收敛到 0. PBD 的力不和 1/compliance 成正比, 所以每种豆腐的 compliance 单独拟合. 压到 7 mm 时, 五种豆腐的力都和实测相差 0.5% 以内, 但要 $h = 0.25\,h_{\max}$; $h = 0.5\,h_{\max}$ 时三种硬豆腐对不上. 如果用反推的 $E$, 低 82% 到 85%.

<p align="center"><img src="results/fig_indent_gs_pbd.png" alt="Genesis PBD, ball" width="440"></p>

### 2.9 Newton MPM

**自由振动.** Newton 的一步在静止处线性化, 就是 backward Euler, 阻尼 $d K$ ($d$ 就是 $\beta K$ 的 $\beta$), 刚度是应变投影到 `Q1d` 基上的混合刚度, 质量集中在网格节点上. 另外速度每步从粒子到网格再回来 (APIC), 只留下每个格子里的仿射部分, 多一份阻尼. 空心圈是把这一步线性化, 用读 run 的同一种方法读出的 $E^\star$ 和 $\zeta^\star$, 什么都不拟合. 验收同其它方法 (拟合残差 1e-6 以下), 有 48 个点; 另有 6 个 (10 mm 网格, 2 到 4.5 ms) 残差在 1e-6 到 2e-6, Newton 是 float32, 读数的噪声就有这么大, 图上用三角单独画出. 这 54 个点上 run 的 $E^\star$ 比线性化一步低 5e-5 到 7e-5, $\zeta^\star$ 相差 1.2e-5 以内 (见第 5 节). 没有这份传递的阻尼时, $E^\star = E\,S(\Delta x)\,T(h)$, $\zeta^\star$ 同 2.1 节 (虚线, 都展开到 $h$ 的二阶), $S$ 由混合刚度和集中质量的、对应连续体最低模态的那个模态算出. 传递的阻尼用成对的一步来量: 同样的质量 (连同 air drag), 初值和读法, 一个是 APIC 往返, 一个把网格动量原样带到下一步; 两者之差约为 $3.5\times10^{3}\,\Delta x^4/h$ (s, m), 拟合 $\Delta x^a h^b$ 得 $a$ = 3.92, $b$ = −1.01, 是 Genesis MPM ($8.5\times10^{3}\,\Delta x^4/h$) 的 0.41 倍, 只在粗网格上看得出. 10 mm 网格 $h$ = 0.25 ms 时没有解: 线性化一步的拟合残差 0.023, 拟合到的 $d$ 已低于 $-h$ (这时 Newton 的柔度 $C/(1 + d/h)$ 变号). $h$ = 5 ms 时 $d^\star < -h/2$, backward Euler 放大网格上 $\omega^2 h(-2d^\star - h) > 4$ 的快模态, run 和线性化一步都不稳定 (同 2.3 节的 quadratic).

![Newton MPM](results/fig_flow_nw_mpm.png)

**Jello 视频.** 5 mm 网格, 20×19×18 个粒子, 底部用一层运动学粒子 (质量 0) 夹住. 两个 sway 的频率只差 1%, 迭代可能收敛到另一个方向, 所以按镜面对称把模态限制在一个方向上, 事后再用质量加权的振型重叠核对. 同其它 arm, 给 8.01 Hz 的是 P1 方块最低的 sway, 沿 y. Newton 有阻尼参数, 所以同 FEM implicit, $h$ = 1 ms. $E^\star$ = 0.949 $E$ 和 $d^\star$ = −0.415 ms 由线性化一步算出: 在这两个值, 线性化一步的 sway 正好是视频的 8.01 Hz 和 0.015. 什么都不拟合, sway 对上了: 8.011 Hz, $\zeta$ 0.0150. 用名义的 $E$ 和 $d$: 8.217 Hz, $\zeta$ 0.041. twist 在 9.81 Hz, 视频里是 10.0 到 10.4 Hz. 线性化一步里另一个 sway (沿 x) 在 7.94 Hz, 比 y 向的低, 和 P1 方块的次序相反. 而 `calibration/sysid.py` 把视频的 8.01 Hz 配给连续体沿 x 的 sway; 改成校准 x 向: $E^\star$ = 0.965 $E$, $d^\star$ = −0.418 ms, run 8.011 Hz, $\zeta$ 0.0150.

![Jello, Newton MPM](results/fig_jello_nw_mpm.png)

**压球.** 连续体也按 Hencky 算. 接触在粒子上, 粒子中心离球面保持 $p/2$ (粒子尺寸的一半, 用 shape 的 margin), 所以压深 0 时板的上表面刚碰到球. 球是运动学刚体, 力是它的接触冲量除以 $h$; 用半高处截面上的应力核对, 5 mm 网格相差 1.3% 到 7.8%, 压到 7 mm 时 6.3% 以内. $h$ = 1 ms, 同 FEM implicit. 有接触时 Newton 不能用共轭残差这类方法, 只有 Gauss-Seidel 和 Jacobi; 这里用 Gauss-Seidel, 容差取 1e-6, 默认的 1e-4 让力变 1.3% 以内. 5 mm, 3.333 mm, 2.5 mm 网格在前 0.05 s 快于实时的 0.01 倍, 整个压下去平均是 0.097, 0.031, 0.0084 倍; 2 mm 网格前 0.05 s 只有 0.0096 倍 (不能录成 CUDA graph, 见第 5 节), 按截断不做. 力都比连续体高, 网格越细越接近: 5 mm 网格高 37% 到 109%, 3.333 mm 高 8% 到 92%, 2.5 mm 高 6% 到 57%; 5 mm 网格压到 7 mm 时高 13%. 压深 0 是名义板面和球的切点; 离轴最近的四个顶层粒子 (离轴 $p/\sqrt2$, 计入 margin) 到压深 $(R + p/2) - \sqrt{(R + p/2)^2 - p^2/2}$ 才碰到球: 5 mm, 3.333 mm, 2.5 mm 网格分别是 0.11, 0.051, 0.029 mm. 这让浅处的力偏低, 不能解释浅处偏高. `pic8` 每个格子最多取 8 个粒子作接触, 压到 7 mm 时有格子装了 12 个; 换成 `pic27`, 力最多变 1.3%, 7 mm 处 0.5%. 压到 7 mm 时, 如果用 $E^\star$ (0.887 $E$), 五种豆腐的力和实测最多相差约 0.4%; 如果用反推的 $E$, 高 12% 到 13%.

<p align="center"><img src="results/fig_indent_nw_mpm.png" alt="Newton MPM, ball" width="440"></p>

## 3. 压点的位置

第 2 节的压球, 球心都对准一个顶点. 这一节把球心挪到格子里的别处 (四个特殊点和 32 个随机点), 看力变多少, 顶点是不是平均情况.

![压点的位置](results/fig_indent_position.png)

- 浅处差得多, 深处差得少.
- 球心在顶点不是平均情况.
- 到 Brookfield 的 7 mm, 顶点和平均的差别: 三种 FEM 2% 以内, MPM 5%, PBD 8%. 第 2 节的 $E^\star$ 按顶点定; 如果改按平均定, 三种 FEM 变 2% 以内, MPM 变 5%.

## 4. 豆腐和果冻的真实参数

| 材料 | 量 | 值 | 来源 |
|---|---|---|---|
| 豆腐, Mori-nu silken soft / firm / extra firm | 剪切模量 $\mu$, 14 Hz | 3.88 / 11.8 / 21.1 kPa | Pattison et al. 2015 |
| | 阻尼比 $\zeta$ | 0.10 / 0.11 / 0.12 | 同上 |
| | 泊松比 $\nu$ | 0.45 (假设) | 同上 |
| 豆腐, firm / extra firm | $G'$, 0.22 到 4.64 rad/s | 5.67 / 11.0 kPa | Dunne et al. 2025 |
| | $\tan\delta$ | 0.229 / 0.241 | 同上 |
| 豆腐, 五个牌子 | 25.4 mm 球压到 7 mm 的峰值力 | 173 到 479 g | Brookfield 应用说明 |
| | 由此反推的 $E$ (neo-Hookean) | 13.3 到 36.7 kPa | 本实验, 由上一行的力反推 |
| 绢豆腐 | 压缩破坏的名义应力 | 7.1 到 8.4 kPa | Kohyama and Nishinari 1992 |
| | 压缩破坏的工程应变 | 0.44 到 0.56 (Green 应变 0.34 到 0.40) | 同上 |
| 明胶, 2 / 4 / 6 / 8% | $E$ | 3.2-4.0 / 10.6-14.6 / 22.9-34.2 / 40.4-50.2 kPa | Gravelle and Marangoni 2021 |
| | 真实破坏应力 | 7-10 / 21-30 / 33-51 / 52-63 kPa | 同上 |
| Jell-O, 流变仪 | $G'$, $G''$, 10 rad/s | 168 Pa, 6 Pa | Ata et al. 2026 |
| Jello 方块, 视频 | 两个 sway / twist 的频率 | 8.0 到 8.3 / 10.0 到 10.4 Hz | 本实验, Jello 视频 |
| | $\zeta$ | 0.015 到 0.022 | 同上 |
| | $E$ ($\rho$ = 1080 kg/m³) | 11.8 kPa | 同上 |

牌子, 频率, 应变, 温度和凝固时间, 每一项都能让这些值差到 10 倍.

## 5. 引擎的坑

- MuJoCo 4.0 的 `discrete` 积分器会限制接触刚度: $K \to \min(K, 1/(h^2 d))$ (`mj_makeImpedance` 里的 refsafe).
- MuJoCo 的 `flexvert_xpos` 在 `mj_step` 之后滞后一步. 要从 `qpos` 读顶点.
- MuJoCo 球面接触的法向沿半径方向. 球受的力要取竖直分量; 把各接触力的大小直接相加, 会高 3% 到 5%.
- Genesis 的 legacy coupler 默认 `coup_softness` 为 2 mm, 和压深一样厚. 要设成 1e-5 m.
- Genesis 每步把被驱动的球放回指定位置, 但一步之内板会把球推回去. 球取豆腐的密度时, 力会低 20%. 要用 1e7 kg/m³ 的球.
- Genesis 默认把碰撞网格简化到 500 个面 (`decimate`, 由 `convexify` 隐含). 要加 `decimate=False`.
- Genesis 1.5.0 在 CPU 上每个进程只用一个线程.
- Genesis 默认给只有一个 slide 或 hinge dof 的 link 加 0.1 的 armature. 球只带竖直的 slide joint, 所以 z 向的惯量是质量加 0.1, 从速度变化读力要乘这个惯量, 不是质量. MPM 和 PBD 之前按质量读, 低了 0.12% 到 0.16%; 已有结果乘 (质量 + 0.1)/质量 修正, 没有重跑.
- Genesis 的 IPC coupler 把 FEM 交给 libuipc 算: 材料固定是 libuipc 的 stable neo-Hookean, Genesis 的阻尼选项传不进去, 也不能固定顶点或设初速度.
- IPC 的 Newton 容差默认 `velocity_tol` = 0.05 m/s, 对豆腐太松: 压球力差 40% 到 60%. 接触距离 `d_hat` 默认 1 cm, 不能用; 1e-5 m 仍留下 8 μm 的间隙, 压 0.25 mm 时力高 4%, 要 2e-6 m.
- Genesis 的 MPM 只有显式的 MLS-MPM (最愚蠢的默认配置).
  - 速度每步从粒子传到网格再传回粒子, 每次都抹掉一点运动. 这个阻尼约为 $8.5\times10^{3}\,\Delta x^4/h$ (s, m), 没有参数能关掉, $h$ 只能拿来凑阻尼.
  - 接触算在网格节点上, 球最多提前一个格子碰到豆腐. 用真实的 $E$ 时, 压球的力低 18% 到 69%.
  - 太慢: 压球只有 5 mm 网格快于实时的 0.01 倍.
- Genesis 的 PBD 不是 XPBD: 它不保留拉格朗日乘子 $\lambda$, 所以 compliance $\alpha$ 不是刚度.
  - 刚度由每步的迭代次数 (4) 和松弛系数 (0.1) 决定. 迭代越多越硬, 迭代到收敛就是刚体. 怎么调 $\alpha$ 都得不到给定 $E$ 的弹性体.
  - 体积约束的修正量多乘了一次 $|\nabla C|^2$ (1 cm 网格上约 $10^{-10}$ m⁴), 所以不起作用, 豆腐只是一张沿四面体边的弹簧网.
  - 阻尼约为 $\omega h/2$, 没有参数; 10 mm 网格上最大 0.043, 不到豆腐的 0.10.
  - 改法: 每条边存一个 $\lambda$, 每个子步清零, 每次迭代 $\Delta\lambda = (-C - \tilde\alpha\lambda)/(w_1 + w_2 + \tilde\alpha)$, $\lambda \mathrel{+}= \Delta\lambda$, $\tilde\alpha = \alpha/h^2$; 体积约束去掉多乘的 $|\nabla C|^2$.
- Newton 1.8.0 的 MPM 只有隐式的 (`SolverImplicitMPM`), 全是 float32. 默认值是给颗粒材料的, 用在弹性体上要改:
  - `tensile_yield_ratio` 默认 0, 受拉没有强度, 要设成 1.
  - 应变基默认 `P0` (每个格子一个常应变), 零能的沙漏模态很多: 10 mm 网格的块上 69 个 (刚体的只有 6 个), 最低的非零模态只有 32.7 rad/s; 按连续体振型起振, 读出的块的模态比 `Q1d` 低 3.3% (10 mm, 1 ms) 和 0.9% (5 mm, 0.25 ms). Newton 自己的弹性例子用 `P1d`, 也多 3 个零能模态, 还有 57 和 71 rad/s 两个假模态, 比块真正最低的 89.2 rad/s 还低, 加密网格也不走. `Q1d` 没有, 本实验用它.
  - 收敛容差默认 1e-4. Gauss-Seidel 判的是残差的绝对值; 共轭残差停在残差 ≤ 容差 × max(√(1+N), ‖b‖), 小应变下 ‖b‖ 远小于 √(1+N), 也由绝对容差主导. 用共轭残差 (CR) 时, 1e-4 让频率低 21% 到 76%, 阻尼比也全错; 1e-6 频率差 0.6% 以内, 阻尼比还低 4% 到 40%; 要 1e-9.
  - 默认的 Gauss-Seidel 在细网格大步长上收敛慢: 2 mm 网格 5 ms 时, 到 1e-9 而只迭代 250 次, 频率高 0.12%, 阻尼比低 0.9%; 用默认的 1e-4, 频率高 28%, 阻尼比 0.13 (应为 0.30); 所列求解设置恢复默认 (`P0`, Gauss-Seidel, 1e-4, 不带残余应变) 频率低 6.8%. 本实验没有接触时用共轭残差 (CR), 到 1e-9, 最多 250 次 (每一步是否到了容差, 结果里没有记); 有接触时 CR 不能用, 只有 Gauss-Seidel 和 Jacobi.
  - 默认网格接触 (`S2`) 在网格节点上; 压球用粒子接触 (`pic8`). Newton 把球形状网格化成 32 条纬线, 面离球面 76 μm, 是第一个压深的 30%; 本实验给它一个六次细分的二十面体 (0.9 μm). shape 的 margin 默认 0, 粒子中心会贴到球面上, 而粒子在板面以内 $p/2$, 所以 margin 要取 $p/2$.
- 全是 float32, 每个粒子的形变梯度存成接近单位阵的 3×3 矩阵. run 的频率比线性化一步高 3e-5 到 6e-5; 起振的振幅大 10 倍时 9e-6, 小 10 倍时 2.4e-4. 振幅同时改变了运动和求解容差的比, 所以是 float32 的舍入还是求解容差, 还没有分开. 读数的噪声约 1e-5, 拟合 $E^\star$, $\zeta^\star$ 要用 1e-3 的差分步长, 否则斜率全是噪声.
- 速度从粒子到网格再回来 (APIC), 只留下每个格子里的仿射部分, 三线性场的 $xy$, $yz$, $xz$, $xyz$ 项每步被抹掉一点. 这个阻尼约为 $3.5\times10^{3}\,\Delta x^4/h$ (s, m), 粗网格小步长时比豆腐的 0.10 还大, 而 $d$ 不能低于 $-h$, 最多只能抵消 backward Euler 那一份, 这时没有 $E^\star$, $\zeta^\star$ 能给出这个模态. 用 PIC 传递时, 10 mm 和 5 mm 网格上读不出振荡: 拟合的振荡频率接近零, 只剩衰减, 衰减率约 91 /s 和 93 /s.
- 录成 CUDA graph 跑: 不给 `temporary_store`, 2.5 mm 网格的板 (20 万粒子) 回放时非法访存; 给了以后 2.5 mm 可以, 2 mm 的板 (40 万粒子) 还是不行, 只能不录.
- `mpm:particle_stress` 文档说是 Cauchy 应力, 实际是受压为正, 和通常的符号相反.

## 6. 代码

脚本直接运行, 如 `python plots/plot_flow.py`; 参数见各文件开头. 数据和图在 `results/`, 文献在 `papers/`.

- `theory/`: 理论和参考解, 不跑引擎.
  - `common.py`, `ritz.py`: 自由振动的块和它在连续体里的模态; 拟合 $E^\star$ 和 $\zeta^\star$ 的公用函数.
  - `counterterms.py`: 各时间格式的修正项, 符号推导 (第 2 节的公式).
  - `p1.py`, `p2.py`: 空间离散自己的模态. 线性四面体是 MuJoCo 和 Genesis 的 FEM 的单元; 二次四面体给果冻块的参考解.
  - `indentation.py`, `axisym.py`, `axisym_nl.py`: 压球, 和它的连续体解 (轴对称, 大变形).
  - `p1_contact.py`, `p1_static.py`: 压球在线性四面体网格上的静力解.
  - `pbd_linear.py`, `mpm_linear.py`: Genesis 的 PBD 和 MPM 一步的线性化.
  - `newton_mpm_linear.py`: Newton 的 MPM 一步的线性化.
- `calibration/`: 真实参数 (第 4 节).
  - `calibrate.py`: 豆腐的 $E$, 由文献.
  - `video_modes.py`, `jello_model.py`, `sysid.py`: 果冻块. 视频里的模态频率; 由频率得 $E/\rho$; 由视频辨识 $E$ 和阻尼.
- `engines/`: 三个引擎里的模型.
  - `mujoco_sim.py`, `genesis_sim.py`, `genesis_ipc.py`, `newton_mpm.py`: 块和压球. MuJoCo flex; Genesis 的 FEM, MPM, PBD; Genesis 的 IPC coupler; Newton 的 MPM.
  - `jello_sim.py`, `jello_mujoco_variants.py`, `genesis_jello.py`, `newton_jello.py`: 果冻块. MuJoCo flex; MuJoCo 的其它 flex; Genesis 的四种方法; Newton 的 MPM. 直接运行就出各自的结果.
  - `speed_accuracy_mujoco.py`, `speed_accuracy_genesis.py`, `speed_accuracy_newton.py`: 速度和精度对比用的模型.
- `runs/`: 跑引擎, 结果写进 `results/`.
  - `run_flow.py`, `flow_mujoco_variants.py`: 自由振动, $(h, \Delta x)$ 网格上的 $E^\star$ 和 $\zeta^\star$.
  - `run_indent.py`, `run_indent_particles.py`, `run_deep_implicit.py`: 压球. FEM; 两种 MPM 和 PBD, 连同 Brookfield; implicit FEM 压到 7 mm.
  - `run_indent_position.py`: 压点的位置 (第 3 节).
  - `run_ipc.py`: IPC coupler 的三个测试.
  - `pluck.py`: 速度和精度.
  - `newton_checks.py`: Newton 的默认值和各项设置对自由振动的影响 (第 5 节).
- `plots/`: 图和视频.
  - `plot_flow.py`: `fig_flow_*`, 包括 `fig_flow_nw_mpm`.
  - `plot_indent.py`, `plot_indent_position.py`: `fig_indent_*`, `fig_indent_position`.
  - `plot_jello.py`, `plot_jello_genesis.py`, `plot_jello_mujoco_variants.py`: `fig_jello`, `fig_jello_gs_*` 和 `fig_jello_nw_mpm`, `fig_jello_mj_*` 和 `fig_flow_mj_trilinear_quadratic`.
  - `plot_ipc.py`: IPC 的三张图.
  - `plot_speed_accuracy.py`, `video_jello.py`: `fig_speed_accuracy`, `jello.mp4`.
