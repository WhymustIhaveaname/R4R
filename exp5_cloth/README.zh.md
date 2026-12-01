# 实验 5: 抹布

机器人拿起一块抹布, 或者把它铺在东西上. 仿真要做到两件事:

1. 形状对: 布被提起和垂下时的弯曲.
2. 和夹爪, 桌子的接触对: 布是留在手里, 还是滑走; 夹爪受多大的力.

布有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较两个引擎: MuJoCo 4.0.0 (用 MJWarp 跑, float32) 和 Genesis 1.5.0 (libuipc 0.0.30), 都在 AWS 的 RTX PRO 6000 上跑.

三个数值实验. Pilot 给出理论, 另外两个各对应真实数据. 数值实验只和参考解比: 解析解, 或者细网格上的收敛解.

| 数值实验 | 对应的真实数据 |
|---|---|
| **Pilot, 布条和挂着的布**: 两个子实验. 10×4 cm 布条夹住一端, 无重力, 小幅自由振动, 由第一个弯曲模态定 $D^\star$. 40×20 cm 布上边夹住, 有重力, 不带弯曲, 由第一个摆动模态定 MuJoCo edge equality 的 `solref` 和空气阻力的 `inertiabox`; Genesis 没有这两个参数. | 无, 只和同一网格的线性理论及连续体比. |
| **拿起**: 30×30 cm, 0.2 kg/m² 的洗碗布平铺在桌上. 夹爪夹住一整条边 (宽 3.2 cm 的一条), 平着提起 1 cm, 静止. 离开桌面的那段是 heavy elastica, 形状由弯曲决定. 比被提起的面积. 夹持的上限是 Coulomb 的 $T \le 2\mu N$. | **夹持**: Donaire et al. (RA-L 2020) 在夹住的毛巾下逐级加砝码, 给出保持 20 s 的最大负载和更重时的滑脱时间. Herz and Kyosev (2024) 给出 16 种布料在硅胶夹爪中的最大保持力, 以及它们和硅胶的摩擦系数. |
| **悬垂**: 同一块洗碗布放在直径 21 cm 的圆台中央, 自然垂下, 静止. 比悬垂系数 $(A_\mathrm{projected} - A_\mathrm{disc})/(A_\mathrm{cloth} - A_\mathrm{disc})$. 褶里同时有柱面弯曲和扭转. | **悬垂**: Garcia-Camacho et al. 的方法, 21 cm 圆台. Household Cloth Object Set 三块抹布的悬垂比 (15.5% 到 21.4%); Coltraro 四种布料的悬垂刚度. |

## 1. 模拟方法

| 方法 | 拉伸 | 弯曲 | 时间积分 | 阻尼 | 空气阻力 | 与刚体的接触 | Pilot | 拿起 | 悬垂 |
|---|---|---|---|---|---|---|---|---|---|
| MJWarp flex, `discrete` | Saint Venant-Kirchhoff, 线性三角形 | quadratic cotangent bending (Wardetzky, Bergou), 带 Garg 对弯曲静止形状的修正 | backward Euler (线性化) | $\beta K$ | 每个顶点一个 inertia box 的流体力 | soft contact (`solref`, `solimp`); 平面对每个顶点一个, 其它几何体对每个三角形 | ✓ |  |  |
| MJWarp flex, Euler | 同上 | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | 同上 |  |  |  |
| MJWarp flex, edge equality | 每条边一个长度等式约束 (soft, `solref`) | 同上 | backward Euler (线性化) | $\beta K$, 约束自带 `solref` 的阻尼 | 同上 | 同上 |  |  |  |
| MJWarp flex, `dof="trilinear"` | 同第一行, 算在细网格上; 自由度只在背景格子 (`cellcount`) 的节点上, 细网格的顶点由三线性插值得到 | 同第一行, 算在插值出的细网格上 | backward Euler (线性化) | $\beta K$ | 同上 | 同上; MJWarp 不支持插值 flex 的 self-collision |  |  |  |
| Genesis FEM cloth, IPC coupler (libuipc) | StrainLimitingBaraffWitkinShell, 线性三角形 | discrete shell 的铰链能量 | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | 没有 | IPC 的 log barrier, 带摩擦; 刚体按 ABD 进入 | ✓ | ✓ | ✗ |

MJWarp 的四种方法都在三种网格上跑: `grid` (每个四边形沿同一条对角线切开), 交替对角线, 非结构网格. 三种网格的弯曲能量形式不同, `grid` 还把弯曲和扭转耦合在一起; 这是 $\Delta x$ 带来的 flow, 要测, 不是不用的理由.

没用的:

- MuJoCo 的 `ipc` flag: 布和固定在世界上的几何体 (比如桌子) 之间没有摩擦.
- MuJoCo 的 `dof="quadratic"`: MJWarp 不支持.
- Genesis 的 PBD cloth: 它不是 XPBD, 不保留拉格朗日乘子, compliance 不是刚度; 拉伸和弯曲的刚度由迭代次数, 松弛系数, $h$ 和 $\Delta x$ 决定 (见实验 4 的第 5 节和本实验的 NOTES). 和刚体的接触也没有摩擦.
- Genesis 的其它求解器 (FEM 的四面体, MPM, PBD 的四面体, SPH) 都是体积或流体方法, 布只能做成一层 1 mm 厚的四面体或粒子. Genesis 专门给布的材料只有 PBD cloth 和上表的 FEM cloth.
  - 线性四面体又薄又宽时弯曲会 shear locking, 偏硬; 要避免, 面内尺寸得缩到和厚度相当, 30×30 cm 的布就要 10⁵ 到 10⁶ 个单元.
  - 布的 $E = Y/t \approx$ 1 MPa, $\rho = \rho_A/t \approx$ 200 kg/m³, 波速约 70 m/s; explicit 的步长要小于 1 mm 的厚度除以波速, 约 14 µs.
  - MPM 的格子要比 1 mm 的布厚更小, 0.3 m 见方的空间就要 10⁸ 量级的格子.

## 2. 重整化

要重整化的参数: 弯曲刚度 $D^\star$ (Genesis 里是 $\kappa^\star$), 阻尼 $\beta^\star$, MuJoCo 接触和 edge equality 的时间常数 (`solref`), `impratio`, 空气阻力的 `inertiabox`.

### 2.1 Genesis FEM cloth, IPC coupler

**Pilot.** 布条定 $\kappa^\star$: $\kappa^\star = (D/2)\,T(h)/S_D(\Delta x)$. $S_D$ 由同一网格的线性模型算出: libuipc 的铰链能量, 按面积分配的质量, 一个本征值问题. Genesis 给的 $\kappa = D/2$ 硬了 $S_D$ 倍: 2 cm 网格 1.8 倍, $\Delta x \to 0$ 时 2.5 倍, 网格变细也不回到 1. $T(h) - 1 < 7\times10^{-4}$ ($h \le$ 20 ms), 所以 $\kappa^\star$ 只随 $\Delta x$ 改. 阻尼没有参数, 只有 backward Euler 自带的, 阻尼比约 $\omega h/2$. 挂着的布的第一个摆动模态偏低, 是 $\Delta x$ 的二阶: 8 cm 网格低 1.3%, 1 cm 网格低 0.03%. 偏差来自按面积分配的质量. 这个频率只由重力和布长决定, EOM 里没有对应的参数, libuipc 也没有能改它的量.

**拿起.** 夹住布的一条边提起 1 cm, 离桌的那段是 heavy elastica, 桌面无摩擦. 参考是解析的 heavy elastica, 用真实的 $D$. 每个网格扫一组 $\kappa$, 拟合出 $\kappa^\star$: 让抬起的布下面的面积等于参考的那个. 理论是在同一张网格上解同一个静力平衡: libuipc 的铰链能量和膜能量, 按面积分配的质量, 刚性桌面. run 和理论相差: 5 mm 到 1.25 mm 的五个网格 0.9% 以内, 6.67 mm 网格 2%, 1 cm 网格 4.2%. $\kappa^\star$ 随 $\Delta x$ 变得比布条快得多, 1 cm 网格要 0.86 $(D/2)$, 布条只要 0.47 $(D/2)$: elastica 只有 3.75 cm 长, 粗网格描不出它. 外推到 $\Delta x \to 0$, run 给 0.40 $(D/2)$, 理论给 0.39 $(D/2)$, 布条是 0.41 $(D/2)$: 网格细到能描出 elastica 时, 拿起和布条要的是同一个 $\kappa^\star$.

**悬垂.** 布放在 21 cm 的圆台上, 褶里同时有柱面弯曲和扭转. 没有解析解, 参考是 5 mm 网格配布条的 $\kappa^\star$. 每个网格扫一组 $\kappa$, 按悬垂系数 $\propto \kappa^{1/3}$ 拟合出 $\kappa^\star$ (垂下的部分只在离圆台边缘一个弯曲长度 $(D/\rho_A g)^{1/3}$ 以内弯). 理论用布条的. 6 mm 到 1 cm 的四个网格散在理论两侧, 最多差 21%, 没有规律: 悬垂系数随褶的形态跳动约 5%, 换成 $\kappa$ 就是 15% 以上. 这个实验分辨不出 counterterm.

<p align="center"><img src="results/fig_flow_gs.png" alt="Genesis, pilot" height="300"> <img src="results/fig_lift_gs.png" alt="Genesis, lift" height="300"> <img src="results/fig_drape_gs.png" alt="Genesis, drape" height="300"></p>

### 2.2 MJWarp flex, `discrete`

**Pilot.** 布条定 $D^\star$ 和 $\beta^\star$: $D^\star = D\,S(\Delta x)\,T(h)$. $S$ 由同一网格的最低模态算出; 顶点质量相等, 所以 $S - 1$ 随 $\Delta x$ 一阶变化, 2 cm 网格 1.94, 5 mm 网格 1.38. $T(h) - 1 < 0.3\%$. 12 个 run 和理论相差 0.05% 以内. 阻尼的理论是 $\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$, run 最多偏 8.6%: MJWarp 是 float32, 膜的拉伸项多出一份阻尼 (第 3 节); MuJoCo (float64) 上同样的 run 和理论相差 $5\times10^{-5}$. 2.5 mm 网格的拟合在 float32 下停在残差 $10^{-3}$, 没有画. 挂着的布定另外两个参数, 都用 edge equality 管拉伸. 一是 edge equality 的 `solref` 时间常数 $\tau^\star$: 让布在自重下伸长 1% 的那个. 理论是同一网格的静力解, 每条边是一根弹簧, 力为 $K d^2 r/((1-d)\hat A)$, $K = 1/(d_{\max}\tau)^2$, $d(r)$ 是 `solimp` 的 impedance, $\hat A$ 是顶点质量的倒数. $\tau^\star$ 近似正比于 $\Delta x$: 8 cm 网格 22.2 ms, 1 cm 网格 2.16 ms; MuJoCo 的默认值在每个 $\Delta x$ 上都是 20 ms. 7 个网格的 run 和理论相差 0.008% 以内. 二是空气阻力的 `inertiabox`: 让空气给第一个摆动模态加 0.01 阻尼比的那个. 理论是 MuJoCo 的 inertia box 流体模型用在同一网格上. 它也近似正比于 $\Delta x$: 8 cm 网格 20.7 mm, 1 cm 网格 2.34 mm; 默认值在每个 $\Delta x$ 上都是 5 mm. run 和理论相差 0.43% 以内.

<p align="center"><img src="results/fig_flow_mjw_discrete.png" alt="MJWarp discrete, strip" height="215"> <img src="results/fig_flow_mjw_solref.png" alt="MJWarp, solref" height="215"> <img src="results/fig_flow_mjw_inertiabox.png" alt="MJWarp, inertiabox" height="215"></p>

## 3. 引擎的坑

- MJWarp (float32) 的 flex 带膜弹性时 (`elastic2d` 含 stretch), 阻尼比 MuJoCo (float64) 多: 1 cm 网格的布条, $h$ = 10 ms, 不设阻尼, MuJoCo 的阻尼比是 backward Euler 的 0.0082, MJWarp 是 0.0099. 多出的部分正比于 $Y$ 和 $h$, 还随布离世界原点的距离变 (离 3 m 时 0.017). 只开弯曲 (`elastic2d="bend"`) 时两者一致. 频率不受影响.
- MuJoCo 的 `discrete` 下, 关节阻尼 $c$ 会进入约束的有效质量 ($1/(m + hc)$), 让 edge equality 变硬: 带着 settle 用的阻尼去读, 布的伸长偏小 4%. 去掉阻尼以后, 伸长还要几秒才稳定 (2 cm 网格 1 s 后差 1.7%, 6 s 后差 0.005%).
- Genesis 的 `FEM.Cloth` 在 libuipc 里是 StrainLimitingBaraffWitkinShell, 不是 docstring 说的 NeoHookeanShell. `thickness` 是半厚度. 要得到布的面内刚度 $Y$, 得直接在 libuipc 的几何体上设 $\lambda = Y/2$, $\mu = Y/4$.
- Genesis 的 Newton 和 PCG 默认容差会多出很大的阻尼: 布条在 $h$ = 1 ms 时阻尼比 0.45, backward Euler 本来只有 0.0015. 要用 `velocity_tol` 1e-6 m/s 和 PCG 1e-8.
- Genesis 默认的接触距离 $\hat d$ = 1 cm, 比 1 mm 厚的布还厚. 夹爪在布的上下各浮一层, 两爪相隔 8 到 18 mm. 要设成 1 mm.
- 默认的 $\epsilon_v$ = 1 cm/s: 低于这个速度, 摩擦是粘性的. 夹住的布角 4.6 s 里滑出 0.1 到 1.1 mm. 要设成 0.1 mm/s.
- 布按实际高度放在桌上, 就在 barrier 里面, 第一步就被弹飞 ($\hat d$ = 1 cm 时弹起 8 cm). 要从 barrier 外 (1.05 $\hat d$) 开始.
- libuipc 在 CUDA MPS 下, 一个进程出错, 同一张卡上的所有进程一起死. 不开 MPS, 每张卡同时跑 3 到 5 个.
