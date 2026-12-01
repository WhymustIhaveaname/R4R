# 实验 5: 抹布

机器人拿起一块抹布, 或者把它铺在东西上. 仿真要做到两件事:

1. 形状对: 布被提起和垂下时的弯曲.
2. 和桌子, 台子的接触对: 布搭在上面, 不陷进去, 也不被弹开.

布有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较两个引擎: MuJoCo 4.0.0 (用 MJWarp 跑, float32) 和 Genesis 1.5.0 (libuipc 0.0.30), 都在 AWS 的 RTX PRO 6000 上跑. 只有悬垂 MJWarp 跑不了, 用 MuJoCo (float64) 在 CPU 上跑.

三个数值实验. Pilot 给出理论, 另外两个各对应真实数据. 数值实验只和参考解比: 解析解, 或者细网格上的收敛解.

| 数值实验 | 对应的真实数据 |
|---|---|
| **Pilot, 布条和挂着的布**: 两个子实验. 10×4 cm 布条夹住一端, 无重力, 小幅自由振动, 由第一个弯曲模态定 $D^\star$. 40×20 cm 布上边夹住, 有重力, 不带弯曲, 由第一个摆动模态定 MuJoCo edge equality 的 `solref` 和空气阻力的 `inertiabox`; Genesis 没有这两个参数. | 无, 只和同一网格的线性理论及连续体比. |
| **拿起**: 30×30 cm, 0.2 kg/m² 的洗碗布平铺在桌上, 桌面无摩擦. 夹爪夹住一整条边 (宽 3.2 cm 的一条), 平着提起 1 cm, 静止. 离开桌面的那段是 heavy elastica, 形状由弯曲和自重决定. 比抬起的布下面的面积, 参考是解析的 heavy elastica. | **弯曲长度**: 纺织业的 cantilever 测试 (Peirce) 量的是同一个平衡, 弯曲长度 $(D/\rho_A g)^{1/3}$. 平纹棉布的 cantilever 弯曲刚度 4.8 到 9.6 µN·m (Szymańska 2025; Tania 2021), 毛巾布 7.0 到 20.5 µN·m (Krasteva 2015). |
| **悬垂**: 同一块洗碗布放在直径 21 cm 的圆台中央, 自然垂下, 静止; 圆台无摩擦, 布的中心固定. 比悬垂系数 $(A_\mathrm{projected} - A_\mathrm{disc})/(A_\mathrm{cloth} - A_\mathrm{disc})$, 取多次摆放的平均. | **悬垂**: Garcia-Camacho et al. 的方法, 21 cm 圆台. Household Cloth Object Set 三块抹布的悬垂比 (15.5% 到 21.4%); Coltraro 四种布料的悬垂刚度. |

## 1. 模拟方法

| 方法 | 拉伸 | 弯曲 | 时间积分 | 阻尼 | 空气阻力 | 与刚体的接触 | Pilot | 拿起 | 悬垂 |
|---|---|---|---|---|---|---|---|---|---|
| MJWarp flex, `discrete` | Saint Venant-Kirchhoff, 线性三角形 | quadratic cotangent bending (Wardetzky, Bergou), 带 Garg 对弯曲静止形状的修正 | backward Euler (线性化) | $\beta K$ | 每个顶点一个 inertia box 的流体力 | soft contact (`solref`, `solimp`); 平面对每个顶点一个, 其它几何体对每个三角形 | ✓ | ✓ | ✗ |
| MJWarp flex, Euler | 同上 | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | 同上 |  |  |  |
| MJWarp flex, edge equality | 每条边一个长度等式约束 (soft, `solref`) | 同上 | backward Euler (线性化) | $\beta K$, 约束自带 `solref` 的阻尼 | 同上 | 同上 | ✓ | ✓ | ✗ |
| MJWarp flex, `dof="trilinear"` | 同第一行, 算在细网格上; 自由度只在背景格子 (`cellcount`) 的节点上, 细网格的顶点由三线性插值得到 | 同第一行, 算在插值出的细网格上 | backward Euler (线性化) | $\beta K$ | 同上 | 同上; MJWarp 不支持插值 flex 的 self-collision |  |  |  |
| Genesis FEM cloth, IPC coupler (libuipc) | StrainLimitingBaraffWitkinShell, 线性三角形 | discrete shell 的铰链能量 | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | 没有 | IPC 的 log barrier, 带摩擦; 刚体按 ABD 进入 | ✓ | ✓ | ✗ |

网格都用交替对角线, 只有挂着的布用 `grid` (每个四边形沿同一条对角线切开). Genesis 的布条在 `grid` 和非结构网格上也测了, 都和各自网格的理论一致 (图注).

没用的:

- MuJoCo 的 `ipc` flag: 布和固定在世界上的几何体 (比如桌子) 之间没有摩擦.
- MuJoCo 的 `dof="quadratic"`: MJWarp 不支持.
- Genesis 的 PBD cloth: 它不是 XPBD, 不保留拉格朗日乘子, compliance 不是刚度; 拉伸和弯曲的刚度由迭代次数, 松弛系数, $h$ 和 $\Delta x$ 决定 (见实验 4 的第 5 节和本实验的 NOTES). 和刚体的接触也没有摩擦.
- Genesis 的其它求解器 (FEM 的四面体, MPM, PBD 的四面体, SPH) 都是体积或流体方法, 布只能做成一层 1 mm 厚的四面体或粒子. Genesis 专门给布的材料只有 PBD cloth 和上表的 FEM cloth.
  - 线性四面体又薄又宽时弯曲会 shear locking, 偏硬; 要避免, 面内尺寸得缩到和厚度相当, 30×30 cm 的布就要 10⁵ 到 10⁶ 个单元.
  - 布的 $E = Y/t \approx$ 1 MPa, $\rho = \rho_A/t \approx$ 200 kg/m³, 波速约 70 m/s; explicit 的步长要小于 1 mm 的厚度除以波速, 约 14 µs.
  - MPM 的格子要比 1 mm 的布厚更小, 0.3 m 见方的空间就要 10⁸ 量级的格子.

**精度和速度 (挂着的布).**

模型是 pilot 里上边夹住的那块布 (40×20 cm), 只有两个引擎都有的物理: 重力, 质量, 弯曲, 面内拉伸. 没有空气, 没有材料阻尼, 所以每种方法自带的数值阻尼都算进误差.
GT 是这个模型最准的解: 连续体的布在自重张力下的面外模态, 用 5 次 B-spline 的 Ritz 算出 2.6 Hz 以下的 7 个模态, 精确叠加; 换一套网格频率只差 2×10⁻⁵. 起步是敲一下, 摆动里带 34% 的扭转, 幅度 0.9 mm. 仿真 3 个摆动周期 (3.2 s), 误差是 40 个物质点的面外位移和 GT 的相对 L2.
各方法只重整化, 不拟合, 都在 RTX PRO 6000 上跑, 计时的时候 GPU 上没有别的进程. MJWarp 的弹性膜用 CG 求解器: 默认的 Newton 误差相同, 慢 1.1 到 7 倍, 在 6.25 mm 和 5 mm 网格上跑不了. edge equality 用 Newton: CG 慢 5 倍, 误差还大 8% 到 10%.

<p align="center"><img src="results/fig_speed_accuracy.png" alt="精度和速度" width="900"></p>

**结论.**

- Pilot 和拿起很准: 三种方法的最优弯曲刚度都和理论对上, 相差 0.001% 到 0.9% (Genesis 的拿起在 6.67 mm 和 1 cm 网格上是 2% 和 4.2%). 例外是 MJWarp 带弹性膜时的阻尼, float32 让它偏 8.6%.
- MuJoCo 的顶点质量要重整化. flexcomp 给每个顶点相同的质量, 边界上的顶点多背一倍; 改成按面积分配以后, 2 cm 和更粗的网格上误差小 5 到 7 倍 (2 cm 网格 37% 降到 6.8%).
- 质量改对以后, MJWarp 的弹性膜和 Genesis 是同一张离散的布: libuipc 的铰链能量正好是 MuJoCo 弯曲能量的 3 倍, 各用布条的 counterterm, 模态的误差一样 (2 cm 网格: 摆动低 0.07%, 扭转高 1.28%), 两条线在精度上重合.
- 剩下的 5% 来自扭转. 两个引擎的弯曲能量里, 扭转相对弯曲都是 Kirchhoff 板的 2 倍. 布条的 counterterm 把弯曲调对以后, 扭转硬 2.8 到 3.4 倍, 扭转模态高 1.0% 到 1.3%, 加密网格和减小 $h$ 都去不掉: 一个刚度吸收不了.
- 拿起不能直接用布条的 counterterm: 网格描不出 3.75 cm 长的 elastica 时, 要的刚度是布条的 1.7 到 1.8 倍 (1 cm 网格). 它可以由同一网格的静力解算出来.
- 悬垂验证不了 counterterm: 在 5 到 15 mm 的网格上, 最优的刚度不跟着理论走.
- 最推荐 MJWarp 的弹性膜加按面积分配的质量, 用 CG: 同样 6.8% 的误差, 它用实时的 1.3 倍, Genesis 用 2.9 倍. 布要放在世界原点附近, 离远了 float32 会多出阻尼 (第 3 节). 要接触 (夹持, 悬垂) 就用 Genesis: MJWarp 的 flex 对圆柱会生成假接触, 还会合并接触 (第 3 节). edge equality 最慢, 细网格上超过实时的 100 倍.

## 2. 重整化

要重整化的参数: 弯曲刚度 $D^\star$ (Genesis 里是 $\kappa^\star$), 阻尼 $\beta^\star$, MuJoCo 的顶点质量, edge equality 的时间常数 (`solref`), 空气阻力的 `inertiabox`. 每张图的横轴是 $\Delta x$ 或 $h$, 纵轴是参数的最优值; 圆圈或黑线是理论, 点是 run, 虚线是对点的拟合.

### 2.1 Genesis FEM cloth, IPC coupler

**Pilot.** 布条定 $\kappa^\star$: $\kappa^\star = (D/2)\,T(h)/S_D(\Delta x)$. $S_D$ 由同一网格的线性模型算出: libuipc 的铰链能量, 按面积分配的质量, 一个本征值问题. Genesis 给的 $\kappa = D/2$ 硬了 $S_D$ 倍: 2 cm 网格 1.8 倍, $\Delta x \to 0$ 时 2.5 倍, 网格变细也不回到 1. $T(h) - 1 < 7\times10^{-4}$ ($h \le$ 20 ms), 所以 $\kappa^\star$ 只随 $\Delta x$ 改. 阻尼没有参数, 只有 backward Euler 自带的, 阻尼比约 $\omega h/2$. 挂着的布的第一个摆动模态偏低, 是 $\Delta x$ 的二阶: 8 cm 网格低 1.3%, 1 cm 网格低 0.03%. 偏差来自按面积分配的质量. 这个频率只由重力和布长决定, EOM 里没有对应的参数, libuipc 也没有能改它的量.

**拿起.** 夹住布的一条边提起 1 cm, 离桌的那段是 heavy elastica, 桌面无摩擦. 参考是解析的 heavy elastica, 用真实的 $D$. 每个网格扫一组 $\kappa$, 拟合出 $\kappa^\star$: 让抬起的布下面的面积等于参考的那个. 理论是在同一张网格上解同一个静力平衡: libuipc 的铰链能量和膜能量, 按面积分配的质量, 刚性桌面. run 和理论相差: 5 mm 到 1.25 mm 的五个网格 0.9% 以内, 6.67 mm 网格 2%, 1 cm 网格 4.2%. $\kappa^\star$ 随 $\Delta x$ 变得比布条快得多, 1 cm 网格要 0.86 $(D/2)$, 布条只要 0.47 $(D/2)$: elastica 只有 3.75 cm 长, 粗网格描不出它. 外推到 $\Delta x \to 0$, run 给 0.40 $(D/2)$, 理论给 0.39 $(D/2)$, 布条是 0.41 $(D/2)$: 网格细到能描出 elastica 时, 拿起和布条要的是同一个 $\kappa^\star$.

**悬垂.** 布放在 21 cm 的圆台上, 圆台无摩擦, 布的中心固定. 布垂下来有不止一种褶法 (4 到 12 个褶), 不同褶法的悬垂系数差 4% 到 10%; 而在同一种褶法上, 悬垂系数几乎不随 $\kappa$ 变 ($\kappa \approx 0.4\,(D/2)$ 处, $\kappa$ 变 1%, 系数只变 0.06%). 所以像实测那样读多次摆放的平均: 每次摆放, 每个顶点从 0 到 0.1 mm 的随机高度落下. 平均悬垂系数 $\propto \kappa^{1/3}$ (垂下的部分只在离圆台边缘一个弯曲长度 $(D/\rho_A g)^{1/3}$ 以内弯; 5 mm 和 1 cm 网格实测的指数是 0.35 和 0.36). $\kappa^\star$ 是让平均悬垂系数等于参考的那个, 参考是 5 mm 网格配布条的 $\kappa^\star$, 理论用布条的. 结果是 1 cm 网格低 33%, 12.5 mm 网格高 4%, 15 mm 网格高 40%, 统计误差 2% 到 4%: 点穿过理论, 不跟着理论走. 布在圆台边缘要在一个弯曲长度 (1.4 cm) 之内转过 90°, 这些格子和它一样大, 布条的 counterterm 管不了. 更细的网格太慢: 5 mm 网格一次摆放要独占 GPU 4 到 5 分钟, 一个网格要几十次摆放.

<p align="center"><img src="results/fig_flow_gs.png" alt="Genesis, pilot" width="32%"> <img src="results/fig_lift_gs.png" alt="Genesis, lift" width="32%"> <img src="results/fig_drape_gs.png" alt="Genesis, drape" width="32%"></p>

### 2.2 MJWarp flex, `discrete`

**Pilot.** 布条定 $D^\star$ 和 $\beta^\star$: $D^\star = D\,S(\Delta x)\,T(h)$. $S$ 由同一网格的最低模态算出; 顶点质量相等, 所以 $S - 1$ 随 $\Delta x$ 一阶变化, 2 cm 网格 1.94, 5 mm 网格 1.38. $T(h) - 1 < 0.3\%$. 12 个 run 和理论相差 0.05% 以内. 阻尼的理论是 $\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$, run 最多偏 8.6%: MJWarp 是 float32, 膜的拉伸项多出一份阻尼 (第 3 节); MuJoCo (float64) 上同样的 run 和理论相差 $5\times10^{-5}$. 2.5 mm 网格的拟合在 float32 下停在残差 $10^{-3}$, 没有画. 顶点质量改成按面积分配以后 (第 3 节), 布条的 $S$ 变成 1.65, 1.42, 1.31 (2 cm, 1 cm, 5 mm 网格), 正好是 Genesis 的 $3/S_D$: 质量只占 $S$ 的一小部分, 其余来自弯曲算子在网格尺度上的松弛.

**拿起.** 实验和参考同 2.1. 每个网格在理论值两侧各取一个刚度, 拟合出 $D^\star$. 理论是在同一张网格上解同一个静力平衡: MuJoCo 的 cotangent bending, Saint Venant-Kirchhoff 膜, 相等的顶点质量, 桌面的 soft contact (布陷进桌面 0.37 mm). 1 cm 到 2.5 mm 的 5 个网格, run 和理论相差 0.027% 以内. $D^\star/D$ 在 1 cm 网格是 2.63, 2.5 mm 网格是 1.52; 布条在这两个网格上只要 1.55 和 1.30. 和 Genesis 一样, 粗网格描不出 3.75 cm 长的 elastica. 外推到 $\Delta x \to 0$ 是 1.27, 布条是 1.22. 理论要按整块布的宽度解: 相等的顶点质量让两条侧边偏重, 按无限宽算, $D^\star$ 低 0.9% 到 3.5%.

**悬垂.** 实验和读法同 2.1: 圆台无摩擦, 布的中心固定, 读多次摆放的平均. MJWarp 跑不了这个实验 (第 3 节), 用 MuJoCo (float64) 跑. 顶点质量按面积分配: 用相等的质量, 圆台外沿的顶点偏重, 15 mm 网格的悬垂系数低 13% 到 18%. 参考是 6 mm 网格配布条的 $D^\star$, 理论用同样质量的布条. 结果是 7.5 mm 网格高 23%, 1 cm 和 12.5 mm 网格低 36% 和 38%, 15 mm 网格高 17%. 在 1 cm 和更粗的网格上, 平均悬垂系数不随刚度单调变, 同一网格不同摆放相差 10% 到 20%. 和 Genesis 一样, 验证不了.

<p align="center"><img src="results/fig_flow_mjw_discrete.png" alt="MJWarp discrete, strip" width="46%"> <img src="results/fig_lift_mjw_discrete.png" alt="MJWarp discrete, lift" width="25%"> <img src="results/fig_drape_mj_discrete.png" alt="MuJoCo discrete, drape" width="25%"></p>

### 2.3 MJWarp flex, edge equality

**Pilot.** 布条: 拉伸换成 edge equality 以后, $D^\star$ 和 2.2 的相同, run 和理论相差 0.0016% 以内; 阻尼和 backward Euler 的理论相差 0.01% 以内, 不带膜就没有 float32 多出的那份阻尼. 挂着的布定另外两个参数. 一是 edge equality 的 `solref` 时间常数 $\tau^\star$: 让布在自重下伸长 1% 的那个. 理论是同一网格的静力解, 每条边是一根弹簧, 力为 $K d^2 r/((1-d)\hat A)$, $K = 1/(d_{\max}\tau)^2$, $d(r)$ 是 `solimp` 的 impedance, $\hat A$ 是顶点质量的倒数. $\tau^\star$ 近似正比于 $\Delta x$: 8 cm 网格 22.2 ms, 1 cm 网格 2.16 ms; MuJoCo 的默认值在每个 $\Delta x$ 上都是 20 ms. 7 个网格的 run 和理论相差 0.0003% 以内. 二是空气阻力的 `inertiabox`: 让空气给第一个摆动模态加 0.01 阻尼比的那个. 理论是 MuJoCo 的 inertia box 流体模型用在同一网格上. 它也近似正比于 $\Delta x$: 8 cm 网格 20.6 mm, 1 cm 网格 2.33 mm; 默认值在每个 $\Delta x$ 上都是 5 mm. run 和理论相差 0.49% 以内.

**拿起.** 同 2.2, 膜换成 edge equality (时间常数 20 ms × $\Delta x$ / 8 cm), 理论里每条边是上面那根弹簧. $D^\star/D$ 在 1 cm 网格是 2.76, 2.5 mm 网格是 1.55. MJWarp 的 run 和理论相差 0.033% 以内. 5 mm 和 2.5 mm 网格 MJWarp 一个 run 要一小时以上, 这两个点用 MuJoCo (float64) 跑, 和理论相差 0.017% 以内.

**悬垂.** 同 2.2. 每个网格上平均悬垂系数都随刚度单调变 (指数 0.31 到 0.43), 不同摆放只差 1% 左右. 7.5 mm 网格和理论相差 0.6%, 在 1% 的统计误差以内; 但 1 cm 和 12.5 mm 网格低 35% 和 25%, 15 mm 网格高 9%. 只有最细的两个网格 (7.5 mm 和 6 mm) 互相一致, 所以只能说 7.5 mm 以下也许成立.

<p align="center"><img src="results/fig_flow_mjw_edge.png" alt="MJWarp edge equality, strip" width="46%"> <img src="results/fig_flow_mjw_solref.png" alt="MJWarp, solref" width="25%"> <img src="results/fig_flow_mjw_inertiabox.png" alt="MJWarp, inertiabox" width="25%"></p>

<p align="center"><img src="results/fig_lift_mjw_edge.png" alt="MJWarp edge equality, lift" width="25%"> <img src="results/fig_drape_mj_edge.png" alt="MuJoCo edge equality, drape" width="25%"></p>

## 3. 引擎的坑

- MJWarp (float32) 的 flex 带膜弹性时 (`elastic2d` 含 stretch), 阻尼比 MuJoCo (float64) 多: 1 cm 网格的布条, $h$ = 10 ms, 不设阻尼, MuJoCo 的阻尼比是 backward Euler 的 0.0082, MJWarp 是 0.0099. 多出的部分正比于 $Y$ 和 $h$, 还随布离世界原点的距离变 (离 3 m 时 0.017). 只开弯曲 (`elastic2d="bend"`) 时两者一致. 频率不受影响.
- MuJoCo 的 `discrete` 下, 关节阻尼 $c$ 会进入约束的有效质量 ($1/(m + hc)$), 让 edge equality 变硬: 带着 settle 用的阻尼去读, 布的伸长偏小 3.0% 到 3.6%. 去掉阻尼以后, 伸长还要几秒才稳定 (1 cm 网格 0.2 s 后差 0.45%, 3 s 后差 0.02%).
- `mj_setConst` 会把 `qpos` 重置成 `qpos0`. 改了阻尼或质量以后要调它, 得在它之后再写回位置.
- MuJoCo 的 flexcomp 给每个顶点相同的质量, 边界上的顶点因此多背一倍. 挂着的布在 2 cm 网格上扭转模态低 7%, 摆动低 1.6%; 没有材料参数能补. 要在编译以后把 `body_mass` 改成每个顶点周围三角形面积的三分之一.
- MJWarp 的 flex 对圆柱 geom 会生成假接触: 三角形只有一个顶点在圆柱端面上方时, 它的边被算成从侧面穿进了圆柱, 法向水平, 穿透深度 2 到 15 mm. 平放在圆柱顶上的布 (2.5 cm 网格) MuJoCo 给出 128 个竖直的接触, MJWarp 给出 68 个, 其中 20 个是这种假接触; 布被弹起, 滑下圆台. 用 16 个长方体拼成圆台可以绕开.
- MJWarp 会把一个 flex 和同一个 geom 之间相距 1 mm 以内的接触合并 (`_FLEX_CONTACT_DEDUP_TOLERANCE`), MuJoCo 每一行都留着. soft contact 的刚度随行数增加, 所以 MJWarp 的接触更软: 1 cm 网格的悬垂系数低 3%. 把这个距离设成 0, 2.5 cm 网格上两者逐位相同.
- MJWarp 默认的 Newton 求解器在细网格上报 CUDA 的 shared memory 错误 (稀疏 Cholesky 要的 dynamic shared memory 超过上限): 拿起的 6.67 mm 和 5 mm 网格, 挂着的布的 6.25 mm 和 5 mm 网格. 要换成 CG; 对弹性膜, CG 的结果相同, 还快 1.1 到 7 倍.
- Warp 的 graph capture 只记录, 不执行: 录制的那一段不能算作已经走过的步.
- Genesis 的 `FEM.Cloth` 在 libuipc 里是 StrainLimitingBaraffWitkinShell, 不是 docstring 说的 NeoHookeanShell. `thickness` 是半厚度. 要得到布的面内刚度 $Y$, 得直接在 libuipc 的几何体上设 $\lambda = Y/2$, $\mu = Y/4$.
- Genesis 的 Newton 和 PCG 默认容差会多出很大的阻尼: 布条在 $h$ = 1 ms 时阻尼比 0.45, backward Euler 本来只有 0.0015. 要用 `velocity_tol` 1e-6 m/s 和 PCG 1e-8.
- Genesis 默认的接触距离 $\hat d$ = 1 cm, 比 1 mm 厚的布还厚. 夹爪在布的上下各浮一层, 两爪相隔 8 到 18 mm. 要设成 1 mm.
- 默认的 $\epsilon_v$ = 1 cm/s: 低于这个速度, 摩擦是粘性的. 夹住的布角 4.6 s 里滑出 0.1 到 1.1 mm. 要设成 0.1 mm/s.
- 布按实际高度放在桌上, 就在 barrier 里面, 第一步就被弹飞 ($\hat d$ = 1 cm 时弹起 8 cm). 要从 barrier 外 (1.05 $\hat d$) 开始.
- libuipc 在 CUDA MPS 下, 一个进程出错, 同一张卡上的所有进程一起死. 不开 MPS, 每张卡同时跑 3 到 5 个.

## 4. 代码

脚本直接运行, 如 `python plots/plot_mjw.py`; 参数见各文件开头. 数据和图在 `results/`, 文献在 `papers/`.

- `theory/`: 理论和参考解, 不跑引擎.
  - `common.py`, `meshes.py`: 布的参数, 三种网格, 读一个阻尼模态的频率和阻尼.
  - `plate_ritz.py`, `strip_theory.py`, `linear.py`, `bend_form.py`: 布条. 连续体的模态; MuJoCo 网格自己的模态给出 $S(\Delta x)$ (等质量或按面积分配质量), backward Euler 给出 $T(h)$; MuJoCo 弯曲能量的二次型.
  - `genesis_ipc_linear.py`, `genesis_pbd_theory.py`: Genesis 的 FEM cloth 和 PBD cloth, 在平铺状态附近线性化.
  - `rag.py`: 拿起和悬垂共用的布, 夹爪和圆台; 抬起的面积和悬垂系数怎么读; heavy elastica.
  - `genesis_ipc_statics.py`, `mujoco_statics.py`, `mujoco_rows.py`: 拿起在同一网格上的静力解, Genesis 的和 MuJoCo 的; MuJoCo 软约束静止时的力.
- `engines/`: 两个引擎里的模型.
  - `mjcloth.py`, `mjwarp.py`: MuJoCo 的 flex; 同一套调用在 MuJoCo (float64) 或 MJWarp (float32) 上走步.
  - `strip.py`, `hang.py`: MuJoCo 里的布条和挂着的布.
  - `genesis_ipc_cloth.py`, `genesis_pbd_cloth.py`: Genesis 的 FEM cloth (IPC coupler) 和 PBD cloth.
  - `genesis_static.py`: Genesis 里的拿起和悬垂, 直接运行就出一个 run.
- `runs/`: 跑引擎, 结果写进 `results/`.
  - `run_flow.py`, `peirce.py`, `mjw_strip.py`, `mjw_hang.py`: Pilot 在 MuJoCo 里. 布条和挂着的布 (CPU); Peirce 悬臂; 布条, $\tau^\star$ 和 inertiabox$^\star$ (MJWarp).
  - `genesis_ipc_strip.py`, `genesis_ipc_hang.py`, `genesis_ipc_checks.py`: Pilot 在 Genesis 的 FEM cloth 里, 和它的设置的检查.
  - `genesis_pbd_strip.py`, `genesis_pbd_hang.py`: Pilot 在 Genesis 的 PBD cloth 里 (第 1 节说为什么不用它).
  - `mjw_lift.py`, `run_genesis.py`: 拿起在 MJWarp 里; Genesis 的拿起和悬垂, 一次跑完.
  - `mj_drape.py`: 悬垂在 MuJoCo (float64) 里.
  - `swing.py`: 精度和速度.
- `plots/`: 图和表.
  - `plot_genesis.py`: `fig_flow_gs`, `fig_lift_gs`, `fig_drape_gs`.
  - `plot_mjw.py`: `fig_flow_mjw_*`, `fig_lift_mjw_*`, `fig_drape_mj_*`.
  - `plot_speed_accuracy.py`: `fig_speed_accuracy`.
  - `genesis_ipc_tables.py`, `genesis_pbd_summary.py`: NOTES 里 Genesis 两种布的表.

