# 实验 5: 抹布

机器人拿起一块抹布, 或者把它铺在东西上. 仿真要做到两件事:

1. 形状对: 布被提起和垂下时的弯曲.
2. 和桌子, 台子的接触对: 布搭在上面, 不陷进去, 也不被弹开.

布有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较两个引擎: MuJoCo 4.0.0 和 Genesis 1.5.0. MuJoCo 的 run 有的用 MJWarp 4.0.0 (GPU, float32), 有的用 MuJoCo 本身 (CPU, float64), 见第 1 节方法表下面.

三个数值实验. Pilot 给出理论, 另外两个各对应真实数据. 数值实验只和参考解比: 解析解, 或者细网格上的收敛解.

| 数值实验 | 对应的真实数据 |
|---|---|
| **Pilot, 布条和挂着的布**: 布条夹住一端, 无重力, 自由振动, 由弯曲模态定 $D^\star$. 布的上边夹住, 有重力, 由摆动模态定 MuJoCo edge equality 的 `solref` 和空气阻力的 `inertiabox`. 视频 (运动放大): [`results/video_pilot.mp4`](results/video_pilot.mp4). | 无, 只和同一网格的线性理论及连续体比. |
| **拿起**: 30×30 cm 的洗碗布平铺在无摩擦的桌上, 夹爪夹住一条边, 平着提起 10 cm, 一半的布离开桌面. 离开桌面的那段是 heavy elastica. 比抬起的布下面的面积, 参考是连续体的解. 视频: [`results/video_lift.mp4`](results/video_lift.mp4), 夹爪从桌面升到 10 cm, 每一帧是那个高度上的平衡. | **弯曲长度**: 纺织业的 cantilever 测试 (Peirce) 量的是同一种平衡; 棉布和毛巾布的弯曲刚度 (Szymańska 2025; Tania 2021; Krasteva 2015). 还没有和实测比. |
| **悬垂**: 同一块布放在直径 21 cm 的无摩擦圆台中央, 布的中心固定, 自然垂下. 比悬垂系数, 取多次摆放的平均. 视频: [`results/video_drape.mp4`](results/video_drape.mp4). | **悬垂**: Garcia-Camacho et al. 的方法, 同样的圆台; Household Cloth Object Set 三块抹布的悬垂比, Coltraro 四种布料的悬垂刚度. 还没有和实测比. |

布的参数: 面密度 $\rho_A$ (pilot 0.15 kg/m², 抹布 0.2 kg/m²) 和弯曲刚度 $D$ = 5 µN·m 在平纹棉布的实测范围里; 面内刚度 $Y$ = 1000 N/m 和 pilot 的阻尼比 $\zeta$ = 0.05 是占位值, 没有出处 (`theory/common.py`). 材料各向同性, $\nu = 0$. 真实的布: $D$ 有纺织测试的 KES 和 cantilever 值, 也可以用同样的悬垂程序从悬垂比反推 (Coltraro 的四种布料, Household Cloth Object Set 的三块抹布), 反推前先确认所用网格上平均悬垂系数随刚度单调 (MuJoCo 的弹性膜在 1 cm 及更粗的网格上不单调, NOTES); $Y$ 可以从 Coltraro 给的伸长率 (0.5 kg 下) 反推; $\mu$ 有布对桌面, 对硅胶夹爪和布对布的实测. 出处和数值在 NOTES 的 External data.

## 1. 模拟方法

| 方法 | 拉伸 | 弯曲 | 时间积分 | 阻尼 | 空气阻力 | 与刚体的接触 | Pilot | 拿起 | 悬垂 |
|---|---|---|---|---|---|---|---|---|---|
| MJWarp flex, `discrete` | Saint Venant-Kirchhoff, 线性三角形 | quadratic cotangent bending (Wardetzky, Bergou), 带 Garg 对弯曲静止形状的修正 | backward Euler (线性化) | $\beta K$ | 每个顶点一个 inertia box 的流体力 | soft contact (`solref`, `solimp`); 平面对每个顶点一个, 其它几何体对每个三角形 | ✓ | ✓ | ✗ |
| MJWarp flex, Euler | 同上 | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | 同上 | ✓ | ✓ | ✗ |
| MJWarp flex, edge equality | 每条边一个长度等式约束 (soft, `solref`) | 同上 | backward Euler (线性化) | $\beta K$, 约束自带 `solref` 的阻尼 | 同上 | 同上 | ✓ | ✓ | ✗ |
| MJWarp flex, `dof="trilinear"` | 算在背景格子 (`cellcount`) 的面上, 不在细网格上: 每个面是一个双线性四边形, corotated 的线性膜. 平的布成了一个扁盒子的皮, 上下两层面 | 相邻两个面在公共边中点的法向之差, 每层各算; 面自己的扭转另算 | 面的刚度 backward Euler (线性化, conjugate gradient), 面与面之间的弯曲显式 | $\beta K$, 只作用在面上; 弯曲没有阻尼 | 每个节点一个 inertia box | 细网格的顶点由节点插值, 再和几何体碰; 和一个平面最多 50 个接触; MJWarp 不支持插值 flex 的 self-collision | ✓ | ✗ | ✗ |
| Genesis FEM cloth, IPC coupler (libuipc) | StrainLimitingBaraffWitkinShell, 线性三角形 | discrete shell 的铰链能量, 每条边一个 $\kappa$ (Genesis 只给一个值; 本实验也按边设, 2.5) | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | 没有 | IPC 的 log barrier, 带摩擦; 刚体按 ABD 进入 | ✓ | ✓ | ✗ |

后三列: ✓ 是这个方法跑了这个实验, 重整化后和理论或参考对上; ✗ 是没对上或跑不了. 悬垂各方法都跑了 (MuJoCo 的在 CPU 上), 布条的 counterterm 减小了误差, 但消不掉悬垂自己的网格误差 (2.1 到 2.5); trilinear 的拿起和悬垂跑不了 (2.4).

MJWarp 的四种方法: Pilot 和精度速度在 MJWarp (float32) 上跑, 只有 Euler 和 trilinear 的布条在 MuJoCo (float64) 上跑 (2.2, 2.4); 拿起和悬垂在 CPU 上的 MuJoCo (float64) 上跑, 同一个模型; MJWarp 会合并接触, 在拼接圆台的那组对照中悬垂系数比 CPU 上的 MuJoCo 低约 3% (第 3 节).

网格都用交替对角线, 只有 pilot 里挂着的布用 `grid` (每个四边形沿同一条对角线切开); 精度和速度里的那块挂着的布用交替对角线. Genesis 的布条在 `grid` 和非结构网格上也测了, 都和各自网格的理论一致 (NOTES).

没用的:

- MuJoCo 的 `ipc` flag: 布和固定在世界上的几何体 (比如桌子) 之间没有摩擦.
- MuJoCo 的 `dof="quadratic"`: MJWarp 不支持.
- Genesis 的 PBD cloth: 它不是 XPBD, 不保留 Lagrange multiplier, compliance 不是刚度; 拉伸和弯曲的刚度由迭代次数, 松弛系数, $h$ 和 $\Delta x$ 决定 (见实验 4 的第 5 节和本实验的 NOTES). 和刚体的接触也没有摩擦.
- Genesis 的其它求解器 (四面体 FEM, MPM, PBD 的四面体, SPH) 只有体积材料, 没有薄壳单元, 也没有薄壳版本的 MPM (codimensional MPM 是有的: Jiang, Gast, Teran 2017; Guo 等 2018; Genesis 没实现). 布只能做成一层 1 mm 厚的四面体或粒子. Genesis 专门给布的材料只有 PBD cloth 和上表的 FEM cloth.
  - 一层线性四面体弯曲时 shear locking: 单元宽时 $D/Y \approx 1.4\,w^2/12$, 只由单元宽度 $w$ 定, 调 Young's modulus 和厚度都改不了. 匹配这块布的 $D$ 和 $Y$ 时估算的单元宽度约 0.2 mm, 已经超出 $1.4\,(w/T)^2$ 这个近似的适用区间 (NOTES). MuJoCo 的三维 flex 也用四面体, 没有单独跑. explicit 的步长要小于厚度除以波速, 1 mm 厚时约 14 µs; Genesis 的 FEM 也有隐式求解器 (实验 4).
  - MPM 的格子要能分辨布的厚度, Genesis 的稠密格子要 10⁸ 量级.

**精度和速度 (挂着的布).**

模型是 pilot 里上边夹住的那块布, 只有两个引擎都有的物理: 重力, 质量, 弯曲, 面内拉伸. 没有空气, 没有材料阻尼, 所以每种方法自带的数值阻尼都算进误差.
GT 是这个模型最准的解: 连续体的布在自重张力下的面外模态 (Ritz), 精确叠加. 起步是敲一下, 摆动和扭转都有. 仿真 3 个摆动周期, 误差是物质点的面外位移和 GT 的相对 L2.
各方法只重整化, 不拟合: 弯曲刚度取同样 $\Delta x$ 的布条的 counterterm. 例外是沿 40 cm 只有 5, 8, 10 格的网格 ($\Delta x$ = 80, 50, 40 mm): 它们比布条最粗的网格 (25 mm, 10 cm 上 4 格) 还粗, 两个引擎都用 25 mm 布条的 counterterm, 不是这些网格自己的 (`runs/swing.py` 的 `strip_cells`). 都在 NVIDIA L40S (AWS g6e) 上跑, 卡上一次只有一个 run; MuJoCo 的方法用 MJWarp 跑, 布的中心在世界原点 (第 3 节). 步长从 20 ms 到 0.25 ms; Euler 取它稳定上限的 0.9, 0.5, 0.25 倍. MJWarp 的弹性膜, Euler 和 trilinear 用 CG, edge equality 用 Newton (弹性膜和 edge equality 各取快的那个; 另外两种没有约束).
Genesis 有两条线: $\kappa$ 每条边一样 (Genesis 自己的接口), 和按边设 (对角线是横竖边的一半, 2.5; 虚线). 按边的那条在另一台 g6e (g6e.xlarge, 原来的是 g6e.2xlarge, 同一块 L40S) 上跑; 每条边一样的 63 个点在那台机器上重跑过一遍, wall time 和原来的差 −1.3% 到 +1.0%, 误差差 $2\times10^{-6}$ 以内 (`results/swing_control/`).
trilinear 是例外: MJWarp 算不对它, 也不能重整化 (2.4), 所以这条线没有重整化, 大多发散.

<p align="center"><img src="results/fig_speed_accuracy.png" alt="精度和速度" width="900"></p>

L40S 和 RTX PRO 6000 跑得差不多快, 便宜三分之一, 性价比更高, 所以这张图在 L40S 上做.

**结论.**

- 和真实任务最近的三个场景: 抖动 (布挂在衣架上, 按 Coltraro 的轨迹抖), 擦拭 (手压着布在桌上来回擦; 折成四层的布用一张等效的薄片代替, 没有模拟层间滑移), 夹住一角提起 (NOTES 的 Plan). 在 Genesis 里, $h$ = 5 ms, 四档 $\Delta x$, 每档 $\kappa = D/2$ 和 $\kappa^\star$ 各一组: 抖动的底边 RMS 速度和最细网格的差在 1.4% 以内, 擦拭的拉力和 Coulomb 的差在 0.25% 以内 (两组之间差 0.002%), 角离开桌面时的载荷在 1 cm 网格上变 1.7% (NOTES 2026-11-30 的 findings; 脚本和 run 没有留下). 所以在 Genesis, $h$ = 5 ms 和所测的四档网格下, 若只关心这三个读数, 调弯曲刚度的收益很小. 1.7% 只是角离开桌面时的载荷, 不说明布的形状或夹持的滑移对网格不敏感. MuJoCo 里只有抖动做过这里引用的刚度对照 (CPU, 相等的顶点质量): $D$ 减半或加倍, 运动的变化在混沌本身的散布以下; 但 $h$ 有影响, 底边 RMS 速度在 2 ms 比 0.25 ms 低 11%, 5 ms 低 15%, 是 backward Euler 给摆动的数值阻尼 $\omega h/2$, Genesis 也有 (NOTES).
- MuJoCo 的四种方法里推荐 `discrete`. Euler 网格一细就慢, edge equality 最慢; trilinear 接触有上限, 拿起和悬垂都做不了, MJWarp 也算不对它.
- 挂着的布 (没有接触) 上, 在给定的误差上限内取最便宜的实测点 (wall time 除以模拟时间, L40S, NOTES): 上限 6.5% 时 MJWarp 的 `discrete` 1.7, Genesis 按边设 $\kappa$ 2.8; 6% 时 3.2 对 2.8; 5% 时 13.4 对 2.8; 4.6% 以下只有 Genesis 按边的做得到, 最低 1.75%. 只在这几个上限上比过, 中间的上限不一定 (6.75% 时 Genesis 按边是 1.6, MJWarp 1.7). $\kappa$ 每条边一样时, Genesis 在 6% 时是 5.6, 5% 时 11.1, 最低 4.7%. 有接触的场景 (拿起, 悬垂) 还没比过速度.
- MJWarp 的 flex 和圆柱的接触有错; 圆台用 16 个长方体拼, 可以绕开 (第 3 节). MJWarp 还会合并 1 mm 以内的接触, 在拼接圆台的那组对照中悬垂系数比 CPU 上的 MuJoCo 低约 3% (第 3 节).
- 用 MJWarp 时把场景原点放在布附近: float32 多出的阻尼随布离世界原点的距离变大 (第 3 节). 精度和速度的布在原点.
- Pilot 实验 (布条, 挂着的布) 和拿起实验里, 重整化后的参数都和理论对上. 例外是 MJWarp 弹性膜的阻尼: float32 下多出阻尼, 偏离理论最多 8.6% (2.1, NOTES).
- MuJoCo 的顶点质量也要重整化, 按面积分配.
- 质量改对以后, MJWarp 的 `discrete` 和 Genesis ($\kappa$ 每条边一样时) 精度一样.
- 扭转偏硬大部分来自网格和铰链的边权, 不是一个标量 $D^\star$ 能修的. libuipc 的铰链能量每条边乘 $3L^2/(A_1+A_2)$; 交替网格上均匀的扭转只折对角线, 而定 $\kappa$ 的布条第一弯曲模态的能量大部分在横竖边上 (对角线占 12.1%, 14.2%, 15.3%, 在 10, 5, 2.5 mm 上; NOTES), 所以扭转没被标定. $\kappa$ 对上这个模态以后, 第一扭转模态的刚度是连续体的 2.3 倍. MuJoCo 的 cotangent bending 在平坦状态附近正好是 libuipc 铰链能量的 1/3, 小斜率时 (布条, 挂着的布) 原因和倍数都一样 (质量按面积分配时两个引擎的布条扭转倍数差 4e-9 以内); 折角大了就不是 1/3 (单个铰链折到 45° 时 0.317, 90° 时 0.270, NOTES), 拿起和悬垂的大折角上不能套用. libuipc 按边读 $\kappa$, 所以 Genesis 里可以按边写 (2.5, 第 4 节的 `genesis_cloth`): 对角线减半以后 1.31 到 1.37 倍 (1 cm 到 2.5 mm), 挂着的布的扭转频率误差从 +1.1% 降到 +0.3% (1 cm 网格), 位置误差最低从 4.7% 降到 1.75%. 要弯曲各向同性, 两类边的权重只能这样取, 这时网格整体像 $\nu = -1/3$ 的板 (平均曲率在网格尺度上松弛变软), 剩下的 1.33 倍去不掉; 近似等边的非结构网格也是 $\nu \approx -1/3$ (NOTES). 不要求各向同性的话, 单独对准布条的第一扭转模态做得到 (5 mm 时对角线取横竖边的 0.3145 倍), 代价是沿 45° 的弯曲只有沿 x 的 0.73 倍. MuJoCo 的 flexcomp 只给一个 $D$, 编译后每条边的弯曲模板 (`flex_bending`) 可以改, 没试.
- 该设多少: 第 4 节. `recipe.py` 按引擎, 任务, 网格和 $\Delta x$ 给出 $D^\star$ 和 $\kappa^\star$, 超出标定范围就报错; 构造函数把第 3 节必改的设置都设好.
- 拿起实验在粗网格上要比布条更硬的弯曲刚度, 由同一网格的静力平衡算出.
- 悬垂实验: 网格要比弯曲长度细.

## 2. 重整化

要重整化的参数: 弯曲刚度 $D^\star$ (Genesis 里是 $\kappa^\star$), 阻尼 $\beta^\star$, MuJoCo 的顶点质量, edge equality 的时间常数 (`solref`), 空气阻力的 `inertiabox`. 每张图的横轴是 $\Delta x$ 或 $h$, 纵轴是参数的最优值; 圆圈或黑线是理论, 点是 run, 虚线是对点的拟合. 悬垂是唯一的例外: 纵轴是平均悬垂系数相对参考的误差, 比重整化和不重整化的 run.

### 2.1 MJWarp flex, `discrete`

**Pilot.** 布条定 $D^\star = D\,S(\Delta x)\,T(h)$, $S$ 由同一网格的最低模态算出. 顶点质量相等时 $S - 1$ 随 $\Delta x$ 一阶变化; 改成按面积分配 (第 3 节) 以后, $S$ 正好是 Genesis 的 $3/S_D$ (2.5). $T(h) \approx 1$. 阻尼 $\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$. run 用 MJWarp (float32) 跑, 阻尼偏离这条理论, 是 float32 下膜多出的阻尼 (第 3 节), MuJoCo (float64) 上没有.

**拿起.** 让抬起的布下面的面积等于连续体的 heavy elastica, 定 $D^\star$. 理论是同一网格上的静力平衡 (MuJoCo 的 cotangent bending, Saint Venant-Kirchhoff 膜, 桌面的 soft contact), 按整块布的宽度解 (相等的顶点质量让两条侧边偏重). run 用 MuJoCo (float64) 跑, 从挂着的形状开始 (从夹爪的高度落下会折在桌上), 和理论对上. 布的重量把夹爪下的弯拉得很急, 尺度 $\sqrt{D/\rho_A g Z}$ ≈ 5 mm; 粗网格描不出它, 所以 $D^\star$ 比布条的大. 最细的网格只有这个尺度的一半, 外推到 $\Delta x \to 0$ 还比布条的低, 要更细的网格才说得清.

**悬垂.** 同一个 $D$ 下布有几种褶法, 所以和实测一样, 读多次随机摆放的平均悬垂系数. 它只随刚度的 1/3 次方变, 反推最优刚度会把别的误差放大三倍, 所以这张图不画最优参数, 而是比平均悬垂系数相对参考的误差: 每个网格上用布条的 $D^\star$ (重整化) 和用 $D$ (不重整化) 各跑一组摆放, 参考是最细的网格配它的 $D^\star$. 顶点质量按面积分配, 用 MuJoCo (float64) 跑: MJWarp 的圆柱接触有错, 用长方体拼的圆台能绕开, 但 MJWarp 合并接触, 在那组对照中悬垂系数比 CPU 上的 MuJoCo 低约 3% (第 3 节). 粗一些的网格上, 重整化大多把误差减小了, 但没有消掉: 布在圆台边缘一个弯曲长度 (1.4 cm) 之内转过 90°, 格子和它一样大, 褶法随网格变, 布条的 counterterm 管不了.

<p align="center"><img src="results/fig_flow_mjw_discrete.png" alt="MJWarp discrete, strip" width="46%"> <img src="results/fig_lift_mjw_discrete.png" alt="MuJoCo discrete, lift" width="25%"> <img src="results/fig_drape_mj_discrete.png" alt="MuJoCo discrete, drape" width="25%"></p>

### 2.2 MJWarp flex, Euler

**Pilot.** 网格, 质量和能量都和 2.1 相同, 所以布条的 $S(\Delta x)$ 相同: $D^\star = D\,S(\Delta x)\,T(h)$. 时间上是 symplectic Euler, $T(h) = 1 - (\omega h)^2/12$, 在稳定上限以内和 1 差不到 $10^{-8}$, 所以图只画 $\Delta x$. 它没有数值阻尼 (读出的阻尼比在 $2\times10^{-7}$ 以下), 阻尼不用重整化. 步长上限是 $2/\omega_{\max}$, 约 $0.7\,\Delta x/c$ 到 $0.8\,\Delta x/c$, $c = \sqrt{Y/\rho_A}$ 是面内的波速: 2 cm 网格 0.17 ms, 5 mm 网格 0.046 ms. run 取上限的 0.9, 0.5, 0.25 倍 (2.5 mm 网格只有前两个), 不带材料阻尼 (第 3 节), 用 MuJoCo (float64) 跑; 挂着的布 (精度和速度) 在 MJWarp (float32) 和 MuJoCo 里的运动只差 $10^{-5}$.

**拿起.** 平衡态和积分器无关: 模型和 2.1 是同一个, 理论就是 2.1 的静力解. run 用 Euler 跑到静止 (MuJoCo float64, 一半上限), 和理论对上. 2.5 mm 网格没有点: 同样的 6 秒过后, 桌上的那段布还在以 1.7 m/s 抖动, 没有静下来 (第 3 节).

**悬垂.** 同 2.1, 用 Euler 跑, 最晚在 20 秒后的第一次读数 (20 或 20.5 秒) 停下 (第 3 节). 这时 6 mm 和 7.5 mm 网格的 64 个 run (包括作参考的 16 个) 和 1 cm 网格的 9 个还没满足静止的判据: 悬垂系数 3 秒内仍在变, 0.04% 到 0.55%, 中位数 0.1%; 最大的和摆放之间的标准误差 (约 0.5%) 相当. 所以这张图比的是有限时长的读数, 参考也是. 参考 (最细的网格配 $D^\star$) 和 2.1 的一致. 网格比弯曲长度细时, 重整化同样把误差减小. 格子和弯曲长度一样大时, 落成哪种褶法还取决于积分器, 平均悬垂系数和 2.1 的不同, 布条的 counterterm 管不了.

<p align="center"><img src="results/fig_flow_mjw_euler.png" alt="MuJoCo Euler, strip" width="32%"> <img src="results/fig_lift_mjw_euler.png" alt="MuJoCo Euler, lift" width="32%"> <img src="results/fig_drape_mj_euler.png" alt="MuJoCo Euler, drape" width="32%"></p>

### 2.3 MJWarp flex, edge equality

**Pilot.** 布条和挂着的布都用 MJWarp 跑. 布条的 $D^\star$ 和阻尼同 2.1, 没有 float32 多出的阻尼. 挂着的布定另外两个参数, 都近似正比于 $\Delta x$, 而 MuJoCo 的默认值不随 $\Delta x$ 变:

- edge equality 的 `solref` 时间常数 $\tau^\star$: 让布在自重下伸长 1%. 理论是同一网格的静力解, 每条边是 MuJoCo 软约束的一根弹簧.
- 空气阻力的 `inertiabox`: 让空气给摆动模态加 0.01 的阻尼比. 理论是 MuJoCo 的 inertia box 流体模型用在同一网格上.

**拿起.** 同 2.1, 膜换成 edge equality ($\tau \propto \Delta x$), 理论里每条边是上面那根弹簧. run 和理论对上.

**悬垂.** 同 2.1. 最细的两个网格上, 重整化以后几乎没有误差. 格子和弯曲长度一样大时, 网格折不出窄的褶, 悬垂系数偏大, 这和刚度无关; 不重整化的刚度偏软, 让它偏小, 两个误差碰巧抵消, 所以看起来比重整化的准. 重整化把刚度修对以后, 只剩网格的那个误差, 布条的 counterterm 管不了它.

<p align="center"><img src="results/fig_flow_mjw_edge.png" alt="MJWarp edge equality, strip" width="46%"> <img src="results/fig_flow_mjw_solref.png" alt="MJWarp, solref" width="25%"> <img src="results/fig_flow_mjw_inertiabox.png" alt="MJWarp, inertiabox" width="25%"></p>

<p align="center"><img src="results/fig_lift_mjw_edge.png" alt="MuJoCo edge equality, lift" width="25%"> <img src="results/fig_drape_mj_edge.png" alt="MuJoCo edge equality, drape" width="25%"></p>

### 2.4 MJWarp flex, `dof="trilinear"`

MuJoCo 4.0.0 把 2D flex 的 `dof="trilinear"` 算在背景格子的面上: 弹性只算在格子的面上, 细网格只用来显示和碰撞. 平的布编译不过 (格子没有高度), 要把两个顶点垫起一点. 编出来是一个扁盒子的皮: 上下两层面, 四周一圈窄面把两层连起来. 每层各有自己的膜和弯曲, 所以每层给 $D^\star$ 和 $Y/2$.

**Pilot.** 两层的间隙取 1 µm, 用 MuJoCo (float64) 跑, 顶点质量和 2.1 的布条一样相等. $D^\star$ 是让格子自己的弯曲模态对上连续体频率的那个刚度 (一个本征值问题, 准到 $10^{-5}$): 2 cm 网格 1.14 $D$, 5 mm 网格 0.63 $D$, 网格变细趋向 $D/2$ (两层). run 和它对上. 时间上, 面的刚度是隐式的 (backward Euler), 面与面之间的弯曲是显式的. 面占这个模态 $\omega^2$ 的份额 $a$ (2 cm 网格 0.059, 1 cm 0.019, 5 mm 0.005) 决定 $T(h)$: $T - 1 = -(\tfrac1{12} - \tfrac a2)(\omega h)^2/(1-a)$; 读出的阻尼比是 $a\omega h/2$, 没有参数. 两者都和 run 对上. 弯曲显式, 所以步长有上限 $2/\omega_{\max}$ ($\omega_{\max}$ 是弯曲自己的最高频率), 随 $\Delta x^2$ 缩小: 2 cm 网格 26 ms, 1 cm 7 ms, 5 mm 1.9 ms. 超过就发散, 图里只有上限以内的 run.

这个方法有三个毛病, 重整化补不了:

- $D^\star$ 取决于间隙. 两层在边上连着, 模态的刚度有一部分来自面的拉伸, 不随 $D$ 变: 按面积分配质量, 间隙 1 µm 时, 它占连续体那个模态 $\omega^2$ 的 2.5% (1 cm 网格) 到 15% (2.5 cm 网格); 10 µm 和 0.1 mm 时已经超过连续体的全部, 没有 $D^\star$.
- MJWarp (float32) 算不对格子. 同一个挂着的布, 在 MuJoCo 里静置好, 再用 1 ms 的步长各跑一遍: 间隙 1 µm 和 10 µm 时 MJWarp 的运动和 MuJoCo 的差 6 到 500 倍; 0.1 mm 时 5 格的粗网格差 8%, 10 格差 3 倍. 要有 $D^\star$ 就得用 1 µm, 所以这个方法在 MJWarp 里不能重整化.
- 扭转太软: 布条的第一个扭转模态在弯曲模态的 0.66 到 0.89 倍, 连续体是 6.0 倍.

**拿起, 悬垂.** 做不了: 插值 flex 和任何一个几何体的接触都被压到最多 50 个 (`mjMAXCONPAIR`, `engine_collision_driver.c` 的 `flexReducible`), 普通 flex 和平面每个顶点一个. 抹布平放在桌上: 7.5 cm 和 5 cm 网格 (25 和 49 个顶点) 还停得住; 3 cm 网格 (121 个顶点) 1 秒后陷进桌面 1 cm, 还在以 0.33 m/s 动, 1.5 cm 网格陷进 3 cm. 悬垂的圆台上也一样: 1 cm 网格的抹布有 293 个顶点在圆台上, 只有 50 个接触, 1 秒后陷进圆台 5 mm (普通 flex 376 个接触, 0.04 mm); 1.5 cm 网格陷进 1.3 mm. 拿起和悬垂要的网格在 1 cm 上下或更细.

<p align="center"><img src="results/fig_flow_mjw_trilinear.png" alt="MuJoCo trilinear, strip" width="62%"></p>

### 2.5 Genesis FEM cloth, IPC coupler

**Pilot.** 布条定 $\kappa^\star = (D/2)\,T(h)/S_D(\Delta x)$, $S_D$ 由同一网格的线性模型 (libuipc 的铰链能量, 按面积分配的质量) 算出. Genesis 的 $\kappa = D/2$ 偏硬, 网格变细也不回到 $D/2$. $T(h) \approx 1$, 所以 $\kappa^\star$ 只随 $\Delta x$ 改. 阻尼没有参数, 只有 backward Euler 自带的. 挂着的布的摆动只由重力和布长决定, 没有要重整化的参数. 按边设 $\kappa$ 时 (横竖边 $\kappa$, 对角线 $\kappa/2$; libuipc 逐边读, Genesis 的接口只给一个值, 第 3 节), 同样定横竖边的 $\kappa^\star$, 理论换成按边的线性模型: $\kappa^\star/(D/2)$ 在 20, 10, 5, 2.5 mm 上是 0.594, 0.525, 0.497, 0.483 (各步长的平均; 每条边一样时 0.551, 0.472, 0.438, 0.422), run 和理论差 0.0025% 以内 (`fig_flow_gs_beta`). 线性模型的 Hessian 用 P1 斜率的跳量算, 是精确的; 2026-12-06 以前用二面角的中心差分, 结构网格上差 1.6e-5, 非结构网格上差 6e-4 (NOTES). 布条的第一扭转模态刚度从连续体的 2.25 到 2.30 倍降到 1.31 到 1.37 倍 (线性模型, NOTES).

**拿起.** 同 2.1, 理论换成 libuipc 的能量和刚性桌面. run 和理论对上, 粗网格上 $\kappa^\star$ 同样比布条的大. 网格细到 1.25 mm, 外推到 $\Delta x \to 0$ 和布条的一致: 描得出急弯时, 拿起要的就是布条的刚度. 按边设 $\kappa$ 时, 粗网格上的 $\kappa^\star$ 和每条边一样时几乎相同 (10 mm 0.714 对 0.713, 5 mm 0.542 对 0.539): 拿起主要是柱面弯曲, 对角线不怎么折. 网格变细, 1.67 和 1.25 mm 上是 0.472 和 0.471 (每条边一样时 0.445 和 0.437), 已经是按边的布条外推到 $\Delta x \to 0$ 的 0.470. run 和同一网格的静力解差 0.94% 以内 (`fig_lift_gs_beta`).

**悬垂.** 同 2.1. 不重整化 ($\kappa = D/2$) 偏高; 重整化以后误差小了很多, 只有 1 cm 网格还明显偏高. 更细的网格太慢. 按边设 $\kappa$ 后, 5 mm 网格的平均悬垂系数从 0.366 降到 0.338, 低 7.5% (各 8 次摆放, 标准误差 0.8% 和 0.9%); 绕圆台一圈的褶数从 8 个 (8 次里 7 次, 另一次 7 个) 变成 5 到 8 个 (中位数 7). 这组同时改了边权, 也重新标定了横竖边的 $\kappa$, 所以 7.5% 里多少来自哪一项分不开. 一个可能的解释: 每条边一样时网格沿 45° 弯曲比沿 x 硬 1.6 倍, 布被撑开. 连续体的悬垂系数没有算, 说不清两者哪个更准; 按边的网格各向同性, 但平均曲率偏软 (NOTES). 按边的这组以按边的 5 mm 网格为参考 (图中绿色): 10, 12.5, 15 mm 上 +9.3%, −5.2%, −5.6%, 每条边一样时 +12.1%, −3.3%, −3.8%; 两组在粗网格上剩下的误差差不多.

<p align="center"><img src="results/fig_flow_gs.png" alt="Genesis, pilot" width="32%"> <img src="results/fig_lift_gs.png" alt="Genesis, lift" width="32%"> <img src="results/fig_drape_gs.png" alt="Genesis, drape" width="32%"></p>

<p align="center"><img src="results/fig_flow_gs_beta.png" alt="Genesis, pilot, kappa by edge" width="32%"> <img src="results/fig_lift_gs_beta.png" alt="Genesis, lift, kappa by edge" width="32%"></p>

## 3. 引擎的坑

- MJWarp (float32) 的 flex 带膜弹性时 (`elastic2d` 含 stretch), 阻尼比 MuJoCo (float64) 多, 多出的部分随 $Y$, $h$ 和布离世界原点的距离变大. 只开弯曲 (`elastic2d="bend"`) 时没有. 频率不受影响. 1 cm 网格的布条 (尖端振幅 10 µm), 10 ms, 不带材料阻尼: backward Euler 自带的阻尼比是 0.0082, 布条夹在原点时 MJWarp 读出 0.0099, 移到离原点 3 m 处读出 0.017, 约为 backward Euler 自带的两倍 (NOTES). 所以把场景原点放在布附近. 挂着的布 (弹性膜, 40 格, 4 ms) 在原点时, MJWarp 和 MuJoCo 运动的相对 L2 差是 $7\times10^{-5}$ (`results/swing/check_precision_40cells_0.json`).
- MuJoCo 的 `discrete` 下, 关节阻尼 $c$ 会进入约束的有效质量 ($1/(m + hc)$), 让 edge equality 变硬. 读静止的形状前要去掉阻尼, 再等几秒.
- `mj_setConst` 会把 `qpos` 重置成 `qpos0`. 改了阻尼或质量以后调它, 要在它之后再写回位置.
- MuJoCo 的 `discrete` 在细的 flex 网格上 (2.5 mm 的布) effective-metric 的 preconditioned solve 不收敛, 只打一个警告. 平衡态不受影响, 每一步的加速度会受影响.
- MuJoCo 的 flexcomp 给每个顶点相同的质量, 边界上的顶点因此多背一倍, 没有材料参数能补. 要在编译以后把 `body_mass` 改成每个顶点周围三角形面积的三分之一.
- MJWarp 的 flex 对圆柱 geom 会生成假接触: 三角形只有一个顶点在圆柱端面上方时, 它的边被算成从侧面穿进了圆柱, 法向水平. 平放在圆台上的布被弹起, 滑下去. 用 16 个长方体拼成圆台可以绕开.
- MJWarp 会把一个 flex 和同一个 geom 之间相距 1 mm 以内的接触合并 (`_FLEX_CONTACT_DEDUP_TOLERANCE`), MuJoCo 不合并. soft contact 的刚度随行数增加, 所以 MJWarp 的接触更软: 在拼接圆台的那组对照中, 悬垂系数比 CPU 上的 MuJoCo 低约 3%; 这不是每个网格和每种方法都一样的固定偏差. 把这个距离设成 0, 2.5 cm 网格上两者逐位相同, 1 cm 网格上差 1% 以内.
- MJWarp 默认的 Newton 求解器在细网格上报 CUDA 的 shared memory 错误 (稀疏 Cholesky), 模型里没有约束时也一样. 要换成 CG.
- MuJoCo 的 Euler 配 flex 的材料阻尼会发散: 布条带 pilot 的阻尼 ($\zeta$ = 0.05), 在一半稳定上限处就发散. Euler 的 run 都不带材料阻尼.
- Euler 没有数值阻尼, 靠关节阻尼静下来比 `discrete` 慢. 悬垂头 32 个 run 里有 3 个到 60 秒还没满足静止的判据 (悬垂系数 3 秒内仍变 1 到 2×10⁻⁴), 所以 Euler 的悬垂最晚在 20 秒后的第一次读数 (20 或 20.5 秒) 停下 (`discrete` 最慢的 run 是 19.5 秒); 这时 160 个 run 里有 73 个还没满足静止的判据. 拿起在 2.5 mm 网格上 6 秒静不下来.
- MuJoCo 和 MJWarp 的 `discrete` 用 conjugate gradient 解 $M + K$, 最多迭代 `iterations` 次 (默认 100). 在 `dof="trilinear"` 的 flex 上 100 次不够, 只打一个警告, 算出的加速度偏小, 模态变慢: 1 cm 网格的布条在 1 ms 的步长下, 频率只有该有的 0.61 倍. 要把 `iterations` 调大.
- `dof="trilinear"` 的 2D flex 不是由格子插值的一张布, 而是格子表面的皮 (2.4): 平的布编译不过; 垫起以后是两层; 结果随垫起的高度变; 和任何一个几何体最多 50 个接触; MJWarp 算不对它.
- Warp 的 graph capture 只记录, 不执行: 录制的那一段不能算作已经走过的步.
- Genesis 的 `FEM.Cloth` 在 libuipc 里是 StrainLimitingBaraffWitkinShell, 不是 docstring 说的 NeoHookeanShell. `thickness` 是半厚度. 要得到布的面内刚度 $Y$, 得直接在 libuipc 的几何体上设 $\lambda = Y/2$, $\mu = Y/4$.
- Genesis 的 `FEM.Cloth` 只有一个 `bending_stiffness`, 填进 libuipc 的每条边. 交替网格上这让扭转对弯曲硬 2.3 倍, 沿 45° 的弯曲比沿 x 硬 1.6 倍. libuipc 按边读 $\kappa$ (`discrete_shell_bending.cu`), 在同一个 hook 里把对角线写成横竖边的一半, 弯曲就各向同性了 (`recipe.genesis_cloth`, NOTES).
- StrainLimitingBaraffWitkinShell 的拉伸能量还有一项立方项, 每个方向 $\eta\,\max(|F_a| - 1, 0)^3$, $\eta$ = 100 是 libuipc 的默认值, Genesis 不暴露. 所以 $Y$ 只是小应变的刚度: 切线刚度是 $Y(1 + 3\eta\varepsilon)$, 应变 1% 时是 $Y$ 的 4 倍. 按 pilot 里那块静止挂布的顶边估算 (应变 $\rho_A g L/Y \approx 5.9\times10^{-4}$), 切线刚度约 1.18 $Y$; 拿起, 悬垂和运动中各处的最大应变没有记录.
- Genesis 的 Newton 和 PCG 默认容差会多出很大的阻尼, 远超 backward Euler 自带的. 要用 `velocity_tol` 1e-6 m/s 和 PCG 1e-8.
- Genesis 默认的接触距离 $\hat d$ = 1 cm, 比布还厚, 夹爪夹不住布. 要设成 1 mm.
- 默认的 $\epsilon_v$ = 1 cm/s: 低于这个速度, 摩擦是粘性的, 夹住的布会慢慢滑出. 要设成 0.1 mm/s.
- 布按实际高度放在桌上, 就在 barrier 里面, 第一步就被弹飞. 要从 barrier 外开始.
- libuipc 在 CUDA MPS 下, 一个进程出错, 同一张卡上的所有进程一起死. 不开 MPS.

## 4. 怎么用

`recipe.py` 把本实验的结论做成能直接调用的函数: 弯曲刚度按引擎, 任务, 网格和 $\Delta x$ 查; 构造函数把第 3 节必改的设置都设好. 标定只用了本实验的布 ($D$ = 5 µN·m, $Y$ = 1000 N/m, $\nu$ = 0) 和 `theory/meshes.py` 的网格. 在实验跑过的网格上, 函数返回 run 实际用的值 (从 run 自己的记录或运行表来); 只在值随 $\Delta x$ 平滑变化的任务上在网格之间插值; 别的 $\Delta x$, 没跑过的网格, 方法, 质量分配, 边权组合, 都报 `OutOfRange`, 不返回端点的值. `python recipe.py check` 把每个已有 run 记录的值和函数给的比一遍: 挂着的布 265 个 run, 悬垂 304 个, 拿起 28 个网格, 逐位相同 (`results/checks/recipe.json`).

**弯曲刚度.** `bending(engine, task, dx, mesh="alternating", ...)` 返回要给的刚度和布本身的比: MuJoCo 和 MJWarp 是 $D^\star/D$ (把 flex 的弯曲刚度设成 $D$ 乘它), Genesis 是 $\kappa^\star/(D/2)$ (把 libuipc 的 $\kappa$ 设成 $D/2$ 乘它). 下表是交替网格上的值 (`python recipe.py table` 生成, 未舍入的值取三位), "-" 是没标定过.

| 引擎 | 任务 | 设置 | 20 mm | 15 mm | 12.5 mm | 10 mm | 5 mm | 2.5 mm | 1.25 mm |
|---|---|---|---|---|---|---|---|---|---|
| MuJoCo, MJWarp: $D^\star/D$ | 布条 | 质量按面积分配 (`mujoco_cloth` 的) | 1.654 | 1.530 | 1.472 | 1.416 | 1.314 | 1.266 | - |
|  | 布条 | 相等的质量 (flexcomp 的) | 1.941 | 1.739 | 1.643 | 1.551 | 1.379 | 1.298 | - |
|  | 挂着的布 | 质量按面积分配, 弹性膜或 Euler | 1.654 | - | 1.522 | 1.416 | 1.314 | - | - |
|  | 挂着的布 | 质量按面积分配, edge equality | 1.654 | - | 1.522 | 1.416 | - | - | - |
|  | 拿起 | 相等的质量, 弹性膜 | - | - | - | 2.433 | 1.709 | 1.406 | - |
|  | 拿起 | 相等的质量, Euler | - | - | - | 2.433 | 1.709 | - | - |
|  | 拿起 | 相等的质量, edge equality | - | - | - | 2.543 | 1.795 | 1.473 | - |
|  | 悬垂 | 质量按面积分配, 6 到 15 mm | - | 1.550 | 1.522 | 1.416 | - | - | - |
| Genesis: $\kappa^\star/(D/2)$ | 布条 | 按边 (`genesis_cloth` 的) | 0.593 | 0.558 | 0.541 | 0.525 | 0.496 | 0.483 | - |
|  | 布条 | 每条边一样 (Genesis 自己的接口) | 0.551 | 0.510 | 0.491 | 0.472 | 0.438 | 0.422 | - |
|  | 挂着的布 | 按边 | 0.594 | - | 0.578 | 0.525 | 0.496 | - | - |
|  | 挂着的布 | 每条边一样 | 0.551 | - | 0.507 | 0.472 | 0.438 | - | - |
|  | 拿起 | 按边 | - | - | - | 0.714 | 0.542 | 0.477 | 0.471 |
|  | 拿起 | 每条边一样 | - | - | - | 0.713 | 0.539 | 0.462 | 0.437 |
|  | 悬垂 | 按边, 5 到 15 mm | - | 0.558 | 0.541 | 0.526 | 0.496 | - | - |
|  | 悬垂 | 每条边一样, 5 到 15 mm | - | 0.510 | 0.491 | 0.472 | 0.438 | - | - |

- 布条: 布条第一弯曲模态的 counterterm, 取格子是方的那些布条 (10 cm 上 5 到 40 格, 20 到 2.5 mm; 布条的 run 都在这上面), 之间单调三次插值. 只是空间部分: run 拟合出的 $D^\star$ 是它乘 $T(h)$; Genesis 没有阻尼参数, 20 ms 以内 $T - 1 < 7\times10^{-4}$; MuJoCo 带 pilot 的阻尼 ($\zeta$ = 0.05) 时 10 ms 是 $9.8\times10^{-4}$, 20 ms 是 $1.9\times10^{-3}$ (`theory/strip_theory.py` 的 `T`, 2.1). run 和它 (乘上 $T$) 的差: Genesis 四种网格和边权在 0.0025% 以内; MuJoCo 的 `discrete` 在 0.05% 以内, 只算通过拟合判据的点 (残差小于 $10^{-4}$, `plots/plot_mjw.py`; 2.5 mm 上 10 ms 和 5 ms 两点差 0.26% 和 0.24%, 被判据排除), edge equality 0.004%, Euler $10^{-6}$ 以内. 格子不方的布条值不一样, 而且随格数跳 (12.5 mm 时按边的 8 格布条是 0.578, 方格插值是 0.541; `results/genesis_ipc/strip_cells.json`).
- 挂着的布: 精度和速度那块布 (40 cm 长, $\Delta x$ = 40 cm 除以格数) 的 run 用的值, 即 `swing.strip_cells` 格的布条的值 (有的格子不方); 只在跑过的那几档网格上有, edge equality 只到 10 mm (6.25 mm 和 5 mm 上 MJWarp 的 Newton 报 shared memory 错误, 没跑成). 今天的线性模型和这些记录差 1.5e-5 以内 (Genesis; Hessian 改成精确的以后) 和 2e-11 (MuJoCo).
- 拿起: 每档网格上 run 拟合出的 $\kappa^\star$ ($D^\star$), 之间单调三次插值. 和同一网格的静力解差: MuJoCo 0.03% 以内, Genesis 0.94% 以内. MuJoCo 的只标定了相等的顶点质量.
- 悬垂: run 用的值 (`run_genesis.py` 的表, `mj_drape.renormalized`), 之间用同样的规则 (Genesis: 方格布条的理论拟合成 $\Delta x$ 的二次式; MuJoCo: `strip_S`, 整数格布条的表线性插值), 四位小数. 重整化不消除悬垂自己的网格误差: 网格比弯曲长度 (这块布 1.4 cm) 粗时, 褶法随网格变 (2.1 到 2.5).
- Genesis 的 `edges="beta"` (默认) 是 `genesis_cloth` 按边写的 $\kappa$: 交替网格上横竖边 $\kappa$, 对角线 $\kappa/2$, 返回的是横竖边的. `edges="uniform"` 是 Genesis 自己的单个 $\kappa$. Genesis 的布条在 `grid` 和非结构网格上也标定了 (每条边一样).
- MuJoCo 的 `stretch`: `membrane`, `euler`, `edge`. `dof="trilinear"` 报错: 它的 $D^\star$ 随两层的间隙变, MJWarp 也算不对它 (2.4).

**Genesis.**

```python
import genesis as gs
import recipe as R

R.genesis_init()                       # gs.init(GPU, float64); 有 CUDA MPS 就报错
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1e-3, gravity=(0, 0, -9.81)),
                 coupler_options=gs.options.IPCCouplerOptions(**R.genesis_ipc_options()))
pts[:, 2] += R.genesis_start(5e-4)     # 桌面在 z = 0: 布从 barrier 外开始
cloth = R.genesis_cloth(scene, pts, tris, D=5e-6, Y=1000, rho_a=0.2, half_thickness=5e-4,
                        task="lift", dx=5e-3, fixed=held)
scene.build()                          # n_envs 也行: 每个环境的布都写上
```

`genesis_ipc_options` 设 `velocity_tol` 1e-6 m/s, PCG 1e-8, 关掉 semi-implicit, $\hat d$ = 1 mm, $\epsilon_v$ = 0.1 mm/s, 开摩擦. `genesis_cloth` 在 libuipc 的几何体上直接写 $\lambda = Y/2$, $\mu = Y/4$, 按边的 $\kappa^\star$, 固定的顶点, 初始位置和速度 (Genesis 不传这些); `thickness` 给半厚度, 关掉自碰撞. 用它和真实的半厚度建布条, 频率和 pilot 原来的写法 ($r$ = 0.5 m) 差 1.1e-9; 拿起用它重跑, 抬起的面积和旧 run 差 2e-12, 同一块卡上两次之间也差 4e-13 (`results/checks/recipe_regression.json`).

**MuJoCo, MJWarp.**

```python
m = R.mujoco_cloth(pts, tris, D=5e-6 * R.bending("mujoco", "strip", 1e-2), Y=1000, rho_a=0.2,
                   h=1e-3, pins=held_ids)                  # discrete, 弹性膜, CG, 质量按面积分配
d = R.mujoco_data(m, qpos)                                 # mj_setConst 之后再写 qpos
e = R.mjwarp(m, d)                                         # GPU; e.steps(k), e.qpos()
```

- `mujoco_cloth` 默认 `discrete` 加弹性膜, `solver="CG"` (MJWarp 默认的 Newton 在细网格上报 shared memory 错误), 编译后把顶点质量改成按面积分配并调 `mj_setConst`. `stretch="euler"` 时检查步长在稳定上限以内, 不许带材料阻尼. `iterations` 可调 (默认 100 次, 用完只打警告).
- 没有重力也没有接触, 又只动一点点时 (pilot 的布条, 末端 10 µm), 给 `scale=1e4`: 它把 $\rho_A$, $D$, $Y$ 同乘一个数, 运动不变. 不乘的话 `discrete` 的 effective-metric solve 把太小的弹性力当成零 (`mjMINVAL`), 1 cm, 1 ms 的布条第一模态读出 1.431 rad/s, 乘了是 2.030, 连续体也是 2.030 (`results/checks/recipe.json`).
- `stretch="edge"` 要给 `edge_tau`, `R.edge_tau(task, dx, h)` 有各 run 用的: 布条 20 ms (MuJoCo 的默认); 挂着的布用让布在自重下伸长和弹性膜一样的那个时间常数, 但不小于 $2h$, 这是 `swing.py` 自己的选择; 拿起 20 ms 乘 $\Delta x$/8 cm (10 mm 时 2.5 ms, run 的步长 2 ms); 悬垂每 mm 0.21 ms, 不小于 $2h$ (10 mm, 1 ms 时 2.1 ms). MuJoCo 照给的时间常数算: $h$ = 2 ms 时约束行的刚度在 1 到 4 ms 之间随 $1/\tau^2$ 变 (2.5 ms 时 177285, 4 ms 时 69252), 不会自己抬到 $2h$.
- `lattice=` (`dof="trilinear"`) 报错: 它的质量, $D^\star$ 和 `iterations` 要用 `swing.py` 里专门的那套.
- `mujoco_data` 设关节阻尼, 在 `mj_setConst` 之后写回位置. `mjwarp` 的 `dedup_tolerance` 是 MJWarp 合并接触的距离: 默认 1 mm, 在长方体拼的圆台那组对照里悬垂系数比 MuJoCo 低 3%; 设成 0 时那组对照在 2.5 cm 网格上和 MuJoCo 逐位一样, 1 cm 上还差约 1% (第 3 节). 布离原点超过 1 m 或场景里有圆柱时警告.

## 5. 代码

脚本直接运行, 如 `python plots/plot_mjw.py`; 参数见各文件开头. 数据和图在 `results/`, 文献在 `papers/`.

- `recipe.py`: 第 4 节的函数, 给使用者调用.
- `theory/`: 理论和参考解, 不跑引擎.
  - `common.py`, `meshes.py`: 布的参数, 三种网格, 读一个阻尼模态的频率和阻尼.
  - `plate_ritz.py`, `strip_theory.py`, `linear.py`, `bend_form.py`: 布条. 连续体的模态; MuJoCo 网格自己的模态给出 $S(\Delta x)$ (等质量或按面积分配质量), backward Euler 或 symplectic Euler 给出 $T(h)$; trilinear 的格子自己的模态给出它的 $D^\star$ 和步长上限; MuJoCo 弯曲能量的二次型; 一个 flex 的最高频率 (Euler 的稳定上限).
  - `genesis_ipc_linear.py`, `genesis_pbd_theory.py`: Genesis 的 FEM cloth 和 PBD cloth, 在平铺状态附近线性化; 前者也算按边的 $\kappa$: 能量的二次型 (强加的和网格松弛后的), 布条的扭转 (`edges`). `bend_form.py twist` 算 MuJoCo 的同样的量.
  - `rag.py`: 拿起和悬垂共用的布, 夹爪和圆台; 抬起的面积和悬垂系数怎么读; heavy elastica.
  - `genesis_ipc_statics.py`, `mujoco_statics.py`, `mujoco_rows.py`: 拿起在同一网格上的静力解, Genesis 的和 MuJoCo 的; MuJoCo 软约束静止时的力.
- `engines/`: 两个引擎里的模型.
  - `mjcloth.py`, `mjwarp.py`: MuJoCo 的 flex, 普通的或 `dof="trilinear"` 的; 同一套调用在 MuJoCo (float64) 或 MJWarp (float32) 上走步.
  - `strip.py`, `hang.py`: MuJoCo 里的布条和挂着的布.
  - `genesis_ipc_cloth.py`, `genesis_pbd_cloth.py`: Genesis 的 FEM cloth (IPC coupler) 和 PBD cloth.
  - `genesis_static.py`: Genesis 里的拿起和悬垂, 直接运行就出一个 run; `--video` 留下每一步的位置.
- `runs/`: 跑引擎, 结果写进 `results/`.
  - `run_flow.py`, `peirce.py`, `mjw_strip.py`, `mjw_hang.py`: Pilot 在 MuJoCo 里. 布条和挂着的布 (CPU); Peirce 悬臂; 四种 MuJoCo 方法的布条 (MJWarp 或 MuJoCo), $\tau^\star$ 和 inertiabox$^\star$ (MJWarp).
  - `genesis_ipc_strip.py`, `genesis_ipc_hang.py`, `genesis_ipc_checks.py`: Pilot 在 Genesis 的 FEM cloth 里 (`--edges beta`: 按边的 $\kappa$), 和它的设置的检查 (`edges`: libuipc 按边读 $\kappa$).
  - `genesis_pbd_strip.py`, `genesis_pbd_hang.py`: Pilot 在 Genesis 的 PBD cloth 里 (第 1 节说为什么不用它).
  - `mjw_lift.py`, `run_genesis.py`: 拿起在 MuJoCo 里 (CPU 或 MJWarp; 弹性膜, edge equality, Euler); Genesis 的拿起和悬垂, 一次跑完 (`compare` 同上; `lift_beta`, `compare_beta`: 按边的 $\kappa$).
  - `mj_drape.py`: 悬垂在 MuJoCo (float64) 里 (弹性膜, edge equality, Euler); `compare` 跑每个网格重整化和不重整化的两组摆放.
  - `lattice_checks.py`: 第 2.2, 2.4 和第 3 节里关于 Euler 和 trilinear 的各条说法的检查, 结果在 `results/checks/`.
  - `swing.py`: 精度和速度; `--modes`: Genesis 的挂着的布当线性模型, 它的模态和 GT 的比.
  - `video_pilot.py`, `video_mj.py`: 视频用的 run. Pilot (两个引擎); 拿起和悬垂 (MuJoCo).
- `plots/`: 图和表.
  - `plot_genesis.py`: `fig_flow_gs`, `fig_lift_gs`, 按边的 `fig_flow_gs_beta`, `fig_lift_gs_beta`.
  - `plot_mjw.py`: `fig_flow_mjw_*`, `fig_lift_mjw_*`.
  - `plot_drape.py`: `fig_drape_gs`, `fig_drape_mj_*`.
  - `plot_speed_accuracy.py`: `fig_speed_accuracy`.
  - `video.py`: `video_pilot.mp4`, `video_lift.mp4`, `video_drape.mp4`, 每个实验一个, 三种方法并排.
  - `genesis_ipc_tables.py`, `genesis_pbd_summary.py`: NOTES 里 Genesis 两种布的表.

