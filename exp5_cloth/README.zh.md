# 实验 5: 抹布

机器人拿起一块抹布, 或者把它铺在东西上. 仿真要做到两件事:

1. 形状对: 布被提起和垂下时的弯曲.
2. 和桌子, 台子的接触对: 布搭在上面, 不陷进去, 也不被弹开.

布有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较两个引擎: MuJoCo 4.0.0 (用 MJWarp 跑) 和 Genesis 1.5.0.

三个数值实验. Pilot 给出理论, 另外两个各对应真实数据. 数值实验只和参考解比: 解析解, 或者细网格上的收敛解.

| 数值实验 | 对应的真实数据 |
|---|---|
| **Pilot, 布条和挂着的布**: 布条夹住一端, 无重力, 自由振动, 由弯曲模态定 $D^\star$. 布的上边夹住, 有重力, 由摆动模态定 MuJoCo edge equality 的 `solref` 和空气阻力的 `inertiabox`. 视频 (运动放大): [`results/video_pilot.mp4`](results/video_pilot.mp4). | 无, 只和同一网格的线性理论及连续体比. |
| **拿起**: 30×30 cm 的洗碗布平铺在无摩擦的桌上, 夹爪夹住一条边, 平着提起 10 cm, 一半的布离开桌面. 离开桌面的那段是 heavy elastica. 比抬起的布下面的面积, 参考是连续体的解. 视频: [`results/video_lift.mp4`](results/video_lift.mp4), 夹爪从桌面升到 10 cm, 每一帧是那个高度上的平衡. | **弯曲长度**: 纺织业的 cantilever 测试 (Peirce) 量的是同一种平衡; 棉布和毛巾布的弯曲刚度 (Szymańska 2025; Tania 2021; Krasteva 2015). |
| **悬垂**: 同一块布放在直径 21 cm 的无摩擦圆台中央, 布的中心固定, 自然垂下. 比悬垂系数, 取多次摆放的平均. 视频: [`results/video_drape.mp4`](results/video_drape.mp4). | **悬垂**: Garcia-Camacho et al. 的方法, 同样的圆台; Household Cloth Object Set 三块抹布的悬垂比, Coltraro 四种布料的悬垂刚度. |

## 1. 模拟方法

| 方法 | 拉伸 | 弯曲 | 时间积分 | 阻尼 | 空气阻力 | 与刚体的接触 | Pilot | 拿起 | 悬垂 |
|---|---|---|---|---|---|---|---|---|---|
| MJWarp flex, `discrete` | Saint Venant-Kirchhoff, 线性三角形 | quadratic cotangent bending (Wardetzky, Bergou), 带 Garg 对弯曲静止形状的修正 | backward Euler (线性化) | $\beta K$ | 每个顶点一个 inertia box 的流体力 | soft contact (`solref`, `solimp`); 平面对每个顶点一个, 其它几何体对每个三角形 | ✓ | ✓ | ✗ |
| MJWarp flex, Euler | 同上 | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | 同上 | ✓ | ✓ | ✗ |
| MJWarp flex, edge equality | 每条边一个长度等式约束 (soft, `solref`) | 同上 | backward Euler (线性化) | $\beta K$, 约束自带 `solref` 的阻尼 | 同上 | 同上 | ✓ | ✓ | ✗ |
| MJWarp flex, `dof="trilinear"` | 算在背景格子 (`cellcount`) 的面上, 不在细网格上: 每个面是一个双线性四边形, corotated 的线性膜. 平的布成了一个扁盒子的皮, 上下两层面 | 相邻两个面在公共边中点的法向之差, 每层各算; 面自己的扭转另算 | 面的刚度 backward Euler (线性化, 共轭梯度), 面与面之间的弯曲显式 | $\beta K$, 只作用在面上; 弯曲没有阻尼 | 每个节点一个 inertia box | 细网格的顶点由节点插值, 再和几何体碰; 和一个平面最多 50 个接触; MJWarp 不支持插值 flex 的 self-collision | ✓ | ✗ | ✗ |
| Genesis FEM cloth, IPC coupler (libuipc) | StrainLimitingBaraffWitkinShell, 线性三角形 | discrete shell 的铰链能量 | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | 没有 | IPC 的 log barrier, 带摩擦; 刚体按 ABD 进入 | ✓ | ✓ | ✗ |

网格都用交替对角线, 只有 pilot 里挂着的布用 `grid` (每个四边形沿同一条对角线切开); 精度和速度里的那块挂着的布用交替对角线. Genesis 的布条在 `grid` 和非结构网格上也测了, 都和各自网格的理论一致 (图注).

没用的:

- MuJoCo 的 `ipc` flag: 布和固定在世界上的几何体 (比如桌子) 之间没有摩擦.
- MuJoCo 的 `dof="quadratic"`: MJWarp 不支持.
- Genesis 的 PBD cloth: 它不是 XPBD, 不保留拉格朗日乘子, compliance 不是刚度; 拉伸和弯曲的刚度由迭代次数, 松弛系数, $h$ 和 $\Delta x$ 决定 (见实验 4 的第 5 节和本实验的 NOTES). 和刚体的接触也没有摩擦.
- Genesis 的其它求解器 (FEM 的四面体, MPM, PBD 的四面体, SPH) 都是体积或流体方法, 布只能做成一层 1 mm 厚的四面体或粒子. Genesis 专门给布的材料只有 PBD cloth 和上表的 FEM cloth.
  - 一层线性四面体弯曲时会 shear locking, 偏硬: 1 mm 厚的布, 单元宽 1, 2, 5, 10 mm 时硬 4.4, 8.3, 35, 129 倍. 重整化能把弯曲调回来, 但杨氏模量同时管拉伸, 拉伸跟着变软同样的倍数, 布挂着会像橡皮筋一样伸长. MuJoCo 的三维 flex 也是这样.
  - explicit 的步长要小于厚度除以波速, 约 10 µs.
  - MPM 的格子要比布厚更小, 要 10⁸ 量级的格子.

**精度和速度 (挂着的布).**

模型是 pilot 里上边夹住的那块布, 只有两个引擎都有的物理: 重力, 质量, 弯曲, 面内拉伸. 没有空气, 没有材料阻尼, 所以每种方法自带的数值阻尼都算进误差.
GT 是这个模型最准的解: 连续体的布在自重张力下的面外模态 (Ritz), 精确叠加. 起步是敲一下, 摆动和扭转都有. 仿真 3 个摆动周期, 误差是物质点的面外位移和 GT 的相对 L2.
各方法只重整化, 不拟合, 都在 NVIDIA L40S (AWS g6e) 上跑, 卡上一次只有一个 run. 步长从 20 ms 到 0.25 ms; Euler 取它稳定上限的 0.9, 0.5, 0.25 倍. MJWarp 的弹性膜, Euler 和 trilinear 用 CG, edge equality 用 Newton (弹性膜和 edge equality 各取快的那个; 另外两种没有约束).
trilinear 是例外: MJWarp 算不对它, 也不能重整化 (2.4), 所以这条线没有重整化, 大多发散.

<p align="center"><img src="results/fig_speed_accuracy.png" alt="精度和速度" width="900"></p>

L40S 和 RTX PRO 6000 跑得差不多快, 便宜三分之一, 性价比更高, 所以这张图在 L40S 上做.

**结论.**

- MuJoCo 的四种方法里推荐 `discrete`. Euler 网格一细就慢, edge equality 最慢; trilinear 接触有上限, 拿起和悬垂都做不了, MJWarp 也算不对它.
- 台子是圆柱这类几何体时用 Genesis, 因为 MJWarp 的 flex 和圆柱的接触有错. 只有平面时, MJWarp 的 `discrete` 更快.
- Pilot 实验 (布条, 挂着的布) 和拿起实验里, 重整化后的参数都和理论对上.
- MuJoCo 的顶点质量也要重整化, 按面积分配.
- 质量改对以后, MJWarp 的 `discrete` 和 Genesis 精度一样.
- 剩下的误差来自扭转: 两个引擎的扭转都偏硬, 重整化去不掉.
- 拿起实验在粗网格上要比布条更硬的弯曲刚度, 由同一网格的静力平衡算出.
- 悬垂实验: 网格要比弯曲长度细.

## 2. 重整化

要重整化的参数: 弯曲刚度 $D^\star$ (Genesis 里是 $\kappa^\star$), 阻尼 $\beta^\star$, MuJoCo 的顶点质量, edge equality 的时间常数 (`solref`), 空气阻力的 `inertiabox`. 每张图的横轴是 $\Delta x$ 或 $h$, 纵轴是参数的最优值; 圆圈或黑线是理论, 点是 run, 虚线是对点的拟合. 悬垂是唯一的例外: 纵轴是平均悬垂系数相对参考的误差, 比重整化和不重整化的 run.

### 2.1 MJWarp flex, `discrete`

**Pilot.** 布条定 $D^\star = D\,S(\Delta x)\,T(h)$, $S$ 由同一网格的最低模态算出. 顶点质量相等时 $S - 1$ 随 $\Delta x$ 一阶变化; 改成按面积分配 (第 3 节) 以后, $S$ 正好是 Genesis 的 $3/S_D$ (2.5). $T(h) \approx 1$. 阻尼 $\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$; run 偏离它, 是 float32 下膜多出的阻尼 (第 3 节), MuJoCo (float64) 上没有.

**拿起.** 让抬起的布下面的面积等于连续体的 heavy elastica, 定 $D^\star$. 理论是同一网格上的静力平衡 (MuJoCo 的 cotangent bending, Saint Venant-Kirchhoff 膜, 桌面的 soft contact), 按整块布的宽度解 (相等的顶点质量让两条侧边偏重). run 用 MuJoCo (float64) 跑, 从挂着的形状开始 (从夹爪的高度落下会折在桌上), 和理论对上. 布的重量把夹爪下的弯拉得很急, 尺度 $\sqrt{D/\rho_A g Z}$ ≈ 5 mm; 粗网格描不出它, 所以 $D^\star$ 比布条的大. 最细的网格只有这个尺度的一半, 外推到 $\Delta x \to 0$ 还比布条的低, 要更细的网格才说得清.

**悬垂.** 同一个 $D$ 下布有几种褶法, 所以和实测一样, 读多次随机摆放的平均悬垂系数. 它只随刚度的 1/3 次方变, 反推最优刚度会把别的误差放大三倍, 所以这张图不画最优参数, 而是比平均悬垂系数相对参考的误差: 每个网格上用布条的 $D^\star$ (重整化) 和用 $D$ (不重整化) 各跑一组摆放, 参考是最细的网格配它的 $D^\star$. 顶点质量按面积分配, 用 MuJoCo (float64) 跑 (MJWarp 跑不了, 第 3 节). 粗一些的网格上, 重整化大多把误差减小了, 但没有消掉: 布在圆台边缘一个弯曲长度 (1.4 cm) 之内转过 90°, 格子和它一样大, 褶法随网格变, 布条的 counterterm 管不了.

<p align="center"><img src="results/fig_flow_mjw_discrete.png" alt="MJWarp discrete, strip" width="46%"> <img src="results/fig_lift_mjw_discrete.png" alt="MJWarp discrete, lift" width="25%"> <img src="results/fig_drape_mj_discrete.png" alt="MuJoCo discrete, drape" width="25%"></p>

### 2.2 MJWarp flex, Euler

**Pilot.** 网格, 质量和能量都和 2.1 相同, 所以布条的 $S(\Delta x)$ 相同: $D^\star = D\,S(\Delta x)\,T(h)$. 时间上是 symplectic Euler, $T(h) = 1 - (\omega h)^2/12$, 在稳定上限以内和 1 差不到 $10^{-8}$, 所以图只画 $\Delta x$. 它没有数值阻尼 (读出的阻尼比在 $2\times10^{-7}$ 以下), 阻尼不用重整化. 步长上限是 $2/\omega_{\max}$, 约 $0.7\,\Delta x/c$ 到 $0.8\,\Delta x/c$, $c = \sqrt{Y/\rho_A}$ 是面内的波速: 2 cm 网格 0.17 ms, 5 mm 网格 0.046 ms. run 取上限的 0.9, 0.5, 0.25 倍 (2.5 mm 网格只有前两个), 不带材料阻尼 (第 3 节), 用 MuJoCo (float64) 跑; 挂着的布 (精度和速度) 在 MJWarp (float32) 和 MuJoCo 里的运动只差 $10^{-5}$.

**拿起.** 平衡态和积分器无关: 模型和 2.1 是同一个, 理论就是 2.1 的静力解. run 用 Euler 跑到静止 (MuJoCo float64, 一半上限), 和理论对上. 2.5 mm 网格没有点: 同样的 6 秒过后, 桌上的那段布还在以 1.7 m/s 抖动, 没有静下来 (第 3 节).

**悬垂.** 同 2.1, 用 Euler 跑, 最晚在 20 秒后的第一次读数 (20 或 20.5 秒) 停下 (第 3 节). 这时 6 mm 和 7.5 mm 网格的 64 个 run (包括作参考的 16 个) 和 1 cm 网格的 9 个还没满足静止的判据: 悬垂系数 3 秒内仍在变, 0.04% 到 0.55%, 中位数 0.1%; 最大的和摆放之间的标准误差 (约 0.5%) 相当. 所以这张图比的是有限时长的读数, 参考也是. 参考 (最细的网格配 $D^\star$) 和 2.1 的一致. 网格比弯曲长度细时, 重整化同样把误差减小. 格子和弯曲长度一样大时, 落成哪种褶法还取决于积分器, 平均悬垂系数和 2.1 的不同, 布条的 counterterm 管不了.

<p align="center"><img src="results/fig_flow_mjw_euler.png" alt="MuJoCo Euler, strip" width="32%"> <img src="results/fig_lift_mjw_euler.png" alt="MuJoCo Euler, lift" width="32%"> <img src="results/fig_drape_mj_euler.png" alt="MuJoCo Euler, drape" width="32%"></p>

### 2.3 MJWarp flex, edge equality

**Pilot.** 布条的 $D^\star$ 和阻尼同 2.1, 没有 float32 多出的阻尼. 挂着的布定另外两个参数, 都近似正比于 $\Delta x$, 而 MuJoCo 的默认值不随 $\Delta x$ 变:

- edge equality 的 `solref` 时间常数 $\tau^\star$: 让布在自重下伸长 1%. 理论是同一网格的静力解, 每条边是 MuJoCo 软约束的一根弹簧.
- 空气阻力的 `inertiabox`: 让空气给摆动模态加 0.01 的阻尼比. 理论是 MuJoCo 的 inertia box 流体模型用在同一网格上.

**拿起.** 同 2.1, 膜换成 edge equality ($\tau \propto \Delta x$), 理论里每条边是上面那根弹簧. run 和理论对上.

**悬垂.** 同 2.1. 最细的两个网格上, 重整化以后几乎没有误差. 格子和弯曲长度一样大时, 网格折不出窄的褶, 悬垂系数偏大, 这和刚度无关; 不重整化的刚度偏软, 让它偏小, 两个误差碰巧抵消, 所以看起来比重整化的准. 重整化把刚度修对以后, 只剩网格的那个误差, 布条的 counterterm 管不了它.

<p align="center"><img src="results/fig_flow_mjw_edge.png" alt="MJWarp edge equality, strip" width="46%"> <img src="results/fig_flow_mjw_solref.png" alt="MJWarp, solref" width="25%"> <img src="results/fig_flow_mjw_inertiabox.png" alt="MJWarp, inertiabox" width="25%"></p>

<p align="center"><img src="results/fig_lift_mjw_edge.png" alt="MJWarp edge equality, lift" width="25%"> <img src="results/fig_drape_mj_edge.png" alt="MuJoCo edge equality, drape" width="25%"></p>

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

**Pilot.** 布条定 $\kappa^\star = (D/2)\,T(h)/S_D(\Delta x)$, $S_D$ 由同一网格的线性模型 (libuipc 的铰链能量, 按面积分配的质量) 算出. Genesis 的 $\kappa = D/2$ 偏硬, 网格变细也不回到 $D/2$. $T(h) \approx 1$, 所以 $\kappa^\star$ 只随 $\Delta x$ 改. 阻尼没有参数, 只有 backward Euler 自带的. 挂着的布的摆动只由重力和布长决定, 没有要重整化的参数.

**拿起.** 同 2.1, 理论换成 libuipc 的能量和刚性桌面. run 和理论对上, 粗网格上 $\kappa^\star$ 同样比布条的大. 网格细到 1.25 mm, 外推到 $\Delta x \to 0$ 和布条的一致: 描得出急弯时, 拿起要的就是布条的刚度.

**悬垂.** 同 2.1. 不重整化 ($\kappa = D/2$) 偏高; 重整化以后误差小了很多, 只有 1 cm 网格还明显偏高. 更细的网格太慢.

<p align="center"><img src="results/fig_flow_gs.png" alt="Genesis, pilot" width="32%"> <img src="results/fig_lift_gs.png" alt="Genesis, lift" width="32%"> <img src="results/fig_drape_gs.png" alt="Genesis, drape" width="32%"></p>

## 3. 引擎的坑

- MJWarp (float32) 的 flex 带膜弹性时 (`elastic2d` 含 stretch), 阻尼比 MuJoCo (float64) 多, 多出的部分随 $Y$, $h$ 和布离世界原点的距离变大. 只开弯曲 (`elastic2d="bend"`) 时没有. 频率不受影响.
- MuJoCo 的 `discrete` 下, 关节阻尼 $c$ 会进入约束的有效质量 ($1/(m + hc)$), 让 edge equality 变硬. 读静止的形状前要去掉阻尼, 再等几秒.
- `mj_setConst` 会把 `qpos` 重置成 `qpos0`. 改了阻尼或质量以后调它, 要在它之后再写回位置.
- MuJoCo 的 `discrete` 在细的 flex 网格上 (2.5 mm 的布) effective-metric 的预条件解不收敛, 只打一个警告. 平衡态不受影响, 每一步的加速度会受影响.
- MuJoCo 的 flexcomp 给每个顶点相同的质量, 边界上的顶点因此多背一倍, 没有材料参数能补. 要在编译以后把 `body_mass` 改成每个顶点周围三角形面积的三分之一.
- MJWarp 的 flex 对圆柱 geom 会生成假接触: 三角形只有一个顶点在圆柱端面上方时, 它的边被算成从侧面穿进了圆柱, 法向水平. 平放在圆台上的布被弹起, 滑下去. 用长方体拼成圆台可以绕开.
- MJWarp 会把一个 flex 和同一个 geom 之间相距 1 mm 以内的接触合并 (`_FLEX_CONTACT_DEDUP_TOLERANCE`), MuJoCo 不合并. soft contact 的刚度随行数增加, 所以 MJWarp 的接触更软. 把这个距离设成 0, 两者逐位相同.
- MJWarp 默认的 Newton 求解器在细网格上报 CUDA 的 shared memory 错误 (稀疏 Cholesky), 模型里没有约束时也一样. 要换成 CG.
- MuJoCo 的 Euler 配 flex 的材料阻尼会发散: 布条带 pilot 的阻尼 ($\zeta$ = 0.05), 在一半稳定上限处就发散. Euler 的 run 都不带材料阻尼.
- Euler 没有数值阻尼, 靠关节阻尼静下来比 `discrete` 慢. 悬垂头 32 个 run 里有 3 个到 60 秒还没满足静止的判据 (悬垂系数 3 秒内仍变 1 到 2×10⁻⁴), 所以 Euler 的悬垂最晚在 20 秒后的第一次读数 (20 或 20.5 秒) 停下 (`discrete` 最慢的 run 是 19.5 秒); 这时 160 个 run 里有 73 个还没满足静止的判据. 拿起在 2.5 mm 网格上 6 秒静不下来.
- MuJoCo 和 MJWarp 的 `discrete` 用共轭梯度解 $M + K$, 最多迭代 `iterations` 次 (默认 100). 在 `dof="trilinear"` 的 flex 上 100 次不够, 只打一个警告, 算出的加速度偏小, 模态变慢: 1 cm 网格的布条在 1 ms 的步长下, 频率只有该有的 0.61 倍. 要把 `iterations` 调大.
- `dof="trilinear"` 的 2D flex 不是由格子插值的一张布, 而是格子表面的皮 (2.4): 平的布编译不过; 垫起以后是两层; 结果随垫起的高度变; 和任何一个几何体最多 50 个接触; MJWarp 算不对它.
- Warp 的 graph capture 只记录, 不执行: 录制的那一段不能算作已经走过的步.
- Genesis 的 `FEM.Cloth` 在 libuipc 里是 StrainLimitingBaraffWitkinShell, 不是 docstring 说的 NeoHookeanShell. `thickness` 是半厚度. 要得到布的面内刚度 $Y$, 得直接在 libuipc 的几何体上设 $\lambda = Y/2$, $\mu = Y/4$.
- Genesis 的 Newton 和 PCG 默认容差会多出很大的阻尼, 远超 backward Euler 自带的. 要用 `velocity_tol` 1e-6 m/s 和 PCG 1e-8.
- Genesis 默认的接触距离 $\hat d$ = 1 cm, 比布还厚, 夹爪夹不住布. 要设成 1 mm.
- 默认的 $\epsilon_v$ = 1 cm/s: 低于这个速度, 摩擦是粘性的, 夹住的布会慢慢滑出. 要设成 0.1 mm/s.
- 布按实际高度放在桌上, 就在 barrier 里面, 第一步就被弹飞. 要从 barrier 外开始.
- libuipc 在 CUDA MPS 下, 一个进程出错, 同一张卡上的所有进程一起死. 不开 MPS.

## 4. 代码

脚本直接运行, 如 `python plots/plot_mjw.py`; 参数见各文件开头. 数据和图在 `results/`, 文献在 `papers/`.

- `theory/`: 理论和参考解, 不跑引擎.
  - `common.py`, `meshes.py`: 布的参数, 三种网格, 读一个阻尼模态的频率和阻尼.
  - `plate_ritz.py`, `strip_theory.py`, `linear.py`, `bend_form.py`: 布条. 连续体的模态; MuJoCo 网格自己的模态给出 $S(\Delta x)$ (等质量或按面积分配质量), backward Euler 或 symplectic Euler 给出 $T(h)$; trilinear 的格子自己的模态给出它的 $D^\star$ 和步长上限; MuJoCo 弯曲能量的二次型; 一个 flex 的最高频率 (Euler 的稳定上限).
  - `genesis_ipc_linear.py`, `genesis_pbd_theory.py`: Genesis 的 FEM cloth 和 PBD cloth, 在平铺状态附近线性化.
  - `rag.py`: 拿起和悬垂共用的布, 夹爪和圆台; 抬起的面积和悬垂系数怎么读; heavy elastica.
  - `genesis_ipc_statics.py`, `mujoco_statics.py`, `mujoco_rows.py`: 拿起在同一网格上的静力解, Genesis 的和 MuJoCo 的; MuJoCo 软约束静止时的力.
- `engines/`: 两个引擎里的模型.
  - `mjcloth.py`, `mjwarp.py`: MuJoCo 的 flex, 普通的或 `dof="trilinear"` 的; 同一套调用在 MuJoCo (float64) 或 MJWarp (float32) 上走步.
  - `strip.py`, `hang.py`: MuJoCo 里的布条和挂着的布.
  - `genesis_ipc_cloth.py`, `genesis_pbd_cloth.py`: Genesis 的 FEM cloth (IPC coupler) 和 PBD cloth.
  - `genesis_static.py`: Genesis 里的拿起和悬垂, 直接运行就出一个 run; `--video` 留下每一步的位置.
- `runs/`: 跑引擎, 结果写进 `results/`.
  - `run_flow.py`, `peirce.py`, `mjw_strip.py`, `mjw_hang.py`: Pilot 在 MuJoCo 里. 布条和挂着的布 (CPU); Peirce 悬臂; 四种 MuJoCo 方法的布条 (MJWarp 或 MuJoCo), $\tau^\star$ 和 inertiabox$^\star$ (MJWarp).
  - `genesis_ipc_strip.py`, `genesis_ipc_hang.py`, `genesis_ipc_checks.py`: Pilot 在 Genesis 的 FEM cloth 里, 和它的设置的检查.
  - `genesis_pbd_strip.py`, `genesis_pbd_hang.py`: Pilot 在 Genesis 的 PBD cloth 里 (第 1 节说为什么不用它).
  - `mjw_lift.py`, `run_genesis.py`: 拿起在 MuJoCo 里 (CPU 或 MJWarp; 弹性膜, edge equality, Euler); Genesis 的拿起和悬垂, 一次跑完 (`compare` 同上).
  - `mj_drape.py`: 悬垂在 MuJoCo (float64) 里 (弹性膜, edge equality, Euler); `compare` 跑每个网格重整化和不重整化的两组摆放.
  - `lattice_checks.py`: 第 2.2, 2.4 和第 3 节里关于 Euler 和 trilinear 的各条说法的检查, 结果在 `results/checks/`.
  - `swing.py`: 精度和速度.
  - `video_pilot.py`, `video_mj.py`: 视频用的 run. Pilot (两个引擎); 拿起和悬垂 (MuJoCo).
- `plots/`: 图和表.
  - `plot_genesis.py`: `fig_flow_gs`, `fig_lift_gs`.
  - `plot_mjw.py`: `fig_flow_mjw_*`, `fig_lift_mjw_*`.
  - `plot_drape.py`: `fig_drape_gs`, `fig_drape_mj_*`.
  - `plot_speed_accuracy.py`: `fig_speed_accuracy`.
  - `video.py`: `video_pilot.mp4`, `video_lift.mp4`, `video_drape.mp4`, 每个实验一个, 三种方法并排.
  - `genesis_ipc_tables.py`, `genesis_pbd_summary.py`: NOTES 里 Genesis 两种布的表.

