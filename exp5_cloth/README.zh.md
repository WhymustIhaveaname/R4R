# 实验 5: 抹布

机器人用抹布擦桌子, 把它拿起来放到别处, 或者抖开它. 仿真要做到两件事:

1. 动力学对: 布的摆动, 垂坠和落定.
2. 和手, 桌子的接触对: 布是留在手里或掌下, 还是滑走; 手腕受多大的力.

布有两个离散化: 时间步长 $h$ 和网格尺寸 $\Delta x$. 每个有效参数都随 $h$ 和 $\Delta x$ 两者变化. 比较两个引擎: MuJoCo 4.0.0 (用 MJWarp 跑, float32) 和 Genesis 1.5.0 (libuipc 0.0.30), 都在 AWS 的 L40S 上跑.

三个数值实验, 都有重力, 布由手或夹爪按手的轨迹带动, 各对应真实数据. 数值实验只和参考解比: 解析解, 或者 MJWarp 在细网格上的收敛解, 后者的计算时间不超过模拟时间的 1000 倍.

| 数值实验 | 对应的真实数据 |
|---|---|
| **抖**: Coltraro 的聚酯布 (0.58×0.42 m, 0.104 kg/m²) 挂在衣架上快速抖动, 两个上角跟着实测的轨迹走, 14 s. 运动是混沌的, 只比收敛的统计量 (下边缘的 RMS 速度, 摆动的频谱), 逐点只比开头几秒. | **Coltraro**: Coltraro et al. (IJRR 2025) 用 OptiTrack 以 120 Hz 记录了 64 次布的悬挂抖动和扭转, 四种布料各有实测的面密度, 悬垂系数, 摩擦系数和伸长率. |
| **拿起, 搬运, 放下**: 30×30 cm, 0.2 kg/m² 的洗碗布平铺在桌上. 夹爪以 2 N 夹住一角, 提起 45 cm, 平移 30 cm, 边下降边前移把布铺回桌面, 松开, 9 s. 参考: 提起时是 heavy elastica, 夹持的上限是 Coulomb 的 $T \le 2\mu N$, 铺好的形状取收敛解. | **夹持和铺放**: Donaire et al. (RA-L 2020) 在夹住的毛巾下逐级加砝码, 给出保持 20 s 的最大负载和更重时的滑脱时间. Herz and Kyosev (2024) 给出 16 种布料在硅胶夹爪中的最大保持力, 以及它们和硅胶的摩擦系数. Coltraro 的 16 次铺放, 分光滑桌面和桌布两种. |
| **擦桌子**: 40×40 cm 的布折成四折 (20×20 cm) 放在桌上. 一只手以 5 N 按住它, 来回擦两趟 ±10 cm (周期 4 s), 再画一个半径 5 cm 的圆, 抬手, 12.1 s. 参考是 Coulomb: 手对布的摩擦大于桌子的, 布就跟着手走, 拉力是 $\mu_\mathrm{table}(N + mg)$. 四层目前用一张单层布代替, 质量和弯曲刚度各乘 4. | **摩擦系数**: 布在桌面上 (Petrik et al. 2016; Truncytė 2006), 在硅胶上 (Herz and Kyosev 2024), 布和布之间 (Sülar 2013). 没有公开数据记录用抹布擦桌子时的力. |

## 1. 模拟方法

| 方法 | 拉伸 | 弯曲 | 时间积分 | 阻尼 | 空气阻力 | 与刚体的接触 | 抖 | 拿放 | 擦 |
|---|---|---|---|---|---|---|---|---|---|
| MJWarp flex, `discrete` | Saint Venant-Kirchhoff, 线性三角形 | quadratic cotangent bending (Wardetzky, Bergou), 带 Garg 对弯曲静止形状的修正 | backward Euler (线性化) | $\beta K$ | 每个顶点一个 inertia box 的流体力 | soft contact (`solref`, `solimp`); 平面对每个顶点一个, 其它几何体对每个三角形 |  |  |  |
| MJWarp flex, Euler | 同上 | 同上 | symplectic Euler | $\beta K$, 显式 | 同上 | 同上 |  |  |  |
| MJWarp flex, edge equality | 每条边一个长度等式约束 (soft, `solref`) | 同上 | backward Euler (线性化) | $\beta K$, 约束自带 `solref` 的阻尼 | 同上 | 同上 |  |  |  |
| MJWarp flex, `dof="trilinear"` | 同第一行, 算在细网格上; 自由度只在背景格子 (`cellcount`) 的节点上, 细网格的顶点由三线性插值得到 | 同第一行, 算在插值出的细网格上 | backward Euler (线性化) | $\beta K$ | 同上 | 同上; MJWarp 不支持插值 flex 的 self-collision |  |  |  |
| Genesis FEM cloth, IPC coupler (libuipc) | StrainLimitingBaraffWitkinShell, 线性三角形 | discrete shell 的铰链能量 | backward Euler (Newton) | 没有参数, 只有 backward Euler 自带的 | 没有 | IPC 的 log barrier, 带摩擦; 刚体按 ABD 进入 |  |  |  |
| Genesis PBD cloth | 沿边的距离约束, 每步 4 次 Jacobi 投影 | Müller 的二面角约束, 静止时是平的, 每步 1 次 | 先按速度预测位置, 再投影约束 | 没有参数 | 每个粒子 $c\lvert v\rvert v$ | legacy coupler, 沿 SDF 把粒子推出, 没有摩擦 |  | ✗ | ✗ |

MJWarp 的四种方法都在三种网格上跑: `grid` (每个四边形沿同一条对角线切开), 交替对角线, 非结构网格. 三种网格的弯曲能量形式不同, `grid` 还把弯曲和扭转耦合在一起; 这是 $\Delta x$ 带来的 flow, 要测, 不是不用的理由.

没用的:

- MuJoCo 的 `ipc` flag: 布和固定在世界上的几何体 (比如桌子) 之间没有摩擦.
- MuJoCo 的 `dof="quadratic"`: MJWarp 不支持.
- Genesis 的其它求解器 (FEM 的四面体, MPM, PBD 的四面体, SPH) 都是体积或流体方法, 布只能做成一层 1 mm 厚的四面体或粒子. Genesis 专门给布的材料只有上表的两种.
  - 线性四面体又薄又宽时弯曲会 shear locking, 偏硬; 要避免, 面内尺寸得缩到和厚度相当, 30×30 cm 的布就要 10⁵ 到 10⁶ 个单元.
  - 布的 $E = Y/t \approx$ 1 MPa, $\rho = \rho_A/t \approx$ 200 kg/m³, 波速约 70 m/s; explicit 的步长要小于 1 mm 的厚度除以波速, 约 14 µs.
  - MPM 的格子要比 1 mm 的布厚更小, 0.3 m 见方的空间就要 10⁸ 量级的格子.
