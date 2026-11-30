# Experiment 5: cloth, rag, towel (notes, 2026-11-28)

Versions: MuJoCo 4.0.0 and Genesis 1.5.0 (libuipc 0.0.30), as in experiment 4; MuJoCo 3.1.0 only to reproduce Blanco-Mulero's fit. Every external fact below was checked on 2026-11-28 in the downloaded paper, data or source; where a value is our own reading or calculation, it says so.

## Goal

A robot handles a rag: wipes a surface with it, picks it up and puts it down, folds it, wrings it, spreads it, hangs it. Two things matter.

1. Dynamics: the rag swings, drapes and settles. How do its effective parameters flow with the time step $h$ and the mesh size $\Delta x$?
2. Contact with the hand and the table: the hand presses, pinches, lifts, drags. Whether the rag stays in the hand or under the palm, and the force at the wrist, decide what a policy learns. If they change with $h$ and $\Delta x$, a policy trained at one resolution acts differently at another.

## Plan (2026-11-29)

Three experiments, each a task done with a rag, with gravity, the rag moved by a hand along a hand's path (`scenes.py`; videos over each loss window in `results/video_exp{1,2,3}_*.mp4`, `render_scenes.py`). Each runs the steps of experiment 4: 0, the flow of the effective parameters on the $(h, \Delta x)$ grid against a reference; 1, the valid range of each parameter from the literature; 2, fit to public data, measured forces where they exist, tracked positions otherwise. The tests run before this plan (Findings, 2026-11-28) gave the mechanisms each experiment checks.

1. Shake, 14 s. Coltraro's polyester A2 (0.58 × 0.42 m, 0.104 kg/m²) on its hanger, shaken fast, the two upper corners following the tracked markers.
   - Reference: a converged run within 1000 times the simulated time. The motion is chaotic, so it is compared by statistics that converge (the bottom edge's RMS speed, the swing's spectrum), and marker by marker only over the first seconds.
   - Flows to measure: the swing modes' numerical damping, $\omega h/2$, which neither MuJoCo's $\beta$ nor libuipc can remove; the mass lumping (first order with MuJoCo's equal masses, second with libuipc's); the stretch of edge equalities ($\propto \Delta x^{-2}$, counterterm `solref` $\propto \Delta x$) and of PBD ($\propto \Delta x^{-2} h^2$); the air drag per vertex (counterterm `inertiabox` $\propto \Delta x$).
   - Public data: Coltraro's 64 free-hanging takes, four fabrics with measured density, drape, friction and elasticity (External data). Step 2: fit $D^\star$, $Y^\star$, the damping and the drag to every marker, inside the valid ranges; then the R4R test on the $(h, \Delta x)$ grid.
2. Pick up, carry and lay down, 9 s. A 30 × 30 cm dish cloth (0.2 kg/m², 18 g) flat on a table is pinched at a corner by two 3.2 cm jaws squeezing 2 N, lifted 45 cm, carried 30 cm, lowered while moving on 42 cm so that it lies down along its length, and let go.
   - References: the lift's pin force, the heavy elastica ($\rho_A g W z$ above three bending lengths, a correction below); the grip, Coulomb's $T \le 2\mu N$; the swing in the air, the hanging modes; the laid shape, the converged run.
   - Flows to measure: MuJoCo's default contact lets a 1 N pinch go through a light cloth; with $\tau = 2h$ the squeeze penetrates $\propto h^2(1-d)/d$ and the cloth creeps $\propto h(1-d)/d$ out of the grip below $2\mu N$, counterterm `impratio` $\propto h$; libuipc creeps at $\epsilon_v(1 - \sqrt{1 - T/2\mu N})$, free of $h$ and $\Delta x$, and floats the pad at a gap set by $\hat d$ and its stiffness clamp.
   - Public data: Donaire et al. 2020, a towel held in a gripper under added loads, the load it holds for 20 s and the times to slip above it; Herz and Kyosev 2024, the holding force of 16 fabrics in one silicone gripper against their friction on it; Coltraro's 16 lays from two corners onto a polished table and a tablecloth, for the laying and the table's friction.
3. Wipe, 12.1 s. A 40 × 40 cm rag folded in four (20 × 20 cm) lies on a table; a hand (`hand_mesh.py`: MakeHuman's CC0 hand in a light grip, rigid, resting on the heel, the thumb's base and four fingertips) presses it with 5 N, strokes $\pm$10 cm twice (4 s a stroke, up to 16 cm/s), draws a circle of radius 5 cm and lifts.
   - The four layers are one sheet for now, of the stack's thickness (4 mm), four times a layer's density and bending stiffness; it misses the layers slipping on one another. The real fold costs too much in MuJoCo (Findings, 2026-11-29).
   - Reference, Coulomb: the rag moves with the hand if the hand's friction on it exceeds the table's; while it slides the pull is $\mu_\mathrm{table}(N + mg)$ (1.59 N); at each reversal it sticks.
   - Flows to measure: the creep under the hand (the rag slips back a little every stroke, $\propto h(1-d)/d$ in MuJoCo, $\propto \epsilon_v$ in libuipc); the table's friction, viscous below a crossover speed in both engines ($v_c$ in MuJoCo, $\epsilon_v$ in libuipc); the squeeze; how the rag bunches at the hand's leading edge, with $D^\star$ and $\Delta x$.
   - Public data with forces: the friction coefficients of fabrics on tables (Petrik et al. 2016, Truncytė 2006), on silicone (Herz and Kyosev 2024) and on themselves between the folded layers (Sülar 2013). No public data records the forces of wiping with a rag (External data, checked); the test is that the simulation gives Coulomb's pull with those coefficients at wiping speeds, at every $(h, \Delta x)$.

Engines (README's table), all on AWS's L40S:

- MuJoCo 4.0.0 through MJWarp 4.0.0 (float32): flex with `discrete`; with Euler; with edge equalities for the stretch; with `dof="trilinear"` (`cellcount`). Each on three meshes, `grid`, alternating diagonals and unstructured: their bending forms differ and `grid` couples bending to twist, a flow of $\Delta x$ to measure. MJWarp has no `dof="quadratic"` and no self-collision of interpolated flexes.
- Genesis 1.5.0: the FEM cloth through libuipc (IPC coupler) in all three; the PBD cloth in experiment 1 only, its coupling to rigid bodies having no friction. Genesis's other solvers model volumes: a cloth would be one layer of 1 mm tetrahedra or particles (Findings, 2026-11-29).

Valid ranges (step 1): the cloths of step 2 come with their own measurements (Coltraro's density, drape ratio, friction and elasticity; the Household Cloth Object Set's masses and drape ratios). $\rho_A$ is weighed, so it is fixed. $D$ from the drape ratio by simulating the same drape procedure, $Y$ from the elasticity under 0.5 kg, $\mu$ from the incline, each widened by the scatter of cotton, linen and terry in textile testing (below). A fit is good if it lands inside these ranges; what is left after the best fit is reported.

## External data (checked 2026-11-28)

### Dynamics

- Coltraro, Borràs, Alberich-Carramiñana and Torras, Tracking cloth deformation: a novel dataset for closing the sim-to-real gap for robotic cloth manipulation learning, IJRR 44(9):1431 (2025). Local: `/data/datasets/coltraro2025_cloth_mocap/tracking_dataset/` (unpacked). License: CC BY-NC-SA 4.0 in the zip's License.txt; Zenodo says CC BY-SA 4.0.
  - 120 CSV files of OptiTrack markers, 120 Hz, in metres. 20 markers on an A2 cloth (0.42 × 0.594 m), 12 on an A3 (0.297 × 0.420 m), spaced equally.
  - Free hanging (64): shake or twist, slow or fast, held by two upper corners with a hanger or by hand, about 15 s. Twist speeds 0.08 to 0.31 m/s (Table 1).
  - Laid on a table (16, A2): from two corners about 10 cm up, partly or fully, on a polished table (low friction) or on a tablecloth (high friction), about 5 s.
  - Hit by a 75 cm stick (4, A2), about 40 s. Self-collisions (36, A2), about 7 s.
  - Y is up. Markers 1 to 5 are the top row of an A2 cloth (4 rows of 5), 1 to 4 of an A3 (3 rows of 4); the upper corners are 1 and 5 (A2), 1 and 4 (A3).
  - Gaps, our count: 0.3 % of the values in the free hanging, 0.8 % in the lays, 0.1 % in the self-collisions, 19 % in the hitting (48 % in denim). The upper corners have no gap in the free hanging and the self-collisions; in the lays at most 28 frames, except 230 frames of corner 5 in cotton, full lay, low friction; in the hitting up to 441 frames.
  - Fabrics (Fig. 1, measured by the method of Garcia-Camacho et al. 2024): density in kg/m², drape stiffness in %, friction, elasticity (short, long, diagonal):
    - polyester 0.1042, 7.6, 0.48, (3.3, 3.5, 11.3 %)
    - stiff cotton 0.3046, 43.7, 0.68, (0.8, 0.6, 1.0 %)
    - wool 0.1804, 12.9, 0.59, (5.0, 2.4, 9.6 %)
    - denim 0.3046, 20.3, 0.8, (10.0, 3.8, 11.3 %)
- Blanco-Mulero, Barbany, Alcan, Colomé, Torras and Kyrki, Benchmarking the sim-to-real gap in cloth manipulation, RA-L 9(3):2981 (2024), arXiv 2310.09543. Data: Zenodo 13823986, CC BY 4.0, unpacked in `/data/datasets/cloth_sim2real_benchmark/data/`. Code: `/data/datasets/cloth_sim2real_benchmark/code/` (GPL-3.0, commit 178a9b9, not run).
  - Only point clouds: 4950 `.ply` files (float64 xyz in metres, RGB), 16k to 92k points each, 30 fps. No robot poses, no gripper state, no forces.
  - Three rags of 0.5 × 0.7 m, called cotton, linen and chequered in the data. The paper's "towel rag" is the cotton rag, by elimination.
  - Two motions by two Frankas holding two corners of a 0.5 m edge: dynamic (3 trials each, 130 frames, 4.3 s) and quasi-static, lowered onto a table and dragged (3 trials each, 420 frames, 14 s).
  - The end-effector paths exist only as the quintic via-points in `manipulation_utils.py`. The frame of first contact with the table is in `bcm/utils.py` (dynamic: 89 to 99).
  - Their MuJoCo model (`bcm/assets/mujoco3_cloth.xml`): MuJoCo 3.1, flexcomp from `rag.obj` (402 vertices, 0.50 × 0.63 m), radius 0.01, edge equalities, `mujoco.elasticity.shell` plugin, `implicitfast`, $h$ = 10 ms, `viscosity` 0.3. Each corner is one vertex welded to a mocap body: no contact grasp.
  - Fitted per cloth and motion on trial 0 (`bcm/conf/envs/mujoco3.yaml`): mass 2.29 to 4.75 kg (dynamic) and 8.23 to 11.68 kg (quasi-static), against 0.05 to 0.08 kg real; Young's modulus 1.08e4 to 8.52e4 Pa. The two motions of one cloth get different parameters. The search space notes that the real mass "does not stabilise" and that GPa moduli "don't work at all".
  - `viscosity` 0.3 is fixed, not fitted (`density` 0), about 17,000 times that of air. Through the per-vertex fluid model it drags the 402 vertices with 11.4 N at 1 m/s, the same in 3.1.0 and 4.0.0. That is a damping rate of 140 to 230 /s for the real 0.05 to 0.08 kg, and 1.0 to 5.0 /s for the fitted 2.29 to 11.68 kg (measured 2026-11-28). This may be why the fitted masses are so large.
  - At 10 Hz MuJoCo diverged (Chamfer 235 m); at 100 and 1000 Hz, 0.083 and 0.087 m (our reading of the vector Fig. 5c). Section IV-C: "keeping the same fine-tuned simulation parameters as in Section IV-B".
  - Their code pins `mujoco==3.1.0` (`bcm.yml`). MuJoCo 4.0.0 cannot run the model unchanged: the shell plugin was removed in 3.3.3 (changelog, commit 7edbdd0a), and since 3.13.0 flex elasticity under `implicit` or `implicitfast` raises an error. MuJoCo 3.1.0 installs with uv on Python 3.11 and runs the plugin (checked 2026-11-28).
  - On `rag.obj`, 4.0.0's `elastic2d="bend"` with the changelog's migration $E' = \tfrac34(1-\nu)E$ gives the bending energy of 3.1.0's plugin to within 2 % for a cylinder at $\varphi$ = 0°, 45° and 90°. On this mesh the energy at 45° is 1.2 times that at 90°.
- Household Cloth Object Set: Garcia-Camacho, Borràs, Calli, Norton and Alenyà, RA-L 7(3):5866 (2022), arXiv 2111.01527. Local: `/data/datasets/household_cloth_object_set/`. Table II: towel rag 0.05 kg, linen rag 0.05 kg, chequered rag 0.08 kg (three of them), all 0.5 × 0.7 m. No fibre composition and no product names are given.
- Drape ratios of these rags (`TextileCharacterization_repo/code/results/HCOS/HCOS_stiffness_data.csv`, no license file): towel 21.4 %, linen 16.2 %, chequered 15.5 %, folded to 35 × 50 cm on a 21 cm disc. Their friction and elasticity are published only as the range of the whole set.

### Material, from textile testing

Bending rigidity in µN·m per unit width (1 gf·cm²/cm = 98.07 µN·m; 1 mg·cm = 0.0981 µN·m).

- Plain cotton:
  - $\rho_A$ 69 to 200 g/m² (Fabric-101; Clyde et al. 2017, poplin 103.6; Utkun 2021; Kan 2013; Herz and Kyosev 2024). Thickness 0.18 to 0.98 mm, depending on the pressure.
  - KES B 0.022 to 0.125 gf·cm²/cm, 2.2 to 12 µN·m (Utkun 2021 Table 7; Kan 2013). Cantilever 4.8 to 9.6 µN·m (Szymańska 2025; Tania 2021, our conversion).
  - Cusick drape 45 to 55 % (Özdil 2014).
- Linen: $\rho_A$ 117 to 240 g/m² (Fabric-101; Ukey 2023; Vasile 2024; Truncytė 2006). Cusick 76 to 82 % (Ukey 2023). No open KES B or cantilever value found.
- Cotton terry: $\rho_A$ 318 to 626 g/m², thickness 2.6 to 6.8 mm (Krasteva 2015). Cantilever 7.0 to 20.5 µN·m, the mean of warp and weft (Krasteva Table 5; warp alone 6.9 to 28.8); 1.9 to 2.9 µN·m (Mutlu Ala 2017). The two disagree 3 to 7 times.
- Datasets of fitted parameters, downloaded:
  - Wang, O'Brien and Ramamoorthi 2011: 10 fabrics, none plain cotton, linen or terry. `/data/datasets/wang2011_cloth_measurements/`, academic license. The fitted tables are ARCSim 0.2.1's `materials/*.json`, in `/data/datasets/arcsim_0.2.1_materials/`.
  - Feng et al. 2022: 618 fabrics, density and bending, no names. `/data/datasets/feng2022_drape_tester_618fabrics/`.
  - Fabric-101, Gong et al. 2026: 103 fabrics, including plain cotton C01 and C14, linen L01 and L04, terry E-KN06; raw curves; the units of its fitted parameters are not stated; CC BY-NC 4.0. `/data/datasets/fabric101_gong2026/repo`.
  - Bouman et al. 2013: 30 fabrics hanging in a fan's wind, with lab-measured bending and areal density. `/data/datasets/bouman2013_mit_fabric_properties/`.
- Hysteresis: Miguel et al. 2013 (cotton warp, Dahl-type internal friction). Damping of a freely swinging cotton, linen or terry: not found.
- Air: Wilk and Skuta 2009, small flags in a wind tunnel at 4.3 to 13.4 m/s, $c_x$ 0.13 to 0.55, falling with the speed.

### Friction

- Fabric on silicone gripper pads: static 0.86 to 1.28 for 16 fabrics; plain cotton 0.95 to 1.19, plain linen 0.91 (Herz and Kyosev 2024 Table 2, sled at 100 mm/min).
- Plain cotton on itself: static 0.74 to 1.14, kinetic 0.39 to 0.70 (Sülar 2013 Table 4).
- On a table: cotton twill on glass 0.27 and PMMA 0.21, linen on glass 0.31 and PMMA 0.15, dynamic (Truncytė 2006 Table 2); two towels on a melamine-faced chipboard table 0.28 and 0.24, and on a rough tablecloth 1.23 and 1.20, static (Petrik 2016 Table III).
- Terry on terry: static 0.33 to 0.51, dynamic 0.86 to 1.02, as printed (Krasteva 2015 Table 4).

### Contact with a gripper

- Donaire, Borràs, Alenyà and Torras, A versatile gripper for cloth manipulation, RA-L 5(4):6520 (2020), Table II. A hand-held gripper, Dynamixel in position control; a bag clamped 15 cm from the edge, loaded in steps from 7.5 to 250 g, held 20 s, 3 trials. With friction on, a 60 g towel held up to +147.5 g, then slipped after 10.66 s (+185 g) and 1.33 s (+202 g), and at once at +250 g. The clamping force is not given.
- Herz and Kyosev, CDATP 5(2):222 (2024), Table 2: a pneumatic Schmalz OFG silicone finger gripper, 100 mm discs of 16 fabrics, the largest force before the first slip, 1.71 to 2.87 N. The clamping force is not given.
- Lee, Chen, Chen and Rojas, G.O.G., RA-L 9(3):2415 (2024), arXiv 2401.10702: a garment edge in a jig, pulled out by a UR5 through a Robotiq FT 300; peak force before failure, capped at 30 N. Read from the bar chart: 9.5 to 27 N for five garments, single edge, high-friction mode. No $N$, speed or time series.
- FabricBench, arXiv 2611.31577: grasp, hold and release criteria, and a creep law $v = \epsilon(1 - \sqrt{1-\rho})$ in its solver. Code not released (2026-11-28). No comparison with real forces.

### Checked and not usable

- Forces in cloth datasets: the ICRA 2024 Cloth Competition (Zenodo 14621179, 83 GB) and RGBench (HF, 6.7 GB) record no force; RH20T's cloth wiping presses down, it does not drag. The force-time curve of a cloth lifted off a table exists only for a pneumatic gripper, whose air flow dominates (Mykhailyshyn 2025).
- Runia et al. 2020, real flags in wind: the fabric's properties are unknown ("the cloth's internal parameters are unknown").
- Miguel et al. 2012 and Clyde et al. 2017: their measured curves are not released.

## Methods

### MuJoCo 4.0.0 (installed package and source at tag 4.0.0, commit ac60eae, in `/data/src/mujoco-4.0.0`)

- Bending (`elastic2d` bend or both) is the quadratic cotangent bending of Wardetzky and Bergou, with Garg's correction for a curved rest shape (`user_flexcomp.cc`, `engine_passive.c`). Per interior edge a constant 4 × 4 stencil $D\cos\bar\theta_e/(A_1 + A_2)\, c\,c^\mathsf{T}$, $D = Et^3/12(1-\nu^2)$. Its Hessian is constant.
- Stretching is Saint Venant-Kirchhoff on the triangles, through squared edge lengths, with $\mu$ and the plane-stress $\lambda^\ast = E\nu/(1-\nu^2)$. 4.0 fixed both constants.
- `type="grid"` cuts every quad along the same diagonal. Other meshes: `type="mesh"`, `gmsh` or `direct`.
- Every flexcomp vertex has mass `mass`/N and an inertia box of side 2 × `inertiabox`, independent of `radius`. Fluid forces act on these vertex bodies (`mj_fluid`, `mj_inertiaBoxFluidModel`).
- Flex-geom contacts: a plane gets one per vertex; other geoms one per triangle and geom pair (sphere 1, capsule up to 5, box up to 50, mesh, cylinder and ellipsoid 1). Contacts at shared vertices are not merged. Default flex condim 3, friction 1, radius 5 mm.
- Under `discrete`, refsafe bounds a contact's stiffness by $K \le 1/(h^2 d)$ (and changes $B$). Friction rows have $K = 0$; their $B = 2/(d_w \tau)$, with $\tau$ from `solreffriction` or `solref`. The regularizer uses $\hat A$ from `body_invweight0`, $1/m$ for a vertex; the friction rows divide it by `impratio`.
- The creep formula of 0b was checked against a ball on a slide joint to 7 digits, for Euler, implicitfast and `discrete` (2026-11-28).
- The `ipc` flag (experimental, `discrete` only, 2D flex): continuous collision detection, so a flex cannot tunnel. It solves flex with flex, self-contact, and flex with geoms welded to the world, all frictionless. Moving bodies, such as a gripper, keep the usual contacts with friction. Gap 1 mm, band 3 mm, tolerance 0.05 m/s, fixed in `engine_ipc.c`.
- Flex elasticity needs `discrete` or Euler: since 3.13.0, `implicit` and `implicitfast` raise an error (changelog). Blanco-Mulero's model ran under `implicitfast` in 3.1.0. 4.0 also changed the 2D elastic constants (changelog, commit 7ba52b533): bending used $\tfrac34(1-\nu)D$ before.

### Genesis 1.5.0 (installed source) and libuipc v0.0.30 (`/data/src/libuipc`, commit 6c288d9)

- PBD cloth (`gs.materials.PBD.Cloth`): remeshed isotropically to `particle_size` (1 cm by default); equal particle masses. Each substep: 4 Jacobi stretch iterations, 1 bending iteration (Müller's dihedral constraint, flat at rest), then collision. No multiplier is kept, as experiment 4 found. Collision with rigid bodies pushes particles out along the SDF with no friction ("friction left out", `legacy_coupler.py`).
- FEM cloth (`gs.materials.FEM.Cloth`) through the IPC coupler, GPU only:
  - libuipc's StrainLimitingBaraffWitkinShell, not neo-Hookean (Genesis's docstring says NeoHookeanShell). `thickness` is the half thickness $r$, so $\rho_A = 2\rho r$.
  - Its stretch energy is $A_0 K_s[(|F_a| - 1)^2 + \eta \max(|F_a| - 1, 0)^3]$ and the same in $b$, with $K_s = 2rE/(1-\nu^2)$ and no factor 1/2: the membrane stiffness is $Y = 2K_s$. $\eta$ = 100 by default. The shear $E/(2(1+\nu))$ carries no thickness. Genesis rejects $\nu = 0$. For a physical $Y$: $E = Y(1-\nu^2)/(4r)$ (`strain_limiting_baraff_witkin.cpp`, `strain_limiting_baraff_witkin_shell_2d.h`).
  - `bending_stiffness` goes to libuipc as $\kappa$ of a hinge energy $\kappa\,3L_0^2\theta^2/(A_1 + A_2)$ per interior edge, stored as given; $\kappa = D/2$ appears only in libuipc's (E, nu, thickness) overload (`discrete_shell_bending.cpp`). On a flat sheet that $\kappa$ is not $D/2$: see Findings.
  - Defaults: $\hat d$ = 0.01 m, $\epsilon_v$ = 0.01 m/s, `contact_resistance` 1e9. libuipc clamps the contact stiffness to $[\kappa_{lb}, 100\kappa_{lb}]$, where $\kappa_{lb}$ grows with the mean vertex mass and as $1/h^2$, and depends on the scene size and $\hat d$ (`global_contact_manager.cu`). In one test scene, 1e9 became about 2e4 at $h$ = 10 ms and 2e6 at 1 ms. The warning is hidden by Genesis's log level.
  - Rigid bodies enter as ABD, with friction, so fingers can pinch the cloth. No air drag. Genesis passes no fixed vertex and no initial velocity to libuipc; written into libuipc's geometry before the world starts, both work.
  - Masses lumped by area, $\rho_A \sum A/3$: a boundary vertex carries half, a corner a sixth or less.
  - bdf1 (backward Euler), Newton to $\max|\Delta x| \le$ `velocity_tol` $\cdot h$. The default tolerances (PCG 1e-3, one Newton step) damp small motions far beyond backward Euler ($\zeta$ = 0.45 instead of 0.0015 on the strip at 1 ms); 1e-6 m/s and PCG 1e-8 fix it.

## Findings (2026-11-28: tests run before the plan above)

Bending and swing modes in MuJoCo 4.0.0 (`strip.py`, `hang.py`, `peirce.py`, `shake.py`, `run_flow.py`, `plot_flow.py`; data in `results/flow_mj/`, `results/shake_mj/`):

- Bending energy, from MuJoCo's own forces on uniform curvatures (`bend_form.py`). As a quadratic form in $(w_{xx}, w_{yy}, w_{xy}) = (a, c, b)$, in units of $D/2$: `grid` $a^2 + c^2 + 6b^2 + 2ab + 2bc$; alternating diagonals $a^2 + c^2 + 4b^2$; the unstructured mesh about $1.1(a^2 + c^2) + 3.1b^2 - 0.7ac$. Kirchhoff's is $a^2 + c^2 + 2(1-\nu)b^2 + 2\nu ac$. MuJoCo ignores $\nu$ except through $D$; it puts too much energy in twist on every mesh, and couples bending to twist on `grid`.
- The clamped strip's first mode (10 × 4 cm, $\nu = 0$, $\zeta = 0.05$, `discrete`, $\beta K$): $D^\star/D = S(\Delta x)\,T(h)$. The fitted $D^\star$ and $\zeta^\star$ match $S$ from the mesh's own linear modes times backward Euler's $T(h)$ to 5e-5 at all 120 points, on every mesh and in both arms. Fifteen with edge equalities first stalled: the constraints add noise of 1e-5 to the measured mode, which spoils a finite-difference Jacobian; started at the theory with a larger step they converge. Under Euler the $\beta K$ damping is explicit and stable only at tiny steps: 4 of 24 points ran (2 cm cells, $h \le$ 1 ms), with $D^\star = S$ to 1e-4.
  - $S$ is large and converges slowly: 2.0, 1.57, 1.37, 1.28, 1.23 at 20, 10, 5, 2.5, 1.25 mm on `grid` (towards 1.19, the strip with `grid`'s energy form); alternating 1.94 to 1.26; unstructured 1.58 to 1.03. The beam's own shape gives a Rayleigh quotient within $1 + O(\Delta x)$; the mesh's mode is softer because the operator leaves mesh-scale residuals (a checkerboard on the alternating mesh, a twist on `grid`).
  - $T(h) - 1 < 0.3\,\%$ for $h \le 20$ ms (the mode is at 0.32 Hz). Time enters through the damping only: $\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$.
  - With mode 1's $D^\star, \beta^\star$, mode 2 is 1.5 % low at 5 ms and 3 % at 20 ms: one $\beta K$ cannot fix two modes once $h$ grows.
  - Under `discrete` with `elastic2d` stretch, a strip this light does not move: the effective-metric solve returns zero acceleration when $|q_\mathrm{frc,smooth}|^2 < 10^{-15}$ (`mjMINVAL`, `mj_effSolve` in `engine_metric.c`). The strip runs multiply $\rho_A$, $D$ and $Y$ by 1e4, which leaves the motion unchanged. With gravity the force is never that small.
- Peirce's cantilever at 41.5° (`peirce.py`, elastic membrane): the large static deflection needs $D^\star/D$ = 1.66, 1.38, 1.25 on `grid` at 5, 2.5, 1.25 mm (alternating 1.56, 1.38, 1.30; unstructured 1.40, 1.33, 1.17); the same strip's linear mode gives 1.82, 1.46, 1.30 (alternating 1.82, 1.48, 1.34; unstructured 1.66, 1.56, 1.25). The linear $D^\star$ is 3 to 16 % too stiff for the large deflection, the gap shrinking as the mesh refines. With edge equalities instead the strip stretches under its own weight, 9, 19, 38 % at 5, 2.5, 1.25 mm (default `solref`), and a fitted $D^\star$ absorbs the stretch.
- The hanging sheet's first swing mode (40 × 20 cm, top edge clamped, no bending):
  - Elastic membrane (`stretch`): $\omega/\omega_0$ = 0.954, 0.980, 0.991, 0.995 at 8, 4, 2, 1 cm, from the equal vertex masses; no material parameter enters this mode, so no material counterterm exists. $\zeta = \omega h/2$ to within 1e-3 at every $\Delta x$: backward Euler's own damping. $\beta$ does not touch it (0.0267 at $\beta = 0$, 0.0274 at $\beta$ = 0.01 s): the damping acts on the stretching rate, not on the tension's geometric stiffness. Bhat et al.'s damping that "could not be eliminated" is this.
  - Edge equalities (`chain`): no numerical damping ($|\zeta| < 10^{-3}$ up to 10 ms), but the soft constraints stretch under the cloth's own weight as $\Delta x^{-2}$: 0.9, 2.8, 10.6, 40.5 % at 8, 4, 2, 1 cm with the default `solref` 0.02 s, and the mode drops to 0.84. A `solref` time constant in proportion to $\Delta x$ is the counterterm: 0.9, 1.0, 1.2, 1.3 %, and the mode follows the membrane's. It still works with a time constant 20 times below $h$.
- Air drag on the hanging sheet (2 cm swing, air): with the default `inertiabox` the drag's damping ratio is 0.0005, 0.002, 0.006, 0.020 at 8, 4, 2, 1 cm, as the number of vertices; with `inertiabox` in proportion to $\Delta x$ it is 0.008, 0.008, 0.006, 0.006.
- The large motion (`shake.py`): Coltraro's polyester A2 shaken on its hanger, its two corners driven by the data, 14 s.
  - The motion is chaotic: two runs on the same 1.8 cm mesh at 0.25 and 0.5 ms differ by 17 mm RMS over the take, two on 0.9 cm cells at 0.5 and 1 ms by 22 mm, and the difference does not shrink with $h$. Marker-by-marker error against a reference stops at that floor; a statistic of the motion converges instead.
  - The bottom edge's RMS speed on the 1.8 cm mesh: 1.38, 1.33, 1.30, 1.23, 1.17 m/s at $h$ = 0.25, 0.5, 1, 2, 5 ms. The swing loses 11 % by 2 ms and 15 % by 5 ms, the numerical damping of the hanging sheet. At 10 and 20 ms the runs leave this trend.
  - The finest runs, 0.9 cm cells, take 220 times the simulated time at 0.5 ms (within the 1000 bound): 1.44 m/s, and 1.41 at 1 ms. Neither $h$ nor $\Delta x$ has converged this statistic at the finest affordable runs; the trend in $h$ is the robust part. The figure and the numbers: `plot_shake.py`, `results/shake_mj/summary.json`.
  - Halving or doubling $D$ moves the run by 4 to 6 mm RMS, below the chaotic floor. For a hanging cloth the bending counterterm hardly matters; the swing modes' numerical damping, which has no counterterm, does.

Bending and swing modes in Genesis's FEM cloth through libuipc (`genesis_ipc_*.py`; `genesis_ipc_tables.py` prints the tables from `results/genesis_ipc/`):

- The strip: $D^\star/D = T(h)/S_D(\Delta x)$ to 1e-5 at all 60 points, $S_D$ from a linear model of libuipc's energy and masses. $\kappa = D/2$ makes the strip 1.8 to 2.7 times too stiff at 2 to 0.25 cm (`grid`), towards 2.5 (`grid`), 2.4 to 3.0 (alternating) and 3 (unstructured) on fine meshes: libuipc's hinge energy is 3 times MuJoCo's, $(3, 3, 18, 0, 6, 6)$ on `grid` in the units above. So $D^\star \approx 0.42\,D$ on a 2.5 mm mesh.
- No damping parameter: $\zeta^\star = \tfrac{\omega h}{2}(1 - (\omega h)^2/12)$ on every mesh, backward Euler's, and on every mode ($\zeta_n \approx \omega_n h/2$, Rayleigh damping with $\beta = h$). A target damping is reached only through $h = 2\zeta/\omega$. $T(h) - 1 \le 7\times10^{-4}$.
- The hanging sheet: $\omega = S(\Delta x)\,T_{BE}(h)$ for modes 1 to 3 at $\Delta x \le$ 2 cm, $\zeta = \omega h/2$. $S - 1$ is second order in $\Delta x$ (0.988, 0.997, 0.999, 0.9997 for mode 1 at 8, 4, 2, 1 cm), because libuipc lumps masses by area; MuJoCo's equal masses give first order.

Bending and swing modes in Genesis's PBD cloth (`genesis_pbd_*.py`; `genesis_pbd_summary.py` prints the tables from `results/genesis_pbd/`; CPU, float64):

- `bending_compliance` is not a bending rigidity. Müller's constraint has $\sum w|\nabla C|^2 \propto \sin^2\psi$, so any compliance $\alpha > 0$ leaves no linear stiffness near the flat state: a quartic hinge energy $r\psi^4/(4\alpha)$, free of $h$ (`pbd_solver.py`, `kernel_solve_bending`). So a fitted compliance goes as the amplitude squared: fitted at a 1e-5 m tip, it gives 2.5 times the frequency at 1e-4 m. At $\alpha = 0$ (1e-30: exactly 0 gives 0/0) the hinge is a linear spring, $D_\mathrm{eff} = \tfrac{9}{64}\,r\rho_A\Delta x^4/h^2$ on an equilateral mesh, $r$ the relaxation (0.1 by default). On the strip it scales exactly as $1/h^2$: 3.3 D at 1 cm and 1 ms, 0.13 D at 5 ms. The relaxation is the only knob that acts as a stiffness; the linearized step matches Genesis to 1e-5.
- The stretch has the same form: the stiffest membrane is $Y_\mathrm{eff} \approx n_s r_s \rho_A \Delta x^2/(2h^2)$, 9 N/m at 1 cm and 1 ms, a hundred times below a cloth's. Hanging under its own weight, the 40 cm sheet stretches by 4 % at 8 cm and 10 ms and to 3.2 times its length at 1 cm and 10 ms; the swing modes follow the longer sheet. More stretch iterations remove that (64 sweeps: length 1.157 → 1.009 at 4 cm and 10 ms), but only $h$ lowers the damping.
- The hanging sheet's mode 1 at small $h$: 0.953, 0.980, 0.990, 0.997 at 8, 4, 2, 1 cm (equal particle masses); its damping is the step's own, $\omega h/2$, plus up to 0.004 more from the remeshed mesh. Nothing brings it to the continuum at a fixed $\Delta x$.
- The only damping knob is `air_resistance`, quadratic and per particle: a damping ratio of 0.05 on the strip needs $c \approx 0.35\,m/A$ (0.03 to 1.2 kg/m against the default 1e-3), which depends on the amplitude $A$ and on $\Delta x$.
- Genesis's default precision is float32, which reads hinge angles below 5e-4 rad as zero: small bends do not exist.
- The remeshing gives edges of 1.03 $\Delta x$ ± 17 %, from 0.41 to 2.0 $\Delta x$.

Contact in MuJoCo 4.0.0: a pinch, a lift off a table and a drag over it (exploratory scripts, not kept):

- The pinch: a 10 × 4 cm strip between two 2 × 5 cm box pads, the upper pressed with $N$ = 1 N, $\mu$ = 0.9, the strip pulled at its far edge by $T$.
  - With MuJoCo's default contact (`solref` 0.02 s, `solimp` 0.9) the pad goes through the cloth at every $\Delta x$ and $h$: the soft contact's stiffness is an acceleration, so its force is in proportion to the cloth's mass under the pad, $\rho_A A_p$ = 0.12 g. One newton is far beyond it.
  - Here $d \in (0, 1)$ is the impedance of `solimp`, the fraction of a hard constraint's force the contact produces ($d \to 1$ is hard; default 0.9 rising to 0.95 over 1 mm of penetration), and $\tau$ the time constant of `solref`.
  - With the time constant at $2h$, refsafe's bound, the squeeze holds, and the pad's penetration is $\propto h^2 (1-d)/d$, with no $\Delta x$: 0.6, 0.06, 0.006 mm at $h$ = 1 ms for $d$ = 0.9, 0.99, 0.999. At 5 ms with $d$ = 0.9 the pad goes through again.
  - Below Coulomb's $2\mu N$ the strip creeps, at a speed linear in $T$ from zero: no stiction. At $T = 0.3 \cdot 2\mu N$ and $h$ = 1 ms: 36, 4, 0.35 mm/s for $d$ = 0.9, 0.99, 0.999, the same at 5 and 2.5 mm cells, and nearly in proportion to $h$ (0.16, 0.35, 0.70, 2.1 mm/s at 0.5, 1, 2, 5 ms for $d$ = 0.999). On 1 cm cells with $d$ = 0.9 the pads sink past the cloth's mid-surface and it locks instead. Above $2\mu N$ it slides. The creep follows MuJoCo's soft friction, $v = \tfrac{1-d}{d}\,\hat A\,|f_t|/(\mathrm{impratio}\,B_t)$ per contact with $\hat A = 1/m$ and $B_t = 2/(d_w\tau)$, summed over the contacts: $v \approx \frac{1-d}{d}\,\frac{T}{M}\,\frac{d_w \tau}{2\,\mathrm{impratio}}$, $M$ the vertex masses summed over the contacts, Δx-free because the contacts at shared vertices are not merged (0.39 predicted, 0.35 mm/s measured). `impratio` 10 cuts it 20 to 30 times.
  - So with $d$ = 0.9 a pinched cloth slips out of a 2 cm pad in under a second at a third of its holding force; with 0.999, in a minute. Real grips (Donaire et al.) held for the whole 20 s test below their threshold, and just above it slipped after a delay (10.66 s at +185 g, 1.33 s at +202 g): a real grip creeps only near its limit.
  - The creep's counterterm across $h$: keep $(1-d)\tau/(d\,\mathrm{impratio})$ fixed. With $\tau = 2h$ and `impratio` $\propto h$ (10 at 1 ms) the creep is 0.020 mm/s at 0.5, 1, 2 and 5 ms alike. Flex contacts take no `solreffriction` (only `<pair>` does), so the friction rows share the normal time constant.
- The lift (20 × 4 cm strip, one end pinned and raised at 1 cm/s off a frictionless table): the pin force follows the heavy elastica, $F = q c\, f(z/c)$, $f \to z/c$ above $z \approx 3c$ ($q = \rho_A g W$, $c = (D/\rho_A g)^{1/3}$ = 15 mm). Measured over the elastica at $h$ = 1 ms: +58, +31, +17, +8 % at $z$ = 5 mm and 2, 1, 0.5, 0.25 cm cells; +10, +4, +2, +1 % at $z$ = 60 mm. Both are first order in $\Delta x$: at large $z$ the extra weight of the end column under equal vertex masses, at small $z$ also the bending's $S(\Delta x)$. $h$ (1 to 10 ms) and the table's contact parameters change it by at most 4 %: a slow lift is quasi-static.
- The drag (the same strip pulled over a table with $\mu$ = 0.5): with the default contact the pull is $\mu W$ only above about 1 cm/s. Below, the friction is viscous: 0.16, 0.47, 0.86, 1.00 $\mu W$ at 1, 3, 10, 30 mm/s, the same at 2, 1, 0.5 cm cells and at 1 and 5 ms. Per vertex the creep law gives the crossover speed $v_c = \frac{1-d}{d}\,\mu g\,\frac{d_w\tau}{2\,\mathrm{impratio}}$, free of the mass and of $\Delta x$: 5 mm/s by the formula, 6.5 measured. With $d$ = 0.999 and $\tau = 2h$ the pull is 0.91 to 1.09 $\mu W$ from 1 mm/s up.

Contact in Genesis's FEM cloth through libuipc: the same three tests, pads and table as rigid bodies through IPC, the press, the pull and the pin added to libuipc before the world starts (exploratory scripts, not kept):

- Friction is libuipc's smoothed Coulomb law, $|f| = \mu\lambda\, f_1(u/\epsilon_v h)$, $f_1(z) = 2z - z^2$ below 1 (`codim_ipc_contact_function.h`), with $\lambda$ from the start of the step. So the pinched strip creeps at $v = \epsilon_v(1 - \sqrt{1 - T/2\mu N})$ and the dragged strip pulls $f_1(v/\epsilon_v)\,\mu W$, with neither $h$ nor $\Delta x$ in them: measured within 0.8 % on 48 pinch points ($\hat d$ = 0.1 mm) and within 0.1 % on the drag. No stiction: at the default $\epsilon_v$ = 1 cm/s the pinch creeps 1.6 mm/s at $T = 0.3 \cdot 2\mu N$, 5 times MuJoCo's with $d$ = 0.999, and the drag is viscous below 1 cm/s. $\epsilon_v$ is the counterterm and needs no flow: 1e-4 m/s gives 0.017 mm/s.
- The pad never enters the cloth: it floats at a gap between $r$ and $r + \hat d$, which shrinks as $h$ grows because libuipc clamps the contact stiffness to $[\kappa_{lb}, 100\kappa_{lb}]$, $\kappa_{lb} \approx 2.5\times10^{-6}\,\bar m\,\mathrm{diag}^2/(\hat d^4 h^2)$ (`global_contact_manager.cu`). With the default $\hat d$ = 1 cm the pads float 8.1 to 8.7 mm off the cloth and the creep is 15 to 24 % above the law, from runs started with the pads 0.95 $\hat d$ off; started at 0.5 $\hat d$ the barrier launches the cloth. The flows at $\hat d$ = 1 and 0.1 mm do not depend on the start (rerun: creep within 0.1 %, gap within 0.9 %).
- The lift: with $\kappa = (D/2)/S_D$ from the strip's mode the pin force is within 4 to 9 % of the elastica at 1 and 0.5 cm, and exact at large $z$; with the raw $D/2$, 29 % high at 5 mm. An elastica with the `grid` mesh's cylinder rigidity, $3\kappa/(D/2)\cdot D$, reproduces every run at $\Delta x \le$ 1 cm within 1 %: the pin and the table stop the twist that softens the free strip, so the dynamic $S_D$ does not carry over to this static, and the static counterterm on `grid` is $\kappa = D/6$. $h$ changes it by under 1 %. With the default $\hat d$ = 1 cm the pin force is about 12 % above the elastica at 5 to 10 mm (started 0.95 $\hat d$ above the table; at 0.5 $\hat d$ the strip is thrown 21 cm up).

## Findings (2026-11-29: building the three scenes in MuJoCo 4.0.0, CPU)

- The wipe's hand on the light rag: with the rag's contact time constant at $2h$ under both the hand and the table the hand chatters from step to step (the normal force jumps 2 N RMS about its 5 N mean) and the rag slips 8 to 30 % behind the hand over a stroke, by the hand model and the pad shape, though the hand's friction is three times what the table needs. A time constant under the hand different from the table's does the same. Both at 10 ms (`RAG_TAU`, the rag's give through its thickness): jumps of 0.1 to 0.2 N and a slip of 0.6 %. The rigid hand's convex hulls alone touch the rag at a point or two and let it slip 30 %; a pad where each part rests (ellipsoid, the size of the part's patch within 2.5 mm of the table) holds it. A pad 2 mm tall let a corner of the rag get above it and the lifted hand carried the rag; 8 mm tall it does not.
- The real fold: a 40 × 40 cm rag laid out folded in four, its four 1 mm layers touching through flex self-collision. At 1 cm cells 9,000 to 30,000 element contacts and 3 to 5 s a step; at 2 cm 3,100 contacts and 0.3 to 0.45 s a step (300 to 450 times real time). Laid out at exactly the layers' contact distance, the layers push apart and the upper ones are thrown 6 cm up within 0.1 s. Not used: the wipe's rag is one sheet for the stack.
- MuJoCo 4.0.0 compiles a 2D flex with `dof="trilinear"` and `cellcount`, its shell bending computed on the interpolated mesh, but not a flat one: the background grid has no height and the compiler's check that its frame is orthonormal fails ("flex grid rotation R0 is not orthonormal"). A ripple of 1 mm lets it compile; MJWarp 4.0.0 loads it.
- Genesis's volume solvers for a cloth, estimates: linear tetrahedra one layer thick lock in bending unless their width is near the 1 mm thickness, $10^5$ to $10^6$ of them for 30 × 30 cm; the explicit step must stay under the thickness over the wave speed, $\sqrt{E/\rho} = \sqrt{(Y/t)/(\rho_A/t)} \approx$ 70 m/s, about 14 µs; MPM's cells must be under the thickness, about $10^8$ of them for a 0.3 m cube.
- The hand (`hand_mesh.py`): MakeHuman's base mesh, default skeleton and weights (CC0, fetched from a fixed commit), skinned in numpy; fingers curled by `CURL`, the forearm at 15°, the wrist extended and the hand rolled until the heel and the middle and ring fingertips rest on the table, then the index, the little finger and the thumb turned until they rest there too. The mesh's helper cubes inside the fingers carry finger weights too and must be left out of every vertex group. SMPL+H's MANO hand was tried first and dropped: its licence forbids redistribution.

## References

- Verbin, Eur. J. Phys. 36:015005 (2015), arXiv 1412.1846: the hanging chain.
- Timoshenko, Vibration problems in engineering, 2nd ed. (1937), pp. 344–345. Leissa, Vibration of plates, NASA SP-160 (1969).
- Peirce, The "handle" of cloth as a measurable quantity, J. Textile Inst. Trans. 21(9):T377–T416 (1930). Lammens et al., Textile Res. J. 84(12):1307 (2014).
- Singh and Hanna, J. Mech. Phys. Solids 106:46 (2017), arXiv 1611.03332: a rope lifted off a plane.
- Grinspun, Hirani, Desbrun and Schröder, Discrete shells, SCA 2003. Bergou, Wardetzky, Harmon, Zorin and Grinspun, A quadratic bending model for inextensible surfaces, SGP 2006.
- Chen, Kry and Vouga, Locking-free simulation of isometric thin plates, arXiv 1911.05204 (2019).
- Li, Kaufman and Jiang, Codimensional incremental potential contact, ACM TOG 40(4) (2021): with 0.01 times the bending stiffness, locking stays severe at 246K nodes (supplement, Fig. 3).
- Chen, Suri, Wu, Cheng, Abeysirigoonawardena, Vouga, Levin and Pai, SpringTime, Graphics Interface 2026, arXiv 2507.21288: locking is larger on coarse meshes and for folds across the mesh edges.
- Bhat, Twigg, Hodgins, Khosla, Popović and Seitz, Estimating cloth simulation parameters from video, SCA 2003, pp. 37–51.
- Garcia-Camacho, Longhini, Welle, Alenyà, Kragic and Borràs, Standardization of cloth objects and its relevance in robotic manipulation, ICRA 2024, pp. 8298–8304, arXiv 2403.04608.
- Miguel et al., Data-driven estimation of cloth simulation models, CGF 31(2) (2012); Modeling and estimation of internal friction in cloth, ACM TOG (2013).
- Clyde, Teran and Tamstorf, Modeling and data-driven parameter estimation for woven fabrics, SCA 2017.
- The PDFs are in `papers/`.
