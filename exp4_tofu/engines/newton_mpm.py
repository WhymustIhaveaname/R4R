"""Newton 1.8.0's implicit MPM (SolverImplicitMPM, float32) on the tofu block, the slab and the Jello cube.

The solver follows Daviet and Bertails-Descoubes (2016): the stress is an unknown on a strain
basis, solved with the grid velocity each step by an iterative method; the geometry is the
step's start.  Its material is Hencky's (Hooke's law on the log of the elastic stretch), with a
Kelvin-Voigt damping time `mpm:damping`: in the solve the compliance is C / (1 + d / h) and the
last strain 1 / (1 + d / h) of itself, which makes the stress E (eps + d eps').  The particles'
velocity and its gradient go to a trilinear (Q1) grid and back (APIC).

The defaults are for granular media; the arm changes what newton_checks.py shows it must:

  tensile_yield_ratio    1, yield_pressure and friction at their defaults: elastic to 1e15 Pa
                         (the default 0 has no strength in tension)
  strain_basis           "Q1d", a trilinear strain in each cell: the default "P0" (one per cell) has
                         hourglass modes of zero energy, Newton's elastic examples' "P1d" three of
                         them and spurious ones below the block's lowest mode
  solver, tolerance      conjugate residual to 1e-9 in at most 250 iterations: the default Gauss-
                         Seidel to 1e-4 stops early.  Gauss-Seidel's test is an absolute residual;
                         the conjugate residual's, tol max(sqrt(1 + N), |b|), at the free block's
                         small strain its absolute term.  With contacts Newton's Krylov solvers do
                         not run, only Gauss-Seidel and Jacobi: the press runs Gauss-Seidel to 1e-6
                         (PRESS_SOLVER, PRESS_TOLERANCE), the default 1e-4 changing its force by up
                         to 1.3 % on 3.3 mm cells
  carry_residual_strain  "unconverged", as Newton's elastic examples: the strain follows the
                         velocity even if a solve stops early
  collider_basis         "pic8": contacts at the particles (default "S2", at grid nodes)
  temporary_store        a persistent one: without it a captured graph's replay on the slab of
                         2.5 mm cells (220,000 particles) fails with an illegal memory access; with
                         it that slab replays, that of 2 mm cells (400,000) still fails.  The cause
                         is not diagnosed; scenes past CAPTURE_MAX_PARTICLES step uncaptured

The grid is a sparse NanoVDB grid whose cells are centred on multiples of dx: its nodes lie at
(k + 1/2) dx.  The bodies' faces are put on node planes, with particles of size p = dx / 2 at the
centres of the eight sub-cells of each cell (as Genesis's regular sampler), each of volume p^3
(Newton gives a particle the volume 8 r^3, so r = p / 2).  A particle of zero mass is kinematic:
it gives its grid nodes an infinite mass, which holds them.

Scene builds any of the three, steps it as one captured CUDA graph, and rewrites E and d in place.
"""

import numpy as np

STRAIN_BASIS = "Q1d"
SOLVER = "cr"                  # with contacts only Gauss-Seidel or Jacobi run: PRESS_SOLVER
TOLERANCE = 1e-9
MAX_ITERATIONS = 250
PRESS_SOLVER, PRESS_TOLERANCE = "gs", 1e-6
COLLIDER_BASIS = "pic8"
CAPTURE_MAX_PARTICLES = 300_000   # a larger scene's captured graph fails (an illegal access): uncaptured

_INIT = False


def init():
    global _INIT
    if not _INIT:
        import warp as wp
        wp.config.quiet = True
        wp.init()
        _INIT = True


def aligned_lower(sides, dx, centre=(0.0, 0.0, 0.0)):
    """The lower corner nearest centre - sides / 2 that lies on a node plane, (k + 1/2) dx."""
    target = np.asarray(centre, float) - np.asarray(sides, float) / 2
    return (np.round(target / dx - 0.5) + 0.5) * dx


def lattice(lower, sides, p):
    """Particles at the centres of the p-cubes filling the box [lower, lower + sides]."""
    n = np.round(np.asarray(sides) / p).astype(int)
    assert np.allclose(n * p, sides), "the box is not a whole number of particles"
    axes = [lower[k] + (np.arange(n[k]) + 0.5) * p for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def icosphere(radius, subdivisions=6):
    """A sphere's triangles for Newton's mesh collider: Newton meshes a sphere shape at 32 latitudes,
    whose facets lie 76 um inside it at R = 12.7 mm; six subdivisions of an icosahedron lie 0.9 um."""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)


class Scene:
    """Particles of size p in Newton's implicit MPM, optionally a kinematic sphere.

    X: (n, 3) the material's particles, of size `size` (dx / 2 by default); held: (m, 3) kinematic ones
    (mass 0) of size dx / 2;
    sphere: (radius, centre, margin) a kinematic body whose surface the particles' centres keep
    `margin` away from (Newton's shape margin), frictionless.  E, nu, rho, d: the material, d the
    Kelvin-Voigt time (mpm:damping, s).  config: overrides of SolverImplicitMPM.Config.
    """

    def __init__(self, X, dx, h, E, nu, rho, d=0.0, held=None, sphere=None, config=None, capture=True,
                 strain_basis=None, tolerance=None, max_iterations=None, size=None, temporary_store=True,
                 solver=None):
        init()
        import warp as wp
        import newton
        from newton.solvers import SolverImplicitMPM
        self.dx, self.h = dx, h
        p = size or dx / 2            # the material particles' size: volume p^3
        self.p = p
        X = np.asarray(X, float)
        held = np.zeros((0, 3)) if held is None else np.asarray(held, float)
        self.n = len(X)
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverImplicitMPM.register_custom_attributes(b)
        P = np.concatenate([X, held])
        mass = np.concatenate([np.full(len(X), rho * p**3), np.zeros(len(held))])
        radius = np.concatenate([np.full(len(X), p / 2), np.full(len(held), dx / 4)])
        b.add_particles(pos=[tuple(map(float, x)) for x in P], vel=[(0.0, 0.0, 0.0)] * len(P),
                        mass=mass.tolist(), radius=radius.tolist())
        self.sphere_body = None
        if sphere is not None:
            radius, centre, margin = sphere
            verts, faces = icosphere(radius)
            body = b.add_body(xform=wp.transform(wp.vec3(*map(float, centre)), wp.quat_identity()),
                              is_kinematic=True, label="sphere")
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.0, margin=float(margin))
            b.add_shape_mesh(body, mesh=newton.Mesh(verts, faces.ravel(), compute_inertia=False), cfg=cfg)
            self.sphere_body = body
            self.sphere_centre0 = np.asarray(centre, float)
        self.model = model = b.finalize()
        self.E0, self.d0 = E, d
        model.mpm.young_modulus.fill_(E)
        model.mpm.poisson_ratio.fill_(nu)
        model.mpm.damping.fill_(d)
        model.mpm.tensile_yield_ratio.fill_(1.0)
        cfg = SolverImplicitMPM.Config()
        cfg.voxel_size = dx
        cfg.grid_type = "sparse"
        cfg.grid_padding = 0
        cells = int(np.prod(np.ceil(np.ptp(P, 0) / dx) + 3))
        cfg.max_active_cell_count = cells
        cfg.strain_basis = strain_basis or STRAIN_BASIS
        cfg.carry_residual_strain = "unconverged"
        cfg.collider_basis = COLLIDER_BASIS
        cfg.tolerance = TOLERANCE if tolerance is None else tolerance
        cfg.max_iterations = max_iterations or MAX_ITERATIONS
        cfg.solver = solver or SOLVER
        for k, v in (config or {}).items():
            setattr(cfg, k, v)
        self.config = {k: getattr(cfg, k) for k in vars(cfg)} if hasattr(cfg, "__dict__") else {}
        import warp.fem as fem
        self.solver = SolverImplicitMPM(model, cfg, temporary_store=fem.TemporaryStore() if temporary_store else None)
        self.settings = {"strain_basis": cfg.strain_basis, "solver": cfg.solver, "tolerance": cfg.tolerance,
                         "max_iterations": cfg.max_iterations, "carry_residual_strain": cfg.carry_residual_strain,
                         "collider_basis": cfg.collider_basis, "transfer_scheme": cfg.transfer_scheme,
                         "air_drag": cfg.air_drag, "max_active_cell_count": cfg.max_active_cell_count}
        self.state = model.state()
        self.X0 = wp.array(P.astype(np.float32), dtype=wp.vec3)
        self.X0_np = P
        self.graph = None
        self._capture = capture and wp.get_device().is_cuda and len(P) <= CAPTURE_MAX_PARTICLES
        self.settings["captured_cuda_graph"] = bool(self._capture)

    # ---- parameters and state -----------------------------------------------------------------

    def set_params(self, E_ratio=1.0, d=None):
        self.model.mpm.young_modulus.fill_(float(self.E0 * E_ratio))
        if d is not None:
            self.model.mpm.damping.fill_(float(d))

    def start(self, v0=None, sphere_z=None):
        """Back to the rest shape, the material at v0 (n, 3) and the held particles at rest.  A captured
        sparse grid is first checked for a capacity overflow in the rollout before (out of any timing)."""
        import warp as wp
        if self.graph is not None:
            self.solver.check_sparse_grid_rebuild_status()
        s = self.state
        wp.copy(s.particle_q, self.X0)
        v = np.zeros((len(self.X0_np), 3), np.float32)
        if v0 is not None:
            v[: self.n] = v0
        s.particle_qd.assign(v)
        if self.sphere_body is not None:
            self.move_sphere(0.0 if sphere_z is None else sphere_z, 0.0)
        self.solver.reset(s)

    def move_sphere(self, dz, vz):
        """The sphere's centre dz above its start, moving at vz (m/s), as the next step's collider."""
        q = self.state.body_q.numpy()
        q[self.sphere_body, :3] = self.sphere_centre0 + np.array([0.0, 0.0, dz])
        self.state.body_q.assign(q)
        qd = np.zeros_like(self.state.body_qd.numpy())
        qd[self.sphere_body, 2] = vz
        self.state.body_qd.assign(qd)

    def step(self):
        import warp as wp
        if not self._capture:
            self.solver.step(self.state, self.state, None, None, self.h)
            return
        if self.graph is None:            # an uncaptured step builds the solver's inner graphs
            self.solver.step(self.state, self.state, None, None, self.h)
            with wp.ScopedCapture() as cap:
                self.solver.step(self.state, self.state, None, None, self.h)
            self.graph = cap.graph
            return
        wp.capture_launch(self.graph)

    def pos(self):
        """The material's particle positions, as a torch tensor on the device (float32)."""
        import warp as wp
        return wp.to_torch(self.state.particle_q)[: self.n]

    def vel(self):
        import warp as wp
        return wp.to_torch(self.state.particle_qd)[: self.n]

    def sphere_force(self):
        """The force of the material on the sphere over the last step (N): its collider's impulses / h."""
        import warp as wp
        imp, _, ids = self.solver.collect_collider_impulses(self.state)
        imp, ids = wp.to_torch(imp), wp.to_torch(ids)
        body = wp.to_torch(self.solver.collider_body_index)
        on = ids >= 0
        mine = on.clone()
        mine[on] = body[ids[on].long()] == self.sphere_body
        return imp[mine].sum(0) / self.h


class NwBlock:
    """The free block of run_flow in Newton: E* and the damping time d* = 2 zeta* / omega0 fitted.

    The block's faces lie on node planes (aligned_lower), its particles are the continuum's mode's
    velocity at the start, as GsMpmBlock's: MPM has no discrete modes to start in."""

    def __init__(self, arm, dx, h, **scene):
        """scene: Scene's keywords (newton_checks changes the settings with them)."""
        import torch
        from theory import common as c
        self.arm, self.h, self.dx = arm, h, dx
        lower = aligned_lower(c.SIDES, dx)
        X = lattice(lower, c.SIDES, dx / 2)
        self.scene = Scene(X, dx, h, c.E0, c.NU, c.RHO, d=c.damping_param("stiffness", c.ZETA0), **scene)
        Xc = X - (lower + c.HALF)
        shape = c.mode_shape(Xc)
        self.v0 = c.amplitude() * shape + c.seeded_noise(Xc, np.ones(len(Xc)))
        dev = self.scene.pos().device
        self.w_t = torch.as_tensor(c.modal_weights(shape, np.ones(len(Xc))), dtype=torch.float64, device=dev)
        self.shape_t = torch.as_tensor(shape, dtype=torch.float64, device=dev)
        self.X0_t = torch.as_tensor(X, dtype=torch.float64, device=dev)
        self.steps = c.sample_steps(h)

    def modal(self, E_ratio, zeta):
        from theory import common as c
        self.scene.set_params(E_ratio, c.damping_param("stiffness", zeta))
        self.scene.start(self.v0)
        q = np.full(len(self.steps), np.nan)
        rest = np.full(len(self.steps), np.nan)
        j = 0
        for n in range(1, self.steps[-1] + 1):
            self.scene.step()
            if n == self.steps[j]:
                u = self.scene.pos().double() - self.X0_t
                qj = (self.w_t * u).sum()
                q[j] = float(qj)
                rest[j] = float((u - qj * self.shape_t).abs().max())
                if not np.isfinite(q[j]):
                    break
                j += 1
        if c.unstable(rest):
            q[:] = np.nan
        return q

    def measure(self, E_ratio, zeta):
        from theory import common as c
        return c.measure(self.steps * self.h, self.modal(E_ratio, zeta))
