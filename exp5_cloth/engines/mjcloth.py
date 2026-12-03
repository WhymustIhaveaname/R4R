"""A cloth as a MuJoCo 4.0 flex (dim 2), from a mesh of meshes.py.

Every vertex is a body with three slide joints and the mass rho_A * area / N (flexcomp gives
all vertices the same mass).  Pinned vertices are welded to the world.  The bending rigidity is
D = E t^3 / (12 (1 - nu^2)) and the membrane stiffness E t.

dof="trilinear" (lattice): the bodies are the nodes of a lattice of cells x cells x 1 over the mesh's box, two
layers of them GAP apart, each with the same mass; the mesh's vertices are interpolated between them.  MuJoCo 4.0.0
puts the elasticity on the lattice's faces, not on the mesh (engine_passive.c, mj_flexPassiveInterp and
mj_flexPassiveBendInterp): each face a bilinear quad with a corotated linear membrane and, across each edge of two
faces, the energy (D l / h) |n_A - n_B|^2 / 2 of their normals at the edge's midpoint.  A flat sheet's lattice has a
top and a bottom layer of faces, so the sheet is two sheets, joined along the rim by side faces GAP high: twice the
rigidity and twice the membrane stiffness given.  A flat mesh does not compile (the box has no height); two of its
vertices are moved GAP / 2 off the plane.  The damping acts on the membrane only ("Bending damping is not yet
supported for interpolated flex shells").  Under `discrete` the faces' stiffness is implicit and the bending
between them explicit (engine_metric.c: mjd_flexBend_mulRange skips an interpolated flex), and the implicit solve,
conjugate gradients on M + K, stops at the option `iterations`: with MuJoCo's default 100 it stops unconverged on a
lattice ("the M+K solve ran out of iterations"), so a lattice is built with LATTICE_OPTION.

EULER_FLAGS: under Euler a joint damping is implicit, and MJWarp factors M + h B every step whether or not there is
any damping; with eulerdamp disabled the damping is explicit and no factor is made.  Without damping the motion is the
same (2e-7 m apart) and MJWarp 1 to 3 % faster (runs/lattice_checks.py eulerdamp).
"""

import numpy as np
import mujoco


GAP = 1e-6        # m, between a lattice's two layers of nodes: the smallest MuJoCo 4.0.0 compiles (5e-7 too, 1e-7 not)
GAP_FLOAT32 = 1e-4   # m, MJWarp's: no gap tried runs right in float32, this one the nearest MuJoCo's (checks/gap.json)
LATTICE_OPTION = 'iterations="10000"'            # the cap of the M + K solve: off
EULER_FLAGS = '<flag eulerdamp="disable"/>'


def xml(pts, tris, *, rho_a, E, nu, t, beta=0.0, h=1e-3, integrator="discrete",
        elastic2d="both", edge_equality=False, pins=(), gravity=(0, 0, 0), area=None,
        contact=False, radius=1e-3, extra_option="", extra_world="", density=0.0,
        viscosity=0.0, inertiabox=None, edge_solref=None, contact_xml=None, flags="", lattice=None, gap=None):
    """lattice: (cells along x, cells along y) of a dof="trilinear" flex; the mesh must be the structured one of as
    many cells (a vertex over every node), and pins are still the mesh's vertices: both of a vertex's nodes are
    pinned.  gap: between the lattice's two layers, GAP by default."""
    if area is None:
        p = pts[tris]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
    mass = rho_a * area
    dof = ""
    if lattice is not None:
        cx, cy = lattice
        assert len(pts) == (cx + 1) * (cy + 1), "the mesh is not the lattice's"
        pts = np.array(pts, float)
        assert np.ptp(pts[:, 2]) == 0, "a lattice wants a flat mesh"
        gap = GAP if gap is None else gap
        pts[0, 2] -= gap / 2                                          # two corners off the plane: the box gets its height
        pts[-1, 2] += gap / 2
        pins = [node for v in pins for node in lattice_nodes(v, cx, cy)]
        dof = f' dof="trilinear" cellcount="{cx} {cy} 1"'
    point = " ".join(f"{x:.10g}" for x in np.asarray(pts).ravel())
    element = " ".join(str(int(i)) for i in np.asarray(tris).ravel())
    pin = f'<pin id="{" ".join(str(int(i)) for i in pins)}"/>' if len(pins) else ""
    sr = f' solref="{edge_solref[0]:.10g} {edge_solref[1]:.10g}"' if edge_solref is not None else ""
    edge = f'<edge equality="true"{sr}/>' if edge_equality else ""
    con = (contact_xml or "") if contact else '<contact contype="0" conaffinity="0"/>'
    ib = f' inertiabox="{inertiabox}"' if inertiabox is not None else ""
    return f"""<mujoco>
<option timestep="{h}" integrator="{integrator}" gravity="{gravity[0]} {gravity[1]} {gravity[2]}"
        density="{density}" viscosity="{viscosity}" {extra_option}>{flags}</option>
<worldbody>{extra_world}
<flexcomp name="cloth" type="direct" dim="2"{dof} radius="{radius}" mass="{mass:.12g}"{ib}
          point="{point}" element="{element}">
  {con}{edge}{pin}
  <elasticity young="{E:.12g}" poisson="{nu}" thickness="{t:.12g}" damping="{beta:.12g}"
              elastic2d="{elastic2d}"/>
</flexcomp>
</worldbody>
</mujoco>"""


def build(pts, tris, **kw):
    return mujoco.MjModel.from_xml_string(xml(pts, tris, **kw))


def vertex_dofs(m, n_points):
    """For each point of the mesh: the qpos and qvel addresses of its x, y, z (-1 if pinned)."""
    f = 0
    vadr, vnum = m.flex_vertadr[f], m.flex_vertnum[f]
    assert vnum == n_points
    qadr = -np.ones((n_points, 3), int)
    dadr = -np.ones((n_points, 3), int)
    for i in range(n_points):
        b = m.flex_vertbodyid[vadr + i]
        if m.body_jntnum[b] == 0:
            continue
        j0 = m.body_jntadr[b]
        assert m.body_jntnum[b] == 3
        for k in range(3):
            assert m.jnt_type[j0 + k] == mujoco.mjtJoint.mjJNT_SLIDE
            qadr[i, k] = m.jnt_qposadr[j0 + k]
            dadr[i, k] = m.jnt_dofadr[j0 + k]
    return qadr, dadr


def vertex_mass(m):
    b = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    return m.body_mass[b]


def lattice_nodes(v, cx, cy):
    """The two nodes (bottom, top) of a lattice over the mesh's vertex v: meshes.py numbers its vertices row by row
    along x, MuJoCo its nodes by x, then y, then the layer."""
    i, j = v % (cx + 1), v // (cx + 1)
    return 2 * (i * (cy + 1) + j), 2 * (i * (cy + 1) + j) + 1


def lattice_dofs(m, cx, cy):
    """For each vertex of the mesh and each of its two nodes: the qpos (= dof) addresses of x, y, z, (N, 2, 3); -1 if
    pinned.  A vertex in the mid-plane is the mean of its two nodes."""
    body = m.flex_nodebodyid[m.flex_nodeadr[0]:m.flex_nodeadr[0] + m.flex_nodenum[0]]
    assert len(body) == 2 * (cx + 1) * (cy + 1)
    adr = -np.ones(((cx + 1) * (cy + 1), 2, 3), int)
    for v in range(len(adr)):
        for layer, node in enumerate(lattice_nodes(v, cx, cy)):
            b = body[node]
            if b > 0 and m.body_jntnum[b] == 3:
                adr[v, layer] = m.jnt_qposadr[m.body_jntadr[b]] + np.arange(3)
    return adr


def lump_lattice(m, pts, cx, cy, rho_a, held=None):
    """A lattice's masses lumped by area: every node a quarter of its faces' mass, rho_a / 2 a layer (an interior
    node a cell's, an edge node half, a corner a quarter), in place of flexcomp's equal ones, under which a rim node
    carries twice its share.  Returns the vertices' masses (the sum of their two nodes')."""
    import mujoco
    i, j = np.arange(len(pts)) % (cx + 1), np.arange(len(pts)) // (cx + 1)
    dx, dy = np.ptp(pts[:, 0]) / cx, np.ptp(pts[:, 1]) / cy
    mass = rho_a * dx * dy * np.where((i == 0) | (i == cx), 0.5, 1.0) * np.where((j == 0) | (j == cy), 0.5, 1.0)
    q = lattice_dofs(m, cx, cy)
    free = q[:, 0, 2] >= 0
    for layer in range(2):
        m.body_mass[m.dof_bodyid[q[free, layer, 2]]] = mass[free] / 2
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return mass
