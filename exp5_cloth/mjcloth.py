"""A cloth as a MuJoCo 4.0 flex (dim 2), from a mesh of meshes.py.

Every vertex is a body with three slide joints and the mass rho_A * area / N (flexcomp gives
all vertices the same mass).  Pinned vertices are welded to the world.  The bending rigidity is
D = E t^3 / (12 (1 - nu^2)) and the membrane stiffness E t.
"""

import numpy as np
import mujoco


def xml(pts, tris, *, rho_a, E, nu, t, beta=0.0, h=1e-3, integrator="discrete",
        elastic2d="both", edge_equality=False, pins=(), gravity=(0, 0, 0), area=None,
        contact=False, radius=1e-3, extra_option="", extra_world="", density=0.0,
        viscosity=0.0, inertiabox=None, edge_solref=None, contact_xml=None, flags=""):
    if area is None:
        p = pts[tris]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
    mass = rho_a * area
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
<flexcomp name="cloth" type="direct" dim="2" radius="{radius}" mass="{mass:.12g}"{ib}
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
