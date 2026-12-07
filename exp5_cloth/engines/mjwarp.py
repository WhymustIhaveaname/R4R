"""Steps a MuJoCo model in MuJoCo (float64, "mj") or MJWarp (float32, "mjw"), the same calls for both."""

import mujoco
import numpy as np

_DEDUP_DEFAULT = None   # mujoco_warp's _FLEX_CONTACT_DEDUP_TOLERANCE as found the first time an engine looked (1 mm)


def _collision_flex():
    """mujoco_warp's collision_flex module, its merging distance's own default kept the first time it is reached."""
    global _DEDUP_DEFAULT
    from mujoco_warp._src import collision_flex
    if _DEDUP_DEFAULT is None:
        _DEDUP_DEFAULT = float(collision_flex._FLEX_CONTACT_DEDUP_TOLERANCE)
    return collision_flex


class Engine:
    """nconmax, njmax: MJWarp's room for contacts and constraint rows; by default as many rows as the model has
    now, half again (put_data sizes them from d, so the data is brought forward first)."""

    def __init__(self, kind, m, d, nconmax=None, njmax=None, dedup_tolerance=None):
        self.kind, self.m, self.d = kind, m, d
        self.graphs = {}
        # MJWarp's merging of a flex's contacts with one geom (mujoco_warp's module constant
        # _FLEX_CONTACT_DEDUP_TOLERANCE, read when a step is launched, so baked into a captured graph): this engine's
        # own, set before each of its steps and captures; None is mujoco_warp's default (1 mm, as kept when the
        # module was first reached), so an engine never inherits another's
        self.dedup_tolerance = dedup_tolerance
        if kind == "mjw":
            import mujoco_warp as mjw
            _collision_flex()
            if self.dedup_tolerance is None:
                self.dedup_tolerance = _DEDUP_DEFAULT
            self.mjw = mjw
            if njmax is None:
                mujoco.mj_forward(m, d)
                njmax = max(64, int(1.5 * d.nefc))
            self.mw = mjw.put_model(m)
            self.dw = mjw.put_data(m, d, nconmax=nconmax, njmax=njmax)

    def steps(self, k):
        """k steps.  On CUDA the first call of a chunk size steps plainly (it compiles), the second records the
        chunk as a graph and launches it, the later ones launch it."""
        if self.kind == "mj":
            for _ in range(k):
                mujoco.mj_step(self.m, self.d)
            return
        import warp as wp
        _collision_flex()._FLEX_CONTACT_DEDUP_TOLERANCE = float(self.dedup_tolerance)
        if not wp.get_device().is_cuda or k not in self.graphs:
            if wp.get_device().is_cuda:
                self.graphs[k] = None
            for _ in range(k):
                self.mjw.step(self.mw, self.dw)
            return
        if self.graphs[k] is None:                      # a capture records the steps without running them
            with wp.ScopedCapture() as cap:
                for _ in range(k):
                    self.mjw.step(self.mw, self.dw)
            self.graphs[k] = cap.graph
        wp.capture_launch(self.graphs[k])

    def snapshot(self):
        """The whole state, to restore(): MuJoCo's MjData copied (mj_copyData), or every array of MJWarp's data cloned
        (qpos, qvel, time, qacc_warmstart, the contacts and constraint rows, ...), so that a run after a warm-up
        starts where an untouched one would."""
        if self.kind == "mj":
            snap = mujoco.MjData(self.m)
            mujoco.mj_copyData(snap, self.m, self.d)
            return snap
        import warp as wp
        return [(obj, name, wp.clone(arr)) for obj, name, arr in _arrays(self.dw)]

    def restore(self, snap):
        """Back to a snapshot(), in place (a captured graph keeps its arrays)."""
        if self.kind == "mj":
            mujoco.mj_copyData(self.d, self.m, snap)
            return
        import warp as wp
        for obj, name, arr in snap:
            wp.copy(getattr(obj, name), arr)

    def qpos(self):
        return self.d.qpos.copy() if self.kind == "mj" else self.dw.qpos.numpy()[0].astype(float)

    def qvel(self):
        return self.d.qvel.copy() if self.kind == "mj" else self.dw.qvel.numpy()[0].astype(float)

    def state(self):
        return self.qpos(), self.qvel()

    def set_qvel(self, qvel):
        if self.kind == "mj":
            self.d.qvel[:] = qvel
        else:
            self.dw.qvel.assign(qvel[None, :].astype(np.float32))


def _arrays(obj, seen=None):
    """(owner, attribute, array) of every warp array in MJWarp's data, nested dataclasses included."""
    import dataclasses
    import warp as wp
    seen = set() if seen is None else seen
    for name in (f.name for f in dataclasses.fields(obj)) if dataclasses.is_dataclass(obj) else vars(obj):
        val = getattr(obj, name, None)
        if isinstance(val, wp.array):
            if id(val) not in seen:
                seen.add(id(val))
                yield obj, name, val
        elif dataclasses.is_dataclass(val) and not isinstance(val, type):
            yield from _arrays(val, seen)
