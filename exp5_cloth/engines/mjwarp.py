"""Steps a MuJoCo model in MuJoCo (float64, "mj") or MJWarp (float32, "mjw"), the same calls for both."""

import mujoco
import numpy as np


class Engine:
    """nconmax, njmax: MJWarp's room for contacts and constraint rows; by default as many rows as the model has
    now, half again (put_data sizes them from d, so the data is brought forward first)."""

    def __init__(self, kind, m, d, nconmax=None, njmax=None):
        self.kind, self.m, self.d = kind, m, d
        self.graphs = {}
        if kind == "mjw":
            import mujoco_warp as mjw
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
