"""One-off probe (#1015): the task expert with a first stage that checks the observed point cloud and the door."""
from a2r.benchmark.bimanual_rl.experts.cooperative import press_microwave_start as task


def check(h):
    h.step(1)
    def stats():
        pts = h._st.env._get_observations()["points"]
        return tuple(pts.shape), float(pts.abs().max()), float(pts.norm(dim=-1).max())

    shape, max_abs, max_norm = h._port.call(stats)
    h.log("points shape", shape, "max_abs_m", round(max_abs, 3), "max_norm_m", round(max_norm, 3))
    h.log("door_rad", round(float(h.joint_value("oven.door")), 4), "terms", h.criteria())


check.reset_type = "reach"
STAGES = [check, *task.STAGES]
