"""Diagnostic wrapper (#1015, not committed): task expert + a final stage that logs which success terms are unmet."""
import numpy as np
from a2r.benchmark.bimanual_rl.experts.cooperative import press_microwave_start as task


def diag(h):
    h.step(1)
    key, out, _ = task._key(h)
    tcp = h.right.tcp_pose()[0]
    h.log("DIAG terms", h.criteria(), "start_mm", round(1000 * float(h.joint_value(task.JOINT)), 2),
          "tcp_out_cm", round(100 * float((tcp - key) @ out), 1))


diag.reset_type = "near"
STAGES = [*task.STAGES, diag]
