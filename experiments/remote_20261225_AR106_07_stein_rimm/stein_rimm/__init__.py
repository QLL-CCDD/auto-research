"""AR106-07: Stein-rIMM strict FP32 PyTorch library."""

from .probit import ProbitSteinStats, binary_probit_stein_tilt, probit_stein_stats
from .tree_probit import tree_probit_stein_tilt
from .newton_stein import multiclass_newton_stein_tilt
from .filters import (
    enforce_strict_fp32,
    joseph_kalman_update,
    stein_rimm_filter_smoother,
    kvae_filter_smoother,
    snlds_collapsed_filter_smoother,
    barber_ec_filter_smoother,
    bootstrap_pf_filter,
    exact_branch_oracle,
)

__all__ = [
    "enforce_strict_fp32",
    "ProbitSteinStats",
    "probit_stein_stats",
    "binary_probit_stein_tilt",
    "tree_probit_stein_tilt",
    "multiclass_newton_stein_tilt",
    "joseph_kalman_update",
    "stein_rimm_filter_smoother",
    "kvae_filter_smoother",
    "snlds_collapsed_filter_smoother",
    "barber_ec_filter_smoother",
    "bootstrap_pf_filter",
    "exact_branch_oracle",
]
