"""Small, dependency-free tools for evaluating AI agents: pass@k, trajectory failure tagging, judge agreement."""
from .agreement import cohen_kappa, confusion_matrix, swap_consistency, weighted_kappa
from .passk import bootstrap_ci, pass_at_k, pass_hat_k, summarize
from .trajectory import Trajectory, tag_trajectory

__all__ = ["pass_at_k", "pass_hat_k", "bootstrap_ci", "summarize", "Trajectory", "tag_trajectory",
           "cohen_kappa", "weighted_kappa", "confusion_matrix", "swap_consistency"]
__version__ = "0.1.0"
