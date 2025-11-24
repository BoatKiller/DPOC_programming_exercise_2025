"""ComputeExpectedStageCosts.py

Template to compute the expected stage cost.

Dynamic Programming and Optimal Control
Fall 2025
Programming Exercise

Contact: Antonio Terpin aterpin@ethz.ch
Authors: Marius Baumann, Antonio Terpin

--
ETH Zurich
Institute for Dynamic Systems and Control
--
"""

import numpy as np
from Const import Const
from utils import cachedTransProbs

def compute_expected_stage_cost(C: Const) -> np.array:
    """Computes the expected stage cost for the given problem.

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: Expected stage cost Q of shape (K,L), where
            - K is the size of the state space;
            - L is the size of the input space; and
            - Q[i,l] corresponds to the expected stage cost incurred when using input l at state i.
    """
    Q = np.empty((cachedTransProbs.K(C), C.L), dtype=float) # NOT using C.K as it calls C.state_space, which I don't want to use

    for l, u in enumerate(C.input_space):
        if u == C.U_no_flap:
            Q[:, l] = -1
        elif u == C.U_weak:
            Q[:, l] = C.lam_weak - 1
        elif u == C.U_strong:
            Q[:, l] = C.lam_strong - 1
        else:
            raise KeyError(f"[ERROR] input {u} doesn't have a defined cost.")

    return Q