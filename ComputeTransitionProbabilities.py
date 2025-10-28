"""ComputeTransitionProbabilities.py

Template to compute the transition probability matrix.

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
from utils import next_state, spawn_probability

def compute_transition_probabilities(C:Const) -> np.array:
    """Computes the transition probability matrix P.

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: Transition probability matrix of shape (K,K,L), where:
            - K is the size of the state space;
            - L is the size of the input space.
            - P[i,j,l] corresponds to the probability of transitioning
              from the state i to the state j when input l is applied.
    """
    P = np.zeros((C.K, C.K, C.L))
    
    # TODO fill the transition probability matrix P here
    state_space = C.state_space
    input_space = C.input_space

    for i in range(C.K):
        x = state_space[i]

        W_h = C.S_h
        for l, u in enumerate(input_space):
            W_flap = [0]
            if u == C.U_strong:
                W_flap = range(-C.V_dev, C.V_dev + 1)
            for w_flap in W_flap:
                # No new wall
                ns, prob = next_state(C, x, u, w_flap, False, 0)
                if ns is not None and C.is_valid_state(ns):
                    j = C.state_to_index(ns)
                    P[i, j, l] += prob

                # New wall
                for w_h in W_h:
                    ns, prob = next_state(C, x, u, w_flap, True, w_h)
                    if ns is not None and C.is_valid_state(ns):
                        j = C.state_to_index(ns)
                        P[i, j, l] += prob

    return P