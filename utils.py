"""utils.py

Python script containg utility functions. Modify if needed,
but be careful as these functions are used, e.g., in simulation.py.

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

from Const import Const
from typing import List, Tuple
import numpy as np

def spawn_probability(C: Const, s: int) -> float:
    """Distance-dependent spawn probability p_spawn(s).
    
    Args:
        C (Const): The constants describing the problem instance.
        s (int): Free distance, as defined in the assignment.

    Returns:
        float: The spawn probability p_spawn(s).
    """
    return max(min((s - C.D_min + 1) / (C.X - C.D_min), 1.0), 0.0)

def is_in_gap(C: Const, y: int, h1: int) -> bool:
    """Returns true if bird in gap.
    
    Args:
        C (Const): The constants describing the problem instance.
        y (int): Vertical position of the bird.
        h1 (int): Center of the gap of the first obstacle.

    Returns:
        bool: True if bird is in the gap, False otherwise.
    """
    half = (C.G - 1) // 2
    return abs(y - h1) <= half

def is_passing(C: Const, y: int, d1: int, h1: int) -> bool:
    """Return true if bird is currently passing the gap without colliding.
    
    Args:
        C (Const): The constants describing the problem instance.
        y (int): Vertical position of the bird.
        d1 (int): Distance to the first obstacle.
        h1 (int): Center of the gap of the first obstacle.

    Returns:
        bool: True if bird is passing the gap, False otherwise.
    """
    return (d1 == 0) and is_in_gap(C, y, h1)

def is_collision(C: Const, y: int, d1: int, h1: int) -> bool:
    """Return true if bird is colliding with obstacle.
    
    Args:
        C (Const): The constants describing the problem instance.
        y (int): Vertical position of the bird.
        d1 (int): Distance to the first obstacle.
        h1 (int): Center of the gap of the first obstacle.

    Returns:
        bool: True if bird is colliding with obstacle, False otherwise.
    """
    return (d1 == 0) and not is_in_gap(C, y, h1)

def next_state(C: Const, x: Tuple[int, ...], u: int, w_flap: int, spawn_wall: bool, w_h: int) -> Tuple[Tuple[int, ...], float]:
    # Strong-flap uncertainty
    assert(w_flap == 0 or u == C.U_strong)
    
    # state unpacking
    y, v, D, H = x[0], x[1], list(x[2 : 2 + C.M]), list(x[2 + C.M :])
    prob = 1

    if u == C.U_strong:
        prob *= 1 / (2 * C.V_dev + 1)
    
    if is_collision(C, y, D[0], H[0]):
        return None, 0   # No next state
    
    # Pre-spawn update
    hat_D, hat_H = D.copy(), H.copy()
    if is_passing(C, y, D[0], H[0]):
        hat_D[0] = D[1] - 1
        hat_H[0] = H[1]
        for i in range(1, C.M - 1):
            hat_D[i] = D[i + 1]
            hat_H[i] = H[i + 1]
        hat_D[C.M-1] = 0
        hat_H[C.M-1] = C.S_h[0]
    else:
        hat_D[0] = D[0] - 1
        
    # Check if new obstacle is spawned
    s = (C.X - 1) - sum(hat_D)
    p_s = spawn_probability(C, s)
    
    if spawn_wall:
        prob *= p_s / len(C.S_h)

        # spawn obstacle
        k = C.M - 1
        for i in range(1, C.M - 1):
            if hat_D[i] == 0:
                k = i
                break
        hat_D[k] = np.clip(s, C.D_min, C.X - 1)
        hat_H[k] = w_h
    else:
        prob *= 1 - p_s
    

    # next-state update
    y_next = int(np.clip(y + v, 0, C.Y - 1))
    v_next = int(np.clip(v + u + w_flap - C.g, -C.V_max, C.V_max))
    next_x = tuple([y_next, v_next, *hat_D, *hat_H])
    return next_x, prob

class CacheTransitionProbabilities:
    # @property
    def transitionProbabilities(self, C: Const) -> np.array:
        if not hasattr(self, '_transition_probs') or C != self._cached_C:
            # Caching
            P = np.zeros((C.K, C.K, C.L))
    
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
            self._transition_probs = P
            self._cached_C = C
        return self._transition_probs
    
cachedTransProbs = CacheTransitionProbabilities()