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
from typing import Tuple
import scipy.sparse
from line_profiler import profile
# import time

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

class CacheTransitionProbabilities:

    @profile
    def _computeCaches(self, C: Const, caller: str):
        state_space = C.state_space
        input_space = C.input_space
        W_h = C.S_h
        C_K = C.K
        C_L = C.L
        C_M = C.M
        C_X = C.X
        C_Y = C.Y
        CW_v = C.W_v
        CU_strong = C.U_strong
        CV_max = C.V_max
        CD_min = C.D_min
        C_g = C.g
        C_G = C.G


        if not hasattr(self, '_state_indexing'):
            # Caching
            index: dict[Tuple[int, ...], int] = {s: idx for idx, s in enumerate(state_space)}
            self._state_indexing = index



        if caller == 'sparse':
            # Sparse caching

            data = [[] for _ in range(C_L)]
            rows = [[] for _ in range(C_L)]
            cols = [[] for _ in range(C_L)]

            data_extend = [data[l].extend for l in range(C_L)]
            rows_extend = [rows[l].extend for l in range(C_L)]
            cols_extend = [cols[l].extend for l in range(C_L)]

            # tot_time = 0
            # tot_time2 = 0

            half = (C_G - 1) // 2

            for i, x in enumerate(state_space):
                if x[2] == 0 and not (iig := abs(x[0] - x[2 + C_M]) <= half):
                    continue
                else:
                    iig = True # to save time

                # start = time.time()
                y, v, hat_D, hat_H = x[0], x[1], list(x[2 : 2 + C_M]), list(x[2 + C_M :])

                
                # Update walls
                if hat_D[0] == 0 and iig:
                    hat_D[0] = hat_D[1] - 1
                    hat_H[0] = hat_H[1]
                    for k in range(1, C_M - 1):
                        hat_D[k] = hat_D[k + 1]
                        hat_H[k] = hat_H[k + 1]
                    hat_D[C_M-1] = 0
                    hat_H[C_M-1] = W_h[0]
                else:
                    hat_D[0] = hat_D[0] - 1
                    
                sum_hat_D = sum(hat_D)

                # Check if new obstacle is spawned
                s_p1_m_CD_min = C_X - sum_hat_D - CD_min

                # Update position
                y_next = min(C_Y - 1, max(y + v, 0))
                # end = time.time()
                # tot_time += end - start


                can_spawn_wall = s_p1_m_CD_min > 0
                if can_spawn_wall:
                    k = C_M - 1
                    for ii in range(1, C_M - 1):
                        if hat_D[ii] == 0:
                            k = ii
                            break
                    prev_h = hat_H[k]
                p_s = max(min(s_p1_m_CD_min / (C_X - CD_min), 1.0), 0.0)
                wall_p_s = p_s / len(W_h)
                wall_dist = min(C_X - 1, CD_min + max(s_p1_m_CD_min - 1, 0))

                for l, u in enumerate(input_space):
                    probs = {}
                    prob = 1.0

                    W_flap = [0]
                    if u == CU_strong:
                        W_flap = CW_v
                        prob = 1.0 / len(W_flap)

                    # spawn_probability
                    wall_prob = prob * wall_p_s

                    for w_flap in W_flap:
                        # No new wall
                        # start = time.time()
                        v_next = min(CV_max, max(v + u + w_flap - C_g, -CV_max))
                        ns = (y_next, v_next, *hat_D, *hat_H)
                        # end = time.time()
                        # tot_time += end - start

                        # start = time.time()
                        j = self._state_indexing.get(ns, -1)

                        if j != -1:
                            if j not in probs:
                                probs[j] = 0.0
                            probs[j] += prob * (1 - p_s)


                        if can_spawn_wall:
                            # New wall
                            # spawn obstacle
                            hat_D[k] = wall_dist

                            for w_h in W_h:
                                hat_H[k] = w_h

                                ns2 = (y_next, v_next, *hat_D, *hat_H)

                                j = self._state_indexing.get(ns2, -1)
                                if j != -1:
                                    if j not in probs:
                                        probs[j] = 0.0
                                    probs[j] += wall_prob
                            hat_D[k] = 0
                            hat_H[k] = prev_h
                        # end = time.time()
                        # tot_time2 += end - start
                    rows_extend[l]([i] * len(probs))
                    cols_extend[l](probs.keys())
                    data_extend[l](probs.values())

            sP = []
            for l in range(C_L):
                sP_l_coo = scipy.sparse.coo_matrix((data[l], (rows[l], cols[l])), shape=(C_K, C_K))
                sP.append(sP_l_coo.tocsr())
            
            self._sparse_transition_probs = sP
            self._cached_C = C
        else:
            import numpy as np
            # Normal caching
            P = np.zeros((C_K, C_K, C_L))
            
            data = [[] for _ in range(C_L)]
            rows = [[] for _ in range(C_L)]
            cols = [[] for _ in range(C_L)]

            data_extend = [data[l].extend for l in range(C_L)]
            rows_extend = [rows[l].extend for l in range(C_L)]
            cols_extend = [cols[l].extend for l in range(C_L)]

            # tot_time = 0
            # tot_time2 = 0

            half = (C_G - 1) // 2

            for i, x in enumerate(state_space):
                if x[2] == 0 and not (iig := abs(x[0] - x[2 + C_M]) <= half):
                    continue
                else:
                    iig = True # to save time

                # start = time.time()
                y, v, hat_D, hat_H = x[0], x[1], list(x[2 : 2 + C_M]), list(x[2 + C_M :])

                
                # Update walls
                if hat_D[0] == 0 and iig:
                    hat_D[0] = hat_D[1] - 1
                    hat_H[0] = hat_H[1]
                    for k in range(1, C_M - 1):
                        hat_D[k] = hat_D[k + 1]
                        hat_H[k] = hat_H[k + 1]
                    hat_D[C_M-1] = 0
                    hat_H[C_M-1] = W_h[0]
                else:
                    hat_D[0] = hat_D[0] - 1
                    
                sum_hat_D = sum(hat_D)

                # Check if new obstacle is spawned
                s_p1_m_CD_min = C_X - sum_hat_D - CD_min

                # Update position
                y_next = min(C_Y - 1, max(y + v, 0))
                # end = time.time()
                # tot_time += end - start


                can_spawn_wall = s_p1_m_CD_min > 0
                if can_spawn_wall:
                    k = C_M - 1
                    for ii in range(1, C_M - 1):
                        if hat_D[ii] == 0:
                            k = ii
                            break
                    prev_h = hat_H[k]
                p_s = max(min(s_p1_m_CD_min / (C_X - CD_min), 1.0), 0.0)
                wall_p_s = p_s / len(W_h)
                wall_dist = min(C_X - 1, CD_min + max(s_p1_m_CD_min - 1, 0))

                for l, u in enumerate(input_space):
                    probs = {}
                    prob = 1.0

                    W_flap = [0]
                    if u == CU_strong:
                        W_flap = CW_v
                        prob = 1.0 / len(W_flap)

                    # spawn_probability
                    wall_prob = prob * wall_p_s

                    for w_flap in W_flap:
                        # No new wall
                        # start = time.time()
                        v_next = min(CV_max, max(v + u + w_flap - C_g, -CV_max))
                        ns = (y_next, v_next, *hat_D, *hat_H)
                        # end = time.time()
                        # tot_time += end - start

                        # start = time.time()
                        j = self._state_indexing.get(ns, -1)

                        if j != -1:
                            if j not in probs:
                                probs[j] = 0.0
                            probs[j] += prob * (1 - p_s)


                        if can_spawn_wall:
                            # New wall
                            # spawn obstacle
                            hat_D[k] = wall_dist

                            for w_h in W_h:
                                hat_H[k] = w_h

                                ns2 = (y_next, v_next, *hat_D, *hat_H)

                                j = self._state_indexing.get(ns2, -1)
                                if j != -1:
                                    if j not in probs:
                                        probs[j] = 0.0
                                    probs[j] += wall_prob
                            hat_D[k] = 0
                            hat_H[k] = prev_h
                        # end = time.time()
                        # tot_time2 += end - start
                    rows_extend[l]([i] * len(probs))
                    cols_extend[l](probs.keys())
                    data_extend[l](probs.values())
                    for j, pb in probs.items():
                        P[i, j, l] = pb

            sP = []
            for l in range(C_L):
                sP_l_coo = scipy.sparse.coo_matrix((data[l], (rows[l], cols[l])), shape=(C_K, C_K))
                sP.append(sP_l_coo.tocsr())

            self._transition_probs = P
            self._sparse_transition_probs = sP
            self._cached_C = C

        # print("tot time: ", tot_time, tot_time2)

    def sparseTransitionProbabilities(self, C: Const):
        if not hasattr(self, '_sparse_transition_probs') or C != self._cached_C:
            if hasattr(self, '_state_indexing'):
                del self._state_indexing
            self._computeCaches(C, caller='sparse')
        return self._sparse_transition_probs

    # @property
    def transitionProbabilities(self, C: Const):
        if not hasattr(self, '_transition_probs') or C != self._cached_C:
            if hasattr(self, '_state_indexing'):
                del self._state_indexing
            self._computeCaches(C, caller='normal')
        return self._transition_probs
    
cachedTransProbs = CacheTransitionProbabilities()