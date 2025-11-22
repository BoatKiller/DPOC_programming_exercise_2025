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
import scipy.sparse
import time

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

    def state_to_index(self, x: Tuple[int, ...], C: Const) -> int:
        """Get index of state x = (y, v, d1, d2, ..., dM, h1, h2, ..., hM).
        
        Args:
            x: state tuple (y, v, d1, d2, ..., dM, h1, h2, ..., hM)
        
        Returns:
            int: index of state x in state_space
            or -1 if x is not a valid state
        """
        if not hasattr(self, '_state_indexing'):
            # print('!!!')
            # Caching
            index: dict[Tuple[int, ...], int] = {}
            for idx, s in enumerate(C.state_space):
                index[s] = idx
            self._state_indexing = index
            
        val = self._state_indexing.get(x, -1)
        return val

    def _computeCaches(self, C: Const, caller: str):

        if caller == 'sparse':
            # Sparse caching

            data = [[] for _ in range(C.L)]
            rows = [[] for _ in range(C.L)]
            cols = [[] for _ in range(C.L)]

            state_space = C.state_space
            input_space = C.input_space
            W_h = C.S_h
            C_K = C.K
            C_M = C.M
            C_X = C.X
            C_Y = C.Y
            CW_v = C.W_v
            CU_strong = C.U_strong
            CV_max = C.V_max
            CD_min = C.D_min
            C_g = C.g
            sti = self.state_to_index

            # tot_time = 0
            # tot_time2 = 0

            for i in range(C_K):
                x = state_space[i]

                if is_collision(C, x[0], x[2], x[2 + C_M]): # not really needed, but nice
                    continue

                # start = time.time()
                y, v, hat_D, hat_H = x[0], x[1], list(x[2 : 2 + C_M]), list(x[2 + C_M :])
                prob = 1.0

                
                # Update walls
                if is_passing(C, y, hat_D[0], hat_H[0]):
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
                for l, u in enumerate(input_space):
                    probs = {}

                    W_flap = [0]
                    if u == CU_strong:
                        W_flap = CW_v
                        prob *= 1.0 / len(W_flap)
                    for w_flap in W_flap:
                        # No new wall
                        # start = time.time()
                        v_next = min(CV_max, max(v + u + w_flap - C_g, -CV_max))
                        ns = (y_next, v_next, *hat_D, *hat_H)
                        # end = time.time()
                        # tot_time += end - start
                        # spawn_probability
                        p_s = max(min(s_p1_m_CD_min / (C_X - CD_min), 1.0), 0.0)

                        # start = time.time()
                        j = sti(ns, C)

                        if j != -1:
                            if j not in probs:
                                probs[j] = 0.0
                            probs[j] += prob * (1 - p_s)


                        if can_spawn_wall:
                            # New wall
                            # spawn obstacle
                            k = C_M - 1
                            for ii in range(1, C_M - 1):
                                if hat_D[ii] == 0:
                                    k = ii
                                    break
                            hat_D[k] = min(C_X - 1, CD_min + max(s_p1_m_CD_min - 1, 0))
                            # New wall
                            prev_h = hat_H[k]
                            for w_h in W_h:
                                hat_H[k] = w_h

                                ns2 = (y_next, v_next, *hat_D, *hat_H)

                                j = sti(ns2, C)
                                if j != -1:
                                    if j not in probs:
                                        probs[j] = 0.0
                                    probs[j] += prob * p_s / len(W_h)
                            hat_D[k] = 0
                            hat_H[k] = prev_h
                        # end = time.time()
                        # tot_time2 += end - start
                    for j, pb in probs.items():
                        rows[l].append(i)
                        cols[l].append(j)
                        data[l].append(pb)
            sP = []
            for l in range(C.L):
                sP_l_coo = scipy.sparse.coo_matrix((data[l], (rows[l], cols[l])), shape=(C_K, C_K))
                sP.append(sP_l_coo.tocsr())
            
            self._sparse_transition_probs = sP
            self._cached_C = C
        else:
            # Normal caching
            P = np.zeros((C.K, C.K, C.L))
            
            indptr = np.zeros((C.L, C.K + 1))
            indices = [[] for _ in range(C.L)]
            indLen = [0] * C.L
            data = [[] for _ in range(C.L)]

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
            sti = self.state_to_index
            # tot_time = 0
            # tot_time2 = 0

            for i in range(C_K):
                for l in range(C_L):
                    indptr[l, i] = indLen[l]
                x = state_space[i]

                if is_collision(C, x[0], x[2], x[2 + C_M]): # not really needed, but nice
                    continue

                # start = time.time()
                y, v, hat_D, hat_H = x[0], x[1], list(x[2 : 2 + C_M]), list(x[2 + C_M :])
                prob = 1.0

                
                # Update walls
                if is_passing(C, y, hat_D[0], hat_H[0]):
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
                for l, u in enumerate(input_space):
                    js = set()
                    W_flap = [0]
                    if u == CU_strong:
                        W_flap = CW_v
                        prob *= 1.0 / len(W_flap)
                    for w_flap in W_flap:
                        # No new wall
                        # start = time.time()
                        v_next = min(CV_max, max(v + u + w_flap - C_g, -CV_max))
                        ns = (y_next, v_next, *hat_D, *hat_H)
                        # end = time.time()
                        # tot_time += end - start
                        # spawn probability
                        p_s = max(min(s_p1_m_CD_min / (C_X - CD_min), 1.0), 0.0)

                        # start = time.time()
                        j = sti(ns, C)
                        if j != -1:
                            js.add(j)
                            P[i, j, l] += prob * (1 - p_s)


                        if can_spawn_wall:
                            # New wall
                            # spawn obstacle
                            k = C_M - 1
                            for ii in range(1, C_M - 1):
                                if hat_D[ii] == 0:
                                    k = ii
                                    break
                            hat_D[k] = min(C_X - 1, CD_min + max(s_p1_m_CD_min - 1, 0))
                            # New wall
                            prev_h = hat_H[k]
                            for w_h in W_h:
                                hat_H[k] = w_h

                                ns = (y_next, v_next, *hat_D, *hat_H)

                                j = sti(ns, C)
                                if j != -1:
                                    js.add(j)
                                    P[i, j, l] += prob * p_s / len(W_h)
                            hat_D[k] = 0
                            hat_H[k] = prev_h
                        # end = time.time()
                        # tot_time2 += end - start
                    for j in js:
                        indices[l].append(j)
                        data[l].append(P[i, j, l])
                        indLen[l] += 1
            sP = []
            for l in range(C_L):
                indptr[l, C_K] = indLen[l]
                sP.append(scipy.sparse.csr_matrix((data[l], indices[l], indptr[l]), shape=(C_K, C_K)))
            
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
    def transitionProbabilities(self, C: Const) -> np.array:
        if not hasattr(self, '_transition_probs') or C != self._cached_C:
            if hasattr(self, '_state_indexing'):
                del self._state_indexing
            self._computeCaches(C, caller='normal')
        return self._transition_probs
    
cachedTransProbs = CacheTransitionProbabilities()