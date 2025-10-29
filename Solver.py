"""Solver.py

Template to solve the stochastic shortest path problem.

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
from ComputeTransitionProbabilities import compute_transition_probabilities
from ComputeExpectedStageCosts import compute_expected_stage_cost
import time

def solution(C: Const) -> tuple[np.array, np.array]:
    """Computes the optimal cost and the optimal control policy. 
    
    You can solve the SSP by any method:
    - Value Iteration
    - Policy Iteration
    - Linear Programming
    - A combination of the above
    - Others?

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: The optimal cost to go for the stochastic SPP, 
            of shape (C.K,), where C.K is the number of states.
        np.array: The optimal control policy for the stochastic SPP, 
            of shape (C.K,), where each entry is in {0,...,C.L-1}.
    """
    start = time.time()
    real_start = start

    J_opt = np.zeros(C.K)
    u_opt = np.zeros(C.K)
    l_opt = np.zeros(C.K, dtype=int)

    RTOL = 1e-6
    ATOL = 1e-7
    
    # You're free to use the functions below, implemented in the previous
    # tasks, or come up with something else.
    # If you use them, you need to add the corresponding imports 
    # at the top of this file.
    P = compute_transition_probabilities(C)
    Q = compute_expected_stage_cost(C)
    
    # TODO: implement Value Iteration, Policy Iteration, Linear Programming 
    # or a combination of these

    # Policy Iteration
    V0 = np.zeros(C.K)
    Vn = np.zeros(C.K)

    numIter = 0
    maxIters = 1000

    while numIter == 0 or not np.allclose(Vn, V0, rtol=RTOL, atol=ATOL):
        numIter += 1
        if numIter % 1 == 0:
            end = time.time()
            print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), end - start)
            start = end
        # V0 = Vn.copy()
        # Vn = np.ones(C.K) * np.inf

        # G = np.zeros(C.K)
        # Pi = np.zeros((C.K, C.K))
        # for i in range(C.K):
        #     G[i] = Q[i, l_opt[i]]
        #     Pi[i, :] = P[i, :, l_opt[i]]
        # Vn = np.linalg.solve(np.identity(C.K) - Pi, G)
        # print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), end - start)

        for _ in range(10):
            V0 = Vn.copy()
            Vn = np.ones(C.K) * np.inf
            for i in range(C.K):
                # maxC = np.inf
                for l, u in enumerate(C.input_space):
                    new_cost = Q[i, l] + 0.8 * np.dot(P[i, :, l], V0)
                    if new_cost < Vn[i]:
                        Vn[i] = new_cost
                        u_opt[i] = u
                        l_opt[i] = l
            # print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), end - start)
            if np.allclose(Vn, V0, rtol=RTOL, atol=ATOL):
                break

        if numIter >= maxIters:
            print("max difference: ", np.max(np.abs(V0 - Vn)))
            break
    J_opt = Vn
    
    print("num iters:", numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)))
    print("total time:", time.time() - real_start)
    print(J_opt)
    return J_opt, u_opt
