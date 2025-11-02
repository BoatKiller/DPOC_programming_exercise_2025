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
from utils import cachedTransProbs
import time
from scipy.optimize import linprog
from scipy import linalg
import scipy.sparse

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
    l_opt_r = np.arange(C.K) * 3
    
    RTOL = 0
    ATOL = 1e-8
    
    # You're free to use the functions below, implemented in the previous
    # tasks, or come up with something else.
    # If you use them, you need to add the corresponding imports 
    # at the top of this file.
    # P = compute_transition_probabilities(C)
    sP = cachedTransProbs.sparseTransitionProbabilities(C)
    Q = compute_expected_stage_cost(C)
    
    # TODO: implement Value Iteration, Policy Iteration, Linear Programming 
    # or a combination of these

    # Policy Iteration
    V0 = np.zeros(C.K)
    Vn = np.zeros(C.K)

    numIter = 0


    start1 = time.time()
    c = np.ones(C.K) * -1
    b = Q.T.ravel()
    bnd = [(None, 0)] * C.K
    identity_csr = scipy.sparse.eye(C.K, format='csr')

    A_blocks = [identity_csr - sP[l] for l in range(C.L)]
    A = scipy.sparse.vstack(A_blocks, format='csr') 

    end1 = time.time()
    print(end1 - start1)
    start1 = end1

    res = linprog(c, A_ub=A, b_ub=b, bounds=bnd, method='highs-ds') # TODO: better evaluate the different methods (average over multiple runs)
    if not res.success:
        print("ERROR, linprog returned:", res)

    J_opt = res.x

    end1 = time.time()
    print(end1 - start1)


    # last_u = np.zeros(C.K)
    # ind = np.arange(C.K)

    # print('Preparing Pr...')
    # start1 = time.time()
    # Pr = P.transpose((0, 2, 1)).reshape(-1, C.K) # TODO encode Pr as a sparse matrix

    # end1 = time.time()
    # print("Done:", end1 - start1, np.shape(Pr))


    # while numIter == 0 or (not np.allclose(Vn, V0, rtol=RTOL, atol=ATOL)): # and np.sum(np.abs(last_u - u_opt)) > ATOL):
    #     numIter += 1
    #     if numIter % 1 == 0:
    #         end = time.time()
    #         print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), np.sum(np.abs(last_u - u_opt)), end - start)
    #         start = end

    #     # V0 = Vn.copy()
    #     last_u = u_opt.copy()
    #     print("Hey!")
    #     start1 = time.time()
    #     # G = np.zeros(C.K)
    #     # Pi = np.zeros((C.K, C.K))
    #     # G = np.array([Q[i, l] for i, l in enumerate(l_opt)])
    #     # Pi = np.array([P[i, :, l] for i, l in enumerate(l_opt)])
        
    #     G = Q[ind, l_opt]
    #     Pi = Pr[l_opt_r, :] # Pi is sparse !!!
    #     print(np.sum(Pi))

    #     # for i in range(C.K):
    #     #     G[i] = Q[i, l_opt[i]]
    #         # Pi[i, :] = P[i, :, l_opt[i]]
    #     end1 = time.time()
    #     print(end1 - start1, np.shape(Pi), np.shape(G))
    #     start1 = end1

    #     print("Computing csr...")
    #     I_csr = scipy.sparse.eye(C.K, format='csr')

    #     A_csr = I_csr - scipy.sparse.csr_matrix(Pi)

    #     end1 = time.time()
    #     print("Done:", end1 - start1)
    #     start1 = end1

    #     print("Solving (I-P)V = G...")
    #     # return
    #     Vn = scipy.sparse.linalg.spsolve(A_csr, G)
    #     # print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), end - start)

    #     end1 = time.time()
    #     print("Solved!", end1 - start1)
    #     for _ in range(15):
    #         V0 = Vn.copy()
    #         # Vn = np.ones(C.K) * np.inf
    #         # last_u = u_opt.copy()

    #         # all_costs = Q + np.einsum('ijl,j->il', P, V0, optimize=True)

    #         PrV0 = np.dot(Pr, V0)
    #         all_costs = Q + PrV0.reshape(C.K, C.L)

    #         l_opt = np.argmin(all_costs, axis=1)
    #         u_opt = np.array(C.input_space)[l_opt] 
            
    #         Vn = all_costs[ind, l_opt]
    #         l_opt_r = 3 * ind + l_opt



    #         # for i in range(C.K):
    #         #     maxC = np.inf
    #         #     for l, u in enumerate(C.input_space):
    #         #         new_cost = Q[i, l] + np.dot(Pr[3 * i + l, :], V0)
    #         #         if new_cost < maxC:
    #         #             maxC = new_cost
    #         #             u_opt[i] = u
    #         #             l_opt[i] = l
    #         #             l_opt_r[i] = 3 * i + l
    #         #     Vn[i] = maxC

    #         diffAbs = np.abs(V0 - Vn)
    #         maxAbs = np.max(diffAbs)
    #         print(numIter, maxAbs, maxAbs / ATOL)
    #         if maxAbs < ATOL: # or np.sum(np.abs(last_u - u_opt)) < ATOL:
    #             break
            
    # J_opt = Vn

    new_costs = [sP[l].dot(J_opt) for l in range(C.L)]
    # TODO maybe optimize this further :)
    for i in range(C.K):
        maxC = np.inf
        for l, u in enumerate(C.input_space):
            new_cost = Q[i, l] + new_costs[l][i] # P[i, :, l] could be a sparse matrix (or a row of a sparse matrix)
            if new_cost < maxC:
                maxC = new_cost
                u_opt[i] = u
    
    print("num iters:", numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)))
    print("total time:", time.time() - real_start)
    print(J_opt)
    return J_opt, u_opt
