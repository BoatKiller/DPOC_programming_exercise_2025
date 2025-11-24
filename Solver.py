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
from ComputeExpectedStageCosts import compute_expected_stage_cost
from utils import cachedTransProbs
from scipy.optimize import linprog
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
    C_K = cachedTransProbs.K(C) # NOT using C.K as it calls C.state_space, which I don't want to use

    J_opt = np.zeros(C_K)
    u_opt = np.zeros(C_K)
    l_opt = np.zeros(C_K, dtype=int)
    # l_opt_r = np.arange(C_K) * 3
    
    # RTOL = 0
    # ATOL = 1e-8
    
    # You're free to use the functions below, implemented in the previous
    # tasks, or come up with something else.
    # If you use them, you need to add the corresponding imports 
    # at the top of this file.
    # P = compute_transition_probabilities(C)
    sP = cachedTransProbs.sparseTransitionProbabilities(C)
    Q = compute_expected_stage_cost(C)

    # Linear Programming
    # V0 = np.zeros(C_K)
    # Vn = np.zeros(C_K)

    # numIter = 0


    c = np.ones(C_K) * -1
    b = Q.T.ravel()
    bnd = [(None, 0)] * C_K
    identity_csr = scipy.sparse.eye(C_K, format='csr')

    A_blocks = [identity_csr - sP[l] for l in range(C.L)]
    A = scipy.sparse.vstack(A_blocks, format='csr') 

    res = linprog(c, A_ub=A, b_ub=b, bounds=bnd, method='highs-ds', options={'simplex_dual_edge_weight_strategy':'dantzig'}) # ds clearly better than ipm for this problem
    if not res.success:
        print("ERROR, linprog returned:", res)

    J_opt = res.x


    # last_u = np.zeros(C_K)
    # ind = np.arange(C_K)

    # print('Preparing Pr...')
    # Pr = P.transpose((0, 2, 1)).reshape(-1, C_K) # TODO encode Pr as a sparse matrix

    # print("Done:", np.shape(Pr))


    # while numIter == 0 or (not np.allclose(Vn, V0, rtol=RTOL, atol=ATOL)): # and np.sum(np.abs(last_u - u_opt)) > ATOL):
    #     numIter += 1
    #     if numIter % 1 == 0:
    #         print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), np.sum(np.abs(last_u - u_opt)))

    #     # V0 = Vn.copy()
    #     last_u = u_opt.copy()
    #     print("Hey!")
    #     # G = np.zeros(C_K)
    #     # Pi = np.zeros((C_K, C_K))
    #     # G = np.array([Q[i, l] for i, l in enumerate(l_opt)])
    #     # Pi = np.array([P[i, :, l] for i, l in enumerate(l_opt)])
        
    #     G = Q[ind, l_opt]
    #     Pi = Pr[l_opt_r, :] # Pi is sparse !!!
    #     print(np.sum(Pi))

    #     # for i in range(C_K):
    #     #     G[i] = Q[i, l_opt[i]]
    #         # Pi[i, :] = P[i, :, l_opt[i]]

    #     print("Computing csr...")
    #     I_csr = scipy.sparse.eye(C_K, format='csr')

    #     A_csr = I_csr - scipy.sparse.csr_matrix(Pi)

    #     print("Solving (I-P)V = G...")
    #     # return
    #     Vn = scipy.sparse.linalg.spsolve(A_csr, G)
    #     # print(numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn)/ (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)), end - start)

    #     for _ in range(15):
    #         V0 = Vn.copy()
    #         # Vn = np.ones(C_K) * np.inf
    #         # last_u = u_opt.copy()

    #         # all_costs = Q + np.einsum('ijl,j->il', P, V0, optimize=True)

    #         PrV0 = np.dot(Pr, V0)
    #         all_costs = Q + PrV0.reshape(C_K, C.L)

    #         l_opt = np.argmin(all_costs, axis=1)
    #         u_opt = np.array(C.input_space)[l_opt] 
            
    #         Vn = all_costs[ind, l_opt]
    #         l_opt_r = 3 * ind + l_opt



    #         # for i in range(C_K):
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

    new_costs = scipy.sparse.vstack(sP).dot(J_opt)
    new_costs = Q.T + new_costs.reshape((C.L, C_K))

    l_opt = np.argmin(new_costs, axis=0)
    u_opt = np.array(C.input_space)[l_opt]
    
    # print("num iters:", numIter, np.max(np.abs(V0 - Vn)), np.max(np.abs((V0 - Vn) / (ATOL + RTOL * np.abs(V0)))), np.sum(np.abs(V0 - Vn)))
    # print(J_opt)
    return J_opt, u_opt
