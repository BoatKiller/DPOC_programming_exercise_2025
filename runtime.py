"""test.py

Python script containg some tests to check correctness of the implementation.
NOTE: these tests are not exhaustive. You can add more tests if you want.
Passing all tests here does not guarantee full correctness of your code.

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

import pickle
import numpy as np
import argparse
import time
import os

from Const import Const
from ComputeTransitionProbabilities import compute_transition_probabilities
from ComputeExpectedStageCosts import compute_expected_stage_cost
from Solver import solution

RTOL = 1e-4
ATOL = 1e-7

def apply_overrides_and_instantiate(overrides: dict) -> Const:
    """Apply overrides to Const class and instantiate it.
    
    Args:
        overrides (dict): Dictionary with attribute names as keys and
            the values to override as values.
        
    Returns:
        Const: Instance of Const with overridden attributes.
    """
    for k, v in overrides.items():
        if hasattr(Const, k):
            setattr(Const, k, v)
    return Const()
    

def run_test(test_dir, test_nr: int) -> None:
    """Run a single test case.
    
    Args:
        test_nr (int): Test case number.
    """
    # Load constants overrides
    with open(f"{test_dir}/test{test_nr}.pkl", "rb") as f:
        overrides = pickle.load(f)

    numIters = 20
    sol_time = np.zeros(numIters)
    for i in range(numIters):
        start = time.time()
        C = apply_overrides_and_instantiate(overrides)
        import utils
        sP = utils.cachedTransProbs.sparseTransitionProbabilities(C)
        Q = compute_expected_stage_cost(C)
        end = time.time()
        sol_time[i] = end - start
    
    pq_time = np.mean(sol_time)
    
    numIters = 20
    sol_time = np.zeros(numIters)
    for i in range(numIters):
        start = time.time()
        C = apply_overrides_and_instantiate(overrides)
        J_opt, u_opt = solution(C)
        end = time.time()
        sol_time[i] = end - start

    print(f"Test {test_nr}:", pq_time, np.mean(sol_time), np.var(sol_time))
    return np.mean(sol_time)
    

def main(test_dir, test_main) -> None:
    """Main function to run all tests."""

    if test_main:
        numIters = 20

        sol_time = np.zeros(numIters)
        for i in range(numIters):
            start = time.time()
            C = Const()
            import utils
            sP = utils.cachedTransProbs.sparseTransitionProbabilities(C)
            Q = compute_expected_stage_cost(C)
            end = time.time()
            sol_time[i] = end - start
        
        pq_time = np.mean(sol_time)

        sol_time = np.zeros(numIters)
        for i in range(numIters):
            C = Const()
            start = time.time()
            J_opt, u_opt = solution(C)
            end = time.time()
            sol_time[i] = end - start
            print(sol_time[i])

        print(f"Test main:", pq_time, np.mean(sol_time), np.var(sol_time))

    test_nr = 0
    t_sum = 0
    while os.path.exists(f"{test_dir}/test{test_nr}.pkl"):
        t_i = run_test(test_dir, test_nr)
        t_sum += t_i
        test_nr += 1
    print("-----------")
    print('sum:', t_sum)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom_test_dir", type=str, default="custom_tests")
    parser.add_argument("--test_main", action="store_true")
    args = parser.parse_args()
    main(args.custom_test_dir, args.test_main)
