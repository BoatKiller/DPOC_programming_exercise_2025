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
    C = apply_overrides_and_instantiate(overrides)

    # Compute fresh
    start = time.time()
    P = compute_transition_probabilities(C)
    # sha = np.shape(P)
    # cou = np.count_nonzero(P)
    # print("Shape of P:", sha, cou, cou / (sha[0] * sha[1] * sha[2]))
    Q = compute_expected_stage_cost(C)
    end = time.time()
    pq_time = end - start
    
    numIters = 10
    sol_time = np.zeros(numIters)
    for i in range(numIters):
        start = time.time()
        J_opt, u_opt = solution(C)
        end = time.time()
        sol_time[i] = end - start

    print(f"Test {test_nr}:", pq_time, np.mean(sol_time), np.var(sol_time))
    

def main(test_dir) -> None:
    """Main function to run all tests."""
    test_nr = 0
    while os.path.exists(f"{test_dir}/test{test_nr}.pkl"):
        run_test(test_dir, test_nr)
        test_nr += 1
    print("-----------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom_test_dir", type=str, default="custom_tests")
    args = parser.parse_args()
    main(args.custom_test_dir)
