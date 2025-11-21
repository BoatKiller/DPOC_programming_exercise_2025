"""test.py

Python script generating tests by trying random parameters and keeping 
those for which the solution implemented in Solver.py does not throw any error.
The tests

Dynamic Programming and Optimal Control
Fall 2025
Programming Exercise

Author: Jérémie Pierre
"""

import os
import argparse
import pickle
import numpy as np
import time
from random import Random
from timeout import timeout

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
    
@timeout(2)
def get_K(C: Const):
    return C.K

def run_test(test_dir, test_nr: int) -> None:
    """Run a single test case.
    
    Args:
        test_nr (int): Test case number.
    """
    

    correct = False
    rng = Random(time.time_ns())

    while (not correct):
        try:
            
            overrides = {}
            # {'X': 8, 'Y': 8, 'V_max': 2, 'U_no_flap': 0, 'U_weak': 2, 'U_strong': 3, 'V_dev': 1, 'D_min': 4, 'G': 1, 'S_h': [0, 6], 'g': 1, 'lam_weak': 0.5, 'lam_strong': 0.7}
            overrides['X'] = rng.randrange(0, 30)
            overrides['Y'] = rng.randrange(0, 30)

            overrides['V_max'] = rng.randrange(0, 10)

            overrides['U_no_flap'] = 0
            overrides['U_weak'] = rng.randrange(1, 8)
            overrides['U_strong'] = overrides['U_weak'] + rng.choice(range(0, 8))
            overrides['V_dev'] = rng.randrange(0, min(6, overrides['U_strong']))

            overrides['D_min'] = rng.randrange(1, overrides['X'])
            overrides['G'] = 2 * rng.randrange(0, 6) + 1
            overrides['S_h'] = rng.choices(range(0, overrides['Y']), k=rng.randrange(1, 7))
            overrides['g'] = rng.randrange(1, 6)

            overrides['lam_strong'] = rng.random()
            overrides['lam_weak'] = overrides['lam_strong'] * rng.random()
            
            C = apply_overrides_and_instantiate(overrides)

            print("size:", get_K(C))

            if C.K > 35_000 or C.K < 2_000:
                continue

            # Compute fresh
            P = compute_transition_probabilities(C)
            Q = compute_expected_stage_cost(C)
            print("Shape of P:", np.shape(P))

            start = time.time()
            J_opt, u_opt = solution(C)
            end = time.time()
            # if end - start < 15 and rng.random() > 0.25:
            #     continue
            print(f"Test {test_nr}:", end - start, "s", overrides)
            correct = True
        except KeyboardInterrupt:
            return
        except:
            print("INCORRECT")
            continue

    print("Saving test...")
    with open(f"{test_dir}/test{test_nr}.pkl", "wb") as f:
        pickle.dump(overrides, f, protocol=pickle.HIGHEST_PROTOCOL)

    # np.savez_compressed(f"{test_dir}/test{test_nr}.npz", P=P, Q=Q, J=J_opt, u=u_opt)

def main(test_dir) -> None:
    os.makedirs(test_dir, exist_ok=True)

    n_tests = 10

    prev_n_tests = 0
    while os.path.exists(f"{test_dir}/test{prev_n_tests}.pkl"):
        prev_n_tests += 1

    for test_nr in range(prev_n_tests, prev_n_tests + n_tests):
        print("Starting test", test_nr)
        run_test(test_dir, test_nr)
    print("-----------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom_test_dir", type=str, default="custom_tests")
    args = parser.parse_args()
    main(args.custom_test_dir)
