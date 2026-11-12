"""
Data generation for quadratic equations.
"""

import numpy as np
from typing import Tuple, Dict, List


# Roots scale as 1/a, so near-zero a produces huge targets that dominate MSE.
# Restricting |a| >= 0.5 keeps targets bounded (R^2 went from ~0 to 0.98+).
MIN_ABS_A = 0.5

# Relative tolerance for treating the discriminant as zero. Inputs are stored as
# float32, so an exactly repeated root computed in float64 can drift to a
# discriminant of ~1e-5 after rounding; an absolute 1e-10 test would misfile it.
DISC_REL_TOL = 1e-4

TWO_REAL, ONE_REAL, COMPLEX = "Two real roots", "One real root", "Complex roots"


def classify_roots(a: float, b: float, c: float, rel_tol: float = DISC_REL_TOL) -> str:
    """Return the root type of ax² + bx + c, using a scale-aware zero test."""
    discriminant = b * b - 4 * a * c
    scale = max(b * b, abs(4 * a * c), 1.0)
    if abs(discriminant) <= rel_tol * scale:
        return ONE_REAL
    return TWO_REAL if discriminant > 0 else COMPLEX


def solve_quadratic(a: float, b: float, c: float) -> Tuple[complex, complex, str]:
    """Solve quadratic equation ax² + bx + c = 0."""
    if abs(a) < 1e-10:
        return complex(0, 0), complex(0, 0), "Invalid"

    root_type = classify_roots(a, b, c)
    discriminant = b**2 - 4*a*c

    if root_type == TWO_REAL:
        root1 = (-b + np.sqrt(discriminant)) / (2*a)
        root2 = (-b - np.sqrt(discriminant)) / (2*a)
        return root1, root2, root_type
    elif root_type == ONE_REAL:
        root = -b / (2*a)
        return root, root, root_type
    else:
        real_part = -b / (2*a)
        imag_part = np.sqrt(-discriminant) / (2*a)
        return complex(real_part, imag_part), complex(real_part, -imag_part), root_type


def make_target(a: float, b: float, c: float) -> Tuple[List[float], str]:
    """Build the 4-value target [r1_real, r2_real, r1_imag, r2_imag] and root type."""
    root1, root2, root_type = solve_quadratic(a, b, c)
    if root_type == COMPLEX:
        return [root1.real, root2.real, root1.imag, root2.imag], root_type
    return [float(np.real(root1)), float(np.real(root2)), 0.0, 0.0], root_type


def sample_a(a_range: Tuple[float, float], min_abs_a: float = MIN_ABS_A) -> float:
    """Sample a uniformly from a_range, rejecting values with |a| < min_abs_a."""
    lo, hi = a_range
    if lo > -min_abs_a and hi < min_abs_a:
        raise ValueError(f"a_range {a_range} contains no values with |a| >= {min_abs_a}")
    while True:
        a = np.random.uniform(lo, hi)
        if abs(a) >= min_abs_a:
            return a


def _as_float32(*values: float) -> Tuple[float, ...]:
    """Round coefficients to float32 so targets match the stored inputs exactly."""
    return tuple(float(np.float32(v)) for v in values)


def generate_data(num_samples: int = 10000, a_range: Tuple[float, float] = (-10, 10),
                   b_range: Tuple[float, float] = (-10, 10), c_range: Tuple[float, float] = (-10, 10),
                   min_abs_a: float = MIN_ABS_A) -> Dict[str, np.ndarray]:
    """Generate uniform training data."""
    inputs, targets = [], []

    for _ in range(num_samples):
        a, b, c = _as_float32(sample_a(a_range, min_abs_a),
                              np.random.uniform(*b_range), np.random.uniform(*c_range))
        target, _ = make_target(a, b, c)
        inputs.append([a, b, c])
        targets.append(target)

    return {'inputs': np.array(inputs, dtype=np.float32), 'targets': np.array(targets, dtype=np.float32)}


def generate_stratified_data(num_samples: int = 10000, a_range: Tuple[float, float] = (-10, 10),
                             b_range: Tuple[float, float] = (-10, 10), c_range: Tuple[float, float] = (-10, 10),
                             min_abs_a: float = MIN_ABS_A) -> Dict[str, np.ndarray]:
    """Generate data balanced across two real, complex, and repeated roots."""
    inputs, targets = [], []
    samples_per_type = num_samples // 3

    # Two real roots and complex roots: rejection-sample random coefficients.
    for wanted in (TWO_REAL, COMPLEX):
        count = 0
        while count < samples_per_type:
            a, b, c = _as_float32(sample_a(a_range, min_abs_a),
                                  np.random.uniform(*b_range), np.random.uniform(*c_range))
            target, root_type = make_target(a, b, c)
            if root_type == wanted:
                inputs.append([a, b, c])
                targets.append(target)
                count += 1

    # Repeated roots: choose c so the discriminant is exactly zero (c = b²/4a).
    # Skip draws whose c falls outside c_range so the class matches the other two.
    count, attempts = 0, 0
    while count < samples_per_type:
        attempts += 1
        if attempts > 1000 * max(samples_per_type, 1):
            raise ValueError(f"Could not generate repeated-root samples with c in {c_range}")
        a = sample_a(a_range, min_abs_a)
        b = np.random.uniform(*b_range)
        c = b**2 / (4*a)
        if not (c_range[0] <= c <= c_range[1]):
            continue
        a, b, c = _as_float32(a, b, c)
        target, root_type = make_target(a, b, c)
        if root_type != ONE_REAL:
            continue
        inputs.append([a, b, c])
        targets.append(target)
        count += 1

    indices = np.random.permutation(len(inputs))
    return {'inputs': np.array(inputs, dtype=np.float32)[indices], 'targets': np.array(targets, dtype=np.float32)[indices]}
