"""
Vector mathematics for 3D graphics.

Provides vector operations commonly used in 3D graphics and animation,
including normalization, cross product, dot product, and basic arithmetic.
"""

import numpy as np
from typing import Union, Tuple
import math

# Type alias for vector inputs
Vec3 = Union[np.ndarray, Tuple[float, float, float], list]


def vec3_create(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Create a 3D vector."""
    return np.array([x, y, z], dtype=np.float32)


def vec3_normalize(vector: Vec3) -> np.ndarray:
    """Normalize a 3D vector to unit length."""
    vec = np.array(vector, dtype=np.float32)
    length = np.linalg.norm(vec)
    if length < 1e-9:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    return vec / length


def vec3_cross(a: Vec3, b: Vec3) -> np.ndarray:
    """Calculate the cross product of two 3D vectors."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return np.cross(vec_a, vec_b)


def vec3_dot(a: Vec3, b: Vec3) -> float:
    """Calculate the dot product of two 3D vectors."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return float(np.dot(vec_a, vec_b))


def vec3_length(vector: Vec3) -> float:
    """Calculate the length (magnitude) of a 3D vector."""
    vec = np.array(vector, dtype=np.float32)
    return float(np.linalg.norm(vec))


def vec3_distance(a: Vec3, b: Vec3) -> float:
    """Calculate the distance between two 3D points."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return float(np.linalg.norm(vec_b - vec_a))


def vec3_lerp(a: Vec3, b: Vec3, t: float) -> np.ndarray:
    """Linear interpolation between two 3D vectors."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return vec_a + t * (vec_b - vec_a)


def vec3_add(a: Vec3, b: Vec3) -> np.ndarray:
    """Add two 3D vectors."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return vec_a + vec_b


def vec3_subtract(a: Vec3, b: Vec3) -> np.ndarray:
    """Subtract two 3D vectors."""
    vec_a = np.array(a, dtype=np.float32)
    vec_b = np.array(b, dtype=np.float32)
    return vec_a - vec_b


def vec3_scale(vector: Vec3, scalar: float) -> np.ndarray:
    """Scale a 3D vector by a scalar value."""
    vec = np.array(vector, dtype=np.float32)
    return vec * scalar
