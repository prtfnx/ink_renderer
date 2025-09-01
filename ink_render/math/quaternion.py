"""
Quaternion mathematics for 3D rotations.

Provides quaternion operations for representing and manipulating 3D rotations,
which are essential for bone animation and forward kinematics.
"""

import numpy as np
import math
from typing import Union, Tuple

# Type alias for quaternion inputs (x, y, z, w)
Quat = Union[np.ndarray, Tuple[float, float, float, float], list]


def quat_identity() -> np.ndarray:
    """Create an identity quaternion (no rotation)."""
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def quat_from_axis_angle(axis: Union[np.ndarray, Tuple[float, float, float]], angle: float) -> np.ndarray:
    """Create a quaternion from an axis and angle."""
    axis_vec = np.array(axis, dtype=np.float32)
    axis_normalized = axis_vec / np.linalg.norm(axis_vec)
    
    half_angle = angle * 0.5
    sin_half = math.sin(half_angle)
    cos_half = math.cos(half_angle)
    
    return np.array([
        axis_normalized[0] * sin_half,
        axis_normalized[1] * sin_half,
        axis_normalized[2] * sin_half,
        cos_half
    ], dtype=np.float32)


def quat_multiply(q1: Quat, q2: Quat) -> np.ndarray:
    """Multiply two quaternions."""
    q1_arr = np.array(q1, dtype=np.float32)
    q2_arr = np.array(q2, dtype=np.float32)
    
    x1, y1, z1, w1 = q1_arr
    x2, y2, z2, w2 = q2_arr
    
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=np.float32)


def quat_normalize(quat: Quat) -> np.ndarray:
    """Normalize a quaternion."""
    q = np.array(quat, dtype=np.float32)
    length = np.linalg.norm(q)
    if length < 1e-9:
        return quat_identity()
    return q / length


def quat_to_matrix(quat: Quat) -> np.ndarray:
    """Convert a quaternion to a 3x3 rotation matrix."""
    q = quat_normalize(quat)
    x, y, z, w = q
    
    # Calculate matrix elements
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    
    return np.array([
        [1 - 2*(yy + zz), 2*(xy - wz), 2*(xz + wy)],
        [2*(xy + wz), 1 - 2*(xx + zz), 2*(yz - wx)],
        [2*(xz - wy), 2*(yz + wx), 1 - 2*(xx + yy)]
    ], dtype=np.float32)


def quat_to_matrix4(quat: Quat) -> np.ndarray:
    """Convert a quaternion to a 4x4 rotation matrix."""
    mat3 = quat_to_matrix(quat)
    mat4 = np.eye(4, dtype=np.float32)
    mat4[:3, :3] = mat3
    return mat4


def quat_slerp(q1: Quat, q2: Quat, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions."""
    q1_arr = quat_normalize(q1)
    q2_arr = quat_normalize(q2)
    
    # Calculate dot product
    dot = np.dot(q1_arr, q2_arr)
    
    # If dot product is negative, use -q2 to take the shorter path
    if dot < 0.0:
        q2_arr = -q2_arr
        dot = -dot
    
    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q1_arr + t * (q2_arr - q1_arr)
        return quat_normalize(result)
    
    # Calculate angle between quaternions
    theta_0 = math.acos(abs(dot))
    sin_theta_0 = math.sin(theta_0)
    
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    
    return quat_normalize(s0 * q1_arr + s1 * q2_arr)


def quat_inverse(quat: Quat) -> np.ndarray:
    """Calculate the inverse of a quaternion."""
    q = np.array(quat, dtype=np.float32)
    # For unit quaternions, inverse is just conjugate
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def quat_rotate_vector(quat: Quat, vector: Union[np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Rotate a 3D vector by a quaternion."""
    q = quat_normalize(quat)
    v = np.array(vector, dtype=np.float32)
    
    # Convert vector to quaternion (w=0)
    v_quat = np.array([v[0], v[1], v[2], 0.0], dtype=np.float32)
    
    # Perform rotation: q * v * q^-1
    q_inv = quat_inverse(q)
    rotated = quat_multiply(quat_multiply(q, v_quat), q_inv)
    
    return rotated[:3]  # Return only xyz components


def quat_to_axis_angle(quat: Quat) -> Tuple[np.ndarray, float]:
    """
    Convert a quaternion to axis-angle representation.
    
    Args:
        quat: Input quaternion [x, y, z, w]
        
    Returns:
        (axis, angle) tuple where axis is normalized direction and angle is in radians
    """
    q = quat_normalize(quat)
    w = q[3]
    
    # Handle edge case where w is close to 1 (no rotation)
    if abs(w) >= 1.0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    
    # Calculate angle
    angle = 2.0 * math.acos(abs(w))
    
    # Calculate axis
    sin_half_angle = math.sqrt(1.0 - w * w)
    
    if abs(sin_half_angle) < 1e-6:
        # Angle is very small, return default axis
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    
    axis = np.array([q[0], q[1], q[2]], dtype=np.float32) / sin_half_angle
    
    # Ensure axis is normalized
    axis_length = np.linalg.norm(axis)
    if axis_length > 1e-6:
        axis = axis / axis_length
    else:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    
    return axis, angle
