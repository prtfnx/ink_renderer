"""
Matrix mathematics for 3D transformations.

Provides 4x4 matrix operations for transformations including translation,
rotation, scaling, and their combinations.
"""

import numpy as np
import math
from typing import Union, Tuple
from .quaternion import quat_to_matrix


def mat4_identity() -> np.ndarray:
    """Create a 4x4 identity matrix."""
    return np.eye(4, dtype=np.float32)


def mat4_from_translation(translation: Union[np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Create a 4x4 translation matrix."""
    mat = mat4_identity()
    t = np.array(translation, dtype=np.float32)
    mat[0:3, 3] = t
    return mat


def mat4_from_rotation(quaternion: Union[np.ndarray, Tuple[float, float, float, float]]) -> np.ndarray:
    """Create a 4x4 rotation matrix from a quaternion."""
    mat = mat4_identity()
    rot_mat = quat_to_matrix(quaternion)
    mat[0:3, 0:3] = rot_mat
    return mat


def mat4_from_scale(scale: Union[float, np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Create a 4x4 scale matrix."""
    mat = mat4_identity()
    
    if isinstance(scale, (int, float)):
        mat[0, 0] = scale
        mat[1, 1] = scale
        mat[2, 2] = scale
    else:
        s = np.array(scale, dtype=np.float32)
        mat[0, 0] = s[0]
        mat[1, 1] = s[1]
        mat[2, 2] = s[2]
    
    return mat


def mat4_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two 4x4 matrices."""
    return np.dot(a, b).astype(np.float32)


def mat4_inverse(matrix: np.ndarray) -> np.ndarray:
    """Calculate the inverse of a 4x4 matrix."""
    try:
        return np.linalg.inv(matrix).astype(np.float32)
    except np.linalg.LinAlgError:
        # Return identity if matrix is not invertible
        return mat4_identity()


def mat4_transpose(matrix: np.ndarray) -> np.ndarray:
    """Transpose a 4x4 matrix."""
    return matrix.T.astype(np.float32)


def mat4_transform_point(matrix: np.ndarray, point: Union[np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Transform a 3D point by a 4x4 matrix."""
    p = np.array([point[0], point[1], point[2], 1.0], dtype=np.float32)
    result = np.dot(matrix, p)
    return result[:3]  # Return only xyz components


def mat4_transform_vector(matrix: np.ndarray, vector: Union[np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Transform a 3D vector by a 4x4 matrix (ignoring translation)."""
    v = np.array([vector[0], vector[1], vector[2], 0.0], dtype=np.float32)
    result = np.dot(matrix, v)
    return result[:3]  # Return only xyz components


def mat4_from_trs(translation: Union[np.ndarray, Tuple[float, float, float]],
                  rotation: Union[np.ndarray, Tuple[float, float, float, float]],
                  scale: Union[float, np.ndarray, Tuple[float, float, float]]) -> np.ndarray:
    """Create a 4x4 transformation matrix from translation, rotation (quaternion), and scale."""
    t_mat = mat4_from_translation(translation)
    r_mat = mat4_from_rotation(rotation)
    s_mat = mat4_from_scale(scale)
    
    # Apply in order: Scale * Rotation * Translation
    return mat4_multiply(t_mat, mat4_multiply(r_mat, s_mat))


def mat4_decompose_trs(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose a 4x4 transformation matrix into translation, rotation, and scale."""
    # Extract translation
    translation = matrix[:3, 3]
    
    # Extract scale
    scale_x = np.linalg.norm(matrix[:3, 0])
    scale_y = np.linalg.norm(matrix[:3, 1])
    scale_z = np.linalg.norm(matrix[:3, 2])
    scale = np.array([scale_x, scale_y, scale_z], dtype=np.float32)
    
    # Extract rotation matrix (remove scale)
    rot_matrix = np.copy(matrix[:3, :3])
    rot_matrix[:, 0] /= scale_x
    rot_matrix[:, 1] /= scale_y
    rot_matrix[:, 2] /= scale_z
    
    # Convert rotation matrix to quaternion
    # This is a simplified version - for production use a robust algorithm
    trace = rot_matrix[0, 0] + rot_matrix[1, 1] + rot_matrix[2, 2]
    
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2  # s = 4 * qw
        w = 0.25 * s
        x = (rot_matrix[2, 1] - rot_matrix[1, 2]) / s
        y = (rot_matrix[0, 2] - rot_matrix[2, 0]) / s
        z = (rot_matrix[1, 0] - rot_matrix[0, 1]) / s
    else:
        if rot_matrix[0, 0] > rot_matrix[1, 1] and rot_matrix[0, 0] > rot_matrix[2, 2]:
            s = math.sqrt(1.0 + rot_matrix[0, 0] - rot_matrix[1, 1] - rot_matrix[2, 2]) * 2
            w = (rot_matrix[2, 1] - rot_matrix[1, 2]) / s
            x = 0.25 * s
            y = (rot_matrix[0, 1] + rot_matrix[1, 0]) / s
            z = (rot_matrix[0, 2] + rot_matrix[2, 0]) / s
        elif rot_matrix[1, 1] > rot_matrix[2, 2]:
            s = math.sqrt(1.0 + rot_matrix[1, 1] - rot_matrix[0, 0] - rot_matrix[2, 2]) * 2
            w = (rot_matrix[0, 2] - rot_matrix[2, 0]) / s
            x = (rot_matrix[0, 1] + rot_matrix[1, 0]) / s
            y = 0.25 * s
            z = (rot_matrix[1, 2] + rot_matrix[2, 1]) / s
        else:
            s = math.sqrt(1.0 + rot_matrix[2, 2] - rot_matrix[0, 0] - rot_matrix[1, 1]) * 2
            w = (rot_matrix[1, 0] - rot_matrix[0, 1]) / s
            x = (rot_matrix[0, 2] + rot_matrix[2, 0]) / s
            y = (rot_matrix[1, 2] + rot_matrix[2, 1]) / s
            z = 0.25 * s
    
    rotation = np.array([x, y, z, w], dtype=np.float32)
    
    return translation, rotation, scale


def mat4_to_bytes(matrix: np.ndarray) -> bytes:
    """Convert a 4x4 matrix to bytes for GPU upload (column-major order)."""
    # OpenGL expects column-major order
    return matrix.T.astype(np.float32).tobytes()


def mat4_perspective(fov_y: float, aspect: float, near: float, far: float) -> np.ndarray:
    """
    Create a perspective projection matrix.
    
    Args:
        fov_y: Field of view in Y direction (radians)
        aspect: Aspect ratio (width/height)
        near: Near clipping plane distance
        far: Far clipping plane distance
        
    Returns:
        4x4 perspective projection matrix
    """
    f = 1.0 / math.tan(fov_y / 2.0)
    
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = f / aspect
    mat[1, 1] = f
    mat[2, 2] = -(far + near) / (far - near)
    mat[2, 3] = -2.0 * far * near / (far - near)
    mat[3, 2] = -1.0
    
    return mat


def mat4_ortho(left: float, right: float, bottom: float, top: float,
               near: float, far: float) -> np.ndarray:
    """
    Create an orthographic projection matrix.
    
    Args:
        left: Left clipping plane
        right: Right clipping plane
        bottom: Bottom clipping plane
        top: Top clipping plane
        near: Near clipping plane
        far: Far clipping plane
        
    Returns:
        4x4 orthographic projection matrix
    """
    mat = mat4_identity()
    
    mat[0, 0] = 2.0 / (right - left)
    mat[1, 1] = 2.0 / (top - bottom)
    mat[2, 2] = -2.0 / (far - near)
    
    mat[0, 3] = -(right + left) / (right - left)
    mat[1, 3] = -(top + bottom) / (top - bottom)
    mat[2, 3] = -(far + near) / (far - near)
    
    return mat


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """
    Create a view matrix using the "look at" method.
    
    Args:
        eye: Camera position
        target: Target position to look at
        up: Up vector
        
    Returns:
        4x4 view matrix
    """
    from .vector import vec3_normalize, vec3_cross
    
    # Compute camera coordinate system
    forward = vec3_normalize(target - eye)
    right = vec3_normalize(vec3_cross(forward, up))
    camera_up = vec3_cross(right, forward)
    
    # Create rotation matrix
    rotation = mat4_identity()
    rotation[0, :3] = right
    rotation[1, :3] = camera_up
    rotation[2, :3] = -forward  # Negative because we're looking down -Z
    
    # Create translation matrix
    translation = mat4_from_translation(-eye)
    
    # Combine rotation and translation
    return rotation @ translation


def mat4_fps_view(eye: np.ndarray, pitch: float, yaw: float) -> np.ndarray:
    """
    Create FPS-style view matrix from position and euler angles.
    
    Args:
        eye: Camera position
        pitch: Pitch angle in radians (rotation around X axis)
        yaw: Yaw angle in radians (rotation around Y axis)
        
    Returns:
        4x4 view matrix
    """
    cos_pitch = math.cos(pitch)
    sin_pitch = math.sin(pitch)
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    
    # Camera axes
    right = np.array([cos_yaw, 0, -sin_yaw], dtype=np.float32)
    up = np.array([sin_yaw * sin_pitch, cos_pitch, cos_yaw * sin_pitch], dtype=np.float32)
    forward = np.array([sin_yaw * cos_pitch, -sin_pitch, cos_pitch * cos_yaw], dtype=np.float32)
    
    # Create view matrix
    view = mat4_identity()
    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = -forward
    
    # Apply translation
    view[0, 3] = -np.dot(right, eye)
    view[1, 3] = -np.dot(up, eye)
    view[2, 3] = np.dot(forward, eye)
    
    return view
