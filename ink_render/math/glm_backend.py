"""
GLM-based math utilities with NumPy compatibility.

Provides PyGLM backend for performance while maintaining NumPy-style API
for compatibility with the rest of the system.
"""

import numpy as np
import glm
from typing import Union, Tuple, List

# Type aliases for better API documentation
Vec3 = Union[np.ndarray, glm.vec3, Tuple[float, float, float], List[float]]
Mat4 = Union[np.ndarray, glm.mat4]
Quat = Union[np.ndarray, glm.quat, Tuple[float, float, float, float], List[float]]


def to_numpy(value) -> np.ndarray:
    """Convert GLM types to NumPy arrays for API compatibility."""
    if isinstance(value, (glm.vec3, glm.vec4, glm.quat)):
        return np.array([value.x, value.y, value.z, getattr(value, 'w', 0.0)][:len(value)], dtype=np.float32)
    elif isinstance(value, (glm.mat3, glm.mat4)):
        # Convert GLM matrix to numpy array (handle column-major layout)
        rows = len(value)
        cols = len(value[0]) if rows > 0 else 0
        result = np.zeros((rows, cols), dtype=np.float32)
        for i in range(rows):
            for j in range(cols):
                result[i, j] = value[i][j]
        return result
    elif isinstance(value, np.ndarray):
        return value.astype(np.float32)
    else:
        return np.array(value, dtype=np.float32)


def to_glm_vec3(value: Vec3) -> glm.vec3:
    """Convert various types to GLM vec3."""
    if isinstance(value, glm.vec3):
        return value
    elif hasattr(value, '__len__') and len(value) >= 3:
        return glm.vec3(float(value[0]), float(value[1]), float(value[2]))
    else:
        raise ValueError(f"Cannot convert {type(value)} to glm.vec3")


def to_glm_quat(value: Quat) -> glm.quat:
    """Convert various types to GLM quaternion."""
    if isinstance(value, glm.quat):
        return value
    elif hasattr(value, '__len__') and len(value) >= 4:
        # GLM quaternion constructor: quat(w, x, y, z)
        return glm.quat(float(value[3]), float(value[0]), float(value[1]), float(value[2]))
    else:
        raise ValueError(f"Cannot convert {type(value)} to glm.quat")


def to_glm_mat4(value: Mat4) -> glm.mat4:
    """Convert various types to GLM mat4."""
    if isinstance(value, glm.mat4):
        return value
    elif isinstance(value, np.ndarray):
        if value.shape == (4, 4):
            # Convert row-major numpy to column-major GLM
            m = glm.mat4()
            for i in range(4):
                for j in range(4):
                    m[j][i] = float(value[i, j])  # Note: GLM is column-major
            return m
        else:
            raise ValueError(f"Expected 4x4 matrix, got shape {value.shape}")
    else:
        raise ValueError(f"Cannot convert {type(value)} to glm.mat4")


# Vector operations
def vec3_create(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Create a 3D vector as NumPy array."""
    return np.array([x, y, z], dtype=np.float32)


def vec3_length(vec: Vec3) -> float:
    """Calculate vector length."""
    glm_vec = to_glm_vec3(vec)
    return float(glm.length(glm_vec))


def vec3_normalize(vec: Vec3) -> np.ndarray:
    """Normalize a vector."""
    glm_vec = to_glm_vec3(vec)
    normalized = glm.normalize(glm_vec)
    return to_numpy(normalized)


def vec3_dot(a: Vec3, b: Vec3) -> float:
    """Calculate dot product."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    return float(glm.dot(glm_a, glm_b))


def vec3_cross(a: Vec3, b: Vec3) -> np.ndarray:
    """Calculate cross product."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    result = glm.cross(glm_a, glm_b)
    return to_numpy(result)


def vec3_distance(a: Vec3, b: Vec3) -> float:
    """Calculate distance between two points."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    return float(glm.distance(glm_a, glm_b))


def vec3_lerp(a: Vec3, b: Vec3, t: float) -> np.ndarray:
    """Linear interpolation between vectors."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    result = glm.mix(glm_a, glm_b, t)
    return to_numpy(result)


def vec3_add(a: Vec3, b: Vec3) -> np.ndarray:
    """Add two vectors."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    result = glm_a + glm_b
    return to_numpy(result)


def vec3_subtract(a: Vec3, b: Vec3) -> np.ndarray:
    """Subtract two vectors."""
    glm_a = to_glm_vec3(a)
    glm_b = to_glm_vec3(b)
    result = glm_a - glm_b
    return to_numpy(result)


def vec3_scale(vec: Vec3, scalar: float) -> np.ndarray:
    """Scale a vector by a scalar."""
    glm_vec = to_glm_vec3(vec)
    result = glm_vec * scalar
    return to_numpy(result)


# Quaternion operations
def quat_identity() -> np.ndarray:
    """Create identity quaternion."""
    q = glm.quat()  # GLM quaternion defaults to identity
    return to_numpy(q)


def quat_from_axis_angle(axis: Vec3, angle: float) -> np.ndarray:
    """Create quaternion from axis-angle representation."""
    glm_axis = to_glm_vec3(axis)
    q = glm.angleAxis(angle, glm_axis)
    return to_numpy(q)


def quat_multiply(a: Quat, b: Quat) -> np.ndarray:
    """Multiply two quaternions."""
    glm_a = to_glm_quat(a)
    glm_b = to_glm_quat(b)
    result = glm_a * glm_b
    return to_numpy(result)


def quat_normalize(quat: Quat) -> np.ndarray:
    """Normalize a quaternion."""
    glm_q = to_glm_quat(quat)
    normalized = glm.normalize(glm_q)
    return to_numpy(normalized)


def quat_inverse(quat: Quat) -> np.ndarray:
    """Calculate quaternion inverse."""
    glm_q = to_glm_quat(quat)
    inverted = glm.inverse(glm_q)
    return to_numpy(inverted)


def quat_slerp(a: Quat, b: Quat, t: float) -> np.ndarray:
    """Spherical linear interpolation between quaternions."""
    glm_a = to_glm_quat(a)
    glm_b = to_glm_quat(b)
    result = glm.slerp(glm_a, glm_b, t)
    return to_numpy(result)


def quat_rotate_vector(quat: Quat, vec: Vec3) -> np.ndarray:
    """Rotate a vector by a quaternion."""
    glm_q = to_glm_quat(quat)
    glm_vec = to_glm_vec3(vec)
    rotated = glm_q * glm_vec
    return to_numpy(rotated)


def quat_to_axis_angle(quat: Quat) -> Tuple[np.ndarray, float]:
    """Convert quaternion to axis-angle representation."""
    glm_q = to_glm_quat(quat)
    angle = glm.angle(glm_q)
    axis = glm.axis(glm_q)
    return to_numpy(axis), float(angle)


def quat_to_matrix(quat: Quat) -> np.ndarray:
    """Convert quaternion to 3x3 rotation matrix."""
    glm_q = to_glm_quat(quat)
    mat3 = glm.mat3_cast(glm_q)
    return to_numpy(mat3)


def quat_to_matrix4(quat: Quat) -> np.ndarray:
    """Convert quaternion to 4x4 transformation matrix."""
    glm_q = to_glm_quat(quat)
    mat4 = glm.mat4_cast(glm_q)
    return to_numpy(mat4)


# Matrix operations
def mat4_identity() -> np.ndarray:
    """Create 4x4 identity matrix."""
    mat = glm.mat4()
    return to_numpy(mat)


def mat4_translation(vec: Vec3) -> np.ndarray:
    """Create translation matrix."""
    glm_vec = to_glm_vec3(vec)
    mat = glm.translate(glm.mat4(), glm_vec)
    return to_numpy(mat)


def mat4_rotation(quat: Quat) -> np.ndarray:
    """Create rotation matrix from quaternion."""
    return quat_to_matrix4(quat)


def mat4_scale(scale: Union[float, Vec3]) -> np.ndarray:
    """Create scale matrix."""
    if isinstance(scale, (int, float)):
        scale_vec = glm.vec3(scale, scale, scale)
    else:
        scale_vec = to_glm_vec3(scale)
    
    mat = glm.scale(glm.mat4(), scale_vec)
    return to_numpy(mat)


def mat4_multiply(a: Mat4, b: Mat4) -> np.ndarray:
    """Multiply two 4x4 matrices."""
    glm_a = to_glm_mat4(a)
    glm_b = to_glm_mat4(b)
    result = glm_a * glm_b
    return to_numpy(result)


def mat4_perspective(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Create perspective projection matrix."""
    mat = glm.perspective(fov, aspect, near, far)
    return to_numpy(mat)


def mat4_ortho(left: float, right: float, bottom: float, top: float, 
               near: float, far: float) -> np.ndarray:
    """Create orthographic projection matrix."""
    mat = glm.ortho(left, right, bottom, top, near, far)
    return to_numpy(mat)


def mat4_look_at(eye: Vec3, center: Vec3, up: Vec3) -> np.ndarray:
    """Create look-at view matrix."""
    glm_eye = to_glm_vec3(eye)
    glm_center = to_glm_vec3(center)
    glm_up = to_glm_vec3(up)
    mat = glm.lookAt(glm_eye, glm_center, glm_up)
    return to_numpy(mat)


def mat4_inverse(mat: Mat4) -> np.ndarray:
    """Calculate matrix inverse."""
    glm_mat = to_glm_mat4(mat)
    inverted = glm.inverse(glm_mat)
    return to_numpy(inverted)


def mat4_transpose(mat: Mat4) -> np.ndarray:
    """Calculate matrix transpose."""
    glm_mat = to_glm_mat4(mat)
    transposed = glm.transpose(glm_mat)
    return to_numpy(transposed)


# Utility functions for ModernGL integration
def mat4_to_moderngl(mat: Mat4) -> bytes:
    """Convert matrix to ModernGL-compatible bytes (column-major)."""
    glm_mat = to_glm_mat4(mat)
    # GLM matrices are already column-major, so we can directly convert
    return glm_mat.to_bytes()


def quat_to_moderngl_matrix(quat: Quat) -> bytes:
    """Convert quaternion to ModernGL-compatible matrix bytes."""
    mat4 = quat_to_matrix4(quat)
    return mat4_to_moderngl(mat4)


# Compatibility aliases for existing NumPy-based code
def degrees_to_radians(degrees: float) -> float:
    """Convert degrees to radians."""
    return glm.radians(degrees)


def radians_to_degrees(radians: float) -> float:
    """Convert radians to degrees."""
    return glm.degrees(radians)


# Additional matrix functions needed by Transform3D
def mat4_from_trs(translation: Vec3, rotation: Quat, scale: Union[float, Vec3]) -> np.ndarray:
    """Create transformation matrix from translation, rotation, and scale."""
    # Create individual transformation matrices
    t_mat = mat4_translation(translation)
    r_mat = mat4_rotation(rotation)
    
    if isinstance(scale, (int, float)):
        s_mat = mat4_scale([scale, scale, scale])
    else:
        s_mat = mat4_scale(scale)
    
    # Combine: T * R * S
    result = mat4_multiply(t_mat, r_mat)
    result = mat4_multiply(result, s_mat)
    return result


def mat4_transform_point(matrix: Mat4, point: Vec3) -> np.ndarray:
    """Transform a point by a matrix."""
    glm_mat = to_glm_mat4(matrix)
    glm_point = to_glm_vec3(point)
    
    # Convert to vec4 with w=1 for point transformation
    point_4d = glm.vec4(glm_point.x, glm_point.y, glm_point.z, 1.0)
    transformed = glm_mat * point_4d
    
    # Convert back to vec3 (perspective divide)
    if abs(transformed.w) > 1e-6:
        result_vec = glm.vec3(transformed.x / transformed.w, 
                             transformed.y / transformed.w, 
                             transformed.z / transformed.w)
    else:
        result_vec = glm.vec3(transformed.x, transformed.y, transformed.z)
    
    return to_numpy(result_vec)


def mat4_transform_vector(matrix: Mat4, vector: Vec3) -> np.ndarray:
    """Transform a vector by a matrix (no translation)."""
    glm_mat = to_glm_mat4(matrix)
    glm_vector = to_glm_vec3(vector)
    
    # Convert to vec4 with w=0 for vector transformation
    vector_4d = glm.vec4(glm_vector.x, glm_vector.y, glm_vector.z, 0.0)
    transformed = glm_mat * vector_4d
    
    result_vec = glm.vec3(transformed.x, transformed.y, transformed.z)
    return to_numpy(result_vec)
