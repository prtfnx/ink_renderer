"""
Math utilities for 3D graphics and animation.

This module provides essential mathematical operations for 3D transformations,
quaternions, vectors, and matrices used in skeleton animation.
"""

from .vector import *
from .quaternion import *
from .glm_backend import *
from .transform import *

__all__ = [
    # Vector operations
    'vec3_create', 'vec3_normalize', 'vec3_cross', 'vec3_dot', 'vec3_length',
    'vec3_distance', 'vec3_lerp', 'vec3_add', 'vec3_subtract', 'vec3_scale',
    
    # Quaternion operations
    'quat_identity', 'quat_from_axis_angle', 'quat_multiply', 'quat_to_matrix', 'quat_slerp',
    'quat_normalize', 'quat_to_matrix4', 'quat_inverse', 'quat_rotate_vector', 'quat_to_axis_angle',
    
    # Matrix operations
    'mat4_identity', 'mat4_translation', 'mat4_rotation', 'mat4_scale', 
    'mat4_multiply', 'mat4_inverse', 'mat4_transpose', 'mat4_perspective', 
    'mat4_ortho', 'mat4_look_at', 'mat4_to_moderngl', 'mat4_from_trs',
    'mat4_transform_point', 'mat4_transform_vector',
    
    # Transform operations
    'Transform3D', 'apply_transform', 'transform_point', 'transform_vector'
]
