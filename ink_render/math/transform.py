"""
3D transformation utilities.

Provides a high-level Transform3D class and related operations for managing
3D transformations in skeleton animation systems.
"""

import numpy as np
from typing import Union, Tuple, Optional
from .vector import Vec3, vec3_create
from .quaternion import Quat, quat_identity, quat_normalize, quat_multiply
from .glm_backend import mat4_from_trs, mat4_transform_point, mat4_transform_vector


class Transform3D:
    """
    Represents a 3D transformation with translation, rotation, and scale.
    
    This class provides a convenient interface for managing 3D transformations
    commonly used in skeleton animation and bone hierarchies.
    """
    
    def __init__(self, 
                 translation: Optional[Vec3] = None,
                 rotation: Optional[Quat] = None,
                 scale: Optional[Union[float, Vec3]] = None):
        """
        Initialize a 3D transform.
        
        Args:
            translation: Position offset (default: [0, 0, 0])
            rotation: Rotation quaternion (default: identity)
            scale: Scale factor (default: 1.0)
        """
        self.translation = vec3_create() if translation is None else np.array(translation, dtype=np.float32)
        self.rotation = quat_identity() if rotation is None else quat_normalize(rotation)
        
        if scale is None:
            self.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        elif isinstance(scale, (int, float)):
            self.scale = np.array([scale, scale, scale], dtype=np.float32)
        else:
            self.scale = np.array(scale, dtype=np.float32)
    
    @property
    def position(self) -> np.ndarray:
        """Alias for translation for convenience."""
        return self.translation
    
    @position.setter
    def position(self, value: Vec3):
        """Set position (translation)."""
        self.translation = np.array(value, dtype=np.float32)
    
    def to_matrix(self) -> np.ndarray:
        """Convert transform to a 4x4 transformation matrix."""
        return mat4_from_trs(self.translation, self.rotation, self.scale)
    
    def apply_to_point(self, point: Vec3) -> np.ndarray:
        """Transform a 3D point by this transformation."""
        matrix = self.to_matrix()
        return mat4_transform_point(matrix, point)
    
    def apply_to_vector(self, vector: Vec3) -> np.ndarray:
        """Transform a 3D vector by this transformation (ignoring translation)."""
        matrix = self.to_matrix()
        return mat4_transform_vector(matrix, vector)
    
    def combine(self, other: 'Transform3D') -> 'Transform3D':
        """Combine this transform with another (this * other)."""
        # Combine translations: this.translation + rotated other.translation
        rotated_translation = self.apply_to_vector(other.translation)
        new_translation = self.translation + rotated_translation
        
        # Combine rotations: this.rotation * other.rotation
        new_rotation = quat_multiply(self.rotation, other.rotation)
        
        # Combine scales: component-wise multiplication
        new_scale = self.scale * other.scale
        
        return Transform3D(new_translation, new_rotation, new_scale)
    
    def inverse(self) -> 'Transform3D':
        """Calculate the inverse transformation."""
        # For a transform T = TRS, inverse is T^-1 = S^-1 R^-1 T^-1
        # Since we store as separate components, we can compute directly
        
        # Inverse scale
        inv_scale = 1.0 / self.scale
        
        # Inverse rotation (conjugate for unit quaternions)
        inv_rotation = np.array([-self.rotation[0], -self.rotation[1], -self.rotation[2], self.rotation[3]], dtype=np.float32)
        
        # Inverse translation: -R^-1 * S^-1 * T
        scaled_translation = self.translation / self.scale
        inv_translation = -mat4_transform_vector(quat_to_matrix4(inv_rotation), scaled_translation)
        
        return Transform3D(inv_translation, inv_rotation, inv_scale)
    
    def lerp(self, other: 'Transform3D', t: float) -> 'Transform3D':
        """Linear interpolation between two transforms."""
        from .quaternion import quat_slerp
        from .vector import vec3_lerp
        
        new_translation = vec3_lerp(self.translation, other.translation, t)
        new_rotation = quat_slerp(self.rotation, other.rotation, t)
        new_scale = vec3_lerp(self.scale, other.scale, t)
        
        return Transform3D(new_translation, new_rotation, new_scale)
    
    def __str__(self) -> str:
        """String representation of the transform."""
        return f"Transform3D(t={self.translation}, r={self.rotation}, s={self.scale})"
    
    def __repr__(self) -> str:
        """Detailed string representation."""
        return self.__str__()


def apply_transform(transform: Transform3D, point: Vec3) -> np.ndarray:
    """Apply a transformation to a 3D point."""
    return transform.apply_to_point(point)


def transform_point(translation: Vec3, rotation: Quat, scale: Union[float, Vec3], point: Vec3) -> np.ndarray:
    """Transform a point using individual transformation components."""
    transform = Transform3D(translation, rotation, scale)
    return transform.apply_to_point(point)


def transform_vector(translation: Vec3, rotation: Quat, scale: Union[float, Vec3], vector: Vec3) -> np.ndarray:
    """Transform a vector using individual transformation components."""
    transform = Transform3D(translation, rotation, scale)
    return transform.apply_to_vector(vector)


# Import quat_to_matrix4 for the inverse method
from .quaternion import quat_to_matrix4
