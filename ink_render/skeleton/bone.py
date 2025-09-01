"""
Bone data structure and operations.

Represents individual bones in a skeleton hierarchy with properties for
animation, constraints, and rendering.
"""

import numpy as np
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

from ..math import Transform3D, quat_identity, vec3_create


class ConstraintMode(Enum):
    """Bone constraint types."""
    BALL = "ball"      # Free rotation (ball joint)
    HINGE = "hinge"    # Limited rotation around one axis


@dataclass
class BoneConstraint:
    """Bone rotation constraints."""
    mode: ConstraintMode = ConstraintMode.BALL
    hinge_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float32))
    min_angle: float = -np.pi
    max_angle: float = np.pi


class Bone:
    """
    Represents a single bone in a skeleton hierarchy.
    
    A bone connects two joints (parent and child) and maintains its own
    transformation state, constraints, and animation properties.
    """
    
    def __init__(self, 
                 name: str,
                 parent_joint_idx: int,
                 child_joint_idx: int,
                 length: float = 0.0,
                 direction: Optional[np.ndarray] = None):
        """
        Initialize a bone.
        
        Args:
            name: Bone identifier
            parent_joint_idx: Index of the parent joint
            child_joint_idx: Index of the child joint
            length: Bone length (distance between joints)
            direction: Initial direction vector from parent to child
        """
        self.name = name
        self.parent_joint_idx = parent_joint_idx
        self.child_joint_idx = child_joint_idx
        self.length = length
        
        # Direction from parent to child joint (in rest pose)
        if direction is not None:
            self.rest_direction = np.array(direction, dtype=np.float32)
        else:
            self.rest_direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Default to +X
        
        # Rest pose quaternion (rotates +X to rest_direction)
        self.rest_quaternion = self._compute_rest_quaternion()
        
        # Current animation state
        self.current_quaternion = self.rest_quaternion.copy()
        self.target_angle = 0.0        # Target angle for animation
        self.current_angle = 0.0       # Current smoothed angle
        
        # Constraints
        self.constraint = BoneConstraint()
        
        # Animation properties
        self.animation_properties: Dict[str, Any] = {}
        
        # Runtime caching
        self._world_transform: Optional[Transform3D] = None
        self._transform_dirty = True
    
    def _compute_rest_quaternion(self) -> np.ndarray:
        """Compute the quaternion that rotates +X axis to the rest direction."""
        from ..math import quat_from_axis_angle, vec3_normalize, vec3_cross, vec3_dot
        
        base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        target = vec3_normalize(self.rest_direction)
        
        dot = vec3_dot(base, target)
        
        # If vectors are nearly parallel
        if dot > 0.99999:
            return quat_identity()
        elif dot < -0.99999:
            # Vectors are opposite, rotate 180 degrees around Y axis
            return quat_from_axis_angle((0.0, 1.0, 0.0), np.pi)
        else:
            # General case
            axis = vec3_normalize(vec3_cross(base, target))
            angle = np.arccos(np.clip(dot, -1.0, 1.0))
            return quat_from_axis_angle(axis, angle)
    
    def set_target_angle(self, angle: float) -> None:
        """Set the target angle for animation."""
        # Apply constraints
        if self.constraint.mode == ConstraintMode.HINGE:
            angle = np.clip(angle, self.constraint.min_angle, self.constraint.max_angle)
        
        self.target_angle = angle
        self._transform_dirty = True
    
    def update_current_angle(self, smoothing_factor: float = 0.25) -> None:
        """Update current angle toward target with smoothing."""
        self.current_angle += (self.target_angle - self.current_angle) * smoothing_factor
        self._update_current_quaternion()
        self._transform_dirty = True
    
    def _update_current_quaternion(self) -> None:
        """Update current quaternion based on current angle and constraint mode."""
        from ..math import quat_from_axis_angle, quat_multiply
        
        if self.constraint.mode == ConstraintMode.HINGE:
            # Rotate around the hinge axis
            delta_quat = quat_from_axis_angle(self.constraint.hinge_axis, self.current_angle)
            self.current_quaternion = quat_multiply(delta_quat, self.rest_quaternion)
        else:
            # For ball joints, we could apply more complex rotations
            # For now, just rotate around Z axis
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            delta_quat = quat_from_axis_angle(axis, self.current_angle)
            self.current_quaternion = quat_multiply(delta_quat, self.rest_quaternion)
    
    def get_local_transform(self) -> Transform3D:
        """Get the local transformation for this bone."""
        if self._transform_dirty or self._world_transform is None:
            # Create transform with current rotation and bone length
            translation = vec3_create()  # Bones don't translate locally
            rotation = self.current_quaternion
            scale = np.array([self.length, 1.0, 1.0], dtype=np.float32)  # Scale along bone direction
            
            self._world_transform = Transform3D(translation, rotation, scale)
            self._transform_dirty = False
        
        return self._world_transform
    
    def reset_to_rest_pose(self) -> None:
        """Reset bone to its rest pose."""
        self.current_quaternion = self.rest_quaternion.copy()
        self.current_angle = 0.0
        self.target_angle = 0.0
        self._transform_dirty = True
    
    def set_constraint(self, mode: ConstraintMode, **kwargs) -> None:
        """Set bone constraints."""
        self.constraint.mode = mode
        
        if mode == ConstraintMode.HINGE:
            if 'hinge_axis' in kwargs:
                self.constraint.hinge_axis = np.array(kwargs['hinge_axis'], dtype=np.float32)
            if 'min_angle' in kwargs:
                self.constraint.min_angle = kwargs['min_angle']
            if 'max_angle' in kwargs:
                self.constraint.max_angle = kwargs['max_angle']
    
    def get_info(self) -> Dict[str, Any]:
        """Get bone information for debugging."""
        return {
            'name': self.name,
            'parent_joint': self.parent_joint_idx,
            'child_joint': self.child_joint_idx,
            'length': self.length,
            'rest_direction': self.rest_direction.tolist(),
            'current_angle': self.current_angle,
            'target_angle': self.target_angle,
            'constraint_mode': self.constraint.mode.value,
            'min_angle': self.constraint.min_angle,
            'max_angle': self.constraint.max_angle
        }
    
    def __str__(self) -> str:
        return f"Bone('{self.name}', {self.parent_joint_idx} -> {self.child_joint_idx}, len={self.length:.2f})"
    
    def __repr__(self) -> str:
        return self.__str__()
