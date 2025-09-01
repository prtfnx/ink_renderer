"""
Bone constraint system for limiting bone rotations.

Provides constraint types and enforcement mechanisms for skeletal animation.
"""

import numpy as np
from typing import List, Optional, Dict, Tuple, Union
from enum import Enum
from dataclasses import dataclass

from ..math import (
    quat_identity, quat_multiply, quat_from_axis_angle, quat_to_axis_angle,
    quat_normalize, vec3_normalize, vec3_length, vec3_dot, vec3_cross
)


class ConstraintType(Enum):
    """Types of bone constraints."""
    NONE = "none"
    BALL = "ball"          # Ball joint - rotation around all axes with limits
    HINGE = "hinge"        # Hinge joint - rotation around single axis
    FIXED = "fixed"        # No rotation allowed
    CONE = "cone"          # Cone constraint - rotation within a cone
    TWIST = "twist"        # Twist constraint - rotation around bone axis only


@dataclass
class ConstraintLimits:
    """Constraint limit parameters."""
    min_angle: float = -np.pi
    max_angle: float = np.pi
    cone_angle: float = np.pi / 4  # For cone constraints
    twist_min: float = -np.pi
    twist_max: float = np.pi


class BoneConstraint:
    """
    Represents a constraint on a bone's rotation.
    
    Handles different types of constraints and provides methods
    to enforce them on bone rotations.
    """
    
    def __init__(self, constraint_type: ConstraintType = ConstraintType.NONE,
                 axis: Optional[np.ndarray] = None,
                 limits: Optional[ConstraintLimits] = None):
        """
        Initialize a bone constraint.
        
        Args:
            constraint_type: Type of constraint
            axis: Primary axis for hinge/cone constraints (normalized)
            limits: Constraint limits
        """
        self.constraint_type = constraint_type
        self.limits = limits or ConstraintLimits()
        
        # Set default axis if needed
        if axis is not None:
            self.axis = vec3_normalize(axis)
        else:
            self.axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # Default Z axis
        
        # Derived axes for cone/ball constraints
        self.secondary_axis = self._compute_secondary_axis()
        self.tertiary_axis = self._compute_tertiary_axis()
    
    def _compute_secondary_axis(self) -> np.ndarray:
        """Compute a secondary axis orthogonal to the primary axis."""
        # Find the most orthogonal world axis
        abs_x = abs(self.axis[0])
        abs_y = abs(self.axis[1])
        abs_z = abs(self.axis[2])
        
        if abs_x < abs_y and abs_x < abs_z:
            ref_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        elif abs_y < abs_z:
            ref_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            ref_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        
        secondary = vec3_cross(self.axis, ref_axis)
        return vec3_normalize(secondary)
    
    def _compute_tertiary_axis(self) -> np.ndarray:
        """Compute tertiary axis to complete the orthogonal basis."""
        tertiary = vec3_cross(self.axis, self.secondary_axis)
        return vec3_normalize(tertiary)
    
    def enforce(self, quaternion: np.ndarray, rest_quaternion: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Enforce the constraint on a quaternion rotation.
        
        Args:
            quaternion: Input quaternion
            rest_quaternion: Rest pose quaternion (optional)
            
        Returns:
            Constrained quaternion
        """
        if self.constraint_type == ConstraintType.NONE:
            return quaternion
        elif self.constraint_type == ConstraintType.FIXED:
            return rest_quaternion if rest_quaternion is not None else quat_identity()
        elif self.constraint_type == ConstraintType.HINGE:
            return self._enforce_hinge(quaternion, rest_quaternion)
        elif self.constraint_type == ConstraintType.BALL:
            return self._enforce_ball(quaternion, rest_quaternion)
        elif self.constraint_type == ConstraintType.CONE:
            return self._enforce_cone(quaternion, rest_quaternion)
        elif self.constraint_type == ConstraintType.TWIST:
            return self._enforce_twist(quaternion, rest_quaternion)
        
        return quaternion
    
    def _enforce_hinge(self, quaternion: np.ndarray, rest_quaternion: Optional[np.ndarray]) -> np.ndarray:
        """Enforce hinge constraint (rotation around single axis)."""
        # Extract rotation around the constraint axis
        axis, angle = quat_to_axis_angle(quaternion)
        
        # Project rotation onto constraint axis
        axis_dot = vec3_dot(axis, self.axis)
        projected_angle = angle * axis_dot
        
        # Clamp angle to limits
        clamped_angle = np.clip(projected_angle, self.limits.min_angle, self.limits.max_angle)
        
        # Create constrained quaternion
        return quat_from_axis_angle(self.axis, clamped_angle)
    
    def _enforce_ball(self, quaternion: np.ndarray, rest_quaternion: Optional[np.ndarray]) -> np.ndarray:
        """Enforce ball joint constraint (rotation around all axes with limits)."""
        # Extract axis and angle
        axis, angle = quat_to_axis_angle(quaternion)
        
        # Clamp angle to limits
        clamped_angle = np.clip(angle, self.limits.min_angle, self.limits.max_angle)
        
        # Return constrained quaternion
        return quat_from_axis_angle(axis, clamped_angle)
    
    def _enforce_cone(self, quaternion: np.ndarray, rest_quaternion: Optional[np.ndarray]) -> np.ndarray:
        """Enforce cone constraint (rotation within a cone around an axis)."""
        # Extract rotation axis and angle
        rotation_axis, rotation_angle = quat_to_axis_angle(quaternion)
        
        # Calculate angle between rotation axis and constraint axis
        axis_angle = np.arccos(np.clip(vec3_dot(rotation_axis, self.axis), -1.0, 1.0))
        
        # If rotation is within cone, allow it
        if axis_angle <= self.limits.cone_angle:
            # Still clamp the rotation magnitude
            clamped_angle = np.clip(rotation_angle, self.limits.min_angle, self.limits.max_angle)
            return quat_from_axis_angle(rotation_axis, clamped_angle)
        
        # Project rotation axis onto cone boundary
        # Create a rotation axis that's exactly at the cone boundary
        cross_axis = vec3_cross(self.axis, rotation_axis)
        if vec3_length(cross_axis) < 1e-6:
            # Rotation axis is parallel to constraint axis
            return quat_from_axis_angle(self.axis, 
                                      np.clip(rotation_angle, self.limits.min_angle, self.limits.max_angle))
        
        cross_axis = vec3_normalize(cross_axis)
        
        # Create rotation that moves constraint axis to cone boundary
        boundary_rotation = quat_from_axis_angle(cross_axis, self.limits.cone_angle)
        boundary_axis = quat_rotate_vector(boundary_rotation, self.axis)
        
        # Apply rotation around the boundary axis
        clamped_angle = np.clip(rotation_angle, self.limits.min_angle, self.limits.max_angle)
        return quat_from_axis_angle(boundary_axis, clamped_angle)
    
    def _enforce_twist(self, quaternion: np.ndarray, rest_quaternion: Optional[np.ndarray]) -> np.ndarray:
        """Enforce twist constraint (rotation around bone axis only)."""
        # Extract rotation around the bone axis (typically the bone's local X axis)
        axis, angle = quat_to_axis_angle(quaternion)
        
        # Project onto the twist axis
        axis_projection = vec3_dot(axis, self.axis)
        twist_angle = angle * axis_projection
        
        # Clamp twist angle
        clamped_twist = np.clip(twist_angle, self.limits.twist_min, self.limits.twist_max)
        
        # Return twist rotation only
        return quat_from_axis_angle(self.axis, clamped_twist)
    
    def get_info(self) -> Dict:
        """Get constraint information for debugging."""
        return {
            'type': self.constraint_type.value,
            'axis': self.axis.tolist(),
            'limits': {
                'min_angle': self.limits.min_angle,
                'max_angle': self.limits.max_angle,
                'cone_angle': self.limits.cone_angle,
                'twist_min': self.limits.twist_min,
                'twist_max': self.limits.twist_max
            }
        }


class ConstraintSolver:
    """
    Solves constraints for entire skeleton hierarchies.
    """
    
    def __init__(self):
        self.max_iterations = 5
        self.convergence_threshold = 1e-4
    
    def solve_constraints(self, skeleton) -> bool:
        """
        Solve all constraints in the skeleton.
        
        Args:
            skeleton: Skeleton instance
            
        Returns:
            True if constraints converged
        """
        converged = True
        
        for iteration in range(self.max_iterations):
            max_change = 0.0
            
            for bone in skeleton.bones:
                if bone.constraint is None:
                    continue
                
                # Store previous quaternion
                prev_quat = bone.current_quaternion.copy()
                
                # Apply constraint
                bone.current_quaternion = bone.constraint.enforce(
                    bone.current_quaternion, 
                    bone.rest_quaternion
                )
                
                # Normalize to prevent drift
                bone.current_quaternion = quat_normalize(bone.current_quaternion)
                
                # Calculate change magnitude
                quat_diff = bone.current_quaternion - prev_quat
                change = float(np.linalg.norm(quat_diff))
                max_change = max(max_change, change)
            
            # Check convergence
            if max_change < self.convergence_threshold:
                break
            
            if iteration == self.max_iterations - 1:
                converged = False
        
        # Mark skeleton for position update
        skeleton._positions_dirty = True
        
        return converged
    
    def solve_bone_constraint(self, bone, constraint: BoneConstraint) -> None:
        """
        Solve constraint for a single bone.
        
        Args:
            bone: Bone instance
            constraint: Constraint to apply
        """
        bone.current_quaternion = constraint.enforce(
            bone.current_quaternion,
            bone.rest_quaternion
        )
        bone.current_quaternion = quat_normalize(bone.current_quaternion)


def create_hinge_constraint(axis: np.ndarray, min_angle: float = -np.pi/2, 
                           max_angle: float = np.pi/2) -> BoneConstraint:
    """
    Create a hinge constraint.
    
    Args:
        axis: Hinge axis (will be normalized)
        min_angle: Minimum rotation angle
        max_angle: Maximum rotation angle
        
    Returns:
        BoneConstraint instance
    """
    limits = ConstraintLimits(min_angle=min_angle, max_angle=max_angle)
    return BoneConstraint(ConstraintType.HINGE, axis, limits)


def create_ball_constraint(min_angle: float = -np.pi, max_angle: float = np.pi) -> BoneConstraint:
    """
    Create a ball joint constraint.
    
    Args:
        min_angle: Minimum rotation angle
        max_angle: Maximum rotation angle
        
    Returns:
        BoneConstraint instance
    """
    limits = ConstraintLimits(min_angle=min_angle, max_angle=max_angle)
    return BoneConstraint(ConstraintType.BALL, None, limits)


def create_cone_constraint(axis: np.ndarray, cone_angle: float = np.pi/4,
                          min_rotation: float = -np.pi, max_rotation: float = np.pi) -> BoneConstraint:
    """
    Create a cone constraint.
    
    Args:
        axis: Cone axis (will be normalized)
        cone_angle: Half-angle of the cone
        min_rotation: Minimum rotation magnitude
        max_rotation: Maximum rotation magnitude
        
    Returns:
        BoneConstraint instance
    """
    limits = ConstraintLimits(
        min_angle=min_rotation,
        max_angle=max_rotation,
        cone_angle=cone_angle
    )
    return BoneConstraint(ConstraintType.CONE, axis, limits)


def create_twist_constraint(axis: np.ndarray, min_twist: float = -np.pi/4,
                           max_twist: float = np.pi/4) -> BoneConstraint:
    """
    Create a twist constraint.
    
    Args:
        axis: Twist axis (will be normalized)
        min_twist: Minimum twist angle
        max_twist: Maximum twist angle
        
    Returns:
        BoneConstraint instance
    """
    limits = ConstraintLimits(twist_min=min_twist, twist_max=max_twist)
    return BoneConstraint(ConstraintType.TWIST, axis, limits)


# Import utility for constraint enforcement in math module
def quat_rotate_vector(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate a vector by a quaternion (local implementation)."""
    from ..math import quat_rotate_vector as math_rotate
    return math_rotate(quat, vec)
