"""
Skeleton animation system.

Provides hierarchical bone structures, forward kinematics, constraints,
and animation management for 3D character animation.
"""

from .bone import Bone, ConstraintMode, BoneConstraint as BoneConstraintClass
from .skeleton import Skeleton, Joint
from .kinematics import ForwardKinematics, BoneChain, compute_bone_direction, compute_look_at_rotation, interpolate_skeleton_pose
from .constraints import (
    BoneConstraint, ConstraintType, ConstraintLimits, ConstraintSolver,
    create_hinge_constraint, create_ball_constraint, create_cone_constraint, create_twist_constraint
)
from .animation import AnimationState, AnimationClip, Keyframe, AnimationMode, ProceduralAnimator

__all__ = [
    # Core skeleton components
    'Bone', 'ConstraintMode', 'BoneConstraintClass', 'Skeleton', 'Joint',
    
    # Kinematics
    'ForwardKinematics', 'BoneChain', 'compute_bone_direction', 'compute_look_at_rotation', 'interpolate_skeleton_pose',
    
    # Constraints
    'BoneConstraint', 'ConstraintType', 'ConstraintLimits', 'ConstraintSolver',
    'create_hinge_constraint', 'create_ball_constraint', 'create_cone_constraint', 'create_twist_constraint',
    
    # Animation
    'AnimationState', 'AnimationClip', 'Keyframe', 'AnimationMode', 'ProceduralAnimator'
]
