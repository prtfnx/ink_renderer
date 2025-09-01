"""
Forward kinematics and bone chain calculations.

Provides utilities for computing joint positions, bone transformations,
and related kinematic operations.
"""

import numpy as np
from typing import List, Optional, Dict, Tuple
from ..math import (
    quat_identity, quat_multiply, quat_from_axis_angle, quat_rotate_vector,
    Transform3D, vec3_create, vec3_normalize, vec3_length
)


class ForwardKinematics:
    """
    Forward kinematics solver for skeletal hierarchies.
    
    Computes world-space positions and orientations of joints given
    bone rotations and constraints.
    """
    
    def __init__(self):
        self.transform_cache: Dict[int, Transform3D] = {}
        self.dirty_bones: set = set()
    
    def compute_bone_transform(self, bone, parent_transform: Optional[Transform3D] = None) -> Transform3D:
        """
        Compute the world transform for a bone.
        
        Args:
            bone: Bone instance
            parent_transform: Parent bone's world transform
            
        Returns:
            World transform for the bone
        """
        # Start with identity transform
        local_transform = Transform3D()
        
        # Apply bone rotation
        local_transform.rotation = bone.current_quaternion.copy()
        
        # If we have a parent, combine transformations
        if parent_transform is not None:
            world_transform = parent_transform.combine(local_transform)
        else:
            world_transform = local_transform
        
        return world_transform
    
    def compute_joint_positions(self, skeleton) -> List[np.ndarray]:
        """
        Compute world positions for all joints in the skeleton.
        
        Args:
            skeleton: Skeleton instance
            
        Returns:
            List of world positions (one per joint)
        """
        positions = [None] * len(skeleton.joints)
        transforms: Dict[int, Transform3D] = {}
        
        # Find root joints (not children of any bone)
        children = set(bone.child_joint_idx for bone in skeleton.bones)
        roots = [i for i in range(len(skeleton.joints)) if i not in children]
        
        if not roots and skeleton.joints:
            roots = [0]  # Fallback to first joint
        
        # Initialize root positions and transforms
        for root_idx in roots:
            joint = skeleton.joints[root_idx]
            root_pos = joint.position.copy() + joint.offset
            positions[root_idx] = root_pos
            transforms[root_idx] = Transform3D()
            transforms[root_idx].translation = root_pos.copy()
        
        # Recursive traversal for forward kinematics
        def traverse(parent_idx: int) -> None:
            if parent_idx not in skeleton.adjacency:
                return
            
            parent_pos = positions[parent_idx]
            parent_transform = transforms.get(parent_idx)
            
            if parent_pos is None or parent_transform is None:
                return
            
            for bone_idx in skeleton.adjacency[parent_idx]:
                bone = skeleton.bones[bone_idx]
                child_idx = bone.child_joint_idx
                
                # Compute bone transform
                bone_transform = self.compute_bone_transform(bone, parent_transform)
                
                # Apply bone length in local X direction
                local_offset = np.array([bone.length, 0.0, 0.0], dtype=np.float32)
                world_offset = quat_rotate_vector(bone_transform.rotation, local_offset)
                
                # Calculate child position
                child_pos = parent_pos + world_offset + skeleton.joints[child_idx].offset
                positions[child_idx] = child_pos
                
                # Store child transform
                child_transform = Transform3D()
                child_transform.translation = child_pos.copy()
                child_transform.rotation = bone_transform.rotation.copy()
                transforms[child_idx] = child_transform
                
                # Recurse to children
                traverse(child_idx)
        
        # Process all root chains
        for root_idx in roots:
            traverse(root_idx)
        
        # Fill any missing positions
        for i, pos in enumerate(positions):
            if pos is None:
                joint = skeleton.joints[i]
                positions[i] = joint.position.copy() + joint.offset
        
        return [pos for pos in positions if pos is not None]
    
    def get_bone_world_transform(self, skeleton, bone_idx: int) -> Optional[Transform3D]:
        """
        Get the world transform for a specific bone.
        
        Args:
            skeleton: Skeleton instance
            bone_idx: Index of the bone
            
        Returns:
            World transform or None if bone doesn't exist
        """
        if bone_idx < 0 or bone_idx >= len(skeleton.bones):
            return None
        
        bone = skeleton.bones[bone_idx]
        parent_idx = bone.parent_joint_idx
        
        # Find parent transform by traversing up the hierarchy
        parent_transform = None
        if parent_idx in skeleton.bone_by_child:
            parent_bone_idx = skeleton.bone_by_child[parent_idx]
            parent_transform = self.get_bone_world_transform(skeleton, parent_bone_idx)
        
        return self.compute_bone_transform(bone, parent_transform)
    
    def invalidate_cache(self, bone_indices: Optional[List[int]] = None) -> None:
        """
        Invalidate cached transforms.
        
        Args:
            bone_indices: Specific bones to invalidate, or None for all
        """
        if bone_indices is None:
            self.transform_cache.clear()
            self.dirty_bones.clear()
        else:
            for idx in bone_indices:
                self.transform_cache.pop(idx, None)
                self.dirty_bones.add(idx)


class BoneChain:
    """
    Represents a chain of connected bones for IK or constraint solving.
    """
    
    def __init__(self, skeleton, start_joint_idx: int, end_joint_idx: int):
        """
        Initialize a bone chain.
        
        Args:
            skeleton: Skeleton instance
            start_joint_idx: Starting joint index
            end_joint_idx: Ending joint index
        """
        self.skeleton = skeleton
        self.start_joint_idx = start_joint_idx
        self.end_joint_idx = end_joint_idx
        self.bone_indices = self._find_bone_chain()
        self.joint_indices = self._extract_joint_chain()
    
    def _find_bone_chain(self) -> List[int]:
        """Find the sequence of bone indices connecting start to end joint."""
        # BFS to find path from start to end
        from collections import deque
        
        queue = deque([(self.start_joint_idx, [])])
        visited = set()
        
        while queue:
            current_joint, path = queue.popleft()
            
            if current_joint == self.end_joint_idx:
                return path
            
            if current_joint in visited:
                continue
            visited.add(current_joint)
            
            # Check adjacent bones
            for bone_idx in self.skeleton.adjacency.get(current_joint, []):
                bone = self.skeleton.bones[bone_idx]
                next_joint = bone.child_joint_idx
                
                if next_joint not in visited:
                    queue.append((next_joint, path + [bone_idx]))
        
        return []  # No path found
    
    def _extract_joint_chain(self) -> List[int]:
        """Extract the joint indices from the bone chain."""
        if not self.bone_indices:
            return []
        
        joints = [self.start_joint_idx]
        
        for bone_idx in self.bone_indices:
            bone = self.skeleton.bones[bone_idx]
            joints.append(bone.child_joint_idx)
        
        return joints
    
    def get_length(self) -> float:
        """Get the total length of the bone chain."""
        total_length = 0.0
        for bone_idx in self.bone_indices:
            total_length += self.skeleton.bones[bone_idx].length
        return total_length
    
    def get_joint_positions(self, kinematics: ForwardKinematics) -> List[np.ndarray]:
        """Get current world positions of joints in the chain."""
        all_positions = kinematics.compute_joint_positions(self.skeleton)
        return [all_positions[idx] for idx in self.joint_indices if idx < len(all_positions)]
    
    def get_info(self) -> Dict:
        """Get chain information for debugging."""
        return {
            'start_joint': self.start_joint_idx,
            'end_joint': self.end_joint_idx,
            'bone_count': len(self.bone_indices),
            'joint_count': len(self.joint_indices),
            'bone_indices': self.bone_indices,
            'joint_indices': self.joint_indices,
            'total_length': self.get_length()
        }


def compute_bone_direction(start_pos: np.ndarray, end_pos: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute normalized direction and length from start to end position.
    
    Args:
        start_pos: Starting position
        end_pos: Ending position
        
    Returns:
        (normalized_direction, length)
    """
    direction = end_pos - start_pos
    length = vec3_length(direction)
    
    if length > 1e-6:
        direction = direction / length
    else:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Default direction
    
    return direction, length


def compute_look_at_rotation(direction: np.ndarray, up: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute a quaternion that rotates from +X axis to the given direction.
    
    Args:
        direction: Target direction (normalized)
        up: Up vector for orientation (optional)
        
    Returns:
        Quaternion representing the rotation
    """
    direction = vec3_normalize(direction)
    
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    
    # Default forward is +X
    forward = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    
    # Calculate rotation from forward to direction
    dot = np.dot(forward, direction)
    
    if dot > 0.9999:  # Vectors are nearly parallel
        return quat_identity()
    elif dot < -0.9999:  # Vectors are opposite
        # Find an orthogonal axis
        axis = np.cross(up, forward)
        if vec3_length(axis) < 1e-6:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            axis = vec3_normalize(axis)
        return quat_from_axis_angle(axis, np.pi)
    
    # General case
    axis = np.cross(forward, direction)
    axis = vec3_normalize(axis)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    
    return quat_from_axis_angle(axis, angle)


def interpolate_skeleton_pose(skeleton1, skeleton2, t: float) -> None:
    """
    Interpolate between two skeleton poses.
    
    Args:
        skeleton1: Source skeleton (modified in place)
        skeleton2: Target skeleton
        t: Interpolation factor (0.0 to 1.0)
    """
    if len(skeleton1.bones) != len(skeleton2.bones):
        return
    
    from ..math import quat_slerp
    
    for i, (bone1, bone2) in enumerate(zip(skeleton1.bones, skeleton2.bones)):
        # Interpolate quaternions
        bone1.current_quaternion = quat_slerp(bone1.current_quaternion, bone2.current_quaternion, t)
        bone1.target_quaternion = quat_slerp(bone1.target_quaternion, bone2.target_quaternion, t)
        
        # Interpolate target angles (for simple 1D constraints)
        bone1.target_angle = bone1.target_angle * (1.0 - t) + bone2.target_angle * t
        bone1.current_angle = bone1.current_angle * (1.0 - t) + bone2.current_angle * t
    
    # Invalidate position cache
    skeleton1._positions_dirty = True
