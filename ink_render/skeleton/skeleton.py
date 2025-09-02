"""
Skeleton data structure and management.

Provides the main Skeleton class that manages a hierarchical collection of bones
and joints for animation and rendering.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

from .bone import Bone, ConstraintMode
from ..math import Transform3D, vec3_create, vec3_normalize, vec3_length, quat_identity


@dataclass
class Joint:
    """Represents a joint (connection point) in the skeleton."""
    position: np.ndarray
    offset: Optional[np.ndarray] = None  # Additional offset for manipulation
    
    def __post_init__(self):
        if self.offset is None:
            self.offset = np.array([0.0, 0.0, 0.0], dtype=np.float32)


class Skeleton:
    """
    Hierarchical skeleton for animation.
    
    Manages a collection of joints and bones, providing forward kinematics,
    constraint handling, and GPU buffer management for rendering.
    """
    
    def __init__(self, ctx=None):
        """
        Initialize an empty skeleton.
        
        Args:
            ctx: ModernGL context for GPU resource management (optional)
        """
        self.ctx = ctx
        
        # Core skeleton data
        self.joints: List[Joint] = []
        self.bones: List[Bone] = []
        
        # Topology mapping
        self.bone_by_child: Dict[int, int] = {}  # child_joint_idx -> bone_idx
        self.adjacency: Dict[int, List[int]] = {}  # joint_idx -> [bone_indices]
        
        # GPU resources
        self.vbo = None  # Vertex buffer for line rendering
        self.vao = None  # Vertex array object
        self.circle_vbos: List[Any] = []  # Joint billboard VBOs
        self.circle_vaos: List[Any] = []  # Joint billboard VAOs
        
        # Animation state
        self.smoothing_factor = 0.25
        
        # Caching
        self._positions_cache: Optional[List[np.ndarray]] = None
        self._positions_dirty = True
    
    @classmethod
    def from_segments(cls, segments: np.ndarray, ctx=None) -> 'Skeleton':
        """
        Create a skeleton from a flat array of line segments.
        
        Args:
            segments: Array of shape (N, 6) where each row is [x0,y0,z0, x1,y1,z1]
            ctx: ModernGL context
            
        Returns:
            Skeleton instance
        """
        skeleton = cls(ctx)
        
        # Extract unique joints
        points = segments.reshape(-1, 3)
        joint_map = {}
        
        for point in points:
            key = tuple(point.astype(np.float32))
            if key not in joint_map:
                joint_map[key] = len(skeleton.joints)
                skeleton.joints.append(Joint(np.array(key, dtype=np.float32)))
        
        # Create bones from segments
        for i in range(0, len(points), 2):
            parent_pos = tuple(points[i].astype(np.float32))
            child_pos = tuple(points[i + 1].astype(np.float32))
            
            parent_idx = joint_map[parent_pos]
            child_idx = joint_map[child_pos]
            
            # Calculate bone properties
            direction = points[i + 1] - points[i]
            length = float(np.linalg.norm(direction))
            
            if length > 1e-6:
                direction = direction / length
            
            bone = Bone(
                name=f"bone_{len(skeleton.bones)}",
                parent_joint_idx=parent_idx,
                child_joint_idx=child_idx,
                length=length,
                direction=direction
            )
            
            skeleton.bones.append(bone)
            skeleton.bone_by_child[child_idx] = len(skeleton.bones) - 1
            
            # Update adjacency
            if parent_idx not in skeleton.adjacency:
                skeleton.adjacency[parent_idx] = []
            skeleton.adjacency[parent_idx].append(len(skeleton.bones) - 1)
        
        skeleton._setup_gpu_resources()
        return skeleton
    
        
    def create_line_vao(self, program):
        """Create VAO for line rendering with given program."""
        if self.vbo is None:
            return None
        try:
            self.vao = self.ctx.simple_vertex_array(program, self.vbo, 'in_vert')
            return self.vao
        except Exception as e:
            print(f"Failed to create line VAO: {e}")
            return None   
    
    def _setup_gpu_resources(self) -> None:
        """Initialize GPU resources for rendering."""
        if self.ctx is None:
            return
        
        # Create line VBO for skeleton visualization
        self._update_line_vbo()
        
        # Create circle VBOs for joint billboards
        for joint in self.joints:
            # Create placeholder VBO for 6 vertices (2 triangles forming a quad)
            # Each vertex has 5 components: xyz position + uv local coords
            triangle_data = np.zeros((6, 5), dtype=np.float32)  # 6 vertices for 2 triangles
            vbo = self.ctx.buffer(triangle_data.tobytes())
            self.circle_vbos.append(vbo)
    
    def attach_vao(self, program) -> None:
        """Attach vertex array object for line rendering."""
        if self.vbo is not None and self.ctx is not None:
            self.vao = self.ctx.simple_vertex_array(program, self.vbo, 'in_position')
    
    def create_circle_vaos(self, circle_program) -> None:
        """Create vertex array objects for joint billboards."""
        self.circle_vaos = []
        for vbo in self.circle_vbos:
            if self.ctx is not None:
                vao = self.ctx.vertex_array(circle_program, [(vbo, '3f 2f', 'in_position', 'in_local')])
                self.circle_vaos.append(vao)
    
    def update_animation(self) -> None:
        """Update bone animations with smoothing."""
        for bone in self.bones:
            bone.update_current_angle(self.smoothing_factor)
        self._positions_dirty = True
    
    def compute_positions(self) -> List[np.ndarray]:
        """
        Compute world positions of all joints using forward kinematics.
        
        Forward kinematics calculates joint positions by:
        1. Starting with root joint rest positions
        2. For each bone: applying current rotation to bone direction vector
        3. Propagating transforms down the hierarchy tree
        
        Returns:
            List of joint world positions
        """
        if not self._positions_dirty and self._positions_cache is not None:
            return self._positions_cache
        
        # Initialize all positions as numpy arrays
        positions: List[Optional[np.ndarray]] = [None] * len(self.joints)
        
        # Find root joints (joints that are not children of any bone)
        children = set(bone.child_joint_idx for bone in self.bones)
        roots = [i for i in range(len(self.joints)) if i not in children]
        
        if not roots and self.joints:
            roots = [0]  # Fallback to first joint as root
        
        # Initialize root joint positions with their rest positions
        for root_idx in roots:
            positions[root_idx] = self.joints[root_idx].position.copy() + self.joints[root_idx].offset
        
        # Forward kinematics: traverse hierarchy and compute positions
        def traverse(parent_idx: int) -> None:
            """Recursively compute child joint positions from parent transforms."""
            if parent_idx not in self.adjacency:
                return
            
            parent_pos = positions[parent_idx]
            if parent_pos is None:
                return
            
            # Process all bones connected to this parent joint
            for bone_idx in self.adjacency[parent_idx]:
                bone = self.bones[bone_idx]
                child_idx = bone.child_joint_idx
                
                # Apply bone transformation using current rotation
                from ..math import quat_rotate_vector
                
                # Bone's local direction vector (along +X axis)
                local_direction = np.array([bone.length, 0.0, 0.0], dtype=np.float32)
                
                # Rotate the local direction by the bone's current quaternion
                world_direction = quat_rotate_vector(bone.current_quaternion, local_direction)
                
                # Calculate child position: parent_pos + rotated_bone_vector + joint_offset
                child_pos = parent_pos + world_direction + self.joints[child_idx].offset
                positions[child_idx] = child_pos
                
                # Recursively process this child's children
                traverse(child_idx)
        
        # Start forward kinematics from all root joints
        for root_idx in roots:
            traverse(root_idx)
        
        # Fallback: any unprocessed joints use their rest positions
        for i, pos in enumerate(positions):
            if pos is None:
                positions[i] = self.joints[i].position.copy() + self.joints[i].offset
        
        # Convert to final result (all positions should be non-None now)
        result_positions = [pos for pos in positions if pos is not None]
        
        # Cache the results
        self._positions_cache = result_positions
        self._positions_dirty = False
        return result_positions
    
    def _update_line_vbo(self) -> None:
        """Update the line VBO with current bone positions."""
        if self.ctx is None:
            return
        
        positions = self.compute_positions()
        line_vertices = []
        
        for bone in self.bones:
            parent_pos = positions[bone.parent_joint_idx]
            child_pos = positions[bone.child_joint_idx]
            
            if parent_pos is not None and child_pos is not None:
                line_vertices.extend([
                    parent_pos[0], parent_pos[1], parent_pos[2],
                    child_pos[0], child_pos[1], child_pos[2]
                ])
        
        # Debug: Print line vertices every 300 frames (same as renderer debug)
        if hasattr(self, '_debug_frame_count'):
            self._debug_frame_count += 1
        else:
            self._debug_frame_count = 1
            
        if self._debug_frame_count % 300 == 1:
            print("Debug: Line vertices being sent to GPU:")
            for i in range(0, len(line_vertices), 6):
                bone_idx = i // 6
                if bone_idx < len(self.bones):
                    bone_name = self.bones[bone_idx].name
                    start = line_vertices[i:i+3]
                    end = line_vertices[i+3:i+6]
                    print(f"  Bone {bone_idx} ({bone_name}): {start} -> {end}")
            print("")
        
        if line_vertices:
            vertex_data = np.array(line_vertices, dtype=np.float32)
            if self.vbo is None:
                self.vbo = self.ctx.buffer(vertex_data.tobytes())
            else:
                self.vbo.write(vertex_data.tobytes())
    def update_gpu_buffers(self, circle_radius: float, right_world: np.ndarray, up_world: np.ndarray) -> None:
        """Update GPU buffers for rendering."""
        # Update line VBO
        self._update_line_vbo()
        
        # Update circle VBOs for joint billboards - match original test_skeletonbak2.py exactly
        positions = self.compute_positions()
        
        for idx, (vbo, joint_pos) in enumerate(zip(self.circle_vbos, positions)):
            if joint_pos is None or vbo is None:
                continue
            
            # Create billboard quad as 2 triangles (6 vertices) for TRIANGLES mode
            # Triangle 1: bottom-left, bottom-right, top-left
            # Triangle 2: bottom-right, top-right, top-left
            vertices = np.array([
                # Triangle 1
                [joint_pos[0] + right_world[0]*-circle_radius + up_world[0]*-circle_radius, 
                 joint_pos[1] + right_world[1]*-circle_radius + up_world[1]*-circle_radius, 
                 joint_pos[2] + right_world[2]*-circle_radius + up_world[2]*-circle_radius, 
                 -circle_radius, -circle_radius],  # bottom-left
                [joint_pos[0] + right_world[0]*circle_radius + up_world[0]*-circle_radius, 
                 joint_pos[1] + right_world[1]*circle_radius + up_world[1]*-circle_radius, 
                 joint_pos[2] + right_world[2]*circle_radius + up_world[2]*-circle_radius, 
                 circle_radius, -circle_radius],  # bottom-right
                [joint_pos[0] + right_world[0]*-circle_radius + up_world[0]*circle_radius, 
                 joint_pos[1] + right_world[1]*-circle_radius + up_world[1]*circle_radius, 
                 joint_pos[2] + right_world[2]*-circle_radius + up_world[2]*circle_radius, 
                 -circle_radius, circle_radius],  # top-left
                
                # Triangle 2  
                [joint_pos[0] + right_world[0]*circle_radius + up_world[0]*-circle_radius, 
                 joint_pos[1] + right_world[1]*circle_radius + up_world[1]*-circle_radius, 
                 joint_pos[2] + right_world[2]*circle_radius + up_world[2]*-circle_radius, 
                 circle_radius, -circle_radius],  # bottom-right
                [joint_pos[0] + right_world[0]*circle_radius + up_world[0]*circle_radius, 
                 joint_pos[1] + right_world[1]*circle_radius + up_world[1]*circle_radius, 
                 joint_pos[2] + right_world[2]*circle_radius + up_world[2]*circle_radius, 
                 circle_radius, circle_radius],  # top-right
                [joint_pos[0] + right_world[0]*-circle_radius + up_world[0]*circle_radius, 
                 joint_pos[1] + right_world[1]*-circle_radius + up_world[1]*circle_radius, 
                 joint_pos[2] + right_world[2]*-circle_radius + up_world[2]*circle_radius, 
                 -circle_radius, circle_radius],  # top-left
            ], dtype=np.float32)
            
            try:
                vbo.orphan(len(vertices.tobytes()))
                vbo.write(vertices.tobytes())
            except Exception:
                pass  # Ignore VBO update errors
    
    def set_bone_target_angle(self, bone_idx: int, angle: float) -> None:
        """Set target angle for a specific bone."""
        if 0 <= bone_idx < len(self.bones):
            self.bones[bone_idx].set_target_angle(angle)
            self._positions_dirty = True
    
    def get_bone_by_name(self, name: str) -> Optional[int]:
        """Get bone index by name."""
        for idx, bone in enumerate(self.bones):
            if bone.name == name:
                return idx
        return None
    
    def get_bone_transforms(self) -> List[np.ndarray]:
        """
        Get transformation matrices for all bones for mesh skinning.
        
        Returns:
            List of 4x4 transformation matrices for each bone
        """
        transforms = []
        joint_positions = self.compute_positions()
        
        for bone in self.bones:
            # Get parent and child positions
            parent_pos = joint_positions[bone.parent_joint_idx]
            child_pos = joint_positions[bone.child_joint_idx]
            
            # Create transformation matrix from bone rotation and translation
            # This combines the bone's rotation with its position in world space
            transform = np.eye(4, dtype=np.float32)
            
            # Apply bone rotation (as rotation matrix)
            from ..math import quat_to_matrix
            rotation_matrix = quat_to_matrix(bone.current_quaternion)
            transform[:3, :3] = rotation_matrix
            
            # Apply translation (parent joint position)
            transform[:3, 3] = parent_pos
            
            transforms.append(transform)
        
        return transforms
    
    def get_descendants(self, joint_idx: int) -> List[int]:
        """Get all descendant joint indices from a given joint."""
        descendants = []
        stack = [joint_idx]
        
        while stack:
            current = stack.pop()
            descendants.append(current)
            
            # Add children
            for bone_idx in self.adjacency.get(current, []):
                child_idx = self.bones[bone_idx].child_joint_idx
                if child_idx not in descendants:
                    stack.append(child_idx)
        
        return descendants[1:]  # Exclude the root itself
    
    def reset_to_rest_pose(self) -> None:
        """Reset all bones to their rest pose."""
        for bone in self.bones:
            bone.reset_to_rest_pose()
        self._positions_dirty = True
    
    def get_info(self) -> Dict[str, Any]:
        """Get skeleton information for debugging."""
        return {
            'joint_count': len(self.joints),
            'bone_count': len(self.bones),
            'bones': [bone.get_info() for bone in self.bones],
            'adjacency': {k: v for k, v in self.adjacency.items()}
        }