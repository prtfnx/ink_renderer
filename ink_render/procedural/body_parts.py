"""
Parametric body part generation with anatomically correct topology.

Generates limbs, torso, head and other body parts with proper mesh
topology for realistic deformation and efficient rendering.
"""

import numpy as np
import math
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

from ..graphics.gpu_skinning import GPUSkinnedMesh, GPUVertexData
from ..math import vec3_normalize, vec3_cross, vec3_length


@dataclass
class BodyPartParameters:
    """Parameters for procedural body part generation."""
    length: float = 10.0
    radius_start: float = 2.0
    radius_end: float = 1.5
    segments_length: int = 8
    segments_radial: int = 12
    taper_curve: float = 1.0  # Linear taper by default
    twist_amount: float = 0.0  # Twist along length
    

class BodyPart:
    """Represents a procedurally generated body part."""
    
    def __init__(self, name: str, part_type: str, mesh: GPUSkinnedMesh):
        """
        Initialize body part.
        
        Args:
            name: Name of the body part
            part_type: Type (limb, torso, head, etc.)
            mesh: Generated mesh
        """
        self.name = name
        self.part_type = part_type
        self.mesh = mesh
        self.bone_assignments: Dict[int, float] = {}  # vertex_index -> bone_weight
        

class BodyPartGenerator:
    """Generate parametric body part meshes with proper topology."""
    
    def __init__(self, ctx):
        """
        Initialize body part generator.
        
        Args:
            ctx: ModernGL context for mesh creation
        """
        self.ctx = ctx
        
    def generate_limb(self, params: BodyPartParameters, 
                     start_pos: np.ndarray = None, end_pos: np.ndarray = None) -> BodyPart:
        """
        Generate cylindrical limb with anatomical topology.
        
        Args:
            params: Generation parameters
            start_pos: Start position (joint location)
            end_pos: End position (joint location)
            
        Returns:
            Generated limb body part
        """
        if start_pos is None:
            start_pos = np.array([0.0, 0.0, 0.0])
        if end_pos is None:
            end_pos = np.array([0.0, params.length, 0.0])
            
        mesh = GPUSkinnedMesh(self.ctx)
        
        # Calculate limb direction and basis vectors
        limb_direction = vec3_normalize(end_pos - start_pos)
        actual_length = vec3_length(end_pos - start_pos)
        
        # Create orthogonal basis
        if abs(limb_direction[1]) < 0.9:
            right = vec3_normalize(vec3_cross(limb_direction, np.array([0, 1, 0])))
        else:
            right = vec3_normalize(vec3_cross(limb_direction, np.array([1, 0, 0])))
        up = vec3_normalize(vec3_cross(right, limb_direction))
        
        # Generate vertices along the limb
        vertices = []
        for i in range(params.segments_length + 1):
            t = i / params.segments_length  # 0 to 1 along length
            
            # Position along limb axis
            pos_along = start_pos + limb_direction * (t * actual_length)
            
            # Radius interpolation with taper curve
            radius = self._interpolate_radius(params.radius_start, params.radius_end, 
                                            t, params.taper_curve)
            
            # Twist calculation
            twist_angle = params.twist_amount * t
            cos_twist = math.cos(twist_angle)
            sin_twist = math.sin(twist_angle)
            
            # Generate ring of vertices
            ring_vertices = []
            for j in range(params.segments_radial):
                angle = (j / params.segments_radial) * 2 * math.pi
                
                # Base circular position
                local_x = radius * math.cos(angle)
                local_y = radius * math.sin(angle)
                
                # Apply twist
                twisted_x = local_x * cos_twist - local_y * sin_twist
                twisted_y = local_x * sin_twist + local_y * cos_twist
                
                # Transform to world space
                vertex_pos = pos_along + right * twisted_x + up * twisted_y
                
                # Normal calculation (pointing radially outward)
                normal = vec3_normalize(right * twisted_x + up * twisted_y)
                
                # Texture coordinates
                texcoord = np.array([j / params.segments_radial, t], dtype=np.float32)
                
                # Bone weights (simplified - single bone influence)
                bone_indices = np.array([0, 0, 0, 0], dtype=np.int32)
                bone_weights = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                
                mesh.add_vertex(vertex_pos, normal, texcoord, bone_indices, bone_weights)
                ring_vertices.append(len(mesh.vertices) - 1)
                
            vertices.append(ring_vertices)
            
        # Generate indices for triangular faces
        indices = []
        for i in range(params.segments_length):
            for j in range(params.segments_radial):
                # Current ring
                curr_ring = vertices[i]
                next_ring = vertices[i + 1]
                
                # Current and next vertex indices
                curr_idx = curr_ring[j]
                next_idx = curr_ring[(j + 1) % params.segments_radial]
                curr_next_ring = next_ring[j]
                next_next_ring = next_ring[(j + 1) % params.segments_radial]
                
                # Two triangles per quad
                indices.extend([curr_idx, next_idx, curr_next_ring])
                indices.extend([next_idx, next_next_ring, curr_next_ring])
                
        mesh.set_indices(indices)
        return BodyPart(f"limb_{id(mesh)}", "limb", mesh)
        
    def generate_torso(self, width: float, height: float, depth: float) -> BodyPart:
        """
        Generate torso with anatomical proportions.
        
        Args:
            width: Torso width
            height: Torso height  
            depth: Torso depth
            
        Returns:
            Generated torso body part
        """
        mesh = GPUSkinnedMesh(self.ctx)
        
        # Generate torso as tapered cylinder with anatomical shape
        segments_height = 12
        segments_radial = 16
        
        for i in range(segments_height + 1):
            t = i / segments_height  # 0 (bottom) to 1 (top)
            
            # Height position
            y = -height/2 + t * height
            
            # Anatomical width profile (wider at chest, narrower at waist)
            width_factor = self._torso_width_profile(t)
            depth_factor = self._torso_depth_profile(t)
            
            current_width = width * width_factor
            current_depth = depth * depth_factor
            
            # Generate ring of vertices
            for j in range(segments_radial):
                angle = (j / segments_radial) * 2 * math.pi
                
                x = current_width/2 * math.cos(angle)
                z = current_depth/2 * math.sin(angle)
                
                position = np.array([x, y, z], dtype=np.float32)
                normal = vec3_normalize(np.array([x/(current_width/2), 0, z/(current_depth/2)]))
                texcoord = np.array([j/segments_radial, t], dtype=np.float32)
                
                # Multiple bone influences for torso
                bone_indices = np.array([0, 1, 0, 0], dtype=np.int32)  # Spine bones
                
                # Weight distribution based on height
                spine_weight = 1.0 - abs(t - 0.5) * 0.5  # More influence near center
                bone_weights = np.array([spine_weight, 1.0-spine_weight, 0.0, 0.0], dtype=np.float32)
                
                mesh.add_vertex(position, normal, texcoord, bone_indices, bone_weights)
                
        # Generate indices
        indices = []
        for i in range(segments_height):
            for j in range(segments_radial):
                curr_base = i * segments_radial
                next_base = (i + 1) * segments_radial
                
                curr_idx = curr_base + j
                next_idx = curr_base + ((j + 1) % segments_radial)
                curr_next = next_base + j
                next_next = next_base + ((j + 1) % segments_radial)
                
                indices.extend([curr_idx, next_idx, curr_next])
                indices.extend([next_idx, next_next, curr_next])
                
        mesh.set_indices(indices)
        return BodyPart("torso", "torso", mesh)
        
    def generate_head(self, radius: float, detail: int = 16) -> BodyPart:
        """
        Generate spherical head mesh.
        
        Args:
            radius: Head radius
            detail: Level of detail (number of segments)
            
        Returns:
            Generated head body part
        """
        mesh = GPUSkinnedMesh(self.ctx)
        
        # Generate UV sphere
        for i in range(detail + 1):
            lat = math.pi * i / detail - math.pi/2  # -pi/2 to pi/2
            
            for j in range(detail * 2 + 1):
                lon = 2 * math.pi * j / (detail * 2)  # 0 to 2*pi
                
                x = radius * math.cos(lat) * math.cos(lon)
                y = radius * math.sin(lat)
                z = radius * math.cos(lat) * math.sin(lon)
                
                position = np.array([x, y, z], dtype=np.float32)
                normal = vec3_normalize(position)
                texcoord = np.array([j/(detail*2), i/detail], dtype=np.float32)
                
                # Head typically controlled by neck bone
                bone_indices = np.array([0, 0, 0, 0], dtype=np.int32)
                bone_weights = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                
                mesh.add_vertex(position, normal, texcoord, bone_indices, bone_weights)
                
        # Generate indices
        indices = []
        for i in range(detail):
            for j in range(detail * 2):
                curr_row = i * (detail * 2 + 1)
                next_row = (i + 1) * (detail * 2 + 1)
                
                curr_idx = curr_row + j
                next_idx = curr_row + ((j + 1) % (detail * 2 + 1))
                curr_next = next_row + j
                next_next = next_row + ((j + 1) % (detail * 2 + 1))
                
                # Skip degenerate triangles at poles
                if i > 0:
                    indices.extend([curr_idx, next_idx, curr_next])
                if i < detail - 1:
                    indices.extend([next_idx, next_next, curr_next])
                    
        mesh.set_indices(indices)
        return BodyPart("head", "head", mesh)
        
    def _interpolate_radius(self, radius_start: float, radius_end: float, 
                          t: float, curve: float) -> float:
        """Interpolate radius with curve control."""
        # Power curve for more natural tapering
        curved_t = pow(t, curve)
        return radius_start + (radius_end - radius_start) * curved_t
        
    def _torso_width_profile(self, t: float) -> float:
        """Anatomical width profile for torso (wide chest, narrow waist)."""
        # Chest area wider, waist narrower
        if t < 0.3:  # Lower torso
            return 0.8 + 0.2 * (t / 0.3)
        elif t < 0.7:  # Waist
            return 1.0 - 0.3 * math.sin(math.pi * (t - 0.3) / 0.4)
        else:  # Upper chest
            return 0.9 + 0.1 * ((t - 0.7) / 0.3)
            
    def _torso_depth_profile(self, t: float) -> float:
        """Anatomical depth profile for torso."""
        # Generally more uniform than width
        return 0.9 + 0.1 * math.sin(math.pi * t)


class CharacterGenerator:
    """Generate complete character bodies with proper proportions."""
    
    def __init__(self, ctx):
        """Initialize character generator."""
        self.ctx = ctx
        self.body_generator = BodyPartGenerator(ctx)
        
    def generate_humanoid(self, height: float = 180.0) -> List[BodyPart]:
        """
        Generate a complete humanoid character.
        
        Args:
            height: Character height in units
            
        Returns:
            List of body parts forming complete character
        """
        # Anatomical proportions (based on average human)
        head_height = height * 0.12
        torso_height = height * 0.35
        arm_length = height * 0.35
        leg_length = height * 0.45
        
        body_parts = []
        
        # Generate torso
        torso = self.body_generator.generate_torso(
            width=height * 0.15,
            height=torso_height,
            depth=height * 0.08
        )
        body_parts.append(torso)
        
        # Generate head
        head = self.body_generator.generate_head(radius=head_height/2)
        body_parts.append(head)
        
        # Generate arms
        arm_params = BodyPartParameters(
            length=arm_length,
            radius_start=height * 0.02,
            radius_end=height * 0.015,
            segments_length=8,
            segments_radial=12
        )
        
        left_arm = self.body_generator.generate_limb(arm_params)
        left_arm.name = "left_arm"
        body_parts.append(left_arm)
        
        right_arm = self.body_generator.generate_limb(arm_params)
        right_arm.name = "right_arm"
        body_parts.append(right_arm)
        
        # Generate legs
        leg_params = BodyPartParameters(
            length=leg_length,
            radius_start=height * 0.03,
            radius_end=height * 0.02,
            segments_length=10,
            segments_radial=14
        )
        
        left_leg = self.body_generator.generate_limb(leg_params)
        left_leg.name = "left_leg"
        body_parts.append(left_leg)
        
        right_leg = self.body_generator.generate_limb(leg_params)
        right_leg.name = "right_leg"
        body_parts.append(right_leg)
        
        return body_parts