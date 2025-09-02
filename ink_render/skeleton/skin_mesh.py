"""
Skinned mesh implementation for skeleton animation.

This module implements linear blend skinning (LBS) where vertices are influenced
by multiple bones with weighted contributions. Each vertex stores bone indices
and weights that determine how it deforms with bone transformations.
"""

import numpy as np
import moderngl as mgl
from typing import List, Optional, Tuple, Dict, Union
from ..math.vector import vec3_normalize, vec3_cross, vec3_dot
from ..math.quaternion import quat_rotate_vector

class VertexWeight:
    """Represents a vertex's influence by a single bone."""
    
    def __init__(self, bone_index: int, weight: float):
        self.bone_index = bone_index
        self.weight = weight

class SkinVertex:
    """A vertex with bone influences for skinning."""
    
    def __init__(self, position: np.ndarray, normal: Optional[np.ndarray] = None):
        self.rest_position = position.copy()  # Original position in bind pose
        self.rest_normal = normal.copy() if normal is not None else np.array([0.0, 0.0, 1.0])
        self.weights: List[VertexWeight] = []  # Bone influences
        
        # Current transformed position/normal (calculated during skinning)
        self.position = position.copy()
        self.normal = self.rest_normal.copy()
    
    def add_weight(self, bone_index: int, weight: float):
        """Add a bone influence to this vertex."""
        if weight > 0.001:  # Only add significant weights
            self.weights.append(VertexWeight(bone_index, weight))
    
    def normalize_weights(self):
        """Ensure all weights sum to 1.0."""
        total_weight = sum(w.weight for w in self.weights)
        if total_weight > 0.001:
            for weight in self.weights:
                weight.weight /= total_weight
    
    def skin_vertex(self, bone_transforms: List[np.ndarray]):
        """Apply bone transformations to this vertex using linear blend skinning."""
        if not self.weights:
            # No bone influences, keep rest position
            self.position = self.rest_position.copy()
            self.normal = self.rest_normal.copy()
            return
        
        # Linear blend skinning - weighted average of bone transformations
        blended_position = np.zeros(3)
        blended_normal = np.zeros(3)
        
        for weight in self.weights:
            if weight.bone_index < len(bone_transforms):
                transform = bone_transforms[weight.bone_index]
                
                # Transform position (4x4 matrix with homogeneous coordinates)
                pos_homo = np.array([self.rest_position[0], self.rest_position[1], 
                                   self.rest_position[2], 1.0])
                transformed_pos = np.dot(transform, pos_homo)[:3]
                blended_position += transformed_pos * weight.weight
                
                # Transform normal (3x3 rotation part only, no translation)
                rotation_matrix = transform[:3, :3]
                transformed_normal = np.dot(rotation_matrix, self.rest_normal)
                blended_normal += transformed_normal * weight.weight
        
        self.position = blended_position
        self.normal = vec3_normalize(blended_normal) if np.linalg.norm(blended_normal) > 0.001 else self.rest_normal

class SkinnedMesh:
    """A mesh that deforms with a skeleton using linear blend skinning."""
    
    def __init__(self, vertices: List[SkinVertex], indices: List[int]):
        self.vertices = vertices
        self.indices = indices  # Triangle indices for rendering
        
        # OpenGL resources
        self.vao: Optional[mgl.VertexArray] = None
        self.vbo: Optional[mgl.Buffer] = None
        self.ibo: Optional[mgl.Buffer] = None
        
        # Shader program for skinned mesh rendering
        self.program: Optional[mgl.Program] = None
        
        # Current bone transforms for skinning
        self.bone_transforms: List[np.ndarray] = []
    
    def create_simple_cube(self, size: float = 20.0) -> 'SkinnedMesh':
        """Create a simple cube mesh for testing skinning."""
        half_size = size * 0.5
        
        # Cube vertices (8 corners)
        positions = [
            np.array([-half_size, -half_size, -half_size]),  # 0: back-bottom-left
            np.array([+half_size, -half_size, -half_size]),  # 1: back-bottom-right
            np.array([+half_size, +half_size, -half_size]),  # 2: back-top-right
            np.array([-half_size, +half_size, -half_size]),  # 3: back-top-left
            np.array([-half_size, -half_size, +half_size]),  # 4: front-bottom-left
            np.array([+half_size, -half_size, +half_size]),  # 5: front-bottom-right
            np.array([+half_size, +half_size, +half_size]),  # 6: front-top-right
            np.array([-half_size, +half_size, +half_size]),  # 7: front-top-left
        ]
        
        # Cube normals (6 faces)
        normals = [
            np.array([0.0, 0.0, -1.0]),  # Back face
            np.array([0.0, 0.0, +1.0]),  # Front face
            np.array([-1.0, 0.0, 0.0]),  # Left face
            np.array([+1.0, 0.0, 0.0]),  # Right face
            np.array([0.0, -1.0, 0.0]),  # Bottom face
            np.array([0.0, +1.0, 0.0]),  # Top face
        ]
        
        # Create vertices with normals
        vertices = []
        for i, pos in enumerate(positions):
            # Determine which faces this vertex belongs to and average normals
            normal = np.array([0.0, 0.0, 0.0])
            
            # Back/front faces
            if pos[2] < 0:
                normal += normals[0]  # Back
            else:
                normal += normals[1]  # Front
                
            # Left/right faces  
            if pos[0] < 0:
                normal += normals[2]  # Left
            else:
                normal += normals[3]  # Right
                
            # Bottom/top faces
            if pos[1] < 0:
                normal += normals[4]  # Bottom
            else:
                normal += normals[5]  # Top
            
            normal = vec3_normalize(normal)
            vertices.append(SkinVertex(pos, normal))
        
        # Cube indices (12 triangles, 2 per face)
        indices = [
            # Back face (z = -half_size)
            0, 1, 2,  0, 2, 3,
            # Front face (z = +half_size)
            4, 6, 5,  4, 7, 6,
            # Left face (x = -half_size)
            0, 3, 7,  0, 7, 4,
            # Right face (x = +half_size)
            1, 5, 6,  1, 6, 2,
            # Bottom face (y = -half_size)
            0, 4, 5,  0, 5, 1,
            # Top face (y = +half_size)
            3, 2, 6,  3, 6, 7,
        ]
        
        return SkinnedMesh(vertices, indices)
    
    def assign_bone_weights(self, skeleton):
        """Automatically assign bone weights based on distance to bones."""
        from .skeleton import Skeleton
        
        if not isinstance(skeleton, Skeleton):
            return
        
        # Get current joint positions from skeleton
        joint_positions = skeleton.compute_positions()
        
        for vertex in self.vertices:
            # Clear existing weights
            vertex.weights.clear()
            
            # Find the closest bones to this vertex
            bone_distances = []
            
            for bone_idx, bone in enumerate(skeleton.bones):
                # Get bone start and end positions
                start_pos = joint_positions[bone.parent_joint_idx]
                end_pos = joint_positions[bone.child_joint_idx]
                
                # Calculate distance from vertex to bone (line segment)
                bone_vector = end_pos - start_pos
                bone_length = np.linalg.norm(bone_vector)
                
                if bone_length < 0.001:
                    # Zero-length bone, use start position
                    distance = np.linalg.norm(vertex.rest_position - start_pos)
                else:
                    # Calculate closest point on bone line segment
                    bone_dir = bone_vector / bone_length
                    vertex_vector = vertex.rest_position - start_pos
                    projection = np.dot(vertex_vector, bone_dir)
                    
                    # Clamp projection to bone length
                    projection = max(0.0, min(bone_length, projection))
                    closest_point = start_pos + bone_dir * projection
                    distance = np.linalg.norm(vertex.rest_position - closest_point)
                
                bone_distances.append((bone_idx, distance))
            
            # Sort by distance and take the closest bones
            bone_distances.sort(key=lambda x: x[1])
            
            # Assign weights to the 2-4 closest bones using inverse distance
            max_influences = 3  # Limit to 3 bones per vertex for performance
            influence_radius = 30.0  # Maximum distance for bone influence
            
            total_weight = 0.0
            for i, (bone_idx, distance) in enumerate(bone_distances[:max_influences]):
                if distance > influence_radius:
                    break
                
                # Inverse distance weighting with falloff
                if distance < 0.1:
                    weight = 1.0
                else:
                    weight = 1.0 / (1.0 + distance * distance * 0.01)
                
                vertex.add_weight(bone_idx, weight)
                total_weight += weight
            
            # Ensure at least one bone influences each vertex
            if not vertex.weights and bone_distances:
                vertex.add_weight(bone_distances[0][0], 1.0)
            
            # Normalize weights
            vertex.normalize_weights()
    
    def update_skinning(self, skeleton):
        """Update vertex positions based on current skeleton pose."""
        from .skeleton import Skeleton
        
        if not isinstance(skeleton, Skeleton):
            return
        
        # Get bone transformation matrices
        bone_transforms = skeleton.get_bone_transforms()
        
        # Apply skinning to all vertices
        for vertex in self.vertices:
            vertex.skin_vertex(bone_transforms)
    
    def setup_gpu_resources(self, ctx: mgl.Context):
        """Initialize OpenGL resources for rendering."""
        # Create shader program for skinned mesh
        vertex_shader = """
        #version 330 core
        
        uniform mat4 u_model_matrix;
        uniform mat4 u_view_matrix;
        uniform mat4 u_projection_matrix;
        
        in vec3 in_position;
        in vec3 in_normal;
        
        out vec3 v_normal;
        out vec3 v_position;
        
        void main() {
            vec4 world_pos = u_model_matrix * vec4(in_position, 1.0);
            gl_Position = u_projection_matrix * u_view_matrix * world_pos;
            
            v_position = world_pos.xyz;
            v_normal = normalize((u_model_matrix * vec4(in_normal, 0.0)).xyz);
        }
        """
        
        fragment_shader = """
        #version 330 core
        
        uniform vec3 u_color;
        uniform float u_alpha;
        uniform vec3 u_light_dir;
        
        in vec3 v_normal;
        in vec3 v_position;
        
        out vec4 fragColor;
        
        void main() {
            // Simple diffuse lighting
            float diffuse = max(0.0, dot(normalize(v_normal), normalize(-u_light_dir)));
            vec3 color = u_color * (0.3 + 0.7 * diffuse);  // Ambient + diffuse
            
            fragColor = vec4(color, u_alpha);
        }
        """
        
        self.program = ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
        
        # Create vertex and index buffers
        self._update_gpu_buffers(ctx)
    
    def _update_gpu_buffers(self, ctx: mgl.Context):
        """Update GPU buffers with current vertex data."""
        # Prepare vertex data (position + normal)
        vertex_data = []
        for vertex in self.vertices:
            vertex_data.extend([
                vertex.position[0], vertex.position[1], vertex.position[2],  # Position
                vertex.normal[0], vertex.normal[1], vertex.normal[2],        # Normal
            ])
        
        vertex_array = np.array(vertex_data, dtype=np.float32)
        
        # Create or update VBO
        if self.vbo is None:
            self.vbo = ctx.buffer(vertex_array.tobytes())
        else:
            self.vbo.orphan()
            self.vbo.write(vertex_array.tobytes())
        
        # Create index buffer if needed
        if self.ibo is None:
            index_array = np.array(self.indices, dtype=np.uint32)
            self.ibo = ctx.buffer(index_array.tobytes())
        
        # Create or update VAO
        if self.vao is None:
            self.vao = ctx.vertex_array(self.program, [(self.vbo, '3f 3f', 'in_position', 'in_normal')], self.ibo)
    
    def render(self, ctx: mgl.Context, model_matrix: np.ndarray, view_matrix: np.ndarray, projection_matrix: np.ndarray):
        """Render the skinned mesh."""
        if self.vao is None or self.program is None:
            return
        
        # Update vertex data with current skinning
        self._update_gpu_buffers(ctx)
        
        # Set shader uniforms
        try:
            self.program['u_model_matrix'].value = tuple(model_matrix.flatten())  # type: ignore
            self.program['u_view_matrix'].value = tuple(view_matrix.flatten())  # type: ignore  
            self.program['u_projection_matrix'].value = tuple(projection_matrix.flatten())  # type: ignore
            
            # Set material properties
            self.program['u_color'].value = (0.8, 0.6, 0.4)  # type: ignore
            self.program['u_alpha'].value = 0.7  # type: ignore
            self.program['u_light_dir'].value = (1.0, 1.0, 1.0)  # type: ignore
        except Exception:
            pass  # Uniforms might not exist in shader
        
        # Enable transparency
        ctx.enable(mgl.BLEND)
        ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
        
        # Render mesh
        self.vao.render()
        
        ctx.disable(mgl.BLEND)
    
    def cleanup(self):
        """Clean up OpenGL resources."""
        if self.vao:
            self.vao.release()
        if self.vbo:
            self.vbo.release()
        if self.ibo:
            self.ibo.release()
        if self.program:
            self.program.release()
