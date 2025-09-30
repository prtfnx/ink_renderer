"""
High-performance GPU-accelerated skinned mesh implementation.

Provides efficient vertex data management and GPU-based skinning
with optimized buffer usage and rendering pipeline.
"""

import numpy as np
import moderngl as mgl
from typing import List, Optional, Tuple, Dict
import time

from ..gl.shaders import SKINNED_VERTEX_SHADER, SKINNED_FRAGMENT_SHADER
from .bone_uniform_buffer import BoneUniformBuffer, PerformanceMonitor


class GPUVertexData:
    """Optimized vertex data for GPU skinning."""
    
    def __init__(self, position: np.ndarray, normal: np.ndarray, texcoord: np.ndarray,
                 bone_indices: np.ndarray, bone_weights: np.ndarray):
        """
        Initialize GPU vertex data.
        
        Args:
            position: Vertex position (3 floats)
            normal: Vertex normal (3 floats)  
            texcoord: Texture coordinates (2 floats)
            bone_indices: Bone indices (4 integers)
            bone_weights: Bone weights (4 floats)
        """
        self.position = position.astype(np.float32)
        self.normal = normal.astype(np.float32)
        self.texcoord = texcoord.astype(np.float32)
        self.bone_indices = bone_indices.astype(np.int32)
        self.bone_weights = bone_weights.astype(np.float32)
        
        # Ensure weights are normalized
        weight_sum = np.sum(self.bone_weights)
        if weight_sum > 0.001:
            self.bone_weights /= weight_sum


class GPUSkinnedMesh:
    """
    GPU-accelerated skinned mesh for high-performance skeletal animation.
    
    Handles vertex data upload, shader management, and efficient rendering
    with full GPU-based skinning pipeline.
    """
    
    def __init__(self, ctx: mgl.Context):
        """
        Initialize GPU skinned mesh.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        self.vertices: List[GPUVertexData] = []
        self.indices: List[int] = []
        
        # GPU resources
        self.vao: Optional[mgl.VertexArray] = None
        self.vertex_buffer: Optional[mgl.Buffer] = None
        self.index_buffer: Optional[mgl.Buffer] = None
        self.shader_program: Optional[mgl.Program] = None
        
        # Bone management
        self.bone_buffer = BoneUniformBuffer(ctx)
        self.performance_monitor = PerformanceMonitor()
        
        # State
        self.dirty = True
        self.vertex_count = 0
        self.triangle_count = 0
        
        # Create shader program
        self._create_shaders()
        
    def _create_shaders(self):
        """Create GPU skinning shader program."""
        try:
            self.shader_program = self.ctx.program(
                vertex_shader=SKINNED_VERTEX_SHADER,
                fragment_shader=SKINNED_FRAGMENT_SHADER
            )
            
            # Bind bone uniform buffer to shader
            self.bone_buffer.bind_to_shader(self.shader_program, "BoneMatrices")
            
        except Exception as e:
            print(f"Error creating skinning shaders: {e}")
            self.shader_program = None
            
    def add_vertex(self, position: np.ndarray, normal: np.ndarray, 
                   texcoord: np.ndarray = None, bone_indices: np.ndarray = None,
                   bone_weights: np.ndarray = None):
        """
        Add vertex to mesh.
        
        Args:
            position: Vertex position
            normal: Vertex normal
            texcoord: Texture coordinates (optional)
            bone_indices: Bone indices affecting this vertex
            bone_weights: Corresponding bone weights
        """
        # Default values
        if texcoord is None:
            texcoord = np.array([0.0, 0.0], dtype=np.float32)
        if bone_indices is None:
            bone_indices = np.array([0, 0, 0, 0], dtype=np.int32)
        if bone_weights is None:
            bone_weights = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            
        vertex = GPUVertexData(position, normal, texcoord, bone_indices, bone_weights)
        self.vertices.append(vertex)
        self.dirty = True
        
    def set_indices(self, indices: List[int]):
        """Set triangle indices."""
        self.indices = indices
        self.triangle_count = len(indices) // 3
        self.dirty = True
        
    def upload_to_gpu(self):
        """Upload vertex data to GPU buffers."""
        if not self.vertices or not self.dirty:
            return
            
        self.vertex_count = len(self.vertices)
        
        # Pack vertex data
        vertex_data = self._pack_vertex_data()
        index_data = np.array(self.indices, dtype=np.uint32)
        
        # Create or update vertex buffer
        if self.vertex_buffer:
            self.vertex_buffer.write(vertex_data)
        else:
            self.vertex_buffer = self.ctx.buffer(vertex_data)
            
        # Create or update index buffer
        if self.index_buffer:
            self.index_buffer.write(index_data.tobytes())
        else:
            self.index_buffer = self.ctx.buffer(index_data.tobytes())
            
        # Create vertex array object
        if self.vao:
            self.vao.release()
            
        self._create_vertex_array()
        self.dirty = False
        
    def _pack_vertex_data(self) -> bytes:
        """Pack vertex data into GPU-ready format."""
        # Vertex layout: position(3) + normal(3) + texcoord(2) + bone_indices(4) + bone_weights(4)
        vertex_size = 3 + 3 + 2 + 4 + 4  # 16 floats per vertex
        packed_data = np.zeros((len(self.vertices), vertex_size), dtype=np.float32)
        
        for i, vertex in enumerate(self.vertices):
            offset = 0
            
            # Position (3 floats)
            packed_data[i, offset:offset+3] = vertex.position
            offset += 3
            
            # Normal (3 floats)
            packed_data[i, offset:offset+3] = vertex.normal
            offset += 3
            
            # Texcoord (2 floats)
            packed_data[i, offset:offset+2] = vertex.texcoord
            offset += 2
            
            # Bone indices (4 floats - converted from int)
            packed_data[i, offset:offset+4] = vertex.bone_indices.astype(np.float32)
            offset += 4
            
            # Bone weights (4 floats)
            packed_data[i, offset:offset+4] = vertex.bone_weights
            
        return packed_data.tobytes()
        
    def _create_vertex_array(self):
        """Create vertex array object with proper attribute layout."""
        if not self.vertex_buffer or not self.shader_program:
            return
            
        # Vertex attribute layout
        stride = 16 * 4  # 16 floats * 4 bytes per float
        
        self.vao = self.ctx.vertex_array(
            self.shader_program,
            [
                (self.vertex_buffer, '3f 3f 2f 4f 4f', 
                 'in_position', 'in_normal', 'in_texcoord', 
                 'in_bone_indices', 'in_bone_weights')
            ],
            self.index_buffer
        )
        
    def update_bone_transforms(self, bone_transforms: List[np.ndarray]):
        """
        Update bone transformation matrices.
        
        Args:
            bone_transforms: List of 4x4 transformation matrices
        """
        start_time = time.time()
        self.bone_buffer.update_bone_matrices(bone_transforms)
        upload_time = time.time() - start_time
        
        self.performance_monitor.record_upload(upload_time, len(bone_transforms))
        
    def render(self, model_matrix: np.ndarray, view_matrix: np.ndarray, 
               projection_matrix: np.ndarray, material_color: np.ndarray = None,
               light_position: np.ndarray = None, view_position: np.ndarray = None):
        """
        Render the skinned mesh.
        
        Args:
            model_matrix: Model transformation matrix
            view_matrix: View matrix
            projection_matrix: Projection matrix
            material_color: Material color (optional)
            light_position: Light position for shading (optional)
            view_position: Camera position (optional)
        """
        if not self.vao or not self.shader_program:
            return
            
        # Upload vertex data if needed
        if self.dirty:
            self.upload_to_gpu()
            
        start_time = time.time()
        
        # Use shader program
        self.shader_program.use()
        
        # Set matrix uniforms
        self.shader_program['u_model_matrix'].write(model_matrix.astype(np.float32).tobytes())
        self.shader_program['u_view_matrix'].write(view_matrix.astype(np.float32).tobytes())
        self.shader_program['u_projection_matrix'].write(projection_matrix.astype(np.float32).tobytes())
        
        # Set material and lighting uniforms
        if material_color is not None:
            self.shader_program['u_material_color'].value = tuple(material_color[:3])
        else:
            self.shader_program['u_material_color'].value = (0.7, 0.7, 0.7)
            
        if light_position is not None:
            self.shader_program['u_light_position'].value = tuple(light_position[:3])
        else:
            self.shader_program['u_light_position'].value = (10.0, 10.0, 10.0)
            
        if view_position is not None:
            self.shader_program['u_view_position'].value = tuple(view_position[:3])
        else:
            self.shader_program['u_view_position'].value = (0.0, 0.0, 10.0)
            
        # Additional lighting parameters
        self.shader_program['u_light_color'].value = (1.0, 1.0, 1.0)
        self.shader_program['u_material_shininess'].value = 32.0
        
        # Render
        self.vao.render()
        
        render_time = time.time() - start_time
        self.performance_monitor.record_render(render_time, self.vertex_count)
        
    def get_performance_metrics(self) -> dict:
        """Get rendering performance metrics."""
        return self.performance_monitor.get_metrics()
        
    def cleanup(self):
        """Release GPU resources."""
        if self.vao:
            self.vao.release()
        if self.vertex_buffer:
            self.vertex_buffer.release()
        if self.index_buffer:
            self.index_buffer.release()
        if self.shader_program:
            self.shader_program.release()
            
        self.bone_buffer.cleanup()


class GPUMeshBuilder:
    """Builder for creating optimized GPU skinned meshes."""
    
    @staticmethod
    def create_cube(ctx: mgl.Context, size: float = 2.0, bone_index: int = 0) -> GPUSkinnedMesh:
        """
        Create a cube mesh for testing GPU skinning.
        
        Args:
            ctx: ModernGL context
            size: Cube size
            bone_index: Bone index for all vertices
            
        Returns:
            GPU skinned mesh
        """
        mesh = GPUSkinnedMesh(ctx)
        
        # Cube vertices
        s = size / 2
        positions = [
            # Front face
            [-s, -s,  s], [ s, -s,  s], [ s,  s,  s], [-s,  s,  s],
            # Back face
            [-s, -s, -s], [-s,  s, -s], [ s,  s, -s], [ s, -s, -s],
            # Top face
            [-s,  s, -s], [-s,  s,  s], [ s,  s,  s], [ s,  s, -s],
            # Bottom face
            [-s, -s, -s], [ s, -s, -s], [ s, -s,  s], [-s, -s,  s],
            # Right face
            [ s, -s, -s], [ s,  s, -s], [ s,  s,  s], [ s, -s,  s],
            # Left face
            [-s, -s, -s], [-s, -s,  s], [-s,  s,  s], [-s,  s, -s]
        ]
        
        # Normals for each face
        normals = [
            # Front face
            [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1],
            # Back face
            [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1],
            # Top face
            [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0],
            # Bottom face
            [0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0],
            # Right face
            [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0],
            # Left face
            [-1, 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0]
        ]
        
        # Add vertices
        for i, (pos, normal) in enumerate(zip(positions, normals)):
            texcoord = np.array([i % 2, (i // 2) % 2], dtype=np.float32)
            bone_indices = np.array([bone_index, 0, 0, 0], dtype=np.int32)
            bone_weights = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            
            mesh.add_vertex(
                np.array(pos, dtype=np.float32),
                np.array(normal, dtype=np.float32),
                texcoord, bone_indices, bone_weights
            )
            
        # Cube indices (triangles)
        indices = [
            # Front face
            0, 1, 2,  2, 3, 0,
            # Back face
            4, 5, 6,  6, 7, 4,
            # Top face
            8, 9, 10,  10, 11, 8,
            # Bottom face
            12, 13, 14,  14, 15, 12,
            # Right face
            16, 17, 18,  18, 19, 16,
            # Left face
            20, 21, 22,  22, 23, 20
        ]
        
        mesh.set_indices(indices)
        return mesh