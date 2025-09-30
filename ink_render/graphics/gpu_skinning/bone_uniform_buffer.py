"""
Optimized uniform buffer for bone transformation matrices.

Manages efficient upload and binding of bone matrices to GPU shaders
with proper memory alignment and batching.
"""

import numpy as np
import moderngl as mgl
from typing import List, Optional
import struct


class BoneUniformBuffer:
    """
    Uniform buffer object for bone transformation matrices.
    
    Provides efficient GPU memory management for skeletal animation
    with support for up to 256 bones per skeleton.
    """
    
    MAX_BONES = 256
    MATRIX_SIZE = 16 * 4  # 16 floats * 4 bytes per float
    BUFFER_SIZE = MAX_BONES * MATRIX_SIZE
    
    def __init__(self, ctx: mgl.Context):
        """
        Initialize bone uniform buffer.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        self.buffer: Optional[mgl.Buffer] = None
        self.binding_point = 0
        self.bone_count = 0
        
        # Create uniform buffer
        self._create_buffer()
        
    def _create_buffer(self):
        """Create the uniform buffer object."""
        # Initialize with identity matrices
        identity_matrices = np.tile(np.eye(4, dtype=np.float32), (self.MAX_BONES, 1, 1))
        buffer_data = identity_matrices.flatten().tobytes()
        
        self.buffer = self.ctx.buffer(buffer_data)
        self.buffer.bind_to_uniform_block(self.binding_point)
        
    def update_bone_matrices(self, bone_transforms: List[np.ndarray]):
        """
        Update bone transformation matrices in GPU buffer.
        
        Args:
            bone_transforms: List of 4x4 transformation matrices
        """
        if not self.buffer:
            return
            
        self.bone_count = min(len(bone_transforms), self.MAX_BONES)
        
        if self.bone_count == 0:
            return
            
        # Convert to proper format and upload
        matrices_array = np.zeros((self.MAX_BONES, 4, 4), dtype=np.float32)
        
        for i, transform in enumerate(bone_transforms[:self.bone_count]):
            if transform.shape == (4, 4):
                matrices_array[i] = transform.astype(np.float32)
            else:
                # Handle case where transform might not be 4x4
                matrices_array[i] = np.eye(4, dtype=np.float32)
                
        # Upload to GPU
        buffer_data = matrices_array.flatten().tobytes()
        self.buffer.write(buffer_data)
        
    def bind_to_shader(self, program: mgl.Program, binding_name: str = "BoneMatrices"):
        """
        Bind uniform buffer to shader program.
        
        Args:
            program: Shader program to bind to
            binding_name: Name of uniform block in shader
        """
        if not self.buffer:
            return
            
        try:
            # Get uniform block index
            block_index = program.get_uniform_block(binding_name).binding
            self.buffer.bind_to_uniform_block(block_index)
        except Exception as e:
            print(f"Warning: Could not bind bone uniform buffer: {e}")
            
    def cleanup(self):
        """Release GPU resources."""
        if self.buffer:
            self.buffer.release()
            self.buffer = None


class BoneDataUploader:
    """
    Utility for efficiently uploading bone data to GPU.
    
    Handles data conversion, validation, and batching for optimal performance.
    """
    
    @staticmethod
    def validate_bone_matrix(matrix: np.ndarray) -> np.ndarray:
        """
        Validate and fix bone transformation matrix.
        
        Args:
            matrix: Input transformation matrix
            
        Returns:
            Valid 4x4 transformation matrix
        """
        if matrix.shape != (4, 4):
            # Invalid matrix, return identity
            return np.eye(4, dtype=np.float32)
            
        # Check for NaN or infinite values
        if not np.isfinite(matrix).all():
            return np.eye(4, dtype=np.float32)
            
        return matrix.astype(np.float32)
        
    @staticmethod
    def pack_bone_matrices(bone_transforms: List[np.ndarray], max_bones: int = 256) -> bytes:
        """
        Pack bone matrices into GPU-ready format.
        
        Args:
            bone_transforms: List of transformation matrices
            max_bones: Maximum number of bones to pack
            
        Returns:
            Packed binary data ready for GPU upload
        """
        matrices = []
        
        for i in range(max_bones):
            if i < len(bone_transforms):
                matrix = BoneDataUploader.validate_bone_matrix(bone_transforms[i])
            else:
                matrix = np.eye(4, dtype=np.float32)
            matrices.append(matrix)
            
        matrices_array = np.array(matrices, dtype=np.float32)
        return matrices_array.flatten().tobytes()


class PerformanceMonitor:
    """Monitor GPU skinning performance metrics."""
    
    def __init__(self):
        self.upload_time = 0.0
        self.render_time = 0.0
        self.vertex_count = 0
        self.bone_count = 0
        
    def record_upload(self, time: float, bone_count: int):
        """Record bone matrix upload time."""
        self.upload_time = time
        self.bone_count = bone_count
        
    def record_render(self, time: float, vertex_count: int):
        """Record rendering time."""
        self.render_time = time
        self.vertex_count = vertex_count
        
    def get_metrics(self) -> dict:
        """Get performance metrics."""
        return {
            'upload_time_ms': self.upload_time * 1000,
            'render_time_ms': self.render_time * 1000,
            'vertices_per_ms': self.vertex_count / max(self.render_time * 1000, 0.001),
            'bones': self.bone_count
        }