"""
OpenGL context and resource management.

Provides utilities for managing OpenGL contexts, checking capabilities,
and handling OpenGL state.
"""

import moderngl
import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass
import logging

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class OpenGLInfo:
    """OpenGL context information."""
    vendor: str
    renderer: str
    version: str
    glsl_version: str
    extensions: List[str]
    max_texture_size: int
    max_vertex_attribs: int
    max_uniform_locations: int


class GLContext:
    """
    OpenGL context manager and utilities.
    
    Wraps ModernGL context with additional functionality for resource
    management, debugging, and state tracking.
    """
    
    def __init__(self, ctx: moderngl.Context):
        """
        Initialize OpenGL context wrapper.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        self._info: Optional[OpenGLInfo] = None
        self._error_checking = True
        
        # Resource tracking
        self._buffers: Dict[str, moderngl.Buffer] = {}
        self._textures: Dict[str, moderngl.Texture] = {}
        self._programs: Dict[str, moderngl.Program] = {}
        self._vaos: Dict[str, moderngl.VertexArray] = {}
        
        # Initialize context
        self._setup_context()
    
    def _setup_context(self) -> None:
        """Setup OpenGL context with default settings."""
        # Enable depth testing
        self.ctx.enable(moderngl.DEPTH_TEST)
        
        # Set default blend mode for transparency
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        
        # Enable face culling
        self.ctx.enable(moderngl.CULL_FACE)
        
        # Gather context information
        self._gather_info()
    
    def _gather_info(self) -> None:
        """Gather OpenGL context information."""
        try:
            # Get basic info
            vendor = self.ctx.info.get('GL_VENDOR', 'Unknown')
            renderer = self.ctx.info.get('GL_RENDERER', 'Unknown')
            version = self.ctx.info.get('GL_VERSION', 'Unknown')
            glsl_version = self.ctx.info.get('GL_SHADING_LANGUAGE_VERSION', 'Unknown')
            
            # Get extensions
            extensions = []
            if 'GL_EXTENSIONS' in self.ctx.info:
                extensions = self.ctx.info['GL_EXTENSIONS'].split()
            
            # Get limits
            max_texture_size = self.ctx.info.get('GL_MAX_TEXTURE_SIZE', 1024)
            max_vertex_attribs = self.ctx.info.get('GL_MAX_VERTEX_ATTRIBS', 16)
            max_uniform_locations = self.ctx.info.get('GL_MAX_UNIFORM_LOCATIONS', 1024)
            
            self._info = OpenGLInfo(
                vendor=vendor,
                renderer=renderer,
                version=version,
                glsl_version=glsl_version,
                extensions=extensions,
                max_texture_size=int(max_texture_size),
                max_vertex_attribs=int(max_vertex_attribs),
                max_uniform_locations=int(max_uniform_locations)
            )
            
            logger.info(f"OpenGL Context: {vendor} {renderer}")
            logger.info(f"OpenGL Version: {version}")
            logger.info(f"GLSL Version: {glsl_version}")
            
        except Exception as e:
            logger.warning(f"Failed to gather OpenGL info: {e}")
            
            # Create minimal info
            self._info = OpenGLInfo(
                vendor="Unknown",
                renderer="Unknown", 
                version="Unknown",
                glsl_version="Unknown",
                extensions=[],
                max_texture_size=1024,
                max_vertex_attribs=16,
                max_uniform_locations=1024
            )
    
    @property
    def info(self) -> OpenGLInfo:
        """Get OpenGL context information."""
        if self._info is None:
            raise RuntimeError("OpenGL context not properly initialized")
        return self._info
    
    def create_buffer(self, name: str, data: Optional[bytes] = None, 
                     size: Optional[int] = None, dynamic: bool = False) -> moderngl.Buffer:
        """
        Create a buffer with tracking.
        
        Args:
            name: Buffer name for tracking
            data: Initial data (optional)
            size: Buffer size if no data provided
            dynamic: Whether buffer will be updated frequently
            
        Returns:
            ModernGL Buffer object
        """
        if data is not None:
            buffer = self.ctx.buffer(data)
        elif size is not None:
            buffer = self.ctx.buffer(reserve=size)
        else:
            raise ValueError("Either data or size must be provided")
        
        if dynamic:
            buffer.write(buffer.read())  # Mark as dynamic
        
        self._buffers[name] = buffer
        return buffer
    
    def create_texture(self, name: str, size: Tuple[int, int], 
                      components: int = 4, data: Optional[bytes] = None) -> moderngl.Texture:
        """
        Create a texture with tracking.
        
        Args:
            name: Texture name for tracking
            size: Texture dimensions (width, height)
            components: Number of components (1, 2, 3, or 4)
            data: Initial texture data (optional)
            
        Returns:
            ModernGL Texture object
        """
        texture = self.ctx.texture(size, components, data)
        self._textures[name] = texture
        return texture
    
    def create_program(self, name: str, vertex_shader: str, 
                      fragment_shader: str, geometry_shader: Optional[str] = None) -> moderngl.Program:
        """
        Create a shader program with tracking.
        
        Args:
            name: Program name for tracking
            vertex_shader: Vertex shader source
            fragment_shader: Fragment shader source
            geometry_shader: Geometry shader source (optional)
            
        Returns:
            ModernGL Program object
        """
        try:
            if geometry_shader:
                program = self.ctx.program(
                    vertex_shader=vertex_shader,
                    fragment_shader=fragment_shader,
                    geometry_shader=geometry_shader
                )
            else:
                program = self.ctx.program(
                    vertex_shader=vertex_shader,
                    fragment_shader=fragment_shader
                )
            
            self._programs[name] = program
            logger.debug(f"Created shader program: {name}")
            return program
            
        except Exception as e:
            logger.error(f"Failed to create shader program '{name}': {e}")
            raise
    
    def create_vertex_array(self, name: str, program: moderngl.Program,
                           buffers: List[Tuple[moderngl.Buffer, str]],
                           index_buffer: Optional[moderngl.Buffer] = None) -> moderngl.VertexArray:
        """
        Create a vertex array object with tracking.
        
        Args:
            name: VAO name for tracking
            program: Shader program
            buffers: List of (buffer, format) tuples
            index_buffer: Index buffer (optional)
            
        Returns:
            ModernGL VertexArray object
        """
        if index_buffer:
            vao = self.ctx.vertex_array(program, buffers, index_buffer)
        else:
            vao = self.ctx.vertex_array(program, buffers)
        
        self._vaos[name] = vao
        return vao
    
    def get_buffer(self, name: str) -> Optional[moderngl.Buffer]:
        """Get a tracked buffer by name."""
        return self._buffers.get(name)
    
    def get_texture(self, name: str) -> Optional[moderngl.Texture]:
        """Get a tracked texture by name."""
        return self._textures.get(name)
    
    def get_program(self, name: str) -> Optional[moderngl.Program]:
        """Get a tracked program by name."""
        return self._programs.get(name)
    
    def get_vao(self, name: str) -> Optional[moderngl.VertexArray]:
        """Get a tracked VAO by name."""
        return self._vaos.get(name)
    
    def clear(self, color: Optional[Tuple[float, float, float, float]] = None) -> None:
        """Clear the framebuffer."""
        if color:
            # ModernGL uses clear() with color parameters
            self.ctx.clear(color[0], color[1], color[2], color[3])
        else:
            self.ctx.clear()
    
    def set_viewport(self, x: int, y: int, width: int, height: int) -> None:
        """Set the viewport."""
        self.ctx.viewport = (x, y, width, height)
    
    def enable_wireframe(self, enable: bool = True) -> None:
        """Enable or disable wireframe rendering."""
        if enable:
            self.ctx.wireframe = True
        else:
            self.ctx.wireframe = False
    
    def check_error(self) -> None:
        """Check for OpenGL errors (no-op in ModernGL)."""
        # ModernGL handles error checking internally
        pass
    
    def cleanup(self) -> None:
        """Clean up all tracked resources."""
        # Release buffers
        for buffer in self._buffers.values():
            if buffer:
                buffer.release()
        self._buffers.clear()
        
        # Release textures
        for texture in self._textures.values():
            if texture:
                texture.release()
        self._textures.clear()
        
        # Release programs
        for program in self._programs.values():
            if program:
                program.release()
        self._programs.clear()
        
        # Release VAOs
        for vao in self._vaos.values():
            if vao:
                vao.release()
        self._vaos.clear()
        
        logger.info("OpenGL resources cleaned up")
    
    def get_resource_stats(self) -> Dict[str, int]:
        """Get statistics about tracked resources."""
        return {
            'buffers': len(self._buffers),
            'textures': len(self._textures),
            'programs': len(self._programs),
            'vaos': len(self._vaos)
        }


def create_context_from_window(window) -> GLContext:
    """
    Create OpenGL context from a window.
    
    Args:
        window: SDL window or similar
        
    Returns:
        GLContext instance
    """
    # Create ModernGL context
    ctx = moderngl.create_context()
    
    # Wrap in our context manager
    return GLContext(ctx)


def check_opengl_requirements() -> bool:
    """
    Check if OpenGL requirements are met.
    
    Returns:
        True if requirements are satisfied
    """
    try:
        ctx = moderngl.create_context(standalone=True)
        
        # Check version (we need at least OpenGL 3.3)
        version_str = ctx.info.get('GL_VERSION', '0.0')
        version_parts = version_str.split('.')
        if len(version_parts) >= 2:
            major = int(version_parts[0])
            minor = int(version_parts[1].split()[0])  # Handle "3.3.0 NVIDIA" format
            
            if major > 3 or (major == 3 and minor >= 3):
                ctx.release()
                return True
        
        ctx.release()
        return False
        
    except Exception as e:
        logger.error(f"Failed to check OpenGL requirements: {e}")
        return False
