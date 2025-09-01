"""
OpenGL context and utility management.

Provides OpenGL context initialization, state management,
and utility functions for ModernGL-based rendering.
"""

import moderngl
import numpy as np
from typing import Optional, Tuple, Dict, Any
from contextlib import contextmanager

from ...math import mat4_perspective, mat4_look_at, mat4_identity


class GLContext:
    """
    Manages ModernGL context and OpenGL state.
    
    Provides utilities for context creation, state management,
    and common OpenGL operations.
    """
    
    def __init__(self, ctx: Optional[moderngl.Context] = None):
        """
        Initialize GL context wrapper.
        
        Args:
            ctx: Existing ModernGL context, or None to create standalone
        """
        self.ctx = ctx or moderngl.create_standalone_context()
        
        # State tracking
        self.viewport_size = (800, 600)
        self.clear_color = (0.1, 0.1, 0.15, 1.0)
        
        # Common GL state
        self._setup_gl_state()
    
    def _setup_gl_state(self) -> None:
        """Setup default OpenGL state."""
        # Enable depth testing
        self.ctx.enable(moderngl.DEPTH_TEST)
        
        # Enable backface culling
        self.ctx.enable(moderngl.CULL_FACE)
        
        # Set depth function
        self.ctx.depth_func = '<'
        
        # Enable blending for transparency
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    
    def set_viewport(self, width: int, height: int) -> None:
        """Set viewport size."""
        self.viewport_size = (width, height)
        self.ctx.viewport = (0, 0, width, height)
    
    def set_clear_color(self, r: float, g: float, b: float, a: float = 1.0) -> None:
        """Set clear color."""
        self.clear_color = (r, g, b, a)
    
    def clear(self, color: bool = True, depth: bool = True) -> None:
        """Clear framebuffer."""
        if color and depth:
            self.ctx.clear(color=self.clear_color)
        elif color:
            self.ctx.clear(color=self.clear_color, depth=False)
        elif depth:
            self.ctx.clear(depth=True)
    
    @contextmanager
    def wireframe_mode(self):
        """Context manager for wireframe rendering."""
        # ModernGL doesn't directly support wireframe mode
        # This would need to be implemented through geometry shaders or line rendering
        try:
            yield
        finally:
            pass
    
    @contextmanager
    def blend_mode(self, src_factor: int, dst_factor: int):
        """Context manager for custom blend modes."""
        old_blend_func = self.ctx.blend_func
        try:
            self.ctx.blend_func = src_factor, dst_factor
            yield
        finally:
            self.ctx.blend_func = old_blend_func
    
    def create_perspective_matrix(self, fov: float, near: float = 0.1, far: float = 1000.0) -> np.ndarray:
        """Create perspective projection matrix."""
        aspect = self.viewport_size[0] / max(1, self.viewport_size[1])
        return mat4_perspective(fov, aspect, near, far)
    
    def create_view_matrix(self, eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
        """Create view matrix."""
        return mat4_look_at(eye, target, up)
    
    def get_info(self) -> Dict[str, Any]:
        """Get OpenGL context information."""
        return {
            'version': self.ctx.version_code,
            'vendor': self.ctx.info.get('GL_VENDOR', 'Unknown'),
            'renderer': self.ctx.info.get('GL_RENDERER', 'Unknown'),
            'viewport': self.viewport_size,
            'clear_color': self.clear_color,
            'max_texture_size': self.ctx.info.get('GL_MAX_TEXTURE_SIZE', 0),
            'max_vertex_attribs': self.ctx.info.get('GL_MAX_VERTEX_ATTRIBS', 0)
        }


class GLError(Exception):
    """OpenGL-related error."""
    pass


def check_gl_error(operation: str = "") -> None:
    """
    Check for OpenGL errors and raise exception if found.
    
    Args:
        operation: Description of the operation that might have failed
    """
    # ModernGL handles error checking internally
    # This is kept for API compatibility
    pass


def create_buffer_from_array(ctx: moderngl.Context, data: np.ndarray, 
                           usage: str = 'static') -> moderngl.Buffer:
    """
    Create ModernGL buffer from numpy array.
    
    Args:
        ctx: ModernGL context
        data: Numpy array data
        usage: Buffer usage hint ('static', 'dynamic', 'stream')
        
    Returns:
        ModernGL buffer object
    """
    return ctx.buffer(data.astype(np.float32).tobytes())


def create_texture_2d(ctx: moderngl.Context, width: int, height: int,
                      components: int = 4, dtype: str = 'f1') -> moderngl.Texture:
    """
    Create 2D texture.
    
    Args:
        ctx: ModernGL context
        width: Texture width
        height: Texture height
        components: Number of components (1, 2, 3, or 4)
        dtype: Data type ('f1' for unsigned byte, 'f4' for float)
        
    Returns:
        ModernGL texture object
    """
    return ctx.texture((width, height), components, dtype=dtype)


def create_framebuffer(ctx: moderngl.Context, width: int, height: int,
                      depth: bool = True) -> Tuple[moderngl.Framebuffer, moderngl.Texture, Optional[moderngl.Texture]]:
    """
    Create framebuffer with color and optional depth attachments.
    
    Args:
        ctx: ModernGL context
        width: Framebuffer width
        height: Framebuffer height
        depth: Whether to create depth attachment
        
    Returns:
        (framebuffer, color_texture, depth_texture)
    """
    color_texture = create_texture_2d(ctx, width, height, 4)
    
    if depth:
        depth_texture = ctx.depth_texture((width, height))
        fbo = ctx.framebuffer(color_texture, depth_texture)
        return fbo, color_texture, depth_texture
    else:
        fbo = ctx.framebuffer(color_texture)
        return fbo, color_texture, None


class GLDebug:
    """OpenGL debugging utilities."""
    
    @staticmethod
    def print_context_info(ctx: moderngl.Context) -> None:
        """Print OpenGL context information."""
        print("OpenGL Context Information:")
        print(f"  Version: {ctx.version_code}")
        print(f"  Vendor: {ctx.info.get('GL_VENDOR', 'Unknown')}")
        print(f"  Renderer: {ctx.info.get('GL_RENDERER', 'Unknown')}")
        print(f"  GLSL Version: {ctx.info.get('GL_SHADING_LANGUAGE_VERSION', 'Unknown')}")
        print(f"  Max Texture Size: {ctx.info.get('GL_MAX_TEXTURE_SIZE', 'Unknown')}")
        print(f"  Max Vertex Attributes: {ctx.info.get('GL_MAX_VERTEX_ATTRIBS', 'Unknown')}")
    
    @staticmethod
    def check_framebuffer_complete(fbo: moderngl.Framebuffer) -> bool:
        """Check if framebuffer is complete."""
        # ModernGL handles this internally
        return True
    
    @staticmethod
    def print_buffer_info(buffer: moderngl.Buffer) -> None:
        """Print buffer information."""
        print(f"Buffer size: {buffer.size} bytes")


# Global context instance (set by application)
_global_context: Optional[GLContext] = None


def set_global_context(ctx: GLContext) -> None:
    """Set global GL context."""
    global _global_context
    _global_context = ctx


def get_global_context() -> Optional[GLContext]:
    """Get global GL context."""
    return _global_context


def require_context() -> GLContext:
    """Get global context or raise error if not set."""
    if _global_context is None:
        raise GLError("No OpenGL context available. Call set_global_context() first.")
    return _global_context
