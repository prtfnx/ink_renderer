"""
Graphics rendering module.

Provides OpenGL-based rendering capabilities for skeleton animation,
including context management, shader programs, and rendering utilities.
"""

from .gl.gl_context import GLContext, OpenGLInfo, create_context_from_window, check_opengl_requirements
from .gl.shaders import (
    ShaderManager, UniformManager,
    create_skeleton_program, create_skinned_mesh_program, create_circle_program,
    SKELETON_VERTEX_SHADER, SKELETON_FRAGMENT_SHADER,
    SKINNED_VERTEX_SHADER, SKINNED_FRAGMENT_SHADER,
    CIRCLE_VERTEX_SHADER, CIRCLE_FRAGMENT_SHADER
)

__all__ = [
    # OpenGL context
    'GLContext', 'OpenGLInfo', 'create_context_from_window', 'check_opengl_requirements',
    
    # Shader management
    'ShaderManager', 'UniformManager',
    'create_skeleton_program', 'create_skinned_mesh_program', 'create_circle_program',
    
    # Shader sources
    'SKELETON_VERTEX_SHADER', 'SKELETON_FRAGMENT_SHADER',
    'SKINNED_VERTEX_SHADER', 'SKINNED_FRAGMENT_SHADER', 
    'CIRCLE_VERTEX_SHADER', 'CIRCLE_FRAGMENT_SHADER'
]
