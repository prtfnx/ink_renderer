"""
OpenGL utilities and abstractions.

Low-level OpenGL functionality built on ModernGL.
"""

from .gl_context import GLContext, OpenGLInfo, create_context_from_window, check_opengl_requirements
from .shaders import ShaderManager, UniformManager

__all__ = [
    'GLContext', 'OpenGLInfo', 'create_context_from_window', 'check_opengl_requirements',
    'ShaderManager', 'UniformManager'
]
