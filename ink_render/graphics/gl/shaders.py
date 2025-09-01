"""
Shader management and utilities.

Provides shader compilation, linking, uniform management, and common
shader programs for skeleton animation.
"""

import moderngl
import numpy as np
from typing import Dict, Any, Optional, Union, Tuple, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ShaderManager:
    """
    Manages shader programs and provides utilities for common operations.
    """
    
    def __init__(self, ctx: moderngl.Context):
        """
        Initialize shader manager.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        self.programs: Dict[str, moderngl.Program] = {}
        self.shader_cache: Dict[str, str] = {}       

    def load_shader_source(self, filepath: Union[str, Path]) -> str:
        """
        Load shader source from file.
        
        Args:
            filepath: Path to shader file
            
        Returns:
            Shader source code
        """
        filepath = Path(filepath)
        
        if str(filepath) in self.shader_cache:
            return self.shader_cache[str(filepath)]
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                source = f.read()
            
            self.shader_cache[str(filepath)] = source
            return source
            
        except FileNotFoundError:
            logger.error(f"Shader file not found: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Failed to load shader {filepath}: {e}")
            raise
    
    def create_program(self, name: str, vertex_source: str, fragment_source: str,
                      geometry_source: Optional[str] = None) -> moderngl.Program:
        """
        Create and compile a shader program.
        
        Args:
            name: Program name
            vertex_source: Vertex shader source
            fragment_source: Fragment shader source
            geometry_source: Geometry shader source (optional)
            
        Returns:
            Compiled shader program
        """
        try:
            if geometry_source:
                program = self.ctx.program(
                    vertex_shader=vertex_source,
                    fragment_shader=fragment_source,
                    geometry_shader=geometry_source
                )
            else:
                program = self.ctx.program(
                    vertex_shader=vertex_source,
                    fragment_shader=fragment_source
                )
            
            self.programs[name] = program
            logger.debug(f"Created shader program: {name}")
            return program
            
        except Exception as e:
            logger.error(f"Failed to compile shader program '{name}': {e}")
            raise
    
    def create_program_from_files(self, name: str, vertex_file: Union[str, Path],
                                 fragment_file: Union[str, Path],
                                 geometry_file: Optional[Union[str, Path]] = None) -> moderngl.Program:
        """
        Create shader program from files.
        
        Args:
            name: Program name
            vertex_file: Vertex shader file path
            fragment_file: Fragment shader file path
            geometry_file: Geometry shader file path (optional)
            
        Returns:
            Compiled shader program
        """
        vertex_source = self.load_shader_source(vertex_file)
        fragment_source = self.load_shader_source(fragment_file)
        
        geometry_source = None
        if geometry_file:
            geometry_source = self.load_shader_source(geometry_file)
        
        return self.create_program(name, vertex_source, fragment_source, geometry_source)
    
    def get_program(self, name: str) -> Optional[moderngl.Program]:
        """Get a shader program by name."""
        return self.programs.get(name)
    
    def set_mat4_uniform(self, program: moderngl.Program, name: str, matrix: np.ndarray):
        """Set a mat4 uniform with robust error handling."""
        try:
            if name in program:
                uniform = program[name]
                if hasattr(uniform, 'write'):
                    uniform.write(matrix.astype(np.float32).tobytes())  # type: ignore
                elif hasattr(uniform, 'value'):
                    arr = matrix.astype(np.float32).flatten()
                    uniform.value = tuple(float(x) for x in arr)  # type: ignore
            return
        except Exception:
            pass
    
    def set_vec4_uniform(self, program: moderngl.Program, name: str, vec4_tuple):
        """Set a vec4 uniform with robust error handling."""
        try:
            if name in program:
                uniform = program[name]
                if hasattr(uniform, 'write'):
                    arr = np.array(vec4_tuple, dtype=np.float32)
                    uniform.write(arr.tobytes())  # type: ignore
                elif hasattr(uniform, 'value'):
                    uniform.value = tuple(float(x) for x in vec4_tuple)  # type: ignore
            return
        except Exception:
            pass
    
    def set_float_uniform(self, program: moderngl.Program, name: str, value: float):
        """Set a float uniform with robust error handling."""
        try:
            if name in program:
                uniform = program[name]
                if hasattr(uniform, 'write'):
                    uniform.write(np.array([value], dtype=np.float32).tobytes())  # type: ignore
                elif hasattr(uniform, 'value'):
                    uniform.value = float(value)  # type: ignore
            return
        except Exception:
            pass
    
    def cleanup(self) -> None:
        """Release all shader programs."""
        for program in self.programs.values():
            if program:
                program.release()
        self.programs.clear()
        self.shader_cache.clear()


class UniformManager:
    """
    Manages uniform variables for shader programs.
    """
    
    def __init__(self, program: moderngl.Program):
        """
        Initialize uniform manager for a program.
        
        Args:
            program: ModernGL shader program
        """
        self.program = program
        self._uniform_cache: Dict[str, Any] = {}
    
    def set_uniform(self, name: str, value: Any) -> None:
        """
        Set a uniform variable using robust ModernGL methods.
        
        Args:
            name: Uniform name
            value: Uniform value
        """
        try:
            if name in self.program:
                uniform = self.program[name]
                
                # Try different methods based on ModernGL version/type
                # Note: Using dynamic typing here as ModernGL has complex uniform types
                try:
                    uniform.value = value  # type: ignore
                except AttributeError:
                    try:
                        if isinstance(value, (np.ndarray, list, tuple)):
                            data = np.array(value, dtype=np.float32)
                            uniform.write(data.tobytes())  # type: ignore
                        else:
                            # Convert single values to array
                            data = np.array([value], dtype=np.float32)
                            uniform.write(data.tobytes())  # type: ignore
                    except AttributeError:
                        # Direct assignment fallback
                        self.program[name] = value  # type: ignore
                
                self._uniform_cache[name] = value
            else:
                logger.warning(f"Uniform '{name}' not found in shader program")
        except Exception as e:
            logger.error(f"Failed to set uniform '{name}': {e}")
    
    def set_matrix4(self, name: str, matrix: np.ndarray) -> None:
        """Set a 4x4 matrix uniform."""
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected 4x4 matrix, got {matrix.shape}")
        
        # ModernGL expects column-major matrices
        matrix_col_major = matrix.T.astype(np.float32)
        self.set_uniform(name, matrix_col_major)
    
    def set_vector3(self, name: str, vector: Union[np.ndarray, Tuple[float, float, float]]) -> None:
        """Set a 3D vector uniform."""
        if isinstance(vector, tuple):
            vector = np.array(vector, dtype=np.float32)
        self.set_uniform(name, vector)
    
    def set_vector4(self, name: str, vector: Union[np.ndarray, Tuple[float, float, float, float]]) -> None:
        """Set a 4D vector uniform."""
        if isinstance(vector, tuple):
            vector = np.array(vector, dtype=np.float32)
        self.set_uniform(name, vector)
    
    def set_float(self, name: str, value: float) -> None:
        """Set a float uniform."""
        self.set_uniform(name, float(value))
    
    def set_int(self, name: str, value: int) -> None:
        """Set an integer uniform."""
        self.set_uniform(name, int(value))
    
    def set_bool(self, name: str, value: bool) -> None:
        """Set a boolean uniform."""
        self.set_uniform(name, bool(value))
    
    def set_texture(self, name: str, texture: moderngl.Texture, unit: int = 0) -> None:
        """
        Set a texture uniform.
        
        Args:
            name: Uniform name
            texture: Texture object
            unit: Texture unit (0-31)
        """
        texture.use(unit)
        self.set_uniform(name, unit)
    
    def get_cached_uniform(self, name: str) -> Any:
        """Get cached uniform value."""
        return self._uniform_cache.get(name)


# Common shader sources
SKELETON_VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec3 in_position;

uniform mat4 u_model_matrix;
uniform mat4 u_view_matrix;
uniform mat4 u_projection_matrix;

void main() {
    gl_Position = u_projection_matrix * u_view_matrix * u_model_matrix * vec4(in_position, 1.0);
}
"""

SKELETON_FRAGMENT_SHADER = """
#version 330 core

out vec4 FragColor;

uniform vec3 u_color;
uniform float u_alpha;

void main() {
    FragColor = vec4(u_color, u_alpha);
}
"""

SKINNED_VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_normal;
layout (location = 2) in vec2 in_texcoord;
layout (location = 3) in vec4 in_bone_indices;
layout (location = 4) in vec4 in_bone_weights;

out vec3 frag_position;
out vec3 frag_normal;
out vec2 frag_texcoord;

uniform mat4 u_model_matrix;
uniform mat4 u_view_matrix;
uniform mat4 u_projection_matrix;
uniform mat4 u_bone_matrices[64];  // Maximum 64 bones

void main() {
    // Compute skinned position
    mat4 bone_transform = 
        u_bone_matrices[int(in_bone_indices.x)] * in_bone_weights.x +
        u_bone_matrices[int(in_bone_indices.y)] * in_bone_weights.y +
        u_bone_matrices[int(in_bone_indices.z)] * in_bone_weights.z +
        u_bone_matrices[int(in_bone_indices.w)] * in_bone_weights.w;
    
    vec4 skinned_position = bone_transform * vec4(in_position, 1.0);
    vec4 skinned_normal = bone_transform * vec4(in_normal, 0.0);
    
    // Transform to world space
    vec4 world_position = u_model_matrix * skinned_position;
    vec4 world_normal = u_model_matrix * skinned_normal;
    
    frag_position = world_position.xyz;
    frag_normal = normalize(world_normal.xyz);
    frag_texcoord = in_texcoord;
    
    gl_Position = u_projection_matrix * u_view_matrix * world_position;
}
"""

SKINNED_FRAGMENT_SHADER = """
#version 330 core

in vec3 frag_position;
in vec3 frag_normal;
in vec2 frag_texcoord;

out vec4 FragColor;

uniform vec3 u_light_position;
uniform vec3 u_light_color;
uniform vec3 u_view_position;
uniform vec3 u_material_color;
uniform float u_material_shininess;

void main() {
    // Basic Phong lighting
    vec3 ambient = 0.1 * u_light_color;
    
    vec3 norm = normalize(frag_normal);
    vec3 light_dir = normalize(u_light_position - frag_position);
    float diff = max(dot(norm, light_dir), 0.0);
    vec3 diffuse = diff * u_light_color;
    
    vec3 view_dir = normalize(u_view_position - frag_position);
    vec3 reflect_dir = reflect(-light_dir, norm);
    float spec = pow(max(dot(view_dir, reflect_dir), 0.0), u_material_shininess);
    vec3 specular = spec * u_light_color;
    
    vec3 result = (ambient + diffuse + specular) * u_material_color;
    FragColor = vec4(result, 1.0);
}
"""

CIRCLE_VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec2 in_local;

out vec2 frag_local;

uniform mat4 u_model_matrix;
uniform mat4 u_view_matrix;
uniform mat4 u_projection_matrix;

void main() {
    frag_local = in_local;
    gl_Position = u_projection_matrix * u_view_matrix * u_model_matrix * vec4(in_position, 1.0);
}
"""

CIRCLE_FRAGMENT_SHADER = """
#version 330 core

in vec2 frag_local;
out vec4 FragColor;

uniform vec3 u_color;
uniform float u_radius;
uniform float u_border_width;

void main() {
    float distance = length(frag_local);
    
    if (distance > u_radius) {
        discard;
    }
    
    float alpha = 1.0;
    
    // Create border effect
    if (distance > u_radius - u_border_width) {
        alpha = 0.8;
    }
    
    FragColor = vec4(u_color, alpha);
}
"""


def create_skeleton_program(ctx: moderngl.Context) -> moderngl.Program:
    """Create shader program for skeleton line rendering."""
    return ctx.program(
        vertex_shader=SKELETON_VERTEX_SHADER,
        fragment_shader=SKELETON_FRAGMENT_SHADER
    )


def create_skinned_mesh_program(ctx: moderngl.Context) -> moderngl.Program:
    """Create shader program for skinned mesh rendering."""
    return ctx.program(
        vertex_shader=SKINNED_VERTEX_SHADER,
        fragment_shader=SKINNED_FRAGMENT_SHADER
    )


def create_circle_program(ctx: moderngl.Context) -> moderngl.Program:
    """Create shader program for joint circle rendering."""
    return ctx.program(
        vertex_shader=CIRCLE_VERTEX_SHADER,
        fragment_shader=CIRCLE_FRAGMENT_SHADER
    )
