"""
Advanced gradient material system for realistic body rendering.

Provides GPU-based gradient generation, procedural texturing,
and material blending for anatomically correct appearance.
"""

import numpy as np
import moderngl as mgl
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum
import math


class GradientType(Enum):
    """Types of gradient patterns."""
    LINEAR = "linear"
    RADIAL = "radial"
    ANGULAR = "angular"
    NOISE = "noise"
    MUSCLE_DEFINITION = "muscle"


@dataclass
class GradientStop:
    """Color stop in gradient definition."""
    position: float  # 0.0 to 1.0
    color: Tuple[float, float, float, float]  # RGBA
    

@dataclass
class GradientParameters:
    """Parameters for gradient generation."""
    gradient_type: GradientType
    stops: List[GradientStop]
    direction: np.ndarray = None  # For linear gradients
    center: np.ndarray = None     # For radial gradients
    scale: float = 1.0
    rotation: float = 0.0
    noise_frequency: float = 1.0
    noise_amplitude: float = 0.1


class GradientMaterial:
    """Material system for gradient rendering with GPU acceleration."""
    
    def __init__(self, ctx: mgl.Context):
        """
        Initialize gradient material system.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        self.textures: Dict[str, mgl.Texture] = {}
        self.gradient_shader: Optional[mgl.Program] = None
        
        # Create gradient generation shader
        self._create_gradient_shader()
        
    def _create_gradient_shader(self):
        """Create shader for GPU gradient generation."""
        vertex_shader = """
        #version 330 core
        
        layout (location = 0) in vec2 in_position;
        layout (location = 1) in vec2 in_texcoord;
        
        out vec2 texcoord;
        
        void main() {
            texcoord = in_texcoord;
            gl_Position = vec4(in_position, 0.0, 1.0);
        }
        """
        
        fragment_shader = """
        #version 330 core
        
        in vec2 texcoord;
        out vec4 FragColor;
        
        uniform int u_gradient_type;  // 0=linear, 1=radial, 2=angular, 3=noise
        uniform vec2 u_direction;
        uniform vec2 u_center;
        uniform float u_scale;
        uniform float u_rotation;
        uniform float u_noise_frequency;
        uniform float u_noise_amplitude;
        
        // Gradient stops (up to 8 stops)
        uniform int u_stop_count;
        uniform float u_stop_positions[8];
        uniform vec4 u_stop_colors[8];
        
        // Noise function
        float noise(vec2 p) {
            return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
        }
        
        float smoothNoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            
            float a = noise(i);
            float b = noise(i + vec2(1.0, 0.0));
            float c = noise(i + vec2(0.0, 1.0));
            float d = noise(i + vec2(1.0, 1.0));
            
            return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }
        
        vec4 sampleGradient(float t) {
            // Clamp t to [0, 1]
            t = clamp(t, 0.0, 1.0);
            
            // Find the two stops to interpolate between
            for (int i = 0; i < u_stop_count - 1; i++) {
                if (t <= u_stop_positions[i + 1]) {
                    float localT = (t - u_stop_positions[i]) / 
                                  (u_stop_positions[i + 1] - u_stop_positions[i]);
                    return mix(u_stop_colors[i], u_stop_colors[i + 1], localT);
                }
            }
            
            return u_stop_colors[u_stop_count - 1];
        }
        
        void main() {
            vec2 uv = texcoord;
            float t = 0.0;
            
            // Apply rotation
            if (u_rotation != 0.0) {
                float cos_r = cos(u_rotation);
                float sin_r = sin(u_rotation);
                mat2 rot = mat2(cos_r, -sin_r, sin_r, cos_r);
                uv = rot * (uv - 0.5) + 0.5;
            }
            
            if (u_gradient_type == 0) {
                // Linear gradient
                t = dot(uv - 0.5, u_direction) * u_scale + 0.5;
            }
            else if (u_gradient_type == 1) {
                // Radial gradient
                t = length(uv - u_center) * u_scale;
            }
            else if (u_gradient_type == 2) {
                // Angular gradient
                vec2 dir = uv - u_center;
                t = (atan(dir.y, dir.x) + 3.14159) / (2.0 * 3.14159);
                t = fract(t * u_scale);
            }
            else if (u_gradient_type == 3) {
                // Noise-based gradient
                float noiseVal = smoothNoise(uv * u_noise_frequency);
                t = uv.y + noiseVal * u_noise_amplitude;
            }
            
            FragColor = sampleGradient(t);
        }
        """
        
        try:
            self.gradient_shader = self.ctx.program(
                vertex_shader=vertex_shader,
                fragment_shader=fragment_shader
            )
        except Exception as e:
            print(f"Error creating gradient shader: {e}")
            
    def create_gradient_texture(self, params: GradientParameters, 
                               resolution: int = 512, name: str = None) -> str:
        """
        Create gradient texture on GPU.
        
        Args:
            params: Gradient generation parameters
            resolution: Texture resolution
            name: Optional texture name for caching
            
        Returns:
            Texture identifier
        """
        if not self.gradient_shader:
            return None
            
        texture_id = name or f"gradient_{id(params)}"
        
        # Create render target
        texture = self.ctx.texture((resolution, resolution), 4)  # RGBA
        framebuffer = self.ctx.framebuffer(color_attachments=[texture])
        
        # Create quad for rendering
        quad_vertices = np.array([
            -1.0, -1.0, 0.0, 0.0,  # bottom-left
             1.0, -1.0, 1.0, 0.0,  # bottom-right
             1.0,  1.0, 1.0, 1.0,  # top-right
            -1.0,  1.0, 0.0, 1.0   # top-left
        ], dtype=np.float32)
        
        quad_indices = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)
        
        vertex_buffer = self.ctx.buffer(quad_vertices.tobytes())
        index_buffer = self.ctx.buffer(quad_indices.tobytes())
        
        vao = self.ctx.vertex_array(
            self.gradient_shader,
            [(vertex_buffer, '2f 2f', 'in_position', 'in_texcoord')],
            index_buffer
        )
        
        # Set shader uniforms
        with framebuffer:
            self.ctx.clear(0.0, 0.0, 0.0, 1.0)
            self.gradient_shader.use()
            
            # Gradient type
            self.gradient_shader['u_gradient_type'].value = params.gradient_type.value
            
            # Parameters
            if params.direction is not None:
                self.gradient_shader['u_direction'].value = tuple(params.direction[:2])
            else:
                self.gradient_shader['u_direction'].value = (1.0, 0.0)
                
            if params.center is not None:
                self.gradient_shader['u_center'].value = tuple(params.center[:2])
            else:
                self.gradient_shader['u_center'].value = (0.5, 0.5)
                
            self.gradient_shader['u_scale'].value = params.scale
            self.gradient_shader['u_rotation'].value = params.rotation
            self.gradient_shader['u_noise_frequency'].value = params.noise_frequency
            self.gradient_shader['u_noise_amplitude'].value = params.noise_amplitude
            
            # Gradient stops
            self.gradient_shader['u_stop_count'].value = len(params.stops)
            
            positions = [0.0] * 8
            colors = [(0.0, 0.0, 0.0, 1.0)] * 8
            
            for i, stop in enumerate(params.stops[:8]):
                positions[i] = stop.position
                colors[i] = stop.color
                
            self.gradient_shader['u_stop_positions'].value = positions
            self.gradient_shader['u_stop_colors'].value = colors
            
            # Render
            vao.render()
            
        # Cleanup temporary resources
        vertex_buffer.release()
        index_buffer.release()
        vao.release()
        framebuffer.release()
        
        # Store texture
        self.textures[texture_id] = texture
        return texture_id
        
    def get_texture(self, texture_id: str) -> Optional[mgl.Texture]:
        """Get texture by ID."""
        return self.textures.get(texture_id)
        
    def cleanup(self):
        """Release all textures and shaders."""
        for texture in self.textures.values():
            texture.release()
        self.textures.clear()
        
        if self.gradient_shader:
            self.gradient_shader.release()


class BodyGradients:
    """Specialized gradient systems for realistic body rendering."""
    
    @staticmethod
    def create_skin_gradient(material: GradientMaterial) -> str:
        """Create realistic skin color gradient."""
        params = GradientParameters(
            gradient_type=GradientType.LINEAR,
            stops=[
                GradientStop(0.0, (0.95, 0.8, 0.7, 1.0)),    # Light skin
                GradientStop(0.3, (0.9, 0.75, 0.65, 1.0)),   # Mid tone
                GradientStop(0.7, (0.85, 0.7, 0.6, 1.0)),    # Darker
                GradientStop(1.0, (0.8, 0.65, 0.55, 1.0))    # Shadow
            ],
            direction=np.array([0.0, 1.0]),  # Vertical gradient
            scale=1.2
        )\n        \n        return material.create_gradient_texture(params, 1024, \"skin_gradient\")\n        \n    @staticmethod\n    def create_muscle_definition(material: GradientMaterial) -> str:\n        \"\"\"Create muscle definition gradient with anatomical shading.\"\"\"\n        params = GradientParameters(\n            gradient_type=GradientType.NOISE,\n            stops=[\n                GradientStop(0.0, (0.9, 0.8, 0.7, 1.0)),     # Base skin\n                GradientStop(0.4, (0.85, 0.75, 0.65, 1.0)),   # Slight shadow\n                GradientStop(0.7, (0.75, 0.65, 0.55, 1.0)),   # Muscle definition\n                GradientStop(1.0, (0.6, 0.5, 0.4, 1.0))       # Deep shadow\n            ],\n            noise_frequency=4.0,\n            noise_amplitude=0.3,\n            scale=0.8\n        )\n        \n        return material.create_gradient_texture(params, 1024, \"muscle_gradient\")\n        \n    @staticmethod\n    def create_limb_gradient(material: GradientMaterial, limb_type: str = \"arm\") -> str:\n        \"\"\"Create gradient specific to limb type.\"\"\"\n        if limb_type == \"arm\":\n            # Arm typically lighter on inner side, darker on outer\n            params = GradientParameters(\n                gradient_type=GradientType.RADIAL,\n                stops=[\n                    GradientStop(0.0, (0.95, 0.85, 0.75, 1.0)),   # Inner arm (light)\n                    GradientStop(0.6, (0.9, 0.8, 0.7, 1.0)),      # Mid\n                    GradientStop(1.0, (0.8, 0.7, 0.6, 1.0))       # Outer arm (darker)\n                ],\n                center=np.array([0.3, 0.5]),  # Offset toward inner side\n                scale=1.5\n            )\n        elif limb_type == \"leg\":\n            # Leg gradient with muscle definition\n            params = GradientParameters(\n                gradient_type=GradientType.LINEAR,\n                stops=[\n                    GradientStop(0.0, (0.92, 0.82, 0.72, 1.0)),   # Thigh\n                    GradientStop(0.4, (0.88, 0.78, 0.68, 1.0)),   # Knee area\n                    GradientStop(0.8, (0.85, 0.75, 0.65, 1.0)),   # Calf\n                    GradientStop(1.0, (0.82, 0.72, 0.62, 1.0))    # Ankle\n                ],\n                direction=np.array([0.0, 1.0]),\n                scale=1.0\n            )\n        else:\n            # Default gradient\n            params = GradientParameters(\n                gradient_type=GradientType.LINEAR,\n                stops=[\n                    GradientStop(0.0, (0.9, 0.8, 0.7, 1.0)),\n                    GradientStop(1.0, (0.8, 0.7, 0.6, 1.0))\n                ],\n                direction=np.array([0.0, 1.0])\n            )\n            \n        return material.create_gradient_texture(params, 512, f\"{limb_type}_gradient\")\n        \n    @staticmethod\n    def create_torso_gradient(material: GradientMaterial) -> str:\n        \"\"\"Create anatomically correct torso gradient.\"\"\"\n        params = GradientParameters(\n            gradient_type=GradientType.NOISE,\n            stops=[\n                GradientStop(0.0, (0.95, 0.85, 0.75, 1.0)),   # Chest highlights\n                GradientStop(0.2, (0.92, 0.82, 0.72, 1.0)),   # Upper chest\n                GradientStop(0.4, (0.88, 0.78, 0.68, 1.0)),   # Mid torso\n                GradientStop(0.6, (0.85, 0.75, 0.65, 1.0)),   # Waist\n                GradientStop(0.8, (0.82, 0.72, 0.62, 1.0)),   # Lower torso\n                GradientStop(1.0, (0.78, 0.68, 0.58, 1.0))    # Shadows\n            ],\n            noise_frequency=2.0,\n            noise_amplitude=0.15,\n            scale=1.0\n        )\n        \n        return material.create_gradient_texture(params, 1024, \"torso_gradient\")\n\n\nclass MaterialBlender:\n    \"\"\"Blend multiple materials and gradients for complex effects.\"\"\"\n    \n    def __init__(self, ctx: mgl.Context):\n        \"\"\"Initialize material blender.\"\"\"\n        self.ctx = ctx\n        self.blend_shader: Optional[mgl.Program] = None\n        self._create_blend_shader()\n        \n    def _create_blend_shader(self):\n        \"\"\"Create shader for material blending.\"\"\"\n        vertex_shader = \"\"\"\n        #version 330 core\n        \n        layout (location = 0) in vec2 in_position;\n        layout (location = 1) in vec2 in_texcoord;\n        \n        out vec2 texcoord;\n        \n        void main() {\n            texcoord = in_texcoord;\n            gl_Position = vec4(in_position, 0.0, 1.0);\n        }\n        \"\"\"\n        \n        fragment_shader = \"\"\"\n        #version 330 core\n        \n        in vec2 texcoord;\n        out vec4 FragColor;\n        \n        uniform sampler2D u_texture1;\n        uniform sampler2D u_texture2;\n        uniform sampler2D u_blend_mask;\n        uniform float u_blend_factor;\n        uniform int u_blend_mode;  // 0=normal, 1=multiply, 2=overlay, 3=soft_light\n        \n        vec3 blend_multiply(vec3 base, vec3 blend) {\n            return base * blend;\n        }\n        \n        vec3 blend_overlay(vec3 base, vec3 blend) {\n            return mix(\n                2.0 * base * blend,\n                1.0 - 2.0 * (1.0 - base) * (1.0 - blend),\n                step(0.5, base)\n            );\n        }\n        \n        vec3 blend_soft_light(vec3 base, vec3 blend) {\n            return mix(\n                2.0 * base * blend + base * base * (1.0 - 2.0 * blend),\n                sqrt(base) * (2.0 * blend - 1.0) + 2.0 * base * (1.0 - blend),\n                step(0.5, blend)\n            );\n        }\n        \n        void main() {\n            vec4 color1 = texture(u_texture1, texcoord);\n            vec4 color2 = texture(u_texture2, texcoord);\n            float mask = texture(u_blend_mask, texcoord).r;\n            \n            vec3 blended;\n            \n            if (u_blend_mode == 1) {\n                blended = blend_multiply(color1.rgb, color2.rgb);\n            } else if (u_blend_mode == 2) {\n                blended = blend_overlay(color1.rgb, color2.rgb);\n            } else if (u_blend_mode == 3) {\n                blended = blend_soft_light(color1.rgb, color2.rgb);\n            } else {\n                blended = mix(color1.rgb, color2.rgb, u_blend_factor);\n            }\n            \n            // Apply mask\n            vec3 final_color = mix(color1.rgb, blended, mask * u_blend_factor);\n            \n            FragColor = vec4(final_color, color1.a);\n        }\n        \"\"\"\n        \n        try:\n            self.blend_shader = self.ctx.program(\n                vertex_shader=vertex_shader,\n                fragment_shader=fragment_shader\n            )\n        except Exception as e:\n            print(f\"Error creating blend shader: {e}\")\n            \n    def blend_textures(self, texture1_id: str, texture2_id: str, \n                      material1: GradientMaterial, material2: GradientMaterial,\n                      blend_factor: float = 0.5, blend_mode: int = 0) -> mgl.Texture:\n        \"\"\"Blend two textures with specified parameters.\"\"\"\n        if not self.blend_shader:\n            return None\n            \n        texture1 = material1.get_texture(texture1_id)\n        texture2 = material2.get_texture(texture2_id)\n        \n        if not texture1 or not texture2:\n            return None\n            \n        # Create output texture\n        resolution = texture1.size[0]  # Assume square textures\n        output_texture = self.ctx.texture((resolution, resolution), 4)\n        framebuffer = self.ctx.framebuffer(color_attachments=[output_texture])\n        \n        # Render blended result\n        with framebuffer:\n            self.ctx.clear(0.0, 0.0, 0.0, 1.0)\n            self.blend_shader.use()\n            \n            # Bind textures\n            texture1.use(0)\n            texture2.use(1)\n            \n            self.blend_shader['u_texture1'].value = 0\n            self.blend_shader['u_texture2'].value = 1\n            self.blend_shader['u_blend_factor'].value = blend_factor\n            self.blend_shader['u_blend_mode'].value = blend_mode\n            \n            # Render quad (implementation needed)\n            # self._render_fullscreen_quad()\n            \n        framebuffer.release()\n        return output_texture\n        \n    def cleanup(self):\n        \"\"\"Release resources.\"\"\"\n        if self.blend_shader:\n            self.blend_shader.release()\n\n\nclass ProceduralTextureGenerator:\n    \"\"\"Generate procedural textures for enhanced realism.\"\"\"\n    \n    @staticmethod\n    def generate_skin_normal_map(resolution: int = 512) -> np.ndarray:\n        \"\"\"Generate procedural skin normal map.\"\"\"\n        normal_map = np.zeros((resolution, resolution, 3), dtype=np.float32)\n        \n        # Generate skin-like surface details\n        for y in range(resolution):\n            for x in range(resolution):\n                # Basic skin texture using multiple noise octaves\n                u = x / resolution\n                v = y / resolution\n                \n                # Multiple noise layers for skin detail\n                noise1 = ProceduralTextureGenerator._perlin_noise(u * 10, v * 10) * 0.1\n                noise2 = ProceduralTextureGenerator._perlin_noise(u * 25, v * 25) * 0.05\n                noise3 = ProceduralTextureGenerator._perlin_noise(u * 50, v * 50) * 0.02\n                \n                height = noise1 + noise2 + noise3\n                \n                # Calculate normal from height\n                normal_map[y, x] = [0.5, 0.5, 0.5 + height]  # Base normal + height variation\n                \n        # Normalize normals\n        for y in range(resolution):\n            for x in range(resolution):\n                normal = normal_map[y, x]\n                length = np.linalg.norm(normal)\n                if length > 0:\n                    normal_map[y, x] = normal / length\n                    \n        return normal_map\n        \n    @staticmethod\n    def _perlin_noise(x: float, y: float) -> float:\n        \"\"\"Simple Perlin noise implementation.\"\"\"\n        # Simplified noise function\n        return math.sin(x * 12.9898 + y * 78.233) * 43758.5453 % 1.0 - 0.5