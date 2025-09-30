"""
High-performance skinning renderer that integrates GPU skinning,
procedural body generation, and gradient materials.
"""

import numpy as np
import moderngl as mgl
import time
from typing import List, Optional, Dict, Tuple

from .gpu_skinned_mesh import GPUSkinnedMesh
from .bone_uniform_buffer import BoneUniformBuffer, PerformanceMonitor
from ...procedural import BodyPartGenerator, CharacterGenerator, GradientMaterial, BodyGradients
from ...skeleton import Skeleton


class SkinningRenderer:
    """
    Complete skinning renderer with GPU acceleration and procedural generation.
    
    Combines GPU-based skinning, procedural body generation, and gradient materials
    for high-performance, realistic character rendering.
    """
    
    def __init__(self, ctx: mgl.Context):
        """
        Initialize skinning renderer.
        
        Args:
            ctx: ModernGL context
        """
        self.ctx = ctx
        
        # Core systems
        self.bone_buffer = BoneUniformBuffer(ctx)
        self.gradient_material = GradientMaterial(ctx)
        self.body_generator = BodyPartGenerator(ctx)
        self.character_generator = CharacterGenerator(ctx)
        
        # Rendering state
        self.meshes: Dict[str, GPUSkinnedMesh] = {}
        self.materials: Dict[str, str] = {}  # mesh_name -> texture_id
        self.skeleton: Optional[Skeleton] = None
        
        # Performance monitoring
        self.performance_monitor = PerformanceMonitor()
        self.frame_stats = {
            'total_vertices': 0,
            'total_triangles': 0,
            'draw_calls': 0,
            'gpu_time': 0.0
        }
        
        # Rendering settings
        self.use_gradient_materials = True
        self.use_gpu_skinning = True
        self.auto_lod = True
        
        # Create default materials
        self._create_default_materials()
        
    def _create_default_materials(self):
        """Create default gradient materials for body parts."""
        # Create skin gradient
        BodyGradients.create_skin_gradient(self.gradient_material)
        
        # Create muscle definition
        BodyGradients.create_muscle_definition(self.gradient_material)
        
        # Create limb gradients
        BodyGradients.create_limb_gradient(self.gradient_material, "arm")
        BodyGradients.create_limb_gradient(self.gradient_material, "leg")
        
        # Create torso gradient
        BodyGradients.create_torso_gradient(self.gradient_material)
        
    def create_humanoid_character(self, height: float = 180.0, name: str = "character") -> str:
        """
        Create complete humanoid character with procedural generation.
        
        Args:
            height: Character height
            name: Character identifier
            
        Returns:
            Character ID for rendering
        """
        # Generate body parts
        body_parts = self.character_generator.generate_humanoid(height)
        
        # Register meshes and assign materials
        for part in body_parts:
            mesh_name = f"{name}_{part.name}"
            self.meshes[mesh_name] = part.mesh
            
            # Assign appropriate gradient material
            if part.part_type == "torso":
                self.materials[mesh_name] = "torso_gradient"
            elif part.part_type == "head":
                self.materials[mesh_name] = "skin_gradient"
            elif "arm" in part.name:
                self.materials[mesh_name] = "arm_gradient"
            elif "leg" in part.name:
                self.materials[mesh_name] = "leg_gradient"
            else:
                self.materials[mesh_name] = "skin_gradient"
                
        return name
        
    def add_mesh(self, name: str, mesh: GPUSkinnedMesh, material: str = "skin_gradient"):
        """
        Add mesh to renderer.
        
        Args:
            name: Mesh identifier
            mesh: GPU skinned mesh
            material: Material/gradient identifier
        """
        self.meshes[name] = mesh
        self.materials[name] = material
        
    def set_skeleton(self, skeleton: Skeleton):
        """Set skeleton for animation."""
        self.skeleton = skeleton
        
    def update_animation(self, delta_time: float):
        """
        Update animation and bone transformations.
        
        Args:
            delta_time: Time since last frame
        """
        if not self.skeleton:
            return
            
        # Get bone transformations from skeleton
        bone_transforms = self.skeleton.get_bone_transforms()
        
        # Update GPU bone buffer
        start_time = time.time()
        self.bone_buffer.update_bone_matrices(bone_transforms)
        upload_time = time.time() - start_time
        
        self.performance_monitor.record_upload(upload_time, len(bone_transforms))
        
        # Update all meshes with new bone transforms
        for mesh in self.meshes.values():
            if hasattr(mesh, 'update_bone_transforms'):
                mesh.update_bone_transforms(bone_transforms)
                
    def render_character(self, character_id: str, model_matrix: np.ndarray,
                        view_matrix: np.ndarray, projection_matrix: np.ndarray,
                        light_position: Optional[np.ndarray] = None, view_position: Optional[np.ndarray] = None):
        """
        Render complete character with all body parts.
        
        Args:
            character_id: Character to render
            model_matrix: Model transformation
            view_matrix: View matrix
            projection_matrix: Projection matrix
            light_position: Light position for shading
            view_position: Camera position
        """
        start_time = time.time()
        
        # Reset frame stats
        self.frame_stats = {
            'total_vertices': 0,
            'total_triangles': 0,
            'draw_calls': 0,
            'gpu_time': 0.0
        }
        
        # Render all meshes belonging to this character
        for mesh_name, mesh in self.meshes.items():
            if mesh_name.startswith(character_id):
                self._render_mesh(mesh_name, mesh, model_matrix, view_matrix, 
                                projection_matrix, light_position, view_position)
                                
        # Update performance stats
        render_time = time.time() - start_time
        self.frame_stats['gpu_time'] = render_time
        self.performance_monitor.record_render(render_time, self.frame_stats['total_vertices'])
        
    def _render_mesh(self, mesh_name: str, mesh: GPUSkinnedMesh,
                    model_matrix: np.ndarray, view_matrix: np.ndarray,
                    projection_matrix: np.ndarray, light_position: Optional[np.ndarray] = None,
                    view_position: Optional[np.ndarray] = None):
        """Render individual mesh with gradient material."""
        
        # Get material
        material_id = self.materials.get(mesh_name, "skin_gradient")
        texture = self.gradient_material.get_texture(material_id)
        
        # Bind gradient texture if available
        if texture and self.use_gradient_materials:
            texture.use(0)
            
        # Enhanced material color based on gradient
        if "torso" in mesh_name:
            material_color = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        elif "head" in mesh_name:
            material_color = np.array([0.95, 0.85, 0.75], dtype=np.float32)
        elif "arm" in mesh_name or "leg" in mesh_name:
            material_color = np.array([0.88, 0.78, 0.68], dtype=np.float32)
        else:
            material_color = np.array([0.85, 0.75, 0.65], dtype=np.float32)
            
        # Render mesh
        mesh.render(model_matrix, view_matrix, projection_matrix,
                   material_color, light_position, view_position)
                   
        # Update stats
        self.frame_stats['total_vertices'] += mesh.vertex_count
        self.frame_stats['total_triangles'] += mesh.triangle_count
        self.frame_stats['draw_calls'] += 1
        
    def render_all_meshes(self, model_matrix: np.ndarray, view_matrix: np.ndarray,
                         projection_matrix: np.ndarray, light_position: Optional[np.ndarray] = None,
                         view_position: Optional[np.ndarray] = None):
        """
        Render all registered meshes.
        
        Args:
            model_matrix: Model transformation
            view_matrix: View matrix  
            projection_matrix: Projection matrix
            light_position: Light position for shading
            view_position: Camera position
        """
        start_time = time.time()
        
        for mesh_name, mesh in self.meshes.items():
            self._render_mesh(mesh_name, mesh, model_matrix, view_matrix,
                            projection_matrix, light_position, view_position)
                            
        render_time = time.time() - start_time
        self.performance_monitor.record_render(render_time, self.frame_stats['total_vertices'])
        
    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics."""
        base_metrics = self.performance_monitor.get_metrics()
        
        # Add frame-specific stats
        base_metrics.update({
            'frame_vertices': self.frame_stats['total_vertices'],
            'frame_triangles': self.frame_stats['total_triangles'],
            'draw_calls': self.frame_stats['draw_calls'],
            'gpu_time_ms': self.frame_stats['gpu_time'] * 1000,
            'meshes_loaded': len(self.meshes),
            'materials_loaded': len(self.gradient_material.textures)
        })
        
        return base_metrics
        
    def optimize_rendering(self):
        """Optimize rendering performance based on current metrics."""
        metrics = self.get_performance_metrics()
        
        # Auto-adjust LOD based on performance
        if self.auto_lod:
            if metrics['render_time_ms'] > 16.67:  # Below 60 FPS
                self._reduce_quality()
            elif metrics['render_time_ms'] < 8.33:  # Above 120 FPS
                self._increase_quality()
                
    def _reduce_quality(self):
        """Reduce rendering quality for better performance."""
        # Could implement LOD reduction, lower resolution gradients, etc.
        print("Performance optimization: Reducing quality")
        
    def _increase_quality(self):
        """Increase rendering quality when performance allows."""
        # Could implement higher resolution gradients, more detail, etc.
        print("Performance optimization: Increasing quality")
        
    def cleanup(self):
        """Release all resources."""
        for mesh in self.meshes.values():
            mesh.cleanup()
        self.meshes.clear()
        
        self.bone_buffer.cleanup()
        self.gradient_material.cleanup()


class BatchSkinningRenderer(SkinningRenderer):
    """
    Batch renderer for multiple characters with instancing support.
    
    Optimizes rendering of multiple similar characters using GPU instancing
    and efficient batch management.
    """
    
    def __init__(self, ctx: mgl.Context):
        """Initialize batch skinning renderer."""
        super().__init__(ctx)
        
        # Batch management
        self.character_instances: Dict[str, List[Dict]] = {}  # character_type -> instances
        self.instance_buffers: Dict[str, mgl.Buffer] = {}
        
    def add_character_instance(self, character_type: str, transform: np.ndarray,
                              bone_transforms: Optional[List[np.ndarray]] = None):
        """
        Add character instance for batch rendering.
        
        Args:
            character_type: Type of character (determines mesh)
            transform: Instance transformation matrix
            bone_transforms: Per-instance bone transformations
        """
        if character_type not in self.character_instances:
            self.character_instances[character_type] = []
            
        instance_data = {
            'transform': transform,
            'bone_transforms': bone_transforms or []
        }
        
        self.character_instances[character_type].append(instance_data)
        
    def render_batches(self, view_matrix: np.ndarray, projection_matrix: np.ndarray):
        """Render all character instances using batching."""
        for character_type, instances in self.character_instances.items():
            if not instances:
                continue
                
            # Batch render instances of this character type
            self._render_character_batch(character_type, instances, 
                                       view_matrix, projection_matrix)
                                       
    def _render_character_batch(self, character_type: str, instances: List[Dict],
                               view_matrix: np.ndarray, projection_matrix: np.ndarray):
        """Render batch of character instances."""
        # Simplified batch rendering - could be expanded with proper instancing
        for instance in instances:
            self.render_character(character_type, instance['transform'],
                                view_matrix, projection_matrix)
                                
    def clear_instances(self):
        """Clear all character instances."""
        for character_type in self.character_instances:
            self.character_instances[character_type].clear()