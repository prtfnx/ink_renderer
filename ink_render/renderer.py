"""
Main renderer that integrates all modules for skeleton animation.

Combines math, skeleton, graphics, and interaction modules into
a complete 3D skeleton animation system.
"""

import numpy as np
import moderngl as mgl
from typing import Optional, List, Dict, Any, Tuple
import time

from .math import Transform3D, vec3_create, vec3_normalize, vec3_subtract, vec3_cross, vec3_add, vec3_dot, vec3_length
from .math import quat_from_axis_angle, quat_multiply
from .skeleton import Skeleton, Bone, ForwardKinematics, AnimationState
from .graphics import GLContext, ShaderManager
from .graphics.gpu_skinning import GPUSkinnedMesh, SkinningRenderer
from .procedural import BodyPartGenerator
from .interaction import (
    Camera, OrbitCamera, Picker, SkeletonPicker, Manipulator, 
    ManipulatorType, UIManager, Ray
)


class SkeletonRenderer:
    """
    Main skeleton animation renderer.
    
    Integrates all modules to provide complete skeleton animation
    rendering with interaction capabilities.
    """
    
    def __init__(self, window_width: int, window_height: int):
        """
        Initialize skeleton renderer.
        
        Args:
            window_width: Window width in pixels
            window_height: Window height in pixels
        """
        self.window_width = window_width
        self.window_height = window_height
        
        # Core systems (will be initialized externally)
        self.gl_context: Optional[GLContext] = None
        self.shader_manager: Optional[ShaderManager] = None
        
        # Initialize interaction systems
        self.camera = OrbitCamera()
        self.camera.set_target(np.array([0, 50, 0], dtype=np.float32))  # Center of skeleton
        self.camera.max_distance = 500.0  # Allow camera to go further back
        self.camera.distance = 150.0  # Bring camera closer
        self.camera.azimuth = 0.0  # Front view for better visibility
        self.camera.elevation = 0.0  # Horizontal view
        self.camera._update_position()  # Update position after setting distance
        
        self.picker = Picker()
        self.skeleton_picker = SkeletonPicker(self.picker)
        self.manipulator = Manipulator(self.picker)
        self.ui_manager = UIManager(window_width, window_height)
        
        # Skeleton and animation
        self.skeleton: Optional[Skeleton] = None
        self.kinematics: Optional[ForwardKinematics] = None
        self.animation_state: Optional[AnimationState] = None
        self.joint_positions: List[np.ndarray] = []
        
        # Rendering state
        self.show_bones = True
        self.show_joints = True
        self.show_manipulator = True
        self.show_ui = True
        self.wireframe_mode = False
        
        # Bone manipulation mode
        self.bone_length_fixed = False  # Whether bone lengths are fixed during manipulation
        
        # GPU Skinning System (Phase 1 Implementation)
        self.skinning_renderer: Optional[SkinningRenderer] = None
        self.gpu_skinned_meshes: Dict[str, GPUSkinnedMesh] = {}
        self.use_gpu_skinning = True
        self.current_character: Optional[str] = None
        
        # Selection state
        self.selected_bone_index: Optional[int] = None
        self.selected_joint_index: Optional[int] = None
        self.hovered_bone_index: Optional[int] = None
        self.hovered_joint_index: Optional[int] = None
        
        # Animation control
        self.animation_playing = False
        self.animation_time = 0.0
        self.animation_speed = 1.0
        
        # Performance tracking
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.fps = 0.0
    
    def _constrain_joint_position(self, joint_index: int, new_position: np.ndarray) -> np.ndarray:
        """
        Constrain joint position to maintain bone lengths.
        
        Args:
            joint_index: Index of the joint being moved
            new_position: Desired new position
            
        Returns:
            Constrained position that maintains bone lengths
        """
        if self.skeleton is None:
            return new_position
            
        constrained_position = new_position.copy()
        
        # Check bones connected to this joint and maintain their lengths
        for bone_idx, bone in enumerate(self.skeleton.bones):  # type: ignore
            if bone.parent_joint_idx == joint_index:
                # This joint is the parent of the bone
                child_joint_pos = self.skeleton.joints[bone.child_joint_idx].offset  # type: ignore
                if child_joint_pos is not None:
                    original_length = bone.length
                    
                    # Calculate direction from new position to child joint
                    direction = vec3_subtract(child_joint_pos, constrained_position)
                    current_length = vec3_length(direction)
                    
                    if current_length > 0:
                        # Normalize and scale to original length
                        direction_normalized = vec3_normalize(direction)
                        # Move the child joint to maintain length
                        new_child_pos = vec3_add(constrained_position, 
                                             direction_normalized * original_length)
                        self.skeleton.joints[bone.child_joint_idx].offset = new_child_pos  # type: ignore
                    
            elif bone.child_joint_idx == joint_index:
                # This joint is the child of the bone
                parent_joint_pos = self.skeleton.joints[bone.parent_joint_idx].offset  # type: ignore
                if parent_joint_pos is not None:
                    original_length = bone.length
                    
                    # Calculate direction from parent to new position
                    direction = vec3_subtract(constrained_position, parent_joint_pos)
                    current_length = vec3_length(direction)
                    
                    if current_length > 0:
                        # Constrain position to maintain bone length
                        direction_normalized = vec3_normalize(direction)
                        constrained_position = vec3_add(parent_joint_pos,
                                                       direction_normalized * original_length)
        
        return constrained_position

    def toggle_bone_length_fixed(self):
        """Toggle bone length fixation mode."""
        self.bone_length_fixed = not self.bone_length_fixed
        return self.bone_length_fixed
    
    def initialize(self, ctx: mgl.Context):
        """
        Initialize OpenGL resources.
        
        Args:
            ctx: ModernGL context
        """
        self.gl_context = GLContext(ctx)
        self.shader_manager = ShaderManager(ctx)
        self._setup_opengl()
        self._create_shaders()
        
        # Initialize GPU skinning system
        self._initialize_gpu_skinning()
    
    def _create_shaders(self):
        """Create shader programs for rendering."""
        if not self.gl_context:
            return
            
        from .graphics.gl.shaders import create_skeleton_program, create_circle_program
        
        # Create shader programs
        self.skeleton_program = create_skeleton_program(self.gl_context.ctx)
        self.circle_program = create_circle_program(self.gl_context.ctx)
    
    def _setup_opengl(self):
        """Setup OpenGL rendering state."""
        if not self.gl_context:
            return
            
        ctx = self.gl_context.ctx
        
        # Enable depth testing
        ctx.enable(mgl.DEPTH_TEST)
        
        # Enable blending for UI
        ctx.enable(mgl.BLEND)
        ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
        
        # Setup viewport
        ctx.viewport = (0, 0, self.window_width, self.window_height)
    
    def _initialize_gpu_skinning(self):
        """Initialize GPU skinning system."""
        from .graphics.gpu_skinning.skinning_renderer import SkinningRenderer
        from .procedural.body_parts import BodyPartGenerator
        
        if not self.gl_context:
            print("Warning: Cannot initialize GPU skinning - no OpenGL context")
            return
            
        ctx = self.gl_context.ctx
        
        # Initialize skinning renderer
        self.skinning_renderer = SkinningRenderer(ctx)
        
        # Initialize body part generator
        self.body_generator = BodyPartGenerator(ctx)
        
        # Clear any existing GPU skinned meshes
        self.gpu_skinned_meshes.clear()
        
        print("GPU skinning system initialized")
    
    def set_skeleton(self, skeleton: Skeleton):
        """
        Set skeleton to render.
        
        Args:
            skeleton: Skeleton instance
        """
        self.skeleton = skeleton
        self.kinematics = ForwardKinematics()
        
        # Set OpenGL context for GPU resources
        if self.gl_context:
            self.skeleton.ctx = self.gl_context.ctx
            self.skeleton._setup_gpu_resources()
            
            # Attach VAOs for rendering
            if hasattr(self, 'skeleton_program'):
                self.skeleton.attach_vao(self.skeleton_program)
            if hasattr(self, 'circle_program'):
                self.skeleton.create_circle_vaos(self.circle_program)
        
        # Initialize joint positions
        self.joint_positions = [np.zeros(3, dtype=np.float32) for _ in range(len(skeleton.joints))]
        
        # Update kinematics
        self._update_kinematics()
    
    def _update_kinematics(self):
        """Update forward kinematics."""
        if not self.skeleton or not self.kinematics:
            return
        
        # Update joint positions based on bone transforms
        for i, joint in enumerate(self.skeleton.joints):
            self.joint_positions[i] = joint.position.copy()
    
    def update(self, delta_time: float):
        """
        Update renderer state.
        
        Args:
            delta_time: Time since last frame in seconds
        """
        # Update animation
        if self.animation_playing and self.animation_state:
            self.animation_time += delta_time * self.animation_speed
        
        # Update kinematics if skeleton exists
        if self.skeleton and self.kinematics:
            self._update_kinematics()
        
        # Update UI
        self.ui_manager.begin_frame()
        self._update_ui()
        self.ui_manager.end_frame()
        
        # Update manipulator transform if bone is selected
        if self.selected_bone_index is not None and self.skeleton:
            bone = self.skeleton.bones[self.selected_bone_index]
            joint_pos = self.joint_positions[bone.child_joint_idx]
            
            transform = Transform3D()
            transform.translation = joint_pos.copy()
            self.manipulator.set_transform(transform)
        
        # Update FPS
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
    
    def _update_ui(self):
        """Update UI elements."""
        # Main control panel
        panel_width = 250.0
        panel_height = 400.0
        
        if self.ui_manager.begin_panel("main_panel", "Skeleton Controls", 
                                      10, 10, panel_width, panel_height):
            
            y_offset = 50
            
            # Animation controls
            self.ui_manager.label("anim_label", "Animation", 20, y_offset, 200, 20)
            y_offset += 30
            
            if self.ui_manager.button("play_button", "Play" if not self.animation_playing else "Pause",
                                     20, y_offset, 80, 25):
                self.animation_playing = not self.animation_playing
            
            if self.ui_manager.button("reset_button", "Reset", 110, y_offset, 80, 25):
                self.animation_time = 0.0
            
            y_offset += 35
            
            # Animation speed
            self.ui_manager.label("speed_label", "Speed", 20, y_offset, 60, 20)
            self.animation_speed = self.ui_manager.slider("speed_slider", self.animation_speed, 
                                                        0.1, 3.0, 90, y_offset, 140, 20)
            y_offset += 30
            
            # Display options
            self.ui_manager.label("display_label", "Display", 20, y_offset, 200, 20)
            y_offset += 30
            
            self.show_bones = self.ui_manager.checkbox("show_bones", self.show_bones, "Bones",
                                                      20, y_offset, 200, 20)
            y_offset += 25
            
            self.show_joints = self.ui_manager.checkbox("show_joints", self.show_joints, "Joints",
                                                       20, y_offset, 200, 20)
            y_offset += 25
            
            self.show_manipulator = self.ui_manager.checkbox("show_manipulator", self.show_manipulator, 
                                                           "Manipulator", 20, y_offset, 200, 20)
            y_offset += 25
            
            self.wireframe_mode = self.ui_manager.checkbox("wireframe", self.wireframe_mode, 
                                                          "Wireframe", 20, y_offset, 200, 20)
            y_offset += 25
            
            # Bone manipulation mode
            self.ui_manager.label("bone_manip_label", "Bone Manipulation", 20, y_offset, 200, 20)
            y_offset += 30
            
            # Bone length fixation toggle button
            bone_mode_text = "Fixed Length: ON" if self.bone_length_fixed else "Fixed Length: OFF"
            if self.ui_manager.button("bone_length_toggle", bone_mode_text, 20, y_offset, 160, 25):
                self.toggle_bone_length_fixed()
            y_offset += 35
            
            # Manipulator mode
            if self.selected_bone_index is not None:
                self.ui_manager.label("manip_label", "Manipulator", 20, y_offset, 200, 20)
                y_offset += 30
                
                if self.ui_manager.button("translate_button", "Translate", 20, y_offset, 70, 25):
                    self.manipulator.set_mode(ManipulatorType.TRANSLATE)
                
                if self.ui_manager.button("rotate_button", "Rotate", 95, y_offset, 70, 25):
                    self.manipulator.set_mode(ManipulatorType.ROTATE)
                
                if self.ui_manager.button("scale_button", "Scale", 170, y_offset, 60, 25):
                    self.manipulator.set_mode(ManipulatorType.SCALE)
        
        self.ui_manager.end_panel()
        
        # Selection info panel
        if self.selected_bone_index is not None and self.skeleton:
            bone = self.skeleton.bones[self.selected_bone_index]
            info_width = 200.0
            info_height = 150.0
            info_x = self.window_width - info_width - 10
            info_y = 10
            
            if self.ui_manager.begin_panel("selection_panel", "Selection Info", 
                                          info_x, info_y, info_width, info_height):
                
                y_offset = 50
                
                self.ui_manager.label("bone_name", f"Bone: {bone.name}", 
                                     info_x + 10, y_offset, info_width - 20, 20)
                y_offset += 25
                
                self.ui_manager.label("bone_length", f"Length: {bone.length:.2f}", 
                                     info_x + 10, y_offset, info_width - 20, 20)
                y_offset += 25
                
                # Joint positions
                joint_pos = self.joint_positions[bone.child_joint_idx]
                self.ui_manager.label("joint_pos", f"Pos: {joint_pos[0]:.1f}, {joint_pos[1]:.1f}, {joint_pos[2]:.1f}",
                                     info_x + 10, y_offset, info_width - 20, 20)
            
            self.ui_manager.end_panel()
    
    def handle_mouse_input(self, x: float, y: float, pressed: bool, clicked: bool, button: int = 1):
        """
        Handle mouse input.
        
        Args:
            x: Mouse X coordinate
            y: Mouse Y coordinate
            pressed: Mouse button pressed state
            clicked: Mouse button clicked this frame
            button: Mouse button (1=left, 2=middle, 3=right)
        """
        # Update UI mouse state
        self.ui_manager.update_mouse(x, y, pressed, clicked)
        
        # Don't process 3D interaction if UI is handling input
        if self.ui_manager.hovered_element:
            return
        
        # Create ray from mouse position
        ray = self._mouse_to_ray(x, y)
        
        if clicked and self.skeleton:
            # Test skeleton picking
            pick_result = self.skeleton_picker.pick_skeleton(ray, self.skeleton, self.joint_positions)
            
            if pick_result:
                pick_type, pick_index, intersection = pick_result
                
                if pick_type == 'bone':
                    self.selected_bone_index = pick_index
                    self.selected_joint_index = None
                    
                    # Right click on bone = rotation mode
                    if button == 3:  # Right mouse button
                        self.manipulation_mode = 'bone_rotation'
                        self.manipulation_start_mouse = np.array([x, y])
                        # Get parent joint of selected bone for rotation center
                        if self.selected_bone_index < len(self.skeleton.bones):
                            bone = self.skeleton.bones[self.selected_bone_index]
                            self.manipulation_target = bone.parent_joint_idx
                            self.manipulation_start_rotation = bone.current_quaternion.copy()
                    else:
                        self.manipulation_mode = None
                        
                elif pick_type == 'joint':
                    self.selected_joint_index = pick_index
                    self.selected_bone_index = None
                    
                    # Left click on joint = translation mode
                    if button == 1:  # Left mouse button
                        self.manipulation_mode = 'joint_translation'
                        self.manipulation_start_mouse = np.array([x, y])
                        self.manipulation_target = pick_index
                        if self.skeleton.joints[pick_index].offset is not None:
                            self.manipulation_start_position = self.skeleton.joints[pick_index].offset.copy()  # type: ignore
                        else:
                            self.manipulation_start_position = np.zeros(3)
                    else:
                        self.manipulation_mode = None
            else:
                # Clear selection
                self.selected_bone_index = None
                self.selected_joint_index = None
                self.manipulation_mode = None
        
        # Handle active manipulation
        if pressed and hasattr(self, 'manipulation_mode') and self.manipulation_mode:
            self._handle_manipulation(x, y)
        elif not pressed:
            # End manipulation
            if hasattr(self, 'manipulation_mode'):
                self.manipulation_mode = None
        
        # Handle original manipulator interaction (fallback)
        if self.show_manipulator and self.selected_bone_index is not None and not hasattr(self, 'manipulation_mode'):
            if clicked:
                handle = self.manipulator.pick_handle(ray, self.camera.position)
                if handle:
                    self.manipulator.start_interaction(handle, ray, self.camera.up)
            
            if pressed and self.manipulator.state.active:
                # Calculate camera right vector
                forward = vec3_normalize(vec3_subtract(self.camera.target, self.camera.position))
                camera_right = vec3_normalize(vec3_cross(forward, self.camera.up))
                self.manipulator.update_interaction(ray, camera_right, self.camera.up)
            elif not pressed:
                self.manipulator.end_interaction()
    
    def _handle_manipulation(self, mouse_x: float, mouse_y: float):
        """Handle active manipulation based on current mode."""
        if not hasattr(self, 'manipulation_mode') or not self.manipulation_mode:
            return
        
        # Calculate mouse delta
        current_mouse = np.array([mouse_x, mouse_y])
        mouse_delta = current_mouse - self.manipulation_start_mouse
        
        if self.manipulation_mode == 'joint_translation':
            # Translate joint based on mouse movement
            # Convert screen space movement to world space
            sensitivity = 0.5
            world_delta_x = mouse_delta[0] * sensitivity
            world_delta_y = -mouse_delta[1] * sensitivity  # Flip Y
            
            # Apply translation relative to camera
            forward = vec3_normalize(vec3_subtract(self.camera.target, self.camera.position))
            camera_right = vec3_normalize(vec3_cross(forward, self.camera.up))
            camera_up = vec3_normalize(vec3_cross(camera_right, forward))
            
            world_delta = (camera_right * world_delta_x + camera_up * world_delta_y)
            
            # Update joint offset
            if (self.skeleton is not None and 
                self.manipulation_target is not None and 
                self.manipulation_target < len(self.skeleton.joints)):  # type: ignore
                
                new_position = self.manipulation_start_position + world_delta
                
                if self.bone_length_fixed:
                    # Constrain movement to maintain bone lengths
                    new_position = self._constrain_joint_position(self.manipulation_target, new_position)
                
                self.skeleton.joints[self.manipulation_target].offset = new_position  # type: ignore
                
        elif self.manipulation_mode == 'bone_rotation':
            # Rotate bone based on mouse movement
            if (self.skeleton is not None and 
                self.manipulation_target is not None and 
                self.manipulation_target < len(self.skeleton.bones)):  # type: ignore
                bone = self.skeleton.bones[self.manipulation_target]  # type: ignore
                
                # Calculate rotation from mouse delta
                sensitivity = 0.01
                rotation_x = mouse_delta[1] * sensitivity  # Pitch (around X axis)
                rotation_y = mouse_delta[0] * sensitivity  # Yaw (around Y axis)
                
                # Create rotation quaternions
                # Rotate around world X and Y axes
                rot_x = quat_from_axis_angle([1, 0, 0], rotation_x)
                rot_y = quat_from_axis_angle([0, 1, 0], rotation_y)
                
                # Combine rotations
                combined_rotation = quat_multiply(rot_y, rot_x)
                bone.current_quaternion = quat_multiply(combined_rotation, self.manipulation_start_rotation)
        
        # Mark positions as dirty for recalculation
        if self.skeleton is not None:
            self.skeleton._positions_dirty = True  # type: ignore
    
    def handle_mouse_motion(self, dx: float, dy: float, pressed: bool):
        """
        Handle mouse motion.
        
        Args:
            dx: Mouse X delta
            dy: Mouse Y delta
            pressed: Mouse button pressed state
        """
        if not self.ui_manager.hovered_element and pressed:
            # Update camera with mouse delta
            self.camera.azimuth += dx * 0.01
            self.camera.elevation = max(-1.5, min(1.5, self.camera.elevation + dy * 0.01))
            self.camera._update_position()  # Update camera position after rotation
    
    def handle_mouse_wheel(self, delta: float):
        """
        Handle mouse wheel input.
        
        Args:
            delta: Wheel delta
        """
        if not self.ui_manager.hovered_element:
            self.camera.distance = max(10.0, self.camera.distance - delta * 10.0)
            self.camera._update_position()  # Update camera position after zoom
    
    def _mouse_to_ray(self, mouse_x: float, mouse_y: float) -> Ray:
        """
        Convert mouse coordinates to 3D ray.
        
        Args:
            mouse_x: Mouse X coordinate
            mouse_y: Mouse Y coordinate
            
        Returns:
            3D ray from camera through mouse position
        """
        # Convert to normalized device coordinates
        ndc_x = (2.0 * mouse_x / self.window_width) - 1.0
        ndc_y = 1.0 - (2.0 * mouse_y / self.window_height)
        
        # Get view and projection matrices
        view_matrix = self.camera.get_view_matrix()
        
        # Update camera aspect ratio and get projection matrix
        self.camera.set_aspect_ratio(self.window_width / self.window_height)
        proj_matrix = self.camera.get_projection_matrix()
        
        # Calculate inverse view-projection matrix
        view_proj = np.dot(proj_matrix, view_matrix)
        inv_view_proj = np.linalg.inv(view_proj)
        
        # Transform NDC point to world space
        near_point = np.array([ndc_x, ndc_y, -1.0, 1.0])
        far_point = np.array([ndc_x, ndc_y, 1.0, 1.0])
        
        world_near = np.dot(inv_view_proj, near_point)
        world_far = np.dot(inv_view_proj, far_point)
        
        # Perspective divide
        world_near = world_near[:3] / world_near[3]
        world_far = world_far[:3] / world_far[3]
        
        # Create ray
        direction = vec3_normalize(vec3_subtract(world_far, world_near))
        
        return Ray(origin=world_near, direction=direction)
    
    def render(self):
        """Render the complete scene."""
        if not self.gl_context:
            return
            
        ctx = self.gl_context.ctx
        
        # Clear buffers
        # Clear with dark blue background for debugging
        ctx.clear(0.1, 0.1, 0.3, 1.0)  # Dark blue to distinguish from black
        
        if self.wireframe_mode:
            ctx.wireframe = True
        else:
            ctx.wireframe = False
        
        # Get camera matrices
        view_matrix = self.camera.get_view_matrix()
        
        # Update camera aspect ratio and get projection matrix
        self.camera.set_aspect_ratio(self.window_width / self.window_height)
        proj_matrix = self.camera.get_projection_matrix()
        view_proj_matrix = np.dot(proj_matrix, view_matrix)
        
        # Render skeleton
        if self.skeleton and (self.show_bones or self.show_joints):
            self._render_skeleton(view_proj_matrix)
        
        # Render manipulator
        if (self.show_manipulator and self.selected_bone_index is not None and 
            self.manipulator.state.active):
            self._render_manipulator(view_proj_matrix)
        
        # Render UI
        if self.show_ui:
            self._render_ui()
    
    def _render_skeleton(self, view_proj_matrix: np.ndarray):
        """
        Render skeleton bones and joints.
        
        Args:
            view_proj_matrix: Combined view-projection matrix
        """
        if not self.skeleton or not self.gl_context:
            return
        
        ctx = self.gl_context.ctx
        
        # Update skeleton GPU buffers
        if hasattr(self, 'camera'):
            # Calculate camera vectors for billboards
            forward = vec3_normalize(vec3_subtract(self.camera.target, self.camera.position))
            right = vec3_normalize(vec3_cross(forward, self.camera.up))
            up = vec3_normalize(vec3_cross(right, forward))
            
            # Debug camera vectors every 300 frames
            if self.frame_count % 300 == 1:
                print(f"Debug: Camera position: {self.camera.position}")
                print(f"Debug: Camera target: {self.camera.target}")
                print(f"Debug: Camera up: {self.camera.up}")
                print(f"Debug: Forward vector: {forward}")
                print(f"Debug: Right vector: {right}")
                print(f"Debug: Up vector: {up}")
                print("")
            
            self.skeleton.update_gpu_buffers(2.0, right, up)  # Much smaller radius for testing
        
        # Render bones as lines
        if self.show_bones and hasattr(self, 'skeleton_program') and self.skeleton.vao:
            # Enable proper depth testing for 3D rendering
            ctx.enable(mgl.DEPTH_TEST)
            
            # Make lines thicker for better visibility
            ctx.line_width = 3.0
            
            # Get individual matrices
            view_matrix = self.camera.get_view_matrix()
            self.camera.set_aspect_ratio(self.window_width / self.window_height)
            proj_matrix = self.camera.get_projection_matrix()
            
            # Set uniforms using .value for proper ModernGL syntax
            identity_matrix = np.eye(4, dtype=np.float32)
            
            self.skeleton_program['u_model_matrix'].value = identity_matrix.flatten()  # type: ignore
            self.skeleton_program['u_view_matrix'].value = view_matrix.astype(np.float32).flatten()  # type: ignore
            self.skeleton_program['u_projection_matrix'].value = proj_matrix.astype(np.float32).flatten()  # type: ignore
            # Set bone color based on name for easier identification
            if hasattr(self.skeleton, 'bones') and len(self.skeleton.bones) > 0:
                # Color bones differently for debugging
                # Spine and neck: white
                # Left arm: red
                # Right arm: green  
                # Left leg: blue
                # Right leg: yellow
                # Default: gray
                bone_color = (0.5, 0.5, 0.5)  # Default gray
            else:
                bone_color = (0.9, 0.9, 0.9)  # Light gray
            
            self.skeleton_program['u_color'].value = (0.9, 0.9, 0.9)  # type: ignore  # Light gray for now
            self.skeleton_program['u_alpha'].value = 1.0  # type: ignore
            
            # Render skeleton lines
            self.skeleton.vao.render(mode=mgl.LINES)
            
            # Debug: Print joint and bone positions every 300 frames to avoid spam
            if self.frame_count % 300 == 1:
                print(f"\nDebug: Rendered skeleton with {len(self.skeleton.bones)} bones")
                print("Debug: Joint positions:")
                for i, joint in enumerate(self.skeleton.joints):
                    print(f"  Joint {i}: at {joint.position}")
                print("Debug: Bone endpoints:")
                for i, bone in enumerate(self.skeleton.bones):
                    start_pos = self.skeleton.joints[bone.parent_joint_idx].position
                    end_pos = self.skeleton.joints[bone.child_joint_idx].position
                    length = np.linalg.norm(end_pos - start_pos)
                    print(f"  Bone {i}: {bone.name} from {start_pos} to {end_pos} (length: {length:.1f})")
                print(f"Debug: Camera position: {getattr(self.camera, 'position', 'No position attr')}")
                print(f"Debug: Camera distance: {getattr(self.camera, 'distance', 'No distance attr')}")
                print("")
        
        # Render joints as circles - TEMPORARILY DISABLED FOR DEBUGGING
        if True and self.show_joints and hasattr(self, 'circle_program') and self.skeleton.circle_vaos:
            # Enable proper depth testing
            ctx.enable(mgl.DEPTH_TEST)
            ctx.depth_func = '<='
            
            # Get individual matrices for circle program
            view_matrix = self.camera.get_view_matrix()
            self.camera.set_aspect_ratio(self.window_width / self.window_height)
            proj_matrix = self.camera.get_projection_matrix()
            
            # Set matrices using our circle shader's uniform names (fixed matrix format)
            identity_matrix = np.eye(4, dtype=np.float32)
            
            self.circle_program['u_model_matrix'].value = identity_matrix.flatten()  # type: ignore
            self.circle_program['u_view_matrix'].value = view_matrix.astype(np.float32).flatten()  # type: ignore
            self.circle_program['u_projection_matrix'].value = proj_matrix.astype(np.float32).flatten()  # type: ignore
            
            # Set common uniforms for all joints
            circle_radius = 2.0  # Small radius for testing
            self.circle_program['u_radius'].value = circle_radius  # type: ignore
            self.circle_program['u_border_width'].value = 0.1  # type: ignore
            
            # Set default joint color (bright red for visibility)
            joint_color = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            self.circle_program['u_color'].value = joint_color  # type: ignore
            
            # Render each joint using TRIANGLES mode (4-vertex quad as 2 triangles)
            joints_rendered = 0
            for i, vao in enumerate(self.skeleton.circle_vaos):                
                if vao is None:
                    continue
                vao.render(mode=mgl.TRIANGLES)
                joints_rendered += 1
    
    def _render_manipulator(self, view_proj_matrix: np.ndarray):
        """
        Render 3D manipulator.
        
        Args:
            view_proj_matrix: Combined view-projection matrix
        """
        # Get manipulator render data
        render_data = self.manipulator.get_render_data(self.camera.position)
        
        # This would render the manipulator gizmo
        # Implementation depends on specific rendering approach
        pass
    
    def _render_ui(self):
        """Render UI overlay."""
        if not self.gl_context:
            return
            
        # Get UI render data
        ui_render_data = self.ui_manager.get_render_data()
        
        # Switch to UI rendering mode (orthographic projection)
        ctx = self.gl_context.ctx
        ctx.disable(mgl.DEPTH_TEST)
        
        # This would render UI elements using orthographic projection
        # Implementation depends on specific UI rendering approach
        
        # Re-enable depth testing
        ctx.enable(mgl.DEPTH_TEST)
    
    def resize(self, width: int, height: int):
        """
        Handle window resize.
        
        Args:
            width: New window width
            height: New window height
        """
        self.window_width = width
        self.window_height = height
        
        # Update OpenGL viewport
        if self.gl_context:
            self.gl_context.ctx.viewport = (0, 0, width, height)
        
        # Update UI manager
        self.ui_manager.update_window_size(width, height)
        
        # Update camera aspect ratio
        self.camera.set_aspect_ratio(width / height)
    
    def cleanup(self):
        """Cleanup resources."""
        if self.shader_manager:
            self.shader_manager.cleanup()
        if self.gl_context:
            self.gl_context.cleanup()
