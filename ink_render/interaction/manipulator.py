"""
3D manipulation system with gizmos and transform handles.

Provides interactive 3D transformation tools including translation,
rotation, and scaling gizmos for object manipulation.
"""

import numpy as np
import math
from typing import Optional, Tuple, List, Dict, Any, NamedTuple
from dataclasses import dataclass
from enum import Enum

from ..math import vec3_normalize, vec3_dot, vec3_cross, vec3_length
from ..math import vec3_subtract, vec3_add, quat_from_axis_angle, quat_multiply
from ..math import quat_to_matrix, mat4_multiply, Transform3D
from .picker import Ray, Picker, Sphere, Plane, IntersectionResult


class ManipulatorType(Enum):
    """Types of 3D manipulators."""
    TRANSLATE = "translate"
    ROTATE = "rotate"
    SCALE = "scale"
    UNIVERSAL = "universal"


class ManipulatorAxis(Enum):
    """Manipulator axis modes."""
    X = "x"
    Y = "y"
    Z = "z"
    XY = "xy"
    XZ = "xz"
    YZ = "yz"
    XYZ = "xyz"
    SCREEN = "screen"


@dataclass
class ManipulatorHandle:
    """Individual manipulator handle component."""
    axis: ManipulatorAxis
    type: ManipulatorType
    color: np.ndarray
    scale: float = 1.0
    visible: bool = True
    hovered: bool = False
    selected: bool = False


class ManipulatorState(NamedTuple):
    """Current state of manipulator interaction."""
    active: bool
    handle: Optional[ManipulatorHandle]
    start_position: np.ndarray
    start_rotation: np.ndarray
    start_scale: np.ndarray
    current_delta: np.ndarray


class Manipulator:
    """
    3D transformation manipulator with visual handles.
    
    Provides interactive gizmos for translating, rotating, and scaling
    objects in 3D space with visual feedback.
    """
    
    def __init__(self, picker: Picker):
        """
        Initialize manipulator.
        
        Args:
            picker: Picker instance for handle selection
        """
        self.picker = picker
        self.transform = Transform3D()
        self.size = 100.0
        self.line_thickness = 3.0
        self.handle_size = 15.0
        
        # Colors
        self.color_x = np.array([1.0, 0.2, 0.2, 1.0], dtype=np.float32)  # Red
        self.color_y = np.array([0.2, 1.0, 0.2, 1.0], dtype=np.float32)  # Green  
        self.color_z = np.array([0.2, 0.2, 1.0, 1.0], dtype=np.float32)  # Blue
        self.color_center = np.array([1.0, 1.0, 0.2, 1.0], dtype=np.float32)  # Yellow
        self.color_hover = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)  # White
        self.color_selected = np.array([1.0, 0.8, 0.0, 1.0], dtype=np.float32)  # Orange
        
        # Current mode and state
        self.mode = ManipulatorType.TRANSLATE
        self.local_space = False
        self.snap_enabled = False
        self.snap_increment = 1.0
        
        # Interaction state
        self.state = ManipulatorState(
            active=False,
            handle=None,
            start_position=np.zeros(3, dtype=np.float32),
            start_rotation=np.array([0, 0, 0, 1], dtype=np.float32),
            start_scale=np.ones(3, dtype=np.float32),
            current_delta=np.zeros(3, dtype=np.float32)
        )
        
        # Handles
        self.handles: Dict[ManipulatorAxis, ManipulatorHandle] = {}
        self._create_handles()
    
    def _create_handles(self):
        """Create manipulator handles for current mode."""
        self.handles.clear()
        
        if self.mode == ManipulatorType.TRANSLATE:
            self.handles[ManipulatorAxis.X] = ManipulatorHandle(
                axis=ManipulatorAxis.X,
                type=ManipulatorType.TRANSLATE,
                color=self.color_x
            )
            self.handles[ManipulatorAxis.Y] = ManipulatorHandle(
                axis=ManipulatorAxis.Y,
                type=ManipulatorType.TRANSLATE,
                color=self.color_y
            )
            self.handles[ManipulatorAxis.Z] = ManipulatorHandle(
                axis=ManipulatorAxis.Z,
                type=ManipulatorType.TRANSLATE,
                color=self.color_z
            )
            self.handles[ManipulatorAxis.XY] = ManipulatorHandle(
                axis=ManipulatorAxis.XY,
                type=ManipulatorType.TRANSLATE,
                color=self.color_center
            )
            self.handles[ManipulatorAxis.XZ] = ManipulatorHandle(
                axis=ManipulatorAxis.XZ,
                type=ManipulatorType.TRANSLATE,
                color=self.color_center
            )
            self.handles[ManipulatorAxis.YZ] = ManipulatorHandle(
                axis=ManipulatorAxis.YZ,
                type=ManipulatorType.TRANSLATE,
                color=self.color_center
            )
            self.handles[ManipulatorAxis.XYZ] = ManipulatorHandle(
                axis=ManipulatorAxis.XYZ,
                type=ManipulatorType.TRANSLATE,
                color=self.color_center
            )
        
        elif self.mode == ManipulatorType.ROTATE:
            self.handles[ManipulatorAxis.X] = ManipulatorHandle(
                axis=ManipulatorAxis.X,
                type=ManipulatorType.ROTATE,
                color=self.color_x
            )
            self.handles[ManipulatorAxis.Y] = ManipulatorHandle(
                axis=ManipulatorAxis.Y,
                type=ManipulatorType.ROTATE,
                color=self.color_y
            )
            self.handles[ManipulatorAxis.Z] = ManipulatorHandle(
                axis=ManipulatorAxis.Z,
                type=ManipulatorType.ROTATE,
                color=self.color_z
            )
            self.handles[ManipulatorAxis.SCREEN] = ManipulatorHandle(
                axis=ManipulatorAxis.SCREEN,
                type=ManipulatorType.ROTATE,
                color=self.color_center
            )
        
        elif self.mode == ManipulatorType.SCALE:
            self.handles[ManipulatorAxis.X] = ManipulatorHandle(
                axis=ManipulatorAxis.X,
                type=ManipulatorType.SCALE,
                color=self.color_x
            )
            self.handles[ManipulatorAxis.Y] = ManipulatorHandle(
                axis=ManipulatorAxis.Y,
                type=ManipulatorType.SCALE,
                color=self.color_y
            )
            self.handles[ManipulatorAxis.Z] = ManipulatorHandle(
                axis=ManipulatorAxis.Z,
                type=ManipulatorType.SCALE,
                color=self.color_z
            )
            self.handles[ManipulatorAxis.XYZ] = ManipulatorHandle(
                axis=ManipulatorAxis.XYZ,
                type=ManipulatorType.SCALE,
                color=self.color_center
            )
    
    def set_mode(self, mode: ManipulatorType):
        """
        Set manipulator mode.
        
        Args:
            mode: New manipulator mode
        """
        if mode != self.mode:
            self.mode = mode
            self._create_handles()
            self.end_interaction()
    
    def set_transform(self, transform: Transform3D):
        """
        Set manipulator transform.
        
        Args:
            transform: New transform
        """
        self.transform = transform
    
    def get_transform(self) -> Transform3D:
        """Get current manipulator transform."""
        return self.transform
    
    def get_axis_vector(self, axis: ManipulatorAxis) -> np.ndarray:
        """
        Get world space axis vector.
        
        Args:
            axis: Axis to get vector for
            
        Returns:
            World space axis vector
        """
        if self.local_space:
            # Use object's local axes
            rotation_matrix = quat_to_matrix(self.transform.rotation)
            
            if axis == ManipulatorAxis.X:
                return rotation_matrix[:3, 0]
            elif axis == ManipulatorAxis.Y:
                return rotation_matrix[:3, 1]
            elif axis == ManipulatorAxis.Z:
                return rotation_matrix[:3, 2]
        else:
            # Use world axes
            if axis == ManipulatorAxis.X:
                return np.array([1, 0, 0], dtype=np.float32)
            elif axis == ManipulatorAxis.Y:
                return np.array([0, 1, 0], dtype=np.float32)
            elif axis == ManipulatorAxis.Z:
                return np.array([0, 0, 1], dtype=np.float32)
        
        return np.array([1, 0, 0], dtype=np.float32)
    
    def pick_handle(self, ray: Ray, camera_position: np.ndarray) -> Optional[ManipulatorHandle]:
        """
        Pick a manipulator handle.
        
        Args:
            ray: Ray to test
            camera_position: Camera world position
            
        Returns:
            Picked handle or None
        """
        # Calculate scale factor based on distance to camera
        distance_to_camera = vec3_length(vec3_subtract(self.transform.position, camera_position))
        scale_factor = distance_to_camera * 0.1
        
        closest_handle = None
        closest_distance = float('inf')
        
        for handle in self.handles.values():
            if not handle.visible:
                continue
            
            result = self._test_handle_intersection(ray, handle, scale_factor)
            if result and result.hit and result.distance < closest_distance:
                closest_distance = result.distance
                closest_handle = handle
        
        return closest_handle
    
    def _test_handle_intersection(self, ray: Ray, handle: ManipulatorHandle, 
                                scale_factor: float) -> Optional[IntersectionResult]:
        """
        Test intersection with a specific handle.
        
        Args:
            ray: Ray to test
            handle: Handle to test
            scale_factor: Scale factor for handle size
            
        Returns:
            Intersection result or None
        """
        handle_size = self.handle_size * scale_factor
        
        if handle.type == ManipulatorType.TRANSLATE:
            return self._test_translate_handle(ray, handle, scale_factor)
        elif handle.type == ManipulatorType.ROTATE:
            return self._test_rotate_handle(ray, handle, scale_factor)
        elif handle.type == ManipulatorType.SCALE:
            return self._test_scale_handle(ray, handle, scale_factor)
        
        return None
    
    def _test_translate_handle(self, ray: Ray, handle: ManipulatorHandle, 
                             scale_factor: float) -> Optional[IntersectionResult]:
        """Test intersection with translation handle."""
        if handle.axis in [ManipulatorAxis.X, ManipulatorAxis.Y, ManipulatorAxis.Z]:
            # Axis arrow - test cone at end
            axis_vector = self.get_axis_vector(handle.axis)
            arrow_pos = self.transform.position + axis_vector * self.size * scale_factor
            
            sphere = Sphere(
                center=arrow_pos,
                radius=self.handle_size * scale_factor,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
        
        elif handle.axis == ManipulatorAxis.XYZ:
            # Center cube
            sphere = Sphere(
                center=self.transform.position,
                radius=self.handle_size * scale_factor,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
        
        elif handle.axis in [ManipulatorAxis.XY, ManipulatorAxis.XZ, ManipulatorAxis.YZ]:
            # Plane handle - test small offset from center
            offset = self.handle_size * scale_factor * 0.5
            
            if handle.axis == ManipulatorAxis.XY:
                plane_pos = self.transform.position + np.array([offset, offset, 0])
            elif handle.axis == ManipulatorAxis.XZ:
                plane_pos = self.transform.position + np.array([offset, 0, offset])
            else:  # YZ
                plane_pos = self.transform.position + np.array([0, offset, offset])
            
            sphere = Sphere(
                center=plane_pos,
                radius=self.handle_size * scale_factor * 0.5,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
        
        return None
    
    def _test_rotate_handle(self, ray: Ray, handle: ManipulatorHandle, 
                          scale_factor: float) -> Optional[IntersectionResult]:
        """Test intersection with rotation handle."""
        # Rotation handles are torus/circle shapes
        # For simplicity, use sphere intersection at circle radius
        circle_radius = self.size * scale_factor
        
        if handle.axis == ManipulatorAxis.SCREEN:
            # Screen-aligned circle
            sphere = Sphere(
                center=self.transform.position,
                radius=circle_radius,
                object_id=handle
            )
            result = self.picker.ray_sphere_intersection(ray, sphere)
            
            # Additional check: point should be roughly on circle
            if result and result.hit:
                distance_from_center = vec3_length(vec3_subtract(result.point, self.transform.position))
                if abs(distance_from_center - circle_radius) < self.handle_size * scale_factor:
                    return result
            
            return None
        
        else:
            # Axis-aligned circle - approximate with sphere
            sphere = Sphere(
                center=self.transform.position,
                radius=circle_radius,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
    
    def _test_scale_handle(self, ray: Ray, handle: ManipulatorHandle, 
                         scale_factor: float) -> Optional[IntersectionResult]:
        """Test intersection with scale handle."""
        if handle.axis in [ManipulatorAxis.X, ManipulatorAxis.Y, ManipulatorAxis.Z]:
            # Scale cube at end of axis
            axis_vector = self.get_axis_vector(handle.axis)
            cube_pos = self.transform.position + axis_vector * self.size * scale_factor
            
            sphere = Sphere(
                center=cube_pos,
                radius=self.handle_size * scale_factor,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
        
        elif handle.axis == ManipulatorAxis.XYZ:
            # Center uniform scale cube
            sphere = Sphere(
                center=self.transform.position,
                radius=self.handle_size * scale_factor,
                object_id=handle
            )
            return self.picker.ray_sphere_intersection(ray, sphere)
        
        return None
    
    def start_interaction(self, handle: ManipulatorHandle, ray: Ray, camera_up: np.ndarray):
        """
        Start manipulator interaction.
        
        Args:
            handle: Handle being manipulated
            ray: Initial ray
            camera_up: Camera up vector
        """
        self.state = ManipulatorState(
            active=True,
            handle=handle,
            start_position=self.transform.position.copy(),
            start_rotation=self.transform.rotation.copy(),
            start_scale=self.transform.scale.copy(),
            current_delta=np.zeros(3, dtype=np.float32)
        )
        
        # Mark handle as selected
        for h in self.handles.values():
            h.selected = False
        handle.selected = True
    
    def update_interaction(self, ray: Ray, camera_right: np.ndarray, 
                         camera_up: np.ndarray) -> bool:
        """
        Update ongoing interaction.
        
        Args:
            ray: Current ray
            camera_right: Camera right vector
            camera_up: Camera up vector
            
        Returns:
            True if transform was modified
        """
        if not self.state.active or not self.state.handle:
            return False
        
        handle = self.state.handle
        
        if handle.type == ManipulatorType.TRANSLATE:
            return self._update_translation(ray, camera_right, camera_up)
        elif handle.type == ManipulatorType.ROTATE:
            return self._update_rotation(ray, camera_right, camera_up)
        elif handle.type == ManipulatorType.SCALE:
            return self._update_scaling(ray, camera_right, camera_up)
        
        return False
    
    def _update_translation(self, ray: Ray, camera_right: np.ndarray, 
                          camera_up: np.ndarray) -> bool:
        """Update translation interaction."""
        if not self.state.handle:
            return False
            
        handle = self.state.handle
        
        if handle.axis in [ManipulatorAxis.X, ManipulatorAxis.Y, ManipulatorAxis.Z]:
            # Single axis translation
            axis_vector = self.get_axis_vector(handle.axis)
            
            # Create plane perpendicular to axis through object center
            plane = Plane(
                point=self.state.start_position,
                normal=axis_vector,
                object_id=None
            )
            
            # Project ray onto axis
            result = self.picker.ray_plane_intersection(ray, plane)
            if result.hit:
                # Project intersection point onto axis
                to_point = vec3_subtract(result.point, self.state.start_position)
                distance = vec3_dot(to_point, axis_vector)
                
                if self.snap_enabled:
                    distance = round(distance / self.snap_increment) * self.snap_increment
                
                delta = axis_vector * distance
                self.transform.position = self.state.start_position + delta
                self.state = self.state._replace(current_delta=delta)
                return True
        
        elif handle.axis in [ManipulatorAxis.XY, ManipulatorAxis.XZ, ManipulatorAxis.YZ]:
            # Plane translation
            if handle.axis == ManipulatorAxis.XY:
                normal = self.get_axis_vector(ManipulatorAxis.Z)
            elif handle.axis == ManipulatorAxis.XZ:
                normal = self.get_axis_vector(ManipulatorAxis.Y)
            else:  # YZ
                normal = self.get_axis_vector(ManipulatorAxis.X)
            
            plane = Plane(
                point=self.state.start_position,
                normal=normal,
                object_id=None
            )
            
            result = self.picker.ray_plane_intersection(ray, plane)
            if result.hit:
                delta = vec3_subtract(result.point, self.state.start_position)
                
                if self.snap_enabled:
                    delta = np.round(delta / self.snap_increment) * self.snap_increment
                
                self.transform.position = self.state.start_position + delta
                self.state = self.state._replace(current_delta=delta)
                return True
        
        elif handle.axis == ManipulatorAxis.SCREEN:
            # Screen-space translation
            # Create plane facing camera through object center
            camera_to_object = vec3_normalize(vec3_subtract(self.state.start_position, ray.origin))
            
            plane = Plane(
                point=self.state.start_position,
                normal=camera_to_object,
                object_id=None
            )
            
            result = self.picker.ray_plane_intersection(ray, plane)
            if result.hit:
                delta = vec3_subtract(result.point, self.state.start_position)
                self.transform.position = self.state.start_position + delta
                self.state = self.state._replace(current_delta=delta)
                return True
        
        return False
    
    def _update_rotation(self, ray: Ray, camera_right: np.ndarray, 
                       camera_up: np.ndarray) -> bool:
        """Update rotation interaction."""
        if not self.state.handle:
            return False
            
        handle = self.state.handle
        
        # For rotation, we calculate angle based on mouse movement
        # This is a simplified implementation
        
        if handle.axis in [ManipulatorAxis.X, ManipulatorAxis.Y, ManipulatorAxis.Z]:
            axis_vector = self.get_axis_vector(handle.axis)
            
            # Create plane perpendicular to rotation axis
            plane = Plane(
                point=self.transform.position,
                normal=axis_vector,
                object_id=None
            )
            
            result = self.picker.ray_plane_intersection(ray, plane)
            if result.hit:
                # Calculate angle from center to intersection point
                to_point = vec3_normalize(vec3_subtract(result.point, self.transform.position))
                
                # Calculate rotation (simplified - would need start point for proper calculation)
                angle = 0.1  # Placeholder - real implementation would track mouse delta
                
                if self.snap_enabled:
                    snap_angle = math.radians(self.snap_increment)
                    angle = round(angle / snap_angle) * snap_angle
                
                rotation_quat = quat_from_axis_angle(axis_vector, angle)
                self.transform.rotation = quat_multiply(self.state.start_rotation, rotation_quat)
                return True
        
        return False
    
    def _update_scaling(self, ray: Ray, camera_right: np.ndarray, 
                      camera_up: np.ndarray) -> bool:
        """Update scaling interaction."""
        if not self.state.handle:
            return False
            
        handle = self.state.handle
        
        # Scaling based on distance from object center
        # This is a simplified implementation
        
        scale_factor = 1.1  # Placeholder - real implementation would use mouse delta
        
        if handle.axis in [ManipulatorAxis.X, ManipulatorAxis.Y, ManipulatorAxis.Z]:
            # Single axis scaling
            axis_idx = 0 if handle.axis == ManipulatorAxis.X else (1 if handle.axis == ManipulatorAxis.Y else 2)
            self.transform.scale[axis_idx] = self.state.start_scale[axis_idx] * scale_factor
            return True
        
        elif handle.axis == ManipulatorAxis.XYZ:
            # Uniform scaling
            self.transform.scale = self.state.start_scale * scale_factor
            return True
        
        return False
    
    def end_interaction(self):
        """End current interaction."""
        # Clear selection
        for handle in self.handles.values():
            handle.selected = False
        
        self.state = ManipulatorState(
            active=False,
            handle=None,
            start_position=np.zeros(3, dtype=np.float32),
            start_rotation=np.array([0, 0, 0, 1], dtype=np.float32),
            start_scale=np.ones(3, dtype=np.float32),
            current_delta=np.zeros(3, dtype=np.float32)
        )
    
    def set_hover(self, handle: Optional[ManipulatorHandle]):
        """
        Set hovered handle.
        
        Args:
            handle: Handle being hovered or None
        """
        # Clear all hover states
        for h in self.handles.values():
            h.hovered = False
        
        # Set new hover state
        if handle:
            handle.hovered = True
    
    def get_render_data(self, camera_position: np.ndarray) -> Dict[str, Any]:
        """
        Get data for rendering manipulator.
        
        Args:
            camera_position: Camera world position
            
        Returns:
            Render data dictionary
        """
        # Calculate scale factor based on distance to camera
        distance_to_camera = vec3_length(vec3_subtract(self.transform.position, camera_position))
        scale_factor = distance_to_camera * 0.1
        
        render_data = {
            'type': self.mode,
            'position': self.transform.position,
            'rotation': self.transform.rotation,
            'scale_factor': scale_factor,
            'handles': [],
            'local_space': self.local_space
        }
        
        for handle in self.handles.values():
            if handle.visible:
                color = handle.color
                if handle.selected:
                    color = self.color_selected
                elif handle.hovered:
                    color = self.color_hover
                
                handle_data = {
                    'axis': handle.axis,
                    'color': color,
                    'scale': handle.scale * scale_factor,
                    'hovered': handle.hovered,
                    'selected': handle.selected
                }
                render_data['handles'].append(handle_data)
        
        return render_data
