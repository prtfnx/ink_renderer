"""
Camera system for 3D navigation and view control.

Provides camera classes for different interaction modes including orbit, 
first-person, and orthographic cameras.
"""

import numpy as np
import math
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

from ..math import (
    mat4_perspective, mat4_ortho, mat4_look_at, 
    vec3_normalize, vec3_cross, vec3_length, vec3_add, vec3_subtract
)


class CameraType(Enum):
    """Types of camera controllers."""
    ORBIT = "orbit"
    FPS = "fps"
    ORTHOGRAPHIC = "ortho"


@dataclass
class CameraState:
    """Camera state snapshot for animations and interpolation."""
    position: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov: float
    near: float
    far: float
    
    def copy(self) -> 'CameraState':
        """Create a copy of the camera state."""
        return CameraState(
            position=self.position.copy(),
            target=self.target.copy(),
            up=self.up.copy(),
            fov=self.fov,
            near=self.near,
            far=self.far
        )


class Camera:
    """
    Base camera class with common functionality.
    
    Provides view and projection matrix calculation, state management,
    and basic camera operations.
    """
    
    def __init__(self, aspect_ratio: float = 1.0):
        """
        Initialize camera.
        
        Args:
            aspect_ratio: Viewport aspect ratio (width/height)
        """
        self.aspect_ratio = aspect_ratio
        
        # Camera parameters
        self.position = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        
        # Projection parameters
        self.fov = math.radians(45.0)  # Field of view in radians
        self.near = 0.1
        self.far = 10000.0  # Increase far clipping plane for distant viewing
        
        # Cached matrices
        self._view_matrix: Optional[np.ndarray] = None
        self._projection_matrix: Optional[np.ndarray] = None
        self._view_projection_matrix: Optional[np.ndarray] = None
        self._dirty = True
    
    def set_aspect_ratio(self, aspect_ratio: float) -> None:
        """Update aspect ratio and invalidate projection matrix."""
        self.aspect_ratio = aspect_ratio
        self._dirty = True
    
    def set_position(self, position: np.ndarray) -> None:
        """Set camera position."""
        self.position = np.array(position, dtype=np.float32)
        self._dirty = True
    
    def set_target(self, target: np.ndarray) -> None:
        """Set camera target."""
        self.target = np.array(target, dtype=np.float32)
        self._dirty = True
    
    def set_up(self, up: np.ndarray) -> None:
        """Set camera up vector."""
        self.up = vec3_normalize(up)
        self._dirty = True
    
    def set_fov(self, fov_degrees: float) -> None:
        """Set field of view in degrees."""
        self.fov = math.radians(fov_degrees)
        self._dirty = True
    
    def set_clip_planes(self, near: float, far: float) -> None:
        """Set near and far clipping planes."""
        self.near = near
        self.far = far
        self._dirty = True
    
    def get_view_matrix(self) -> np.ndarray:
        """Get view matrix."""
        if self._dirty or self._view_matrix is None:
            self._update_matrices()
        assert self._view_matrix is not None
        return self._view_matrix
    
    def get_projection_matrix(self) -> np.ndarray:
        """Get projection matrix."""
        if self._dirty or self._projection_matrix is None:
            self._update_matrices()
        assert self._projection_matrix is not None
        return self._projection_matrix
    
    def get_view_projection_matrix(self) -> np.ndarray:
        """Get combined view-projection matrix."""
        if self._dirty or self._view_projection_matrix is None:
            self._update_matrices()
        assert self._view_projection_matrix is not None
        return self._view_projection_matrix
    
    def _update_matrices(self) -> None:
        """Update cached matrices."""
        # View matrix
        self._view_matrix = mat4_look_at(self.position, self.target, self.up)
        
        # Projection matrix
        self._projection_matrix = mat4_perspective(
            self.fov, self.aspect_ratio, self.near, self.far
        )
        
        # Combined view-projection matrix
        from ..math import mat4_multiply
        self._view_projection_matrix = mat4_multiply(
            self._projection_matrix, self._view_matrix
        )
        
        self._dirty = False
    
    def get_forward_vector(self) -> np.ndarray:
        """Get camera forward direction vector."""
        return vec3_normalize(vec3_subtract(self.target, self.position))
    
    def get_right_vector(self) -> np.ndarray:
        """Get camera right direction vector."""
        forward = self.get_forward_vector()
        return vec3_normalize(vec3_cross(forward, self.up))
    
    def get_up_vector(self) -> np.ndarray:
        """Get camera up direction vector."""
        return self.up.copy()
    
    def get_state(self) -> CameraState:
        """Get current camera state."""
        return CameraState(
            position=self.position.copy(),
            target=self.target.copy(),
            up=self.up.copy(),
            fov=self.fov,
            near=self.near,
            far=self.far
        )
    
    def set_state(self, state: CameraState) -> None:
        """Set camera state."""
        self.position = state.position.copy()
        self.target = state.target.copy()
        self.up = state.up.copy()
        self.fov = state.fov
        self.near = state.near
        self.far = state.far
        self._dirty = True
    
    def world_to_screen(self, world_pos: np.ndarray, viewport: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """
        Convert world position to screen coordinates.
        
        Args:
            world_pos: World position [x, y, z]
            viewport: Viewport [x, y, width, height]
            
        Returns:
            Screen coordinates (x, y)
        """
        # Transform to clip space
        vp_matrix = self.get_view_projection_matrix()
        from ..math import mat4_transform_point
        clip_pos = mat4_transform_point(vp_matrix, world_pos)
        
        # Perspective divide to NDC
        if abs(clip_pos[2]) > 1e-6:
            ndc_x = clip_pos[0] / clip_pos[2]
            ndc_y = clip_pos[1] / clip_pos[2]
        else:
            ndc_x = clip_pos[0]
            ndc_y = clip_pos[1]
        
        # Convert to screen coordinates
        vx, vy, vw, vh = viewport
        screen_x = vx + (ndc_x + 1.0) * 0.5 * vw
        screen_y = vy + (1.0 - ndc_y) * 0.5 * vh  # Flip Y axis
        
        return screen_x, screen_y
    
    def screen_to_world_ray(self, screen_x: float, screen_y: float, 
                           viewport: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert screen coordinates to world space ray.
        
        Args:
            screen_x: Screen X coordinate
            screen_y: Screen Y coordinate
            viewport: Viewport [x, y, width, height]
            
        Returns:
            (ray_origin, ray_direction) tuple
        """
        vx, vy, vw, vh = viewport
        
        # Convert to NDC
        ndc_x = (screen_x - vx) / vw * 2.0 - 1.0
        ndc_y = 1.0 - (screen_y - vy) / vh * 2.0  # Flip Y axis
        
        # Convert to world space
        from ..math import mat4_inverse, mat4_transform_point
        inv_vp = mat4_inverse(self.get_view_projection_matrix())
        
        # Near and far points in NDC
        near_point = np.array([ndc_x, ndc_y, -1.0], dtype=np.float32)
        far_point = np.array([ndc_x, ndc_y, 1.0], dtype=np.float32)
        
        # Transform to world space
        world_near = mat4_transform_point(inv_vp, near_point)
        world_far = mat4_transform_point(inv_vp, far_point)
        
        # Calculate ray
        ray_origin = world_near
        ray_direction = vec3_normalize(vec3_subtract(world_far, world_near))
        
        return ray_origin, ray_direction


class OrbitCamera(Camera):
    """
    Orbit camera that rotates around a target point.
    
    Provides mouse-controlled orbiting, zooming, and panning around
    a focal point. Commonly used for 3D object inspection.
    """
    
    def __init__(self, aspect_ratio: float = 1.0):
        """Initialize orbit camera."""
        super().__init__(aspect_ratio)
        
        # Orbit parameters
        self.distance = 5.0
        self.azimuth = 0.0  # Horizontal rotation (radians)
        self.elevation = 0.0  # Vertical rotation (radians)
        
        # Constraints
        self.min_distance = 0.1
        self.max_distance = 10000.0  # Increase far limit for zooming out
        self.min_elevation = -math.pi * 0.4
        self.max_elevation = math.pi * 0.4
        
        # Sensitivity
        self.rotate_sensitivity = 0.01
        self.zoom_sensitivity = 0.1
        self.pan_sensitivity = 0.001
        
        self._update_position()
    
    def _update_position(self) -> None:
        """Update camera position based on spherical coordinates."""
        # Convert spherical to cartesian
        x = self.distance * math.cos(self.elevation) * math.cos(self.azimuth)
        y = self.distance * math.sin(self.elevation)
        z = self.distance * math.cos(self.elevation) * math.sin(self.azimuth)
        
        self.position = vec3_add(self.target, np.array([x, y, z], dtype=np.float32))
        self._dirty = True
    
    def orbit(self, delta_azimuth: float, delta_elevation: float) -> None:
        """
        Orbit around the target.
        
        Args:
            delta_azimuth: Change in azimuth (radians)
            delta_elevation: Change in elevation (radians)
        """
        self.azimuth += delta_azimuth
        self.elevation += delta_elevation
        
        # Clamp elevation
        self.elevation = max(self.min_elevation, min(self.max_elevation, self.elevation))
        
        self._update_position()
    
    def zoom(self, delta: float) -> None:
        """
        Zoom in/out by changing distance.
        
        Args:
            delta: Zoom delta (negative to zoom in)
        """
        self.distance += delta
        self.distance = max(self.min_distance, min(self.max_distance, self.distance))
        self._update_position()
    
    def pan(self, delta_x: float, delta_y: float) -> None:
        """
        Pan the target point.
        
        Args:
            delta_x: Horizontal pan delta
            delta_y: Vertical pan delta
        """
        # Get camera basis vectors
        forward = self.get_forward_vector()
        right = self.get_right_vector()
        up = vec3_cross(right, forward)
        
        # Calculate pan offset
        pan_offset = vec3_add(
            np.array(right) * delta_x,
            np.array(up) * delta_y
        )
        
        # Apply to target
        self.target = vec3_add(self.target, pan_offset)
        self._update_position()
    
    def handle_mouse_orbit(self, delta_x: float, delta_y: float) -> None:
        """Handle mouse orbit input."""
        self.orbit(
            delta_x * self.rotate_sensitivity,
            -delta_y * self.rotate_sensitivity  # Invert Y for natural feel
        )
    
    def handle_mouse_zoom(self, delta: float) -> None:
        """Handle mouse zoom input."""
        self.zoom(delta * self.zoom_sensitivity * self.distance)
    
    def handle_mouse_pan(self, delta_x: float, delta_y: float) -> None:
        """Handle mouse pan input."""
        scale = self.distance * self.pan_sensitivity
        self.pan(delta_x * scale, delta_y * scale)
    
    def focus_on_bounds(self, min_point: np.ndarray, max_point: np.ndarray, margin: float = 0.1) -> None:
        """
        Focus camera on bounding box.
        
        Args:
            min_point: Minimum bounds
            max_point: Maximum bounds
            margin: Extra margin around bounds (0.1 = 10%)
        """
        # Calculate center and size
        center = (min_point + max_point) * 0.5
        size = vec3_length(max_point - min_point)
        
        # Set target to center
        self.target = center
        
        # Calculate distance to fit bounds in view
        # Using FOV to determine required distance
        half_fov = self.fov * 0.5
        required_distance = size * (1.0 + margin) / (2.0 * math.tan(half_fov))
        
        self.distance = max(self.min_distance, min(self.max_distance, required_distance))
        self._update_position()


class FPSCamera(Camera):
    """
    First-person camera with pitch/yaw controls.
    
    Provides WASD movement and mouse look controls similar to
    first-person games.
    """
    
    def __init__(self, aspect_ratio: float = 1.0):
        """Initialize FPS camera."""
        super().__init__(aspect_ratio)
        
        # Rotation angles
        self.pitch = 0.0  # Up/down rotation (radians)
        self.yaw = 0.0    # Left/right rotation (radians)
        
        # Movement
        self.move_speed = 5.0
        self.mouse_sensitivity = 0.002
        
        # Constraints
        self.max_pitch = math.pi * 0.49  # Just under 90 degrees
        
        self._update_target()
    
    def _update_target(self) -> None:
        """Update target based on pitch and yaw."""
        # Calculate forward direction
        forward = np.array([
            math.cos(self.pitch) * math.cos(self.yaw),
            math.sin(self.pitch),
            math.cos(self.pitch) * math.sin(self.yaw)
        ], dtype=np.float32)
        
        self.target = vec3_add(self.position, forward)
        self._dirty = True
    
    def rotate(self, delta_yaw: float, delta_pitch: float) -> None:
        """
        Rotate camera.
        
        Args:
            delta_yaw: Change in yaw (radians)
            delta_pitch: Change in pitch (radians)
        """
        self.yaw += delta_yaw
        self.pitch += delta_pitch
        
        # Clamp pitch
        self.pitch = max(-self.max_pitch, min(self.max_pitch, self.pitch))
        
        self._update_target()
    
    def move_forward(self, distance: float) -> None:
        """Move forward/backward."""
        forward = self.get_forward_vector()
        self.position = vec3_add(self.position, forward * distance)
        self._update_target()
    
    def move_right(self, distance: float) -> None:
        """Move left/right."""
        right = self.get_right_vector()
        self.position = vec3_add(self.position, right * distance)
        self._update_target()
    
    def move_up(self, distance: float) -> None:
        """Move up/down."""
        self.position = vec3_add(self.position, self.up * distance)
        self._update_target()
    
    def handle_mouse_look(self, delta_x: float, delta_y: float) -> None:
        """Handle mouse look input."""
        self.rotate(
            delta_x * self.mouse_sensitivity,
            -delta_y * self.mouse_sensitivity  # Invert Y for natural feel
        )
    
    def handle_movement(self, forward: bool, backward: bool, left: bool, right: bool, 
                       up: bool, down: bool, dt: float) -> None:
        """
        Handle WASD-style movement.
        
        Args:
            forward: W key pressed
            backward: S key pressed
            left: A key pressed
            right: D key pressed
            up: Space/E key pressed
            down: Shift/C key pressed
            dt: Delta time
        """
        move_distance = self.move_speed * dt
        
        if forward:
            self.move_forward(move_distance)
        if backward:
            self.move_forward(-move_distance)
        if right:
            self.move_right(move_distance)
        if left:
            self.move_right(-move_distance)
        if up:
            self.move_up(move_distance)
        if down:
            self.move_up(-move_distance)


class OrthographicCamera(Camera):
    """
    Orthographic camera for 2D-style rendering.
    
    Provides orthographic projection without perspective distortion.
    Useful for UI, technical drawings, and 2D games.
    """
    
    def __init__(self, aspect_ratio: float = 1.0):
        """Initialize orthographic camera."""
        super().__init__(aspect_ratio)
        
        # Orthographic parameters
        self.ortho_size = 10.0  # Half-height of view volume
        
    def _update_matrices(self) -> None:
        """Update cached matrices with orthographic projection."""
        # View matrix
        self._view_matrix = mat4_look_at(self.position, self.target, self.up)
        
        # Orthographic projection matrix
        half_height = self.ortho_size
        half_width = half_height * self.aspect_ratio
        
        self._projection_matrix = mat4_ortho(
            -half_width, half_width,
            -half_height, half_height,
            self.near, self.far
        )
        
        # Combined view-projection matrix
        from ..math import mat4_multiply
        self._view_projection_matrix = mat4_multiply(
            self._projection_matrix, self._view_matrix
        )
        
        self._dirty = False
    
    def set_ortho_size(self, size: float) -> None:
        """Set orthographic view size."""
        self.ortho_size = size
        self._dirty = True
    
    def zoom_ortho(self, factor: float) -> None:
        """Zoom orthographic view."""
        self.ortho_size *= factor
        self._dirty = True
