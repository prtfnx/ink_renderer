"""
3D object picking and selection system.

Provides ray casting, intersection testing, and object selection
for interactive 3D applications.
"""

import numpy as np
import math
from typing import Optional, List, Tuple, Any, Dict, NamedTuple
from dataclasses import dataclass
from enum import Enum

from ..math import vec3_normalize, vec3_dot, vec3_cross, vec3_length, vec3_subtract


class IntersectionType(Enum):
    """Types of intersection tests."""
    POINT = "point"
    LINE = "line"
    SPHERE = "sphere"
    PLANE = "plane"
    BOX = "box"
    TRIANGLE = "triangle"


@dataclass
class Ray:
    """3D ray defined by origin and direction."""
    origin: np.ndarray
    direction: np.ndarray
    
    def __post_init__(self):
        """Ensure direction is normalized."""
        self.direction = vec3_normalize(self.direction)
    
    def point_at_distance(self, distance: float) -> np.ndarray:
        """Get point on ray at given distance."""
        return self.origin + self.direction * distance


class IntersectionResult(NamedTuple):
    """Result of an intersection test."""
    hit: bool
    distance: float
    point: np.ndarray
    normal: np.ndarray
    object_id: Any


@dataclass
class Sphere:
    """3D sphere for intersection testing."""
    center: np.ndarray
    radius: float
    object_id: Any = None


@dataclass
class Plane:
    """3D plane for intersection testing."""
    point: np.ndarray
    normal: np.ndarray
    object_id: Any = None


@dataclass
class BoundingBox:
    """Axis-aligned bounding box."""
    min_point: np.ndarray
    max_point: np.ndarray
    object_id: Any = None


@dataclass
class Triangle:
    """3D triangle for intersection testing."""
    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    object_id: Any = None


class Picker:
    """
    3D object picking system using ray casting.
    
    Provides various intersection tests and selection utilities
    for interactive 3D applications.
    """
    
    def __init__(self):
        """Initialize picker."""
        self.tolerance = 1e-6
        self.max_distance = 1000.0
    
    def ray_sphere_intersection(self, ray: Ray, sphere: Sphere) -> IntersectionResult:
        """
        Test ray-sphere intersection.
        
        Args:
            ray: Ray to test
            sphere: Sphere to test against
            
        Returns:
            Intersection result
        """
        # Vector from ray origin to sphere center
        oc = vec3_subtract(ray.origin, sphere.center)
        
        # Quadratic equation coefficients
        a = vec3_dot(ray.direction, ray.direction)
        b = 2.0 * vec3_dot(oc, ray.direction)
        c = vec3_dot(oc, oc) - sphere.radius * sphere.radius
        
        # Discriminant
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            # No intersection
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=sphere.object_id
            )
        
        # Calculate intersection distances
        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)
        
        # Choose closest positive intersection
        t = t1 if t1 > self.tolerance else t2
        
        if t < self.tolerance or t > self.max_distance:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=sphere.object_id
            )
        
        # Calculate intersection point and normal
        point = ray.point_at_distance(t)
        normal = vec3_normalize(vec3_subtract(point, sphere.center))
        
        return IntersectionResult(
            hit=True,
            distance=t,
            point=point,
            normal=normal,
            object_id=sphere.object_id
        )
    
    def ray_plane_intersection(self, ray: Ray, plane: Plane) -> IntersectionResult:
        """
        Test ray-plane intersection.
        
        Args:
            ray: Ray to test
            plane: Plane to test against
            
        Returns:
            Intersection result
        """
        # Check if ray is parallel to plane
        denom = vec3_dot(ray.direction, plane.normal)
        
        if abs(denom) < self.tolerance:
            # Ray is parallel to plane
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=plane.object_id
            )
        
        # Calculate intersection distance
        t = vec3_dot(vec3_subtract(plane.point, ray.origin), plane.normal) / denom
        
        if t < self.tolerance or t > self.max_distance:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=plane.object_id
            )
        
        # Calculate intersection point
        point = ray.point_at_distance(t)
        normal = plane.normal if denom < 0 else -plane.normal  # Face towards ray
        
        return IntersectionResult(
            hit=True,
            distance=t,
            point=point,
            normal=normal,
            object_id=plane.object_id
        )
    
    def ray_box_intersection(self, ray: Ray, box: BoundingBox) -> IntersectionResult:
        """
        Test ray-AABB intersection using slab method.
        
        Args:
            ray: Ray to test
            box: Bounding box to test against
            
        Returns:
            Intersection result
        """
        # Calculate intersection distances for each axis
        inv_dir = 1.0 / (ray.direction + 1e-10)  # Avoid division by zero
        
        t1 = (box.min_point - ray.origin) * inv_dir
        t2 = (box.max_point - ray.origin) * inv_dir
        
        # Ensure t1 <= t2 for each axis
        t_min = np.minimum(t1, t2)
        t_max = np.maximum(t1, t2)
        
        # Find overall intersection interval
        t_enter = np.max(t_min)
        t_exit = np.min(t_max)
        
        # Check for valid intersection
        if t_enter > t_exit or t_exit < self.tolerance or t_enter > self.max_distance:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=box.object_id
            )
        
        # Use entry point if it's positive, otherwise exit point
        t = t_enter if t_enter > self.tolerance else t_exit
        point = ray.point_at_distance(t)
        
        # Calculate normal based on which face was hit
        center = (box.min_point + box.max_point) * 0.5
        size = box.max_point - box.min_point
        local_point = (point - center) / (size * 0.5)
        
        # Find dominant axis
        abs_local = np.abs(local_point)
        max_axis = np.argmax(abs_local)
        
        normal = np.zeros(3, dtype=np.float32)
        normal[max_axis] = 1.0 if local_point[max_axis] > 0 else -1.0
        
        return IntersectionResult(
            hit=True,
            distance=t,
            point=point,
            normal=normal,
            object_id=box.object_id
        )
    
    def ray_triangle_intersection(self, ray: Ray, triangle: Triangle) -> IntersectionResult:
        """
        Test ray-triangle intersection using Möller-Trumbore algorithm.
        
        Args:
            ray: Ray to test
            triangle: Triangle to test against
            
        Returns:
            Intersection result
        """
        # Calculate triangle edges
        edge1 = vec3_subtract(triangle.v1, triangle.v0)
        edge2 = vec3_subtract(triangle.v2, triangle.v0)
        
        # Calculate determinant
        h = vec3_cross(ray.direction, edge2)
        a = vec3_dot(edge1, h)
        
        # Check if ray is parallel to triangle
        if abs(a) < self.tolerance:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=triangle.object_id
            )
        
        f = 1.0 / a
        s = vec3_subtract(ray.origin, triangle.v0)
        u = f * vec3_dot(s, h)
        
        # Check if intersection is outside triangle
        if u < 0.0 or u > 1.0:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=triangle.object_id
            )
        
        q = vec3_cross(s, edge1)
        v = f * vec3_dot(ray.direction, q)
        
        # Check if intersection is outside triangle
        if v < 0.0 or u + v > 1.0:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=triangle.object_id
            )
        
        # Calculate intersection distance
        t = f * vec3_dot(edge2, q)
        
        if t < self.tolerance or t > self.max_distance:
            return IntersectionResult(
                hit=False,
                distance=0.0,
                point=np.zeros(3, dtype=np.float32),
                normal=np.zeros(3, dtype=np.float32),
                object_id=triangle.object_id
            )
        
        # Calculate intersection point and normal
        point = ray.point_at_distance(t)
        normal = vec3_normalize(vec3_cross(edge1, edge2))
        
        return IntersectionResult(
            hit=True,
            distance=t,
            point=point,
            normal=normal,
            object_id=triangle.object_id
        )
    
    def ray_line_distance(self, ray: Ray, line_start: np.ndarray, line_end: np.ndarray) -> float:
        """
        Calculate minimum distance between ray and line segment.
        
        Args:
            ray: Ray to test
            line_start: Line segment start point
            line_end: Line segment end point
            
        Returns:
            Minimum distance between ray and line
        """
        # Line direction
        line_dir = vec3_subtract(line_end, line_start)
        line_length = vec3_length(line_dir)
        
        if line_length < self.tolerance:
            # Degenerate line, return distance to point
            diff = vec3_subtract(line_start, ray.origin)
            proj = vec3_dot(diff, ray.direction)
            closest_on_ray = ray.origin + ray.direction * max(0, proj)
            return vec3_length(vec3_subtract(line_start, closest_on_ray))
        
        line_dir = line_dir / line_length
        
        # Vector between ray and line origins
        w0 = vec3_subtract(ray.origin, line_start)
        
        # Calculate closest points
        a = vec3_dot(ray.direction, ray.direction)
        b = vec3_dot(ray.direction, line_dir)
        c = vec3_dot(line_dir, line_dir)
        d = vec3_dot(ray.direction, w0)
        e = vec3_dot(line_dir, w0)
        
        denom = a * c - b * b
        
        if abs(denom) < self.tolerance:
            # Lines are parallel
            # Find closest point on line to ray origin
            t_line = np.clip(-e / c, 0, 1)
            point_on_line = line_start + line_dir * t_line * line_length
            diff = vec3_subtract(point_on_line, ray.origin)
            proj = vec3_dot(diff, ray.direction)
            closest_on_ray = ray.origin + ray.direction * max(0, proj)
            return vec3_length(vec3_subtract(point_on_line, closest_on_ray))
        
        # Calculate parameters
        t_ray = (b * e - c * d) / denom
        t_line = (a * e - b * d) / denom
        
        # Clamp line parameter to segment
        t_line = np.clip(t_line, 0, 1)
        t_ray = max(0, t_ray)
        
        # Calculate closest points
        point_on_ray = ray.origin + ray.direction * t_ray
        point_on_line = line_start + line_dir * t_line * line_length
        
        return vec3_length(vec3_subtract(point_on_ray, point_on_line))
    
    def pick_closest(self, ray: Ray, objects: List[Any]) -> Optional[IntersectionResult]:
        """
        Pick the closest object along a ray.
        
        Args:
            ray: Ray to cast
            objects: List of objects to test (Sphere, Plane, BoundingBox, Triangle)
            
        Returns:
            Closest intersection result or None
        """
        closest_result = None
        closest_distance = float('inf')
        
        for obj in objects:
            result = None
            
            if isinstance(obj, Sphere):
                result = self.ray_sphere_intersection(ray, obj)
            elif isinstance(obj, Plane):
                result = self.ray_plane_intersection(ray, obj)
            elif isinstance(obj, BoundingBox):
                result = self.ray_box_intersection(ray, obj)
            elif isinstance(obj, Triangle):
                result = self.ray_triangle_intersection(ray, obj)
            
            if result and result.hit and result.distance < closest_distance:
                closest_distance = result.distance
                closest_result = result
        
        return closest_result
    
    def pick_all(self, ray: Ray, objects: List[Any]) -> List[IntersectionResult]:
        """
        Pick all objects along a ray, sorted by distance.
        
        Args:
            ray: Ray to cast
            objects: List of objects to test
            
        Returns:
            List of intersection results sorted by distance
        """
        results = []
        
        for obj in objects:
            result = None
            
            if isinstance(obj, Sphere):
                result = self.ray_sphere_intersection(ray, obj)
            elif isinstance(obj, Plane):
                result = self.ray_plane_intersection(ray, obj)
            elif isinstance(obj, BoundingBox):
                result = self.ray_box_intersection(ray, obj)
            elif isinstance(obj, Triangle):
                result = self.ray_triangle_intersection(ray, obj)
            
            if result and result.hit:
                results.append(result)
        
        # Sort by distance
        results.sort(key=lambda r: r.distance)
        return results


class SkeletonPicker:
    """
    Specialized picker for skeleton structures.
    
    Provides utilities for picking bones, joints, and skeleton-specific
    interactions.
    """
    
    def __init__(self, picker: Picker):
        """
        Initialize skeleton picker.
        
        Args:
            picker: Base picker instance
        """
        self.picker = picker
        self.joint_radius = 5.0  # Default joint picking radius
        self.bone_thickness = 2.0  # Default bone picking thickness
    
    def pick_joint(self, ray: Ray, joint_position: np.ndarray, joint_id: Any = None) -> Optional[IntersectionResult]:
        """
        Pick a skeleton joint.
        
        Args:
            ray: Ray to cast
            joint_position: World position of joint
            joint_id: Joint identifier
            
        Returns:
            Intersection result if hit
        """
        sphere = Sphere(
            center=joint_position,
            radius=self.joint_radius,
            object_id=joint_id
        )
        
        result = self.picker.ray_sphere_intersection(ray, sphere)
        return result if result.hit else None
    
    def pick_bone(self, ray: Ray, bone_start: np.ndarray, bone_end: np.ndarray, 
                  bone_id: Any = None) -> Optional[IntersectionResult]:
        """
        Pick a skeleton bone (line segment with thickness).
        
        Args:
            ray: Ray to cast
            bone_start: Bone start position
            bone_end: Bone end position
            bone_id: Bone identifier
            
        Returns:
            Intersection result if hit
        """
        distance = self.picker.ray_line_distance(ray, bone_start, bone_end)
        
        if distance <= self.bone_thickness:
            # Calculate closest point on bone
            bone_dir = vec3_subtract(bone_end, bone_start)
            bone_length = vec3_length(bone_dir)
            
            if bone_length < 1e-6:
                # Degenerate bone, treat as point
                return self.pick_joint(ray, bone_start, bone_id)
            
            bone_dir = bone_dir / bone_length
            
            # Find closest point on bone to ray origin
            to_start = vec3_subtract(ray.origin, bone_start)
            proj = np.clip(vec3_dot(to_start, bone_dir), 0, bone_length)
            point_on_bone = bone_start + bone_dir * proj
            
            # Calculate intersection distance along ray
            to_point = vec3_subtract(point_on_bone, ray.origin)
            ray_distance = vec3_dot(to_point, ray.direction)
            
            if ray_distance > 0:
                return IntersectionResult(
                    hit=True,
                    distance=ray_distance,
                    point=point_on_bone,
                    normal=vec3_normalize(vec3_subtract(ray.origin + ray.direction * ray_distance, point_on_bone)),
                    object_id=bone_id
                )
        
        return None
    
    def pick_skeleton(self, ray: Ray, skeleton, joint_positions: List[np.ndarray]) -> Optional[Tuple[str, int, IntersectionResult]]:
        """
        Pick from a complete skeleton structure.
        
        Args:
            ray: Ray to cast
            skeleton: Skeleton instance
            joint_positions: List of joint world positions
            
        Returns:
            (type, index, result) tuple where type is 'joint' or 'bone'
        """
        closest_result = None
        closest_distance = float('inf')
        closest_type = None
        closest_index = None
        
        # Test joints
        for i, pos in enumerate(joint_positions):
            result = self.pick_joint(ray, pos, i)
            if result and result.distance < closest_distance:
                closest_distance = result.distance
                closest_result = result
                closest_type = 'joint'
                closest_index = i
        
        # Test bones
        for i, bone in enumerate(skeleton.bones):
            parent_pos = joint_positions[bone.parent_joint_idx]
            child_pos = joint_positions[bone.child_joint_idx]
            
            result = self.pick_bone(ray, parent_pos, child_pos, i)
            if result and result.distance < closest_distance:
                closest_distance = result.distance
                closest_result = result
                closest_type = 'bone'
                closest_index = i
        
        if closest_result:
            assert closest_type is not None
            assert closest_index is not None
            return closest_type, closest_index, closest_result
        
        return None
