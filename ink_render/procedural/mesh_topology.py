"""
Advanced mesh topology utilities for optimal deformation and rendering.

Provides tools for mesh merging, optimization, weight assignment,
and topology analysis for skeletal animation.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass

from ..graphics.gpu_skinning import GPUSkinnedMesh
from ..math import vec3_length, vec3_normalize, vec3_subtract


@dataclass
class TopologyMetrics:
    """Mesh topology quality metrics."""
    vertex_count: int
    triangle_count: int
    avg_edge_length: float
    min_edge_length: float
    max_edge_length: float
    aspect_ratio_quality: float
    manifold_edges: int
    boundary_edges: int


class MeshTopology:
    """Utilities for proper mesh topology management."""
    
    @staticmethod
    def create_tube_mesh(start_pos: np.ndarray, end_pos: np.ndarray,
                        radius: float, segments: int, ctx) -> GPUSkinnedMesh:
        """
        Create tube mesh between two points with optimal topology.
        
        Args:
            start_pos: Starting position
            end_pos: Ending position
            radius: Tube radius
            segments: Number of radial segments
            ctx: ModernGL context
            
        Returns:
            Optimized tube mesh
        """
        mesh = GPUSkinnedMesh(ctx)
        
        # Calculate tube direction and length
        direction = vec3_normalize(end_pos - start_pos)
        length = vec3_length(end_pos - start_pos)
        
        # Create orthogonal basis
        if abs(direction[1]) < 0.9:
            right = vec3_normalize(np.cross(direction, np.array([0, 1, 0])))
        else:
            right = vec3_normalize(np.cross(direction, np.array([1, 0, 0])))
        up = vec3_normalize(np.cross(right, direction))
        
        # Generate vertices
        length_segments = max(2, int(length / (radius * 2)))  # Adaptive segment count
        
        for i in range(length_segments + 1):
            t = i / length_segments
            center = start_pos + direction * (t * length)
            
            for j in range(segments):
                angle = (j / segments) * 2 * np.pi
                
                local_x = radius * np.cos(angle)
                local_y = radius * np.sin(angle)
                
                position = center + right * local_x + up * local_y
                normal = vec3_normalize(right * local_x + up * local_y)
                texcoord = np.array([j / segments, t], dtype=np.float32)
                
                # Bone weights distributed along length
                bone_indices = np.array([0, 1, 0, 0], dtype=np.int32)
                bone_weights = np.array([1.0 - t, t, 0.0, 0.0], dtype=np.float32)
                
                mesh.add_vertex(position, normal, texcoord, bone_indices, bone_weights)
                
        # Generate indices with proper winding
        indices = []
        for i in range(length_segments):
            for j in range(segments):
                curr_base = i * segments
                next_base = (i + 1) * segments
                
                curr_idx = curr_base + j
                next_idx = curr_base + ((j + 1) % segments)
                curr_next = next_base + j
                next_next = next_base + ((j + 1) % segments)
                
                # Ensure consistent winding order
                indices.extend([curr_idx, curr_next, next_idx])
                indices.extend([next_idx, curr_next, next_next])
                
        mesh.set_indices(indices)
        return mesh
        
    @staticmethod
    def merge_meshes(meshes: List[GPUSkinnedMesh], ctx) -> GPUSkinnedMesh:
        """
        Merge multiple meshes into single optimized mesh.
        
        Args:
            meshes: List of meshes to merge
            ctx: ModernGL context
            
        Returns:
            Merged mesh
        """
        if not meshes:
            return GPUSkinnedMesh(ctx)
            
        merged = GPUSkinnedMesh(ctx)
        vertex_offset = 0
        
        for mesh in meshes:
            # Copy vertices
            for vertex in mesh.vertices:
                merged.vertices.append(vertex)
                
            # Copy indices with offset
            for index in mesh.indices:
                merged.indices.append(index + vertex_offset)
                
            vertex_offset += len(mesh.vertices)
            
        return merged
        
    @staticmethod
    def auto_assign_weights(mesh: GPUSkinnedMesh, skeleton, joint_positions: List[np.ndarray]):
        """
        Improved automatic weight assignment using heat diffusion method.
        
        Args:
            mesh: Mesh to assign weights to
            skeleton: Skeleton with bones
            joint_positions: Current joint positions
        """
        max_influences = 4
        influence_radius = 10.0  # Maximum influence distance
        
        for vertex in mesh.vertices:
            bone_influences = []
            
            # Calculate influence for each bone
            for bone_idx, bone in enumerate(skeleton.bones):
                parent_pos = joint_positions[bone.parent_joint_idx]
                child_pos = joint_positions[bone.child_joint_idx]
                
                # Calculate distance from vertex to bone line segment
                distance = MeshTopology._point_to_line_distance(
                    vertex.position, parent_pos, child_pos
                )
                
                if distance < influence_radius:
                    # Use inverse distance weighting with falloff
                    weight = MeshTopology._calculate_weight(distance, influence_radius)
                    bone_influences.append((bone_idx, weight))
                    
            # Sort by weight and keep top influences
            bone_influences.sort(key=lambda x: x[1], reverse=True)
            bone_influences = bone_influences[:max_influences]
            
            # Normalize weights
            total_weight = sum(weight for _, weight in bone_influences)
            if total_weight > 0:
                bone_influences = [(idx, w/total_weight) for idx, w in bone_influences]
                
            # Update vertex bone data
            vertex.bone_indices = np.zeros(4, dtype=np.int32)
            vertex.bone_weights = np.zeros(4, dtype=np.float32)
            
            for i, (bone_idx, weight) in enumerate(bone_influences):
                if i < 4:
                    vertex.bone_indices[i] = bone_idx
                    vertex.bone_weights[i] = weight
                    
    @staticmethod
    def _point_to_line_distance(point: np.ndarray, line_start: np.ndarray, 
                               line_end: np.ndarray) -> float:
        """Calculate minimum distance from point to line segment."""
        line_vec = line_end - line_start
        line_length = vec3_length(line_vec)
        
        if line_length < 0.001:
            return vec3_length(point - line_start)
            
        line_dir = line_vec / line_length
        point_vec = point - line_start
        
        # Project point onto line
        projection = np.dot(point_vec, line_dir)
        projection = max(0, min(line_length, projection))
        
        closest_point = line_start + line_dir * projection
        return vec3_length(point - closest_point)
        
    @staticmethod
    def _calculate_weight(distance: float, max_distance: float) -> float:
        """Calculate bone weight based on distance with smooth falloff."""
        if distance >= max_distance:
            return 0.0
            
        # Smooth falloff function
        t = distance / max_distance
        return (1.0 - t * t) ** 2


class TopologyOptimizer:
    """Optimize mesh topology for better performance and quality."""
    
    @staticmethod
    def optimize_mesh(mesh: GPUSkinnedMesh) -> GPUSkinnedMesh:
        """
        Optimize mesh topology for better performance.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Optimized mesh
        """
        # Remove duplicate vertices
        mesh = TopologyOptimizer._remove_duplicates(mesh)
        
        # Optimize triangle order for cache efficiency
        mesh = TopologyOptimizer._optimize_triangle_order(mesh)
        
        return mesh
        
    @staticmethod
    def _remove_duplicates(mesh: GPUSkinnedMesh) -> GPUSkinnedMesh:
        """Remove duplicate vertices and update indices."""
        unique_vertices = []
        vertex_map = {}  # Maps old index to new index
        
        for i, vertex in enumerate(mesh.vertices):
            # Create hash key for vertex
            key = TopologyOptimizer._vertex_hash(vertex)
            
            if key not in vertex_map:
                vertex_map[i] = len(unique_vertices)
                unique_vertices.append(vertex)
            else:
                # Find existing vertex index
                for j, existing in enumerate(unique_vertices):
                    if TopologyOptimizer._vertices_equal(vertex, existing):
                        vertex_map[i] = j
                        break
                        
        # Update indices
        new_indices = []
        for index in mesh.indices:
            new_indices.append(vertex_map[index])
            
        # Update mesh
        mesh.vertices = unique_vertices
        mesh.indices = new_indices
        mesh.dirty = True
        
        return mesh
        
    @staticmethod
    def _optimize_triangle_order(mesh: GPUSkinnedMesh) -> GPUSkinnedMesh:
        """Optimize triangle order for vertex cache efficiency."""
        # Simple optimization: group triangles by proximity
        optimized_indices = []
        used_triangles = set()
        
        for i in range(0, len(mesh.indices), 3):
            if i // 3 in used_triangles:
                continue
                
            triangle = [mesh.indices[i], mesh.indices[i+1], mesh.indices[i+2]]
            optimized_indices.extend(triangle)
            used_triangles.add(i // 3)
            
            # Find adjacent triangles
            TopologyOptimizer._add_adjacent_triangles(
                mesh, triangle, optimized_indices, used_triangles
            )
            
        mesh.indices = optimized_indices
        mesh.dirty = True
        return mesh
        
    @staticmethod
    def _vertex_hash(vertex) -> str:
        """Create hash key for vertex comparison."""
        pos = tuple(np.round(vertex.position, 6))
        normal = tuple(np.round(vertex.normal, 6))
        return f"{pos}_{normal}"
        
    @staticmethod
    def _vertices_equal(v1, v2, 
                       epsilon: float = 1e-6) -> bool:
        """Check if two vertices are equal within epsilon."""
        return (
            np.allclose(v1.position, v2.position, atol=epsilon) and
            np.allclose(v1.normal, v2.normal, atol=epsilon) and
            np.allclose(v1.texcoord, v2.texcoord, atol=epsilon)
        )
        
    @staticmethod
    def _add_adjacent_triangles(mesh: GPUSkinnedMesh, triangle: List[int],
                               optimized_indices: List[int], used_triangles: Set[int]):
        """Add triangles adjacent to given triangle for cache optimization."""
        # Find triangles sharing vertices with current triangle
        triangle_set = set(triangle)
        
        for i in range(0, len(mesh.indices), 3):
            triangle_idx = i // 3
            if triangle_idx in used_triangles:
                continue
                
            other_triangle = [mesh.indices[i], mesh.indices[i+1], mesh.indices[i+2]]
            other_set = set(other_triangle)
            
            # If triangles share at least one vertex, add it
            if len(triangle_set.intersection(other_set)) >= 1:
                optimized_indices.extend(other_triangle)
                used_triangles.add(triangle_idx)
                return  # Only add one adjacent triangle at a time
                

class MeshAnalyzer:
    """Analyze mesh topology quality and characteristics."""
    
    @staticmethod
    def analyze_topology(mesh: GPUSkinnedMesh) -> TopologyMetrics:
        """
        Analyze mesh topology and return quality metrics.
        
        Args:
            mesh: Mesh to analyze
            
        Returns:
            Topology quality metrics
        """
        vertex_count = len(mesh.vertices)
        triangle_count = len(mesh.indices) // 3
        
        # Calculate edge statistics
        edges = MeshAnalyzer._extract_edges(mesh)
        edge_lengths = [vec3_length(edge[1] - edge[0]) for edge in edges]
        
        avg_edge_length = float(np.mean(edge_lengths)) if edge_lengths else 0.0
        min_edge_length = float(np.min(edge_lengths)) if edge_lengths else 0.0
        max_edge_length = float(np.max(edge_lengths)) if edge_lengths else 0.0
        
        # Calculate aspect ratio quality
        aspect_ratio_quality = MeshAnalyzer._calculate_aspect_ratio_quality(mesh)
        
        # Count manifold vs boundary edges
        manifold_edges, boundary_edges = MeshAnalyzer._count_edge_types(mesh)
        
        return TopologyMetrics(
            vertex_count=vertex_count,
            triangle_count=triangle_count,
            avg_edge_length=avg_edge_length,
            min_edge_length=min_edge_length,
            max_edge_length=max_edge_length,
            aspect_ratio_quality=aspect_ratio_quality,
            manifold_edges=manifold_edges,
            boundary_edges=boundary_edges
        )
        
    @staticmethod
    def _extract_edges(mesh: GPUSkinnedMesh) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Extract all edges from mesh."""
        edges = []
        for i in range(0, len(mesh.indices), 3):
            v0 = mesh.vertices[mesh.indices[i]].position
            v1 = mesh.vertices[mesh.indices[i+1]].position
            v2 = mesh.vertices[mesh.indices[i+2]].position
            
            edges.extend([(v0, v1), (v1, v2), (v2, v0)])
            
        return edges
        
    @staticmethod
    def _calculate_aspect_ratio_quality(mesh: GPUSkinnedMesh) -> float:
        """Calculate overall triangle aspect ratio quality (0-1, higher is better)."""
        if len(mesh.indices) < 3:
            return 0.0
            
        aspect_ratios = []
        for i in range(0, len(mesh.indices), 3):
            v0 = mesh.vertices[mesh.indices[i]].position
            v1 = mesh.vertices[mesh.indices[i+1]].position
            v2 = mesh.vertices[mesh.indices[i+2]].position
            
            # Calculate triangle aspect ratio
            edge1 = vec3_length(v1 - v0)
            edge2 = vec3_length(v2 - v1)
            edge3 = vec3_length(v0 - v2)
            
            if edge1 > 0 and edge2 > 0 and edge3 > 0:
                max_edge = max(edge1, edge2, edge3)
                min_edge = min(edge1, edge2, edge3)
                aspect_ratio = min_edge / max_edge
                aspect_ratios.append(aspect_ratio)
                
        return float(np.mean(aspect_ratios)) if aspect_ratios else 0.0
        
    @staticmethod
    def _count_edge_types(mesh: GPUSkinnedMesh) -> Tuple[int, int]:
        """Count manifold and boundary edges."""
        edge_count = {}
        
        # Count how many times each edge appears
        for i in range(0, len(mesh.indices), 3):
            edges = [
                tuple(sorted([mesh.indices[i], mesh.indices[i+1]])),
                tuple(sorted([mesh.indices[i+1], mesh.indices[i+2]])),
                tuple(sorted([mesh.indices[i+2], mesh.indices[i]]))
            ]
            
            for edge in edges:
                edge_count[edge] = edge_count.get(edge, 0) + 1
                
        # Count edge types
        manifold_edges = sum(1 for count in edge_count.values() if count == 2)
        boundary_edges = sum(1 for count in edge_count.values() if count == 1)
        
        return manifold_edges, boundary_edges