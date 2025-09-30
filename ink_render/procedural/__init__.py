"""
Procedural body part generation system.

Provides parametric generation of anatomically correct body parts
with proper topology and automatic skinning weight assignment.
"""

from .body_parts import BodyPartGenerator, BodyPart
from .mesh_topology import MeshTopology, TopologyOptimizer
from .gradient_materials import GradientMaterial, BodyGradients

__all__ = [
    'BodyPartGenerator',
    'BodyPart',
    'MeshTopology',
    'TopologyOptimizer', 
    'GradientMaterial',
    'BodyGradients'
]