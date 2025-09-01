"""
Animation system for skeletal animations.

Provides animation state management, keyframe interpolation,
and procedural animation utilities.
"""

import numpy as np
import time
from typing import List, Dict, Optional, Callable, Any, Tuple
from dataclasses import dataclass
from enum import Enum

from ..math import quat_slerp, quat_identity, quat_normalize, quat_from_axis_angle


class AnimationMode(Enum):
    """Animation playback modes."""
    ONCE = "once"
    LOOP = "loop"
    PING_PONG = "ping_pong"
    HOLD = "hold"


@dataclass
class Keyframe:
    """Represents a single keyframe in an animation."""
    time: float
    bone_rotations: Dict[int, np.ndarray]  # bone_idx -> quaternion
    
    def __post_init__(self):
        # Ensure all quaternions are normalized
        for bone_idx, quat in self.bone_rotations.items():
            self.bone_rotations[bone_idx] = quat_normalize(quat)


@dataclass 
class AnimationClip:
    """Represents a complete animation sequence."""
    name: str
    duration: float
    keyframes: List[Keyframe]
    mode: AnimationMode = AnimationMode.LOOP
    
    def __post_init__(self):
        # Sort keyframes by time
        self.keyframes.sort(key=lambda k: k.time)
        
        # Update duration if needed
        if self.keyframes:
            self.duration = max(self.duration, self.keyframes[-1].time)


class ProceduralAnimator:
    """
    Handles procedural animation generation.
    
    Provides utilities for creating smooth, parameterized animations
    without requiring keyframe data.
    """
    
    def __init__(self):
        self.time = 0.0
        self.speed_multiplier = 1.0
        self.animation_functions: Dict[str, Callable] = {}
    
    def register_animation(self, name: str, func: Callable[[float, Any], Dict[int, np.ndarray]]) -> None:
        """
        Register a procedural animation function.
        
        Args:
            name: Animation name
            func: Function that takes (time, parameters) and returns bone rotations
        """
        self.animation_functions[name] = func
    
    def update(self, dt: float) -> None:
        """Update animation time."""
        self.time += dt * self.speed_multiplier
    
    def evaluate(self, name: str, parameters: Any = None) -> Dict[int, np.ndarray]:
        """
        Evaluate a procedural animation.
        
        Args:
            name: Animation name
            parameters: Animation parameters
            
        Returns:
            Dictionary of bone rotations
        """
        if name not in self.animation_functions:
            return {}
        
        return self.animation_functions[name](self.time, parameters)
    
    def reset_time(self) -> None:
        """Reset animation time to zero."""
        self.time = 0.0


class AnimationState:
    """
    Manages animation playback state for a skeleton.
    """
    
    def __init__(self, skeleton):
        self.skeleton = skeleton
        self.current_clip: Optional[AnimationClip] = None
        self.current_time = 0.0
        self.is_playing = False
        self.playback_speed = 1.0
        self.loop_count = 0
        
        # Blending state
        self.blend_source: Optional[Dict[int, np.ndarray]] = None
        self.blend_target: Optional[Dict[int, np.ndarray]] = None
        self.blend_time = 0.0
        self.blend_duration = 0.3  # Default blend duration
        self.is_blending = False
        
        # Procedural animation
        self.procedural = ProceduralAnimator()
        self.procedural_weights: Dict[str, float] = {}
        
        # Setup default procedural animations
        self._setup_default_animations()
    
    def _setup_default_animations(self) -> None:
        """Setup built-in procedural animations."""
        
        def pendulum_swing(t: float, params: Dict) -> Dict[int, np.ndarray]:
            """Simple pendulum swing animation."""
            if not params:
                params = {'amplitude': np.pi/6, 'frequency': 1.0, 'bone_indices': []}
            
            amplitude = params.get('amplitude', np.pi/6)
            frequency = params.get('frequency', 1.0)
            bone_indices = params.get('bone_indices', [])
            
            angle = amplitude * np.sin(2 * np.pi * frequency * t)
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            rotation = quat_from_axis_angle(axis, angle)
            
            return {idx: rotation for idx in bone_indices}
        
        def breathing_motion(t: float, params: Dict) -> Dict[int, np.ndarray]:
            """Subtle breathing animation."""
            if not params:
                params = {'amplitude': 0.02, 'frequency': 0.3, 'bone_indices': []}
            
            amplitude = params.get('amplitude', 0.02)
            frequency = params.get('frequency', 0.3)
            bone_indices = params.get('bone_indices', [])
            
            scale = 1.0 + amplitude * np.sin(2 * np.pi * frequency * t)
            # In a real implementation, this would modify bone scales or slight rotations
            # For now, return minimal rotation
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            angle = amplitude * 0.1 * np.sin(2 * np.pi * frequency * t)
            rotation = quat_from_axis_angle(axis, angle)
            
            return {idx: rotation for idx in bone_indices}
        
        def idle_sway(t: float, params: Dict) -> Dict[int, np.ndarray]:
            """Gentle idle swaying motion."""
            if not params:
                params = {'amplitude': 0.05, 'frequency': 0.5, 'bone_indices': []}
            
            amplitude = params.get('amplitude', 0.05)
            frequency = params.get('frequency', 0.5)
            bone_indices = params.get('bone_indices', [])
            
            # Combine multiple sine waves for natural motion
            angle_x = amplitude * np.sin(2 * np.pi * frequency * t)
            angle_z = amplitude * 0.7 * np.sin(2 * np.pi * frequency * t * 1.3 + np.pi/3)
            
            # Create combined rotation
            rot_x = quat_from_axis_angle((1.0, 0.0, 0.0), angle_x)
            rot_z = quat_from_axis_angle((0.0, 0.0, 1.0), angle_z)
            
            from ..math import quat_multiply
            combined_rotation = quat_multiply(rot_x, rot_z)
            
            return {idx: combined_rotation for idx in bone_indices}
        
        # Register animations
        self.procedural.register_animation('pendulum', pendulum_swing)
        self.procedural.register_animation('breathing', breathing_motion)
        self.procedural.register_animation('idle_sway', idle_sway)
    
    def play_clip(self, clip: AnimationClip, blend_in: bool = True) -> None:
        """
        Start playing an animation clip.
        
        Args:
            clip: Animation clip to play
            blend_in: Whether to blend from current pose
        """
        if blend_in and self.current_clip is not None:
            # Start blending from current pose
            self.blend_source = self._get_current_bone_rotations()
            self.blend_target = self._sample_clip_at_time(clip, 0.0)
            self.blend_time = 0.0
            self.is_blending = True
        
        self.current_clip = clip
        self.current_time = 0.0
        self.is_playing = True
        self.loop_count = 0
    
    def stop(self) -> None:
        """Stop animation playback."""
        self.is_playing = False
        self.current_clip = None
        self.is_blending = False
    
    def pause(self) -> None:
        """Pause animation playback."""
        self.is_playing = False
    
    def resume(self) -> None:
        """Resume animation playback."""
        if self.current_clip is not None:
            self.is_playing = True
    
    def update(self, dt: float) -> None:
        """
        Update animation state.
        
        Args:
            dt: Delta time in seconds
        """
        if not self.is_playing:
            return
        
        # Update procedural animations
        self.procedural.update(dt)
        
        # Handle blending
        if self.is_blending:
            self.blend_time += dt
            if self.blend_time >= self.blend_duration:
                self.is_blending = False
                self.blend_time = self.blend_duration
        
        # Update clip playback
        if self.current_clip is not None:
            self.current_time += dt * self.playback_speed
            
            # Handle different playback modes
            if self.current_clip.mode == AnimationMode.ONCE:
                if self.current_time >= self.current_clip.duration:
                    self.current_time = self.current_clip.duration
                    self.is_playing = False
            
            elif self.current_clip.mode == AnimationMode.LOOP:
                if self.current_time >= self.current_clip.duration:
                    self.current_time = self.current_time % self.current_clip.duration
                    self.loop_count += 1
            
            elif self.current_clip.mode == AnimationMode.PING_PONG:
                if self.current_time >= self.current_clip.duration:
                    self.current_time = 2 * self.current_clip.duration - self.current_time
                    self.playback_speed *= -1
                    self.loop_count += 1
                elif self.current_time < 0:
                    self.current_time = -self.current_time
                    self.playback_speed *= -1
            
            elif self.current_clip.mode == AnimationMode.HOLD:
                if self.current_time >= self.current_clip.duration:
                    self.current_time = self.current_clip.duration
        
        # Apply animations to skeleton
        self._apply_animations()
    
    def _get_current_bone_rotations(self) -> Dict[int, np.ndarray]:
        """Get current bone rotations from skeleton."""
        return {i: bone.current_quaternion.copy() for i, bone in enumerate(self.skeleton.bones)}
    
    def _sample_clip_at_time(self, clip: AnimationClip, time: float) -> Dict[int, np.ndarray]:
        """Sample animation clip at specific time."""
        if not clip.keyframes:
            return {}
        
        # Clamp time to valid range
        time = max(0.0, min(time, clip.duration))
        
        # Find surrounding keyframes
        prev_frame = None
        next_frame = None
        
        for keyframe in clip.keyframes:
            if keyframe.time <= time:
                prev_frame = keyframe
            elif keyframe.time > time and next_frame is None:
                next_frame = keyframe
                break
        
        # Handle edge cases
        if prev_frame is None:
            return clip.keyframes[0].bone_rotations.copy()
        if next_frame is None:
            return prev_frame.bone_rotations.copy()
        if prev_frame == next_frame:
            return prev_frame.bone_rotations.copy()
        
        # Interpolate between keyframes
        t = (time - prev_frame.time) / (next_frame.time - prev_frame.time)
        result = {}
        
        # Get all bone indices from both frames
        all_bones = set(prev_frame.bone_rotations.keys()) | set(next_frame.bone_rotations.keys())
        
        for bone_idx in all_bones:
            prev_rot = prev_frame.bone_rotations.get(bone_idx, quat_identity())
            next_rot = next_frame.bone_rotations.get(bone_idx, quat_identity())
            result[bone_idx] = quat_slerp(prev_rot, next_rot, t)
        
        return result
    
    def _apply_animations(self) -> None:
        """Apply all active animations to the skeleton."""
        # Start with current skeleton pose or identity
        final_rotations = {}
        
        # Apply keyframe animation
        if self.current_clip is not None:
            clip_rotations = self._sample_clip_at_time(self.current_clip, self.current_time)
            
            if self.is_blending and self.blend_source is not None:
                # Blend between source and target
                blend_factor = min(1.0, self.blend_time / self.blend_duration)
                
                # Smooth blend curve
                blend_factor = 0.5 * (1.0 - np.cos(np.pi * blend_factor))
                
                for bone_idx in clip_rotations:
                    source_rot = self.blend_source.get(bone_idx, quat_identity())
                    target_rot = clip_rotations[bone_idx]
                    final_rotations[bone_idx] = quat_slerp(source_rot, target_rot, blend_factor)
            else:
                final_rotations.update(clip_rotations)
        
        # Apply procedural animations with weights
        for anim_name, weight in self.procedural_weights.items():
            if weight <= 0:
                continue
            
            # Evaluate procedural animation
            # This would need proper parameters based on the animation
            proc_rotations = self.procedural.evaluate(anim_name, {})
            
            # Blend with existing rotations
            for bone_idx, proc_rot in proc_rotations.items():
                if bone_idx in final_rotations:
                    current_rot = final_rotations[bone_idx]
                    final_rotations[bone_idx] = quat_slerp(current_rot, proc_rot, weight)
                else:
                    base_rot = quat_identity()
                    final_rotations[bone_idx] = quat_slerp(base_rot, proc_rot, weight)
        
        # Apply to skeleton
        for bone_idx, rotation in final_rotations.items():
            if bone_idx < len(self.skeleton.bones):
                self.skeleton.bones[bone_idx].current_quaternion = quat_normalize(rotation)
        
        # Mark skeleton as dirty
        self.skeleton._positions_dirty = True
    
    def set_procedural_weight(self, animation_name: str, weight: float) -> None:
        """Set weight for a procedural animation."""
        self.procedural_weights[animation_name] = np.clip(weight, 0.0, 1.0)
    
    def create_simple_rotation_clip(self, name: str, bone_idx: int, 
                                   axis: np.ndarray, max_angle: float, 
                                   duration: float = 2.0) -> AnimationClip:
        """
        Create a simple rotation animation clip.
        
        Args:
            name: Clip name
            bone_idx: Index of bone to animate
            axis: Rotation axis
            max_angle: Maximum rotation angle
            duration: Animation duration
            
        Returns:
            AnimationClip instance
        """
        keyframes = []
        
        # Create keyframes
        for i in range(5):  # 5 keyframes for smooth animation
            t = (i / 4.0) * duration
            angle = max_angle * np.sin(2 * np.pi * t / duration)
            rotation = quat_from_axis_angle(axis, angle)
            
            keyframe = Keyframe(
                time=t,
                bone_rotations={bone_idx: rotation}
            )
            keyframes.append(keyframe)
        
        return AnimationClip(
            name=name,
            duration=duration,
            keyframes=keyframes,
            mode=AnimationMode.LOOP
        )
    
    def get_info(self) -> Dict[str, Any]:
        """Get animation state information for debugging."""
        return {
            'is_playing': self.is_playing,
            'current_time': self.current_time,
            'current_clip': self.current_clip.name if self.current_clip else None,
            'is_blending': self.is_blending,
            'blend_time': self.blend_time,
            'procedural_weights': self.procedural_weights.copy(),
            'loop_count': self.loop_count
        }
