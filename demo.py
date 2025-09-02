"""
Demo application showcasing the refactored skeleton animation system.

This demonstrates how to use the modular architecture to create
a complete skeleton animation application.
"""

import moderngl
import numpy as np
import time
import math
import logging
import traceback
import sdl3
from typing import Optional
from ink_render import SkeletonRenderer, math as ink_math, skeleton as ink_skeleton

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def create_example_skeleton() -> ink_skeleton.Skeleton:
    """
    Create a simple example skeleton for demonstration.
    
    Returns:
        Example skeleton with a few bones
    """
    skeleton = ink_skeleton.Skeleton()
    
    # Create joints
    root_joint = ink_skeleton.Joint(position=np.array([0.0, 0.0, 0.0], dtype=np.float32))      # Pelvis
    spine_joint = ink_skeleton.Joint(position=np.array([0.0, 50.0, 0.0], dtype=np.float32))     # Lower spine
    neck_joint = ink_skeleton.Joint(position=np.array([0.0, 80.0, 0.0], dtype=np.float32))      # Upper spine
    head_joint = ink_skeleton.Joint(position=np.array([0.0, 100.0, 0.0], dtype=np.float32))     # Head
    
    # Arms
    left_shoulder_joint = ink_skeleton.Joint(position=np.array([-20.0, 75.0, 0.0], dtype=np.float32))
    left_elbow_joint = ink_skeleton.Joint(position=np.array([-40.0, 55.0, 0.0], dtype=np.float32))
    left_hand_joint = ink_skeleton.Joint(position=np.array([-60.0, 35.0, 0.0], dtype=np.float32))
    
    right_shoulder_joint = ink_skeleton.Joint(position=np.array([20.0, 75.0, 0.0], dtype=np.float32))
    right_elbow_joint = ink_skeleton.Joint(position=np.array([40.0, 55.0, 0.0], dtype=np.float32))
    right_hand_joint = ink_skeleton.Joint(position=np.array([60.0, 35.0, 0.0], dtype=np.float32))
    
    # Legs
    left_hip_joint = ink_skeleton.Joint(position=np.array([-15.0, -5.0, 0.0], dtype=np.float32))
    left_knee_joint = ink_skeleton.Joint(position=np.array([-15.0, -35.0, 0.0], dtype=np.float32))
    left_foot_joint = ink_skeleton.Joint(position=np.array([-15.0, -65.0, 0.0], dtype=np.float32))
    
    right_hip_joint = ink_skeleton.Joint(position=np.array([15.0, -5.0, 0.0], dtype=np.float32))
    right_knee_joint = ink_skeleton.Joint(position=np.array([15.0, -35.0, 0.0], dtype=np.float32))
    right_foot_joint = ink_skeleton.Joint(position=np.array([15.0, -65.0, 0.0], dtype=np.float32))
    
    # Add joints to skeleton
    joints = [
        root_joint,           # 0 - Pelvis
        spine_joint,          # 1 - Lower spine
        neck_joint,           # 2 - Upper spine
        head_joint,           # 3 - Head
        left_shoulder_joint,  # 4
        left_elbow_joint,     # 5
        left_hand_joint,      # 6
        right_shoulder_joint, # 7
        right_elbow_joint,    # 8
        right_hand_joint,     # 9
        left_hip_joint,       # 10
        left_knee_joint,      # 11
        left_foot_joint,      # 12
        right_hip_joint,      # 13
        right_knee_joint,     # 14
        right_foot_joint      # 15
    ]
    
    skeleton.joints.extend(joints)
    
    # Create bones with proper lengths and directions
    bones = []
    
    # Helper function to calculate bone properties
    def create_bone_with_properties(name: str, parent_idx: int, child_idx: int):
        parent_pos = joints[parent_idx].position
        child_pos = joints[child_idx].position
        direction = child_pos - parent_pos
        length = np.linalg.norm(direction)
        direction_normalized = direction / length if length > 0 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        
        return ink_skeleton.Bone(
            name=name, 
            parent_joint_idx=parent_idx, 
            child_joint_idx=child_idx,
            length=float(length),
            direction=direction_normalized
        )
    
    bones = [
        # Torso
        create_bone_with_properties("spine", 0, 1),
        create_bone_with_properties("neck", 1, 2),
        create_bone_with_properties("head", 2, 3),
        
        # Left arm
        create_bone_with_properties("left_upper_arm", 1, 4),  # From spine to shoulder
        create_bone_with_properties("left_forearm", 4, 5),
        create_bone_with_properties("left_hand", 5, 6),
        
        # Right arm  
        create_bone_with_properties("right_upper_arm", 1, 7), # From spine to shoulder
        create_bone_with_properties("right_forearm", 7, 8),
        create_bone_with_properties("right_hand", 8, 9),
        
        # Left leg
        create_bone_with_properties("left_thigh", 0, 10),     # From pelvis to hip
        create_bone_with_properties("left_shin", 10, 11),
        create_bone_with_properties("left_foot", 11, 12),
        
        # Right leg
        create_bone_with_properties("right_thigh", 0, 13),    # From pelvis to hip
        create_bone_with_properties("right_shin", 13, 14),
        create_bone_with_properties("right_foot", 14, 15),
    ]
    
    for i, bone in enumerate(bones):
        skeleton.bones.append(bone)
        skeleton.bone_by_child[bone.child_joint_idx] = i
        
        # Update adjacency
        if bone.parent_joint_idx not in skeleton.adjacency:
            skeleton.adjacency[bone.parent_joint_idx] = []
        skeleton.adjacency[bone.parent_joint_idx].append(i)
    
    # Debug: Print adjacency list to understand bone connections
    print("Debug: Skeleton adjacency list:")
    for joint_idx, bone_indices in skeleton.adjacency.items():
        print(f"  Joint {joint_idx} has bones: {bone_indices}")
        for bone_idx in bone_indices:
            bone = skeleton.bones[bone_idx]
            print(f"    Bone {bone_idx} ({bone.name}): {bone.parent_joint_idx} -> {bone.child_joint_idx}")
    print("")
    
    return skeleton


def create_procedural_animation(skeleton: ink_skeleton.Skeleton, time_value: float):
    """
    Create simple procedural animation for demonstration.
    
    Args:
        skeleton: Skeleton to animate
        time_value: Current animation time
    """
    # Simple procedural animation - wave motion in arms
    arm_angle = math.sin(time_value * 2.0) * 0.5
    
    # Find arm bones and apply rotation
    for bone in skeleton.bones:
        if "left_upper_arm" in bone.name:
            # Left arm rotation
            bone.current_quaternion = ink_math.quat_from_axis_angle(
                np.array([0, 0, 1], dtype=np.float32), arm_angle
            )
        elif "right_upper_arm" in bone.name:
            # Right arm rotation (opposite phase)
            right_arm_angle = math.sin(time_value * 2.0 + math.pi) * 0.5
            bone.current_quaternion = ink_math.quat_from_axis_angle(
                np.array([0, 0, 1], dtype=np.float32), right_arm_angle
            )
        elif "left_forearm" in bone.name:
            # Left forearm rotation
            forearm_angle = math.sin(time_value * 3.0) * 0.3
            bone.current_quaternion = ink_math.quat_from_axis_angle(
                np.array([0, 0, 1], dtype=np.float32), forearm_angle
            )
        elif "right_forearm" in bone.name:
            # Right forearm rotation (opposite phase)
            right_forearm_angle = math.sin(time_value * 3.0 + math.pi) * 0.3
            bone.current_quaternion = ink_math.quat_from_axis_angle(
                np.array([0, 0, 1], dtype=np.float32), right_forearm_angle
            )


class SkeletonAnimationDemo:
    """
    Complete skeleton animation demo application.
    
    Demonstrates the full modular architecture with OpenGL rendering,
    skeleton animation, and user interaction.
    """
    
    def __init__(self, width: int = 1200, height: int = 800):
        """
        Initialize demo application.
        
        Args:
            width: Window width
            height: Window height
        """
        self.width = width
        self.height = height
        self.running = True
        
        # Core components
        self.window = None
        self.gl_context_sdl = None
        self.gl_context = None
        self.renderer: Optional[SkeletonRenderer] = None
        self.skeleton: Optional[ink_skeleton.Skeleton] = None
        
        # Timing
        self.last_time = time.time()
        self.animation_time = 0.0
        
        # Input state
        self.mouse_x = 0
        self.mouse_y = 0
        self.mouse_pressed = False
        self.keys_pressed = set()
    
    def initialize(self) -> bool:
        """
        Initialize the demo application.
        
        Returns:
            True if initialization succeeded
        """
        
        # Initialize window and OpenGL context
        if not self._init_window():
            return False
        
        # Create renderer
        self.renderer = SkeletonRenderer(self.width, self.height)
        
        # Initialize renderer with OpenGL context
        if self.gl_context:
            self.renderer.initialize(self.gl_context)
        
        # Create example skeleton
        self.skeleton = create_example_skeleton()
        self.renderer.set_skeleton(self.skeleton)
        
        print("Demo initialized successfully!")
        print("Controls:")
        print("  - Mouse drag: Rotate camera")
        print("  - Mouse wheel: Zoom")
        print("  - Click: Select bones/joints")
        print("  - SPACE: Toggle animation play/pause")
        print("  - R: Reset animation")
        print("  - W: Toggle wireframe mode")
        print("  - ESC: Exit")
        print("  - UI panels: Control animation and display")
        
        return True
            

    
    def _init_window(self) -> bool:
        """Initialize window and OpenGL context."""
        
        # Initialize SDL3
        if not sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO):  # type: ignore
            print("SDL_Init failed")
            return False
        
        # Set GL attributes
        try:
            sdl3.SDL_GL_SetAttribute(sdl3.SDL_GL_CONTEXT_MAJOR_VERSION, 3)  # type: ignore
            sdl3.SDL_GL_SetAttribute(sdl3.SDL_GL_CONTEXT_MINOR_VERSION, 3)  # type: ignore
            sdl3.SDL_GL_SetAttribute(sdl3.SDL_GL_CONTEXT_PROFILE_MASK, sdl3.SDL_GL_CONTEXT_PROFILE_CORE)  # type: ignore
            sdl3.SDL_GL_SetAttribute(sdl3.SDL_GL_DOUBLEBUFFER, 1)  # type: ignore
            sdl3.SDL_GL_SetAttribute(sdl3.SDL_GL_DEPTH_SIZE, 24)  # type: ignore
        except Exception as e:
            print(f"Warning: Could not set GL attributes: {e}")
        
        # Create window
        window_title = b"Skeleton Animation Demo"
        self.window = sdl3.SDL_CreateWindow(  # type: ignore
            window_title,  # type: ignore
            int(self.width), int(self.height),  # type: ignore
            sdl3.SDL_WINDOW_OPENGL | sdl3.SDL_WINDOW_RESIZABLE  # type: ignore
        )
        
        if not self.window:
            print("SDL_CreateWindow failed")
            sdl3.SDL_Quit()  # type: ignore
            return False
        
        # Create OpenGL context
        self.gl_context_sdl = sdl3.SDL_GL_CreateContext(self.window)  # type: ignore
        if not self.gl_context_sdl:
            print("SDL_GL_CreateContext failed")
            sdl3.SDL_DestroyWindow(self.window)  # type: ignore
            sdl3.SDL_Quit()  # type: ignore
            return False
        
        # Enable VSync
        sdl3.SDL_GL_SetSwapInterval(1)  # type: ignore
        
        # Create ModernGL context
        self.gl_context = moderngl.create_context()
        
        print(f"Created SDL3 window {self.width}x{self.height} with OpenGL context")
        return True
    
    def run(self):
        """Run the main application loop."""
        try:
            if not self.initialize():
                return
        except Exception as e:
            logging.exception(f"Failed to initialize demo: {e}")
            print(f"\nFull traceback:")
            traceback.print_exc()
            return
        
        print("Starting demo main loop...")
        
        # Main loop
        frame_count = 0
        start_time = time.time()
        
        try:
            while self.running:
                current_time = time.time()
                delta_time = current_time - self.last_time
                self.last_time = current_time
                self.animation_time += delta_time
                
                # Process events
                self._process_events()
                
                # Update animation (disabled for now)
                # if self.skeleton:
                #     create_procedural_animation(self.skeleton, self.animation_time)
                #     # Force skeleton to recalculate positions after animation
                #     self.skeleton._positions_dirty = True
                
                # Update renderer
                if self.renderer:
                    self.renderer.update(delta_time)
                
                # Render frame
                self._render()
                
                frame_count += 1
                
                # Print progress occasionally
                if frame_count % 300 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"Frame {frame_count}, FPS: {fps:.1f}, Animation time: {self.animation_time:.1f}s")
                

        
        except KeyboardInterrupt:
            logging.info("Demo interrupted by user")
        
        except Exception as e:
            logging.exception(f"Demo error: {e}")
            print(f"\nFull traceback:")
            traceback.print_exc()
            raise  # Re-raise the exception for debugging
        
        finally:
            self.cleanup()
    
    def _process_events(self):
        """Process input events."""
        # Process SDL3 events
        event = sdl3.SDL_Event()  # type: ignore
        while sdl3.SDL_PollEvent(event):  # type: ignore
            if event.type == sdl3.SDL_EVENT_QUIT:  # type: ignore
                self.running = False
                
            elif event.type == sdl3.SDL_EVENT_KEY_DOWN:  # type: ignore
                try:
                    scancode = event.key.scancode  # type: ignore
                    if scancode == sdl3.SDL_SCANCODE_ESCAPE:  # type: ignore
                        self.running = False
                    elif scancode == sdl3.SDL_SCANCODE_SPACE:  # type: ignore
                        # Toggle animation
                        if self.renderer:
                            self.renderer.animation_playing = not self.renderer.animation_playing
                            print(f"Animation {'playing' if self.renderer.animation_playing else 'paused'}")
                    elif scancode == sdl3.SDL_SCANCODE_R:  # type: ignore
                        # Reset animation
                        if self.renderer:
                            self.renderer.animation_time = 0.0
                            print("Animation reset")
                    elif scancode == sdl3.SDL_SCANCODE_W:  # type: ignore
                        # Toggle wireframe
                        if self.renderer:
                            self.renderer.wireframe_mode = not self.renderer.wireframe_mode
                            print(f"Wireframe mode: {'on' if self.renderer.wireframe_mode else 'off'}")
                except Exception as e:
                    logging.exception(f"Key event error: {e}")
                    traceback.print_exc()
                    
            elif event.type == sdl3.SDL_EVENT_MOUSE_BUTTON_DOWN:  # type: ignore
                try:
                    mx = event.button.x  # type: ignore
                    my = event.button.y  # type: ignore
                    button = event.button.button  # type: ignore  # Get which button was pressed
                    
                    if self.renderer:
                        self.renderer.handle_mouse_input(mx, my, True, True, button)
                        
                except Exception as e:
                    logging.exception(f"Mouse button event error: {e}")
                    traceback.print_exc()
                    
            elif event.type == sdl3.SDL_EVENT_MOUSE_BUTTON_UP:  # type: ignore
                try:
                    mx = event.button.x  # type: ignore
                    my = event.button.y  # type: ignore
                    button = event.button.button  # type: ignore  # Get which button was released
                    
                    if self.renderer:
                        self.renderer.handle_mouse_input(mx, my, False, False, button)
                        
                except Exception as e:
                    logging.exception(f"Mouse button event error: {e}")
                    traceback.print_exc()
                    
            elif event.type == sdl3.SDL_EVENT_MOUSE_MOTION:  # type: ignore
                try:
                    dx = event.motion.xrel  # type: ignore
                    dy = event.motion.yrel  # type: ignore
                    
                    if self.renderer:
                        # Check if any mouse button is pressed
                        mouse_state = sdl3.SDL_GetMouseState(None, None)  # type: ignore
                        left_pressed = bool(mouse_state & sdl3.SDL_BUTTON_LMASK)  # type: ignore
                        right_pressed = bool(mouse_state & sdl3.SDL_BUTTON_RMASK)  # type: ignore
                        any_pressed = left_pressed or right_pressed
                        self.renderer.handle_mouse_motion(dx, dy, any_pressed)
                        
                except Exception as e:
                    logging.exception(f"Mouse motion event error: {e}")
                    traceback.print_exc()
                    
            elif event.type == sdl3.SDL_EVENT_MOUSE_WHEEL:  # type: ignore
                try:
                    wheel_y = event.wheel.y  # type: ignore
                    
                    if self.renderer:
                        self.renderer.handle_mouse_wheel(wheel_y)
                        
                except Exception as e:
                    print(f"Mouse wheel event error: {e}")
                    
            elif event.type == sdl3.SDL_EVENT_WINDOW_RESIZED:  # type: ignore
                try:
                    new_width = event.window.data1  # type: ignore
                    new_height = event.window.data2  # type: ignore
                    
                    self.width = new_width
                    self.height = new_height
                    
                    if self.renderer:
                        self.renderer.resize(new_width, new_height)
                        
                    print(f"Window resized to {new_width}x{new_height}")
                    
                except Exception as e:
                    print(f"Window resize event error: {e}")
    
    def _render(self):
        """Render a frame."""
        if not self.renderer:
            return
        
        # Render the scene
        self.renderer.render()            
        # Swap buffers
        sdl3.SDL_GL_SwapWindow(self.window)  # type: ignore
            

    
    def cleanup(self):
        """Cleanup resources."""
        print("Cleaning up demo...")
        
        if self.renderer:
            self.renderer.cleanup()
        
        
        if self.gl_context_sdl:
            try:
                sdl3.SDL_GL_DestroyContext(self.gl_context_sdl)  # type: ignore
            except AttributeError:
                # Different pysdl3 version might have different function names
                pass
        if self.window:
            sdl3.SDL_DestroyWindow(self.window)  # type: ignore
        sdl3.SDL_Quit()  # type: ignore
        
        print("Demo cleanup complete")


def main():
    """Main entry point."""
    print("Skeleton Animation Demo")
    print("======================")
    print()
    print("This demo showcases the refactored modular architecture:")
    print("- Math module: 3D transformations and quaternions")
    print("- Skeleton module: Bone hierarchy and kinematics")
    print("- Graphics module: OpenGL rendering and shaders")
    print("- Interaction module: Camera, picking, manipulation, and UI")
    print("- Renderer: Integration of all modules")
    print()
    
    # Create and run demo
    demo = SkeletonAnimationDemo()
    demo.run()


if __name__ == "__main__":
    main()
