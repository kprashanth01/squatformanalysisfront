import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, List, Dict, Any

class ProcessFrameFront:
    def __init__(self, thresholds: Dict[str, Any] = None, flip_frame: bool = False):
        self.flip_frame = flip_frame
        self.thresholds = thresholds or {}
        
        # Squat analysis state
        self.state = 'S1'  # S1: Standing, S2: Mid-squat, S3: Deep squat
        self.prev_state = 'S1'
        self.rep_count = 0
        self.depth_reached = False
        self.feedback_msgs = []
        
        # Add state stability tracking to prevent false reps
        self.state_counter = 0
        self.min_state_frames = 3  # Reduced from 5 to 3 for better responsiveness
        self.current_state_frames = 0
        self.angle_history = []  # Track recent angles for smoothing
        self.max_history = 5
        
        # MediaPipe setup
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Landmark indices
        self.LEFT_SHOULDER = 11
        self.RIGHT_SHOULDER = 12
        self.LEFT_HIP = 23
        self.RIGHT_HIP = 24
        self.LEFT_KNEE = 25
        self.RIGHT_KNEE = 26
        self.LEFT_ANKLE = 27
        self.RIGHT_ANKLE = 28

    def calculate_angle(self, a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        """Calculate the angle (in degrees) at point b given three points."""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        ba = a - b
        bc = c - b
        
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        return np.degrees(angle)

    def get_landmark_coords(self, landmarks, idx: int, shape: Tuple[int, int]) -> Tuple[int, int]:
        """Convert normalized landmark to pixel coordinates."""
        h, w = shape
        lm = landmarks[idx]
        return int(lm.x * w), int(lm.y * h)

    def process_landmarks(self, landmarks, shape: Tuple[int, int]) -> Dict[str, Any]:
        """Process landmarks and analyze squat form."""
        # Get coordinates
        l_hip = self.get_landmark_coords(landmarks, self.LEFT_HIP, shape)
        r_hip = self.get_landmark_coords(landmarks, self.RIGHT_HIP, shape)
        l_knee = self.get_landmark_coords(landmarks, self.LEFT_KNEE, shape)
        r_knee = self.get_landmark_coords(landmarks, self.RIGHT_KNEE, shape)
        l_ankle = self.get_landmark_coords(landmarks, self.LEFT_ANKLE, shape)
        r_ankle = self.get_landmark_coords(landmarks, self.RIGHT_ANKLE, shape)
        
        # Calculate knee angles
        l_angle = self.calculate_angle(l_hip, l_knee, l_ankle)
        r_angle = self.calculate_angle(r_hip, r_knee, r_ankle)
        avg_knee_angle = (l_angle + r_angle) / 2
        
        # Smooth angle using history to reduce noise
        self.angle_history.append(avg_knee_angle)
        if len(self.angle_history) > self.max_history:
            self.angle_history.pop(0)
        
        # Use smoothed angle for more stable detection
        smoothed_angle = sum(self.angle_history) / len(self.angle_history)
        
        # State machine for squat detection with improved logic
        prev_state = self.state
        
        # Determine new state based on smoothed angle with hysteresis
        new_state = self.state
        if smoothed_angle > 160:  # Lowered from 165 for better detection
            new_state = 'S1'  # Standing
        elif smoothed_angle < 100:  # Raised from 95 for clearer deep squat
            new_state = 'S3'  # Deep squat
        else:
            new_state = 'S2'  # Mid-squat
        
        # Simplified state change logic - less rigid
        if new_state != self.state:
            self.current_state_frames += 1
            # Only need 2-3 consistent frames for state change
            if self.current_state_frames >= self.min_state_frames:
                self.prev_state = self.state
                self.state = new_state
                self.current_state_frames = 0
        else:
            self.current_state_frames = 0
        
        # Rep counting logic - improved conditions
        if (self.prev_state == 'S2' and self.state == 'S1' and 
            self.depth_reached and smoothed_angle > 155):  # Lowered threshold
            self.rep_count += 1
            self.depth_reached = False
        
        # Mark depth reached with more lenient conditions
        if self.state == 'S3' and smoothed_angle < 110:  # More lenient depth requirement
            self.depth_reached = True
        
        # Feedback analysis
        self.feedback_msgs = []
        
        # Check if user didn't go deep enough
        if self.state == 'S1' and prev_state == 'S2' and not self.depth_reached:
            self.feedback_msgs.append("Go Deeper")
        
        # Check for knee valgus (knees caving in)
        if self.state == 'S3':
            knee_dist = abs(l_knee[0] - r_knee[0])
            ankle_dist = abs(l_ankle[0] - r_ankle[0])
            if knee_dist < ankle_dist * 0.95:
                self.feedback_msgs.append("Keep Knees Out")
            
            # Check hip symmetry
            hip_diff = abs(l_hip[1] - r_hip[1])
            if hip_diff > 20:
                self.feedback_msgs.append("Hips Uneven")
        
        return {
            'state': self.state,
            'rep_count': self.rep_count,
            'feedback': self.feedback_msgs,
            'landmarks': {
                'l_hip': l_hip, 'r_hip': r_hip,
                'l_knee': l_knee, 'r_knee': r_knee,
                'l_ankle': l_ankle, 'r_ankle': r_ankle
            },
            'angles': {
                'left_knee': l_angle,
                'right_knee': r_angle,
                'avg_knee': avg_knee_angle
            }
        }

    def draw_overlay(self, frame: np.ndarray, results, analysis: Dict[str, Any]) -> np.ndarray:
        """Draw pose landmarks and analysis overlay on frame."""
        # Draw pose landmarks
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )
        
        # Create overlay box
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 150), (0, 0, 0), -1)
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Display rep count and state
        state_names = {'S1': 'Standing', 'S2': 'Descending', 'S3': 'Bottom'}
        state_name = state_names.get(analysis['state'], analysis['state'])
        
        cv2.putText(frame, f"Reps: {analysis['rep_count']}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"State: {state_name}", (20, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 255, 200), 2)
        
        # Display knee angles
        if 'angles' in analysis:
            cv2.putText(frame, f"Knee Angle: {analysis['angles']['avg_knee']:.1f}°", 
                       (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Display feedback messages
        y = 140
        for msg in analysis['feedback']:
            cv2.putText(frame, msg, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y += 30
        
        return frame

    def process(self, frame: np.ndarray, pose_model) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process a single frame and return annotated frame with analysis."""
        if self.flip_frame:
            frame = cv2.flip(frame, 1)
        
        # Determine if input is BGR or RGB based on the frame format
        # For live camera (BGR input), convert to RGB for MediaPipe
        # For video upload (RGB input), use directly
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            # Assume BGR input from camera, convert to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            is_bgr_input = True
        else:
            # Already RGB
            frame_rgb = frame
            is_bgr_input = False
        
        results = pose_model.process(frame_rgb)
        
        # Use RGB frame for processing and display
        output_frame = frame_rgb.copy()
        
        analysis = {'state': self.state, 'rep_count': self.rep_count, 'feedback': []}
        
        if results.pose_landmarks:
            analysis = self.process_landmarks(results.pose_landmarks.landmark, output_frame.shape[:2])
            output_frame = self.draw_overlay(output_frame, results, analysis)
        
        # Convert back to BGR if input was BGR (for live camera)
        if is_bgr_input:
            output_frame = cv2.cvtColor(output_frame, cv2.COLOR_RGB2BGR)
        
        return output_frame, analysis

    def reset(self):
        """Reset the analyzer state."""
        self.state = 'S1'
        self.prev_state = 'S1'
        self.rep_count = 0
        self.depth_reached = False
        self.feedback_msgs = []
        self.state_counter = 0
        self.current_state_frames = 0
        self.angle_history = []