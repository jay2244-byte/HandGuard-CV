import cv2
import numpy as np
import os
from hand_tracker import HandTracker

def main():
    # Load HSV values if they exist
    if os.path.exists('hsv_val.npy'):
        try:
            hsv_vals = np.load('hsv_val.npy', allow_pickle=True)
            lower_hsv = hsv_vals[0]
            upper_hsv = hsv_vals[1]
            print(f"Loaded HSV values: \nLower: {lower_hsv}\nUpper: {upper_hsv}")
            tracker = HandTracker(hsv_lower=lower_hsv, hsv_upper=upper_hsv)
        except Exception as e:
            print(f"Error loading HSV values: {e}. Using defaults.")
            tracker = HandTracker()
    else:
        print("No calibration file found. Using default skin tone values.")
        print("Run 'calibration.py' to tune for your environment.")
        tracker = HandTracker()

    cap = cv2.VideoCapture(0)
    
    # Virtual Object (Circle)
    # Position will be relative to frame size
    obj_center = (100, 100) # Placeholder, will update in loop
    obj_radius = 50
    
    # Distance thresholds
    WARNING_DIST = 150
    DANGER_DIST = 50 + obj_radius # Touch or close

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        
        # Update object position to be in the center-right of screen
        obj_center = (int(width * 0.75), int(height * 0.5))
        
        # Track hand
        hand_contour, mask = tracker.find_hand(frame)
        topmost, centroid, hull = tracker.get_hand_position(hand_contour)
        
        state = "SAFE"
        color = (0, 255, 0) # Green
        dist = 9999
        
        if centroid is not None:
            # Calculate distance from hand centroid (or topmost) to object center
            # Using topmost (fingertip) is usually better for "touching" logic
            fx, fy = topmost
            ox, oy = obj_center
            dist = np.sqrt((fx - ox)**2 + (fy - oy)**2)
            
            # State Logic
            if dist < DANGER_DIST:
                state = "DANGER"
                color = (0, 0, 255) # Red
            elif dist < WARNING_DIST:
                state = "WARNING"
                color = (0, 255, 255) # Yellow
            else:
                state = "SAFE"
                color = (0, 255, 0) # Green
                
            # Draw Hand
            cv2.drawContours(frame, [hull], -1, (0, 255, 255), 2)
            cv2.circle(frame, topmost, 8, (255, 0, 255), -1) # Fingertip
            cv2.circle(frame, centroid, 5, (255, 0, 0), -1) # Centroid
            
            # Draw line to object
            cv2.line(frame, topmost, obj_center, color, 2)

        # Draw Virtual Object
        cv2.circle(frame, obj_center, obj_radius, (255, 255, 255), 2)
        cv2.circle(frame, obj_center, int(obj_radius * 0.8), color, -1)
        
        # Draw UI Overlay
        cv2.putText(frame, f"State: {state}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        if state == "DANGER":
            cv2.putText(frame, "DANGER DANGER", (width//2 - 200, height//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
            
        # Show small mask in corner
        mask_small = cv2.resize(mask, (width//4, height//4))
        mask_color = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
        frame[height-mask_small.shape[0]:height, 0:mask_small.shape[1]] = mask_color

        cv2.imshow('Hand Tracking Danger Zone', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
