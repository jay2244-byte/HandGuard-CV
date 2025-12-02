import cv2
import numpy as np

class HandTracker:
    def __init__(self, hsv_lower=None, hsv_upper=None):
        # Default skin tone values if none provided (generic approximation)
        if hsv_lower is None:
            self.lower = np.array([0, 20, 70])
        else:
            self.lower = hsv_lower
            
        if hsv_upper is None:
            self.upper = np.array([20, 255, 255])
        else:
            self.upper = hsv_upper

    def find_hand(self, frame):
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask
        mask = cv2.inRange(hsv, self.lower, self.upper)
        
        # Morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        hand_contour = None
        max_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area:
                max_area = area
                hand_contour = contour
                
        if hand_contour is not None and max_area > 1000: # Filter small noise
            return hand_contour, mask
        
        return None, mask

    def get_hand_position(self, contour):
        if contour is None:
            return None
        
        # Convex Hull
        hull = cv2.convexHull(contour)
        
        # Find extreme top point (fingertip approximation)
        # This assumes the hand enters from bottom and fingers point up
        topmost = tuple(contour[contour[:,:,1].argmin()][0])
        
        # Centroid
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            centroid = (cX, cY)
        else:
            centroid = topmost # Fallback
            
        return topmost, centroid, hull
