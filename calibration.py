import cv2
import numpy as np

def nothing(x):
    pass

def main():
    cap = cv2.VideoCapture(0)
    
    # Create a window
    cv2.namedWindow('Calibration')
    
    # Create trackbars for color change
    # Hue is from 0-179 for Opencv
    cv2.createTrackbar('HMin', 'Calibration', 0, 179, nothing)
    cv2.createTrackbar('SMin', 'Calibration', 0, 255, nothing)
    cv2.createTrackbar('VMin', 'Calibration', 0, 255, nothing)
    cv2.createTrackbar('HMax', 'Calibration', 179, 179, nothing)
    cv2.createTrackbar('SMax', 'Calibration', 255, 255, nothing)
    cv2.createTrackbar('VMax', 'Calibration', 255, 255, nothing)

    # Set default value for Max HSV trackbars
    cv2.setTrackbarPos('HMax', 'Calibration', 179)
    cv2.setTrackbarPos('SMax', 'Calibration', 255)
    cv2.setTrackbarPos('VMax', 'Calibration', 255)

    # Initialize to some reasonable skin tone defaults (can be adjusted)
    cv2.setTrackbarPos('HMin', 'Calibration', 0)
    cv2.setTrackbarPos('SMin', 'Calibration', 20)
    cv2.setTrackbarPos('VMin', 'Calibration', 70)
    cv2.setTrackbarPos('HMax', 'Calibration', 20)

    print("Adjust trackbars to isolate your hand. Press 'q' to quit and save values.")

    while(1):
        ret, frame = cap.read()
        if not ret:
            break

        # Flip the frame horizontally for intuitive interaction
        frame = cv2.flip(frame, 1)
        
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Get current positions of all trackbars
        hMin = cv2.getTrackbarPos('HMin', 'Calibration')
        sMin = cv2.getTrackbarPos('SMin', 'Calibration')
        vMin = cv2.getTrackbarPos('VMin', 'Calibration')
        hMax = cv2.getTrackbarPos('HMax', 'Calibration')
        sMax = cv2.getTrackbarPos('SMax', 'Calibration')
        vMax = cv2.getTrackbarPos('VMax', 'Calibration')

        # Set minimum and maximum HSV values to display
        lower = np.array([hMin, sMin, vMin])
        upper = np.array([hMax, sMax, vMax])

        # Create HSV Image and threshold into a range
        mask = cv2.inRange(hsv, lower, upper)
        
        # Bitwise-AND mask and original image
        result = cv2.bitwise_and(frame, frame, mask=mask)

        # Display the resulting frame
        cv2.imshow('Calibration', result)
        cv2.imshow('Original', frame)
        cv2.imshow('Mask', mask)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            print(f"Calibration Complete.")
            print(f"Lower: {lower}")
            print(f"Upper: {upper}")
            # Save to a file
            np.save('hsv_val.npy', [lower, upper])
            print("Values saved to hsv_val.npy")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
