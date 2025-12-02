# Hand Tracking Danger Zone POC

A real-time computer vision prototype that tracks your hand and warns you when you enter a "Danger Zone". Built with OpenCV and Python using classical computer vision techniques (HSV color segmentation).

## Features
- **Real-time Hand Tracking**: Uses HSV color thresholding and convex hull.
- **Dynamic State System**: SAFE (Green) -> WARNING (Yellow) -> DANGER (Red).
- **Visual Feedback**: On-screen overlay and distance-based alerts.
- **Calibration Tool**: Custom tuner for different skin tones and lighting conditions.

## Prerequisites
- Python 3.7+
- A webcam

## Setup

1.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Calibration (Important!)
Lighting conditions vary, so you must calibrate the tracker for your skin tone first.

1.  Run the calibration tool:
    ```bash
    python calibration.py
    ```
2.  Adjust the **HMin/HMax**, **SMin/SMax**, and **VMin/VMax** trackbars.
3.  **Goal**: Make your hand white and the background black in the "Mask" window.
4.  Press **'q'** to save and exit. (Values are saved to `hsv_val.npy`)

### 2. Run the App
Start the main application:

```bash
python main.py
```

- **Safe Zone**: Hand is far from the target.
- **Warning Zone**: Hand is approaching.
- **Danger Zone**: Hand is touching or very close to the target.

Press **'q'** to quit.
