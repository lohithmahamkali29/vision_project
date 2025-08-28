# Setup Instructions for Camera and OpenCV Project

This document provides step-by-step setup instructions for running the
camera feed processing project with OpenCV, including both **Windows CPU
setup** and **NVIDIA GPU setup**.

------------------------------------------------------------------------

## 1. Camera Setup

### Why do we need an IP address?

The camera is accessed over the local network. The **IP address**
uniquely identifies the camera so that your program can receive its
video feed. Without it, OpenCV won't know where to fetch the stream
from.

### Steps:

1.  Connect the camera to your local Wi-Fi or Ethernet.
2.  Open the camera's configuration page or app to find its **IP
    address** (e.g., `192.168.1.100`).
3.  Use this IP in your OpenCV program to fetch the video stream.

Example camera stream URL:

``` python
url = "http://<camera-ip>/video"
```

------------------------------------------------------------------------

## 2. Installing Python and Libraries

### Windows (CPU only)

1.  Install [Python 3.10+](https://www.python.org/downloads/).

2.  Create a virtual environment:

    ``` powershell
    python -m venv venv
    venv\Scripts\activate
    ```

3.  Install dependencies:

    ``` powershell
    pip install opencv-python numpy
    ```

### Windows (with NVIDIA GPU support - OpenCV + CUDA)

1.  Install Python 3.10+.

2.  Install CUDA Toolkit (matching your GPU driver).

3.  Install cuDNN (for deep learning compatibility if needed).

4.  Install OpenCV with CUDA (build or use precompiled wheels):

    ``` powershell
    pip install opencv-contrib-python
    ```

------------------------------------------------------------------------

## 3. Running a Sample Program

Test if the camera is working by running the following:

``` python
import cv2

# Replace <camera-ip> with your actual IP address
url = "http://<camera-ip>/video"
cap = cv2.VideoCapture(url)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Resize to fit laptop screen (e.g., 1366x768)
    resized = cv2.resize(hsv, (1366, 768))

    cv2.imshow("Camera Feed (HSV)", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

Press **Q** to quit the window.

------------------------------------------------------------------------

## 4. Copying Required Libraries

If you plan to run this on another system: 1. Copy the
`requirements.txt` file from your project:
`powershell    pip freeze > requirements.txt` 2. On the target machine,
install all dependencies:
`powershell    pip install -r requirements.txt`

------------------------------------------------------------------------

## 5. Troubleshooting

-   If the camera doesn't open, check the **IP address** and ensure the
    camera and laptop are on the same network.
-   If you see `Could not find cv2`, make sure you installed
    `opencv-python`.
-   For GPU acceleration, verify that **CUDA + cuDNN** versions match
    your installed drivers.

------------------------------------------------------------------------

## ✅ Summary

-   Set up the camera (IP address is required for access).
-   Install Python + OpenCV.
-   Run the sample script.
-   Resize frames to laptop screen resolution for better visualization.
-   Export dependencies with `requirements.txt`.
