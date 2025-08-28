# from MvImport.MvCameraControl_class import *
# import cv2
# import numpy as np

# def open_camera():
#     deviceList = MV_CC_DEVICE_INFO_LIST()
#     MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, deviceList)

#     if deviceList.nDeviceNum == 0:
#         print("No camera found")
#         return None

#     cam = MvCamera()
#     stDeviceList = cast(deviceList.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
#     cam.MV_CC_CreateHandle(stDeviceList)
#     cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)

#     # Start grabbing
#     cam.MV_CC_StartGrabbing()
#     return cam

# def capture_frame(cam):
#     data_buf = (c_ubyte * (1920 * 1080 * 3))()   # adjust resolution
#     stFrameInfo = MV_FRAME_OUT_INFO_EX()
#     ret = cam.MV_CC_GetOneFrameTimeout(data_buf, len(data_buf), stFrameInfo, 1000)

#     if ret == 0:
#         img = np.asarray(data_buf).reshape((stFrameInfo.nHeight, stFrameInfo.nWidth, 3))
#         return img
#     else:
#         return None

# if __name__ == "__main__":
#     cam = open_camera()
#     if cam:
#         img = capture_frame(cam)
#         if img is not None:
#             cv2.imwrite("captured_images/frame.jpg", img)
#             cv2.imshow("Captured", img)
#             cv2.waitKey(0)
#         cam.MV_CC_StopGrabbing()
#         cam.MV_CC_CloseDevice()
#         cam.MV_CC_DestroyHandle()
from MvImport.MvCameraControl_class import *
import cv2
import numpy as np
from ctypes import *
from ultralytics import YOLO
import os
from datetime import datetime

# ---------------------------
# 1️⃣ Open Camera
# ---------------------------
def open_camera():
    deviceList = MV_CC_DEVICE_INFO_LIST()
    MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, deviceList)

    if deviceList.nDeviceNum == 0:
        print("[ERROR] No camera found")
        return None

    print(f"[INFO] {deviceList.nDeviceNum} camera(s) found")
    cam = MvCamera()
    stDeviceList = cast(deviceList.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
    cam.MV_CC_CreateHandle(stDeviceList)
    cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)

    # Set resolution and pixel format
    cam.MV_CC_SetIntValue("Width", 2048)
    cam.MV_CC_SetIntValue("Height", 1536)
    cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BGR8_Packed)
    cam.MV_CC_StartGrabbing()
    return cam

# ---------------------------
# 2️⃣ Capture Frame
# ---------------------------
def capture_frame(cam):
    data_buf = (c_ubyte * (2048 * 1536 * 3))()
    stFrameInfo = MV_FRAME_OUT_INFO_EX()
    ret = cam.MV_CC_GetOneFrameTimeout(data_buf, len(data_buf), stFrameInfo, 1000)

    if ret == 0:
        img = np.asarray(data_buf, dtype=np.uint8)[:stFrameInfo.nWidth * stFrameInfo.nHeight * 3]
        img = img.reshape((stFrameInfo.nHeight, stFrameInfo.nWidth, 3))
        return img
    else:
        return None

# ---------------------------
# 3️⃣ Main Loop with YOLO
# ---------------------------
if __name__ == "__main__":
    cam = open_camera()
    if cam:
        # Load YOLOv8 pre-trained model
        model = YOLO("yolov8n.pt")  # small, fast model

        # Create folder to save frames with detections
        save_dir = "detected_frames"
        os.makedirs(save_dir, exist_ok=True)

        while True:
            frame = capture_frame(cam)
            if frame is None:
                continue

            # Run detection
            results = model(frame)
            annotated_frame = results[0].plot()

            # Save frame if any object is detected
            if len(results[0].boxes) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_path = os.path.join(save_dir, f"detection_{timestamp}.jpg")
                cv2.imwrite(save_path, annotated_frame)
                print(f"[INFO] Saved detected frame: {save_path}")

            # Resize to fit screen
            screen_res = 1366, 768
            scale_width = screen_res[0] / annotated_frame.shape[1]
            scale_height = screen_res[1] / annotated_frame.shape[0]
            scale = min(scale_width, scale_height)
            window_width = int(annotated_frame.shape[1] * scale)
            window_height = int(annotated_frame.shape[0] * scale)
            resized_img = cv2.resize(annotated_frame, (window_width, window_height))

            # Show annotated frame
            cv2.namedWindow("Hikrobot YOLO Detection", cv2.WINDOW_NORMAL)
            cv2.imshow("Hikrobot YOLO Detection", resized_img)

            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cam.MV_CC_StopGrabbing()
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        cv2.destroyAllWindows()
