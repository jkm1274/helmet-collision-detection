import torch
import pandas
import cv2

def model_test(path_to_root, video_path, frame_num, window_depth=9):
    # Loads a test frame from a video and runs the YOLOv5 model on it to detect
    # helmets
    path = 'ultralytics/yolov5'
    model = torch.hub.load(
        path, 'custom',
        path=path_to_root + 'results/yolov5_model/train/exp/weights/best.pt',
        force_reload=True)

    half_wdepth = int(window_depth / 2)
    vidcap = cv2.VideoCapture(video_path)
    vidcap.set(cv2.CAP_PROP_POS_FRAMES, frame_num - 1 - half_wdepth)
    _, image = vidcap.read()

    results = model(image)

    dataframe = results.pandas().xyxy[0]
    return dataframe
