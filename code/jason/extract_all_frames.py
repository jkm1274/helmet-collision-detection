import torch
import pandas
import cv2


def get_img_frames_df(model, video_path):
    # Loads a test frame from a video and runs the YOLOv5 model on it to detect
    # helmets
    s = '../../data/videos/'
    len_s = len(s)
    video_path = s + video_path
    vidcap = cv2.VideoCapture(video_path)
    success, image = vidcap.read()
    count = 1
    dataframe = None
    while success:
        # save frame as JPEG file.
        # cv2.imwrite(video_path[:-4] + "_frame%d.jpg" % count, image)

        results = model(image)
        results = results.pandas().xyxy[0]
        # print(results)
        results.insert(
            0, "img_name", video_path[len_s:-4] + "_frame%d" % count)
        if dataframe is None:
            dataframe = results
        else:
            dataframe.append(results)

        success, image = vidcap.read()
        count += 1

    return dataframe
