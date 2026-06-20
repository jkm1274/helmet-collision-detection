import os
import cv2
import torch
import pandas

def main():
    """
    Script for checking dimensions of bounding boxes in video training set
    """
    
    path_to_root = '../../'

    # Set frame stride
    frame_stride = 20
    
    # Get all train videos
    path_to_train = path_to_root + 'data/train/'
    all_train_vid = os.listdir(path_to_train)

    # Load YOLOv5 model
    path = 'ultralytics/yolov5'
    model = torch.hub.load(
        path, 'custom', 
        path=path_to_root + 'results/yolov5_model/train/exp/weights/best.pt', 
        force_reload=True)

    max_xdim_running = 0
    max_ydim_running = 0
    for idx, vid in enumerate(all_train_vid):
        vidcap = cv2.VideoCapture(path_to_train + vid)
        num_frames = vidcap.get(cv2.CAP_PROP_FRAME_COUNT)

        fnum = 0
        success, image = vidcap.read()
        while success:
            print(f'Vid {idx+1} of {len(all_train_vid)}')
            print(f'Frame num: {fnum} of {int(num_frames)}')
            print('---------------------------------------')
            print(f'Max xdim: {max_xdim_running}')
            print(f'Max ydim: {max_ydim_running}')
            print('---------------------------------------')
            
            # Get result from YOLOv5
            results = model(image)
            dframe = results.pandas().xyxy[0]

            # Find max value in dataframe
            dframe['xdim'] = dframe['xmax'] - dframe['xmin']
            dframe['ydim'] = dframe['ymax'] - dframe['ymin']
            max_xdim = dframe['xdim'].max()
            max_ydim = dframe['ydim'].max()

            # Compared to stored xdim max
            if max_xdim > max_xdim_running:
                max_xdim_running = max_xdim

            # Compared to stored ydim max
            if max_ydim > max_ydim_running:
                max_ydim_running = max_ydim

            # Next frame
            fnum += frame_stride
            vidcap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
            success, image = vidcap.read()


if __name__ == "__main__":
    main()