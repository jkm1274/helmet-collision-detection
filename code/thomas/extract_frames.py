import cv2
import matplotlib.pyplot as plt
import numpy as np
from model_test import model_test
from math import ceil


def get_frame_window(path, frame_num, bbox_dframe, fixed_size=True,
                     pad_width=10, img_tot_size=(90, 90), window_depth=9):
    """ 
    Creates a window of frames given a video, frame number, and bounding box
    coordinates

    Args:
        path (str): path to video file
        frame_num (int): frame number of video to act as center of window
        bbox_dframe (dataframe): dataframe containing bounding boxes for all 
            players
        fixed_size (bool): determines if output windows will all have the
            same, fixed image dimensions, irrespective of bounding box size
        pad_width (int): padding width around the bounding box; only relevant
            if fixed_size==False
        img_tot_size (tuple[int]): image size after adding padding; only 
            relevant if fixed_size==True 
        window_depth (int): number of cropped frames to be used as the input
            to the 3D CNN

    Returns:
        A list of ndarrays. ndarrays have dimensions:
        window_depth x (dimensions of bounding box with added padding) x 3
    """
    # Create videocapture and start on beginning frame of window
    vidcap = cv2.VideoCapture(path)
    half_wdepth = int(window_depth / 2)
    vidcap.set(cv2.CAP_PROP_POS_FRAMES, frame_num - 1 - half_wdepth)

    # Raise exception if window is incompatible dimension
    if window_depth % 2 == 0:
        raise RuntimeError("Window must be of odd depth")

    # Raise exception if window will go past beginning or end of video
    frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    if (frame_num < half_wdepth) or (frame_num > frame_count - half_wdepth):
        raise RuntimeError("Frame number is out of bounds/overlaps with " +
                           "beginning/end of video")

    # Get dimensions of video
    vid_width = vidcap.get(cv2.CAP_PROP_FRAME_WIDTH)
    vid_height = vidcap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    # Iterate through helmet bounding boxes in bbox_dframe
    list_windows = []
    for _, row in bbox_dframe.iterrows():
        # Values in dataframe are floats, so cast them to ints
        xmin = int(row.xmin)
        ymin = int(row.ymin)
        xmax = int(row.xmax)
        ymax = int(row.ymax)

        bbox_width = xmax - xmin
        bbox_height = ymax - ymin

        if fixed_size:  # If using fixed-size window
            # Iterate through frames in window and add to array
            window_array = np.zeros((window_depth,
                                    img_tot_size[0], img_tot_size[1], 3))
            for i in range(window_depth):
                # Get image from video
                _, image = vidcap.read()

                # Padding to add to x and y to maintain constant dimensions
                pad_y = (img_tot_size[0] - bbox_height) / 2
                pad_x = (img_tot_size[1] - bbox_width) / 2

                # Adjusting ymin, ymax, xmin, xmax with padding
                ymin_pad = ceil(ymin - pad_y)
                ymax_pad = ceil(ymax + pad_y)
                xmin_pad = ceil(xmin - pad_x)
                xmax_pad = ceil(xmax + pad_x)

                # Edge cases if padded y dimensions overhang edges of image
                if ymin_pad < 0:
                    ymax_pad += abs(ymin_pad)
                    ymin_pad = 0
                elif ymax_pad > vid_height:
                    ymin_pad -= ymax_pad - vid_height
                    ymax_pad = vid_height

                # Edge cases if padded x dimensions overhang edges of image
                if xmin_pad < 0:
                    xmax_pad += abs(xmin_pad)
                    xmin_pad = 0
                elif xmax_pad > vid_width:
                    xmin_pad -= xmax_pad - vid_width
                    xmax_pad = vid_width

                window_array[i, :, :, :] = image[ymin_pad:ymax_pad,
                                                 xmin_pad:xmax_pad, :]

            list_windows.append(window_array)
        else:  # If window is variable size, and using constant padding
            # Iterate through frames in window and add to array
            window_array = np.zeros((window_depth,
                                    (ymax - ymin) + 2 * pad_width,
                                    (xmax - xmin) + 2 * pad_width, 3))
            for i in range(window_depth):
                # Get image from video
                _, image = vidcap.read()

                # Indices for padding bounding boxes. Correct for when padding
                # makes boxes go off the edge of the image
                ymin_pad = max(ymin - pad_width, 0)
                ymax_pad = min(ymax + pad_width, vid_height)
                xmin_pad = max(xmin - pad_width, 0)
                xmax_pad = min(xmax + pad_width, vid_width)

                window_array[i, :, :, :] = image[ymin_pad:ymax_pad,
                                                 xmin_pad:xmax_pad, :]

            list_windows.append(window_array)

    # Turn all windows to ints
    for idx, w in enumerate(list_windows):
        list_windows[idx] = w.astype(int)

    return list_windows


def main():
    """
    Run test for get_frame_window using model_test.model_test
    """
    path_to_root = '../../'  # ../../
    video_path = path_to_root + 'data/test/57906_000718_Endzone.mp4'
    frame_num = 4

    # Get bounding boxes from YOLO
    dframe = model_test(path_to_root, video_path, frame_num)

    # Get windows
    list_windows = get_frame_window(video_path, frame_num, dframe,
                                    fixed_size=True, img_tot_size=(90, 90),
                                    window_depth=9)

    # Checks
    print(f'Length of window list: {len(list_windows)}')
    print(f'Dimension of first window: {list_windows[0].shape}')

    # Check if images look good
    for idx, img in enumerate(list_windows[0]):
        plt.imshow(img)
        plt.savefig(f'imgs/frm_{idx}.png', bbox_inches='tight')


if __name__ == '__main__':
    # For testing code
    main()
