# import random
# import statistics
# import pprint
# import shutil
# import json
# import math
# import re
import torch
import time
import os
import argparse
from preprocess import get_bbx_labels
import pandas as pd
import numpy as np
import pickle
# from sklearn.model_selection import train_test_split
# from matplotlib import pyplot as plt
# from tensorflow.keras import layers
import tensorflow as tf
import scipy.stats
# import IPython.display as display
# from PIL import Image
from extract_all_frames import get_img_frames_df
# from model_test import model_test
# from extract_frames_single import get_frame
# import extract_frames_single
# import model_test
import sys
from math import ceil
import cv2


def parseArguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window_size", type=int, default=9)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--image_x", type=int, default=90)
    parser.add_argument("--image_y", type=int, default=90)
    parser.add_argument("--train_flag", type=bool, default=True)
    parser.add_argument(
        "--path_to_root", default='../../results/yolov5_model/train/exp/weights/best.pt')
    args = parser.parse_args()
    return args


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


def get_model(window_size, image_x, image_y, lr):
    '''
    Initialize model with sequential layers and compile with optimizer, loss,
    and metrics

    Args:
        window_size: int representing the number of img frames to look at before
        and after the current img frame being trained on
        image_x: int representing x_coord of image patch after cropping an image frame
        image_y: int representing y_coord of image patch after cropping an image frame
        lr: float representing learning rate of model

    Returns:
        model
    '''
    # Create the model.
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Reshape(input_shape=(
                window_size, image_x, image_y, 3), target_shape=(window_size, image_x, image_y, 3)),
            tf.keras.layers.Conv3D(filters=32, kernel_size=3,
                                   activation='relu', name="conv_layer1"),
            tf.keras.layers.Conv3D(filters=64, kernel_size=3,
                                   activation='relu', name="conv_layer2"),
            # tf.keras.layers.Conv3D(filters=128, kernel_size=6,
            #                        activation='relu', name="conv_layer3"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])

    model.compile(optimizer=tf.keras.optimizers.Adam(lr=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Precision(),
                           tf.keras.metrics.Recall()])
    return model


def split_data(path, frac):
    '''
    Split video data into train and test data

    Args:
        path: string representing path to directory containing videos
        frac: float representing fraction of data that is set aside for training

    Return:
        train_data: list of strings representing videos for training
        test_data: list of strings representing videos for testing
    '''
    l_files = os.listdir(path)
    split_idx = int(len(l_files)*frac)
    return l_files[:split_idx+1], l_files[split_idx+1:]


def train(model, window_size, train_data, img_fram_dict, yolov5_model):
    '''
    Trains the CNN model using each video in train_data

    Args:
        model: CNN model for predicting collisions
        window_size: int representing the number of img frames to look at before
            and after the current img frame being trained on
        train_data: list of strings representing videos for training
        img_fram_dict: dictionary where keys are image names and values are
            frame numbers
        yolov5_model: helmet detection model

    Returns:
        None
    '''

    num_iter = len(train_data)
    iter = 1

    start = time.time()
    last = start

    # iterate through every video in train_data
    for video in train_data:
        print(iter, "/", num_iter)
        iter += 1
        # get the the bounding boxes of all image frames in the video, and get
        # the corresponding labels
        temp_df = get_img_frames_df(yolov5_model, video)
        model_bbx_dict, labels_dict = get_bbx_labels(temp_df)
        # iterate through every frame in the video
        for img, bbx in model_bbx_dict.items():
            # get the (9, img_x, img_y, 3) array and corresponding labels, and
            # fit the model
            temp_labels = labels_dict[img]
            temp_frame = img_fram_dict[img]
            len_img_fram_dict = len(img_fram_dict)
            mid_frame = window_size // 2
            if temp_frame < mid_frame and temp_frame > len_img_fram_dict - mid_frame:
                for i in range(len(bbx)):
                    temp_X = get_frame_window(video, temp_frame, bbx[i])
                    tb_callback = tf.keras.callbacks.TensorBoard(
                        './logs', update_freq=1)
                    model.fit(temp_X, temp_labels[i], callbacks=[tb_callback])

        curr = time.time()
        print("time per video:", curr - last)
        last = curr

    print(time.time() - start)


def test(model, window_size, test_data, img_fram_dict, yolov5_model):
    '''
    Evaluates the CNN model using each video in test_data

    Args:
        model: CNN model for predicting collisions
        window_size: int representing the number of img frames to look at before
            and after the current img frame being trained on
        test_data: list of strings representing videos for testing
        img_fram_dict: dictionary where keys are image names and values are
            frame numbers
        yolov5_model: helmet detection model

    Returns:
        loss, accuracy, precision, recall
    '''

    predictions = []
    labels = []
    loss, accuracy, precision, recall = []
    # iterate through every video in test_data
    for video in test_data:
        # get the the bounding boxes of all image frames in the video, and get
        # the corresponding labels
        temp_df = get_img_frames_df(yolov5_model, video)
        model_bbx_dict, labels_dict = get_bbx_labels(temp_df)
        # iterate through every frame in the video
        for img, bbx in model_bbx_dict.items():
            # get the (9, img_x, img_y, 3) array and corresponding labels, and
            # fit the model
            temp_labels = labels_dict[img]
            temp_frame = img_fram_dict[img]
            len_img_fram_dict = len(img_fram_dict)
            mid_frame = window_size // 2
            if temp_frame < mid_frame and temp_frame > len_img_fram_dict - mid_frame:
                for i in range(len(bbx)):
                    temp_X = get_frame_window(video, temp_frame, bbx[i])
                    temp_loss, temp_accuracy, temp_precision, temp_recall = model.evaluate(
                        temp_X, temp_labels[i])
                    loss.append(temp_loss)
                    accuracy.append(temp_accuracy)
                    precision.append(temp_precision)
                    recall.append(temp_recall)
    return np.mean(loss), np.mean(accuracy), np.mean(precision), np.mean(recall)


def main(args):
    print('Loading and Splitting the Data')
    labels_df = pd.read_csv('../../data/train_labels.csv')

    with open('data.pkl', 'rb') as handle:
        img_fram_dict = pickle.load(handle)

    # print(img_fram_dict)
    # print("df len:", len(labels_df))
    # # create dictionary mapping img names to frame_num
    # for index, row in labels_df.iterrows():
    #     print(index)
    #     # print(row)

    #     row['image'] = (row['video'].str[:-4]) + \
    #         '_frame' + row['frame'].astype(str)

    #     # TODO: what is 'image'?
    #     img_fram_dict[row['image']] = row['frame']

    # Get the data and labels, and split into train and test
    data_path = '../../data/train/'
    train_frac = 0.8
    train_data, test_data = split_data(data_path, train_frac)

    # Get an instance of the model
    model = get_model(args.window_size, args.image_x,
                      args.image_y, args.learning_rate)
    # Load trained weights
    # if args.load_weights:
    #    model = load_weights(model)

    # Load Yolov5 model
    path = 'ultralytics/yolov5'
    yolov5_model = torch.hub.load(
        path, 'custom',
        path=args.path_to_root,
        force_reload=True)

    if args.train_flag:
        print("Training")
        # Train the model
        train(model, args.window_size, train_data, img_fram_dict, yolov5_model)

        model.save("my_model")
    else:
        print("Loading saved model")
        model = keras.models.load_model("my_model")

    print(model.summary())

    print("Testing")
    loss, accuracy, precision, recall = test(
        model, args.window_size, test_data, img_fram_dict, yolov5_model)

    print('loss: ', loss)
    print('accuracy: ', accuracy)
    print('precision: ', precision)
    print('recall: ', recall)


if __name__ == "__main__":
    args = parseArguments()
    main(args)
