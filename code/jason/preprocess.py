import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def get_bbx_labels(models_df):
    '''
    Creates a mapping from image frames to their corresponding bounding boxes
    and labels

    Args:
        input_df: input dataframe for all image frames in a video

    Returns:
        model_bbx_dict: dictionary where keys are image names and values are
            lists of bounding boxes
        labels_dict: dictionary where keys are image names and values are
            lists of (boolean) labels
    '''

    labels_df = pd.read_csv('../../data/train_labels.csv')
    # TODO: What does this mean? copy to model_df? If so why copy? If not why not just use input_df?
    # print("!!!labels head:\n", labels_df.head())

    # Compute mean of bounding boxes for both labels and model output
    labels_df['mean_x'] = (labels_df['left'] +
                           (labels_df['left'] + labels_df['width']))/2.0
    labels_df['mean_y'] = (
        labels_df['top'] + (labels_df['top'] - labels_df['height']))/2.0

    models_df['mean_x'] = (models_df['xmin'] + models_df['xmax'])/2.0
    models_df['mean_y'] = (models_df['ymax'] + models_df['ymin'])/2.0

    # model_df['mean_x'] = (model_df['xmin'].astype(float) + model_df['xmax'].astype(float))/2.0
    # model_df['mean_y'] = (model_df['ymin'].astype(float) + model_df['ymax'].astype(float))/2.0

    # Create image name that combines video name and frame number
    #models_df['image'] = (models_df['video'].str[:-4]) + '_frame' + models_df['frame'].astype(str)

    # Determine if collision occurs based on impact, confidence, and visibility
    labels_df['collision_bool'] = (labels_df['impact'] == 1) & (labels_df['confidence'] > 1) & \
        (labels_df['visibility'] > 0)

    # print('labels_df.head(): ', labels_df.head())
    # print('models_df.head(): ', models_df.head())
    # labels_mean_x_arr = labels_df.loc[:,'mean_x'].values

    labels_df['image'] = labels_df['video'].apply(lambda s: s[:-4]) + \
        '_frame' + (labels_df['frame']).astype(str)

    # print("AFTER:\n", labels_df.head())

    # get unique image names from labels
    labels_image_arr = np.array(labels_df['image'].unique())
    model_image_arr = np.array(models_df['img_name'].unique())

    labels_mean_dict = {}
    model_mean_dict = {}
    model_bbx_dict = {}
    labels_dict = {}

    # initialize values in dictionaries
    for img in labels_image_arr:
        labels_mean_dict[img] = []
        labels_dict[img] = []

    for img in model_image_arr:
        model_mean_dict[img] = []
        model_bbx_dict[img] = []

    # populate dictionaries with values from dataframes
    for index, row in labels_df.iterrows():
        temp_img = row['image']
        temp_mean_x = row['mean_x']
        temp_mean_y = row['mean_y']
        temp_bool = row['collision_bool']

        labels_mean_dict[temp_img].append([temp_mean_x, temp_mean_y])
        labels_dict[temp_img].append(temp_bool)

    for index, row in models_df.iterrows():
        temp_img = row['img_name']
        temp_mean_x = row['mean_x']
        temp_mean_y = row['mean_y']
        temp_xmax = row['xmax']
        temp_xmin = row['xmin']
        temp_ymax = row['ymax']
        temp_ymin = row['ymin']

        model_mean_dict[temp_img].append([temp_mean_x, temp_mean_y])
        # TODO: is this supposed to be temp_blah?
        model_bbx_dict[temp_img].append(
            [temp_xmin, temp_ymin, temp_xmax, temp_ymax])

    # sort values in dictionaries such that the helmets represented
    # in the model_bbx_dict dictionary maps to the corresponding label
    # in the labels_dict dictionary
    # print(labels_mean_dict.keys())

    for img, model_l_helmet_mean in model_mean_dict.items():
        sorted_indices = []
        temp_label_l_helmet_mean = labels_mean_dict[img]
        temp_model_l_helmet_bbx = model_bbx_dict[img]
        temp_labels = labels_dict[img]
        num_labels = len(temp_label_l_helmet_mean)
        distances = cdist(model_l_helmet_mean,
                          temp_label_l_helmet_mean, 'euclidean')
        num_helmets = len(model_l_helmet_mean)
        # print(temp_labels)
        for helmet_idx in range(num_helmets):
            curr_distance_array = distances[helmet_idx]
            sorted_distances_idx = np.argsort(curr_distance_array)
            # Get the first element from the sorted distances
            closest_idx = sorted_distances_idx[0]
            sorted_indices.append(closest_idx)

        # if the model detected all of the helmets in the image
        if num_helmets == num_labels:
            # print('here')
            model_mean_dict[img] = list(
                np.array(model_l_helmet_mean)[sorted_indices])
            model_bbx_dict[img] = list(
                np.array(temp_model_l_helmet_bbx)[sorted_indices])
        else:
            # if the model detected less helmets than the labels indicate are
            # in the image, remove the extraneous helmets from the labels arr
            # and then sort the models array
            # 1) find the number of helmets the model failed to detect
            num_helmets_FN = num_labels - num_helmets

            # 2) find the label indices which are not included in sorted_indices
            missing_indices = [elem for elem in range(
                num_labels) if elem not in sorted_indices]
            sorted_indices = np.array(sorted_indices)
            # print("missing indices:", missing_indices)
            for miss_idx in reversed(missing_indices):
                # print("miss idx:", miss_idx)
                # print("LLL:", len(temp_label_l_helmet_mean))
                del temp_label_l_helmet_mean[miss_idx]
                del temp_labels[miss_idx]
                sorted_indices = np.where(
                    sorted_indices < miss_idx, sorted_indices, sorted_indices - 1)

            labels_mean_dict[img] = temp_label_l_helmet_mean
            labels_dict[img] = temp_labels
            model_mean_dict[img] = list(
                np.array(model_l_helmet_mean)[sorted_indices])
            model_bbx_dict[img] = list(
                np.array(temp_model_l_helmet_bbx)[sorted_indices])

    return model_bbx_dict, labels_dict

# def fix_sorted_indices(int[] arr, miss_indices):
#     '''
#     Modifies sorted_indices in order to index into the indices produced by the
#     model
#
#     Parameters
#     ----------
#     arr: int[]
#         input array of sorted indices
#     miss_indices: int[]
#         indices of helmets not detected
#     '''
#     for idx in miss_indices:
#         arr = np.where(arr < idx, arr, arr - 1)


# for img in labels_image_arr:
#     temp_labels_df = labels_df[labels_df['image'] == img]
#     labels_mean_x_arr = temp_labels_df['mean_x']
#     labels_mean_y_arr = temp_labels_df['mean_y']
#     labels_mean_point_arr = np.array(list(zip(labels_mean_x_arr, labels_mean_y_arr)))
#     # print('labels_mean_point_arr.shape: ', labels_mean_point_arr.shape)
#
#     temp_models_df = models_df[models_df['image'] == img]
#     model_mean_x_arr = temp_models_df['mean_x']
#     model_mean_y_arr = temp_models_df['mean_y']
#     model_mean_point_arr = np.array(list(zip(model_mean_x_arr, model_mean_y_arr)))
#     # print('model_mean_point_arr.shape: ', model_mean_point_arr.shape)
#     # print('labels_image_arr.shape: ', labels_image_arr.shape)
# #distances = cdist(test_image_feats, train_image_feats, 'euclidean')
