from pandas import read_csv
import os
from skimage import io


def main():
    """
    Preprocessing for use in YOLOv5 training/testing. Takes care of making .txt
    files to label the images in data/images
    """
    path_ext = '../../'  # path to root directory

    labels = read_csv(path_ext + 'data/image_labels.csv')

    num_img = len(labels['image'].unique())

    # Iterate through all images
    for idx, fname in enumerate(labels['image'].unique()):
        print(f'{idx+1} of {num_img}')

        # Find all rows in csv that refer to image with fname
        selected_rows = labels.loc[labels['image'] == fname]

        # Find dimensions of original image for normalization
        img = io.imread(path_ext + 'data/images/' + fname)
        raw_height, raw_width, _ = img.shape

        # Dictionary mapping label names to numbers for txt file
        lbl_dict = {'Helmet': 0, 'Helmet-Blurred': 0, 'Helmet-Difficult': 0,
                    'Helmet-Sideline': 0, 'Helmet-Partial': 0}

        # Write to txt file with same name as img
        with open(path_ext + 'code/thomas/yolo_processing/' +
                  os.path.splitext(fname)[0] + '.txt', "a") as f:

            # Iterate through all bounding boxes of each img
            for _, row in selected_rows.iterrows():
                # Normalize to dimensions of full image
                width = str(row.width / raw_width)
                height = str(row.height / raw_height)
                x_center = str((row.left + row.width / 2) / raw_width)
                y_center = str((row.top + row.height / 2) / raw_height)
                lbl = str(lbl_dict[row.label])

                # Write to txt row
                txt_row = \
                    ' '.join([lbl, x_center, y_center, width,
                              height]) + '\n'
                f.write(txt_row)


if __name__ == '__main__':
    main()
