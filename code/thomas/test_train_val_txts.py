import random
import os


def main():
    # Get all files from their directory
    path_to_img_dir = '../../data/images'
    image_path = '/home/puthikratanak_dam/datasets/nfl/images/'
    all_files = os.listdir(path_to_img_dir)
    random.shuffle(all_files)

    # Split files into train, validation, test
    img_split = [0.1, 0.2, 0.7]  # Test:validation:train split
    num_imgs = len(all_files)
    test_boundary = round(num_imgs * img_split[0])
    val_boundary = round(num_imgs * (img_split[0] + img_split[1]))

    # Get imgs for train, validation, testing
    test_imgs = all_files[:test_boundary]
    val_imgs = all_files[test_boundary+1:val_boundary]
    train_imgs = all_files[val_boundary+1:]

    # Write images to text files
    path_ext = '../../'  # path to root directory
    with open(path_ext + 'code/thomas/yolo_processing/' +
              'train_nfl.txt', "a") as f:
        for pth in train_imgs:
            f.write(image_path + pth + '\n')

    with open(path_ext + 'code/thomas/yolo_processing/' +
              'val_nfl.txt', "a") as f:
        for pth in val_imgs:
            f.write(image_path + pth + '\n')

    with open(path_ext + 'code/thomas/yolo_processing/' +
              'test_nfl.txt', "a") as f:
        for pth in test_imgs:
            f.write(image_path + pth + '\n')


if __name__ == '__main__':
    main()
