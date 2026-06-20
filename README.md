# CS1430-Final-Project
----------Proper file structure for training YOLOv5 on GCP----------
yolo_preprocess.py creates the necessary txt files for labeling the images, and
the txt files identifying the train, test, and validation images
.
├── datasets/
│   └── nfl/
│       ├── images/
│       │   ├── img0.jpg
│       │   └── ...
│       ├── labels/
│       │   ├── img0.txt
│       │   └── ...
│       ├── train_nfl.txt
│       ├── val_nfl.txt
│       └── test_nfl.txt
├── yolov5/
│   ├── .github
│   ├── models
│   ├── utils
│   └── data/
│       └── final_project.yaml
└── CS1430-Final-Project/
    └── code/
        ├── jason
        ├── put
        ├── thomas/
        │   └── yolo_preprocess.py
        └── data/
            ├── images
            ├── nflimpact
            ├── test 
            └── train