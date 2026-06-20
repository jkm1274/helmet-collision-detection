Collision Detection Pipeline: 
1. Extract image frames from video test data
2. For each image frame, query the associated helmets and their corresponding bounding boxes from the results of the helmet detector model.
3. Find the mean coordinates of each of the bounding boxes from the labels data and from the helmet detector model. 
4. Map the mean coordinates from the labels to the closest mean coordinates from the helmet detector model based on Euclidean distance. Sort the array storing the helmet data from the model based on which label it is mapped to.   
3. Iterate through each image frame starting from the fifth frame.   
4. For each image frame in the array, iterate through each helmet detected in the image.
5. Create an array of nine image frames sorted chronologically, where the fifth frame is the frame upon which the prediction task will be based. The array will be of size (9, X, Y, 3). 
6. Given the bounding box for a helmet, iterate through the nine frame array and create an image patch for each image frame in the nine image frame set that acts as a wrapper around the original bounding box; this wrapper will account for the position changes of the helmet across the 9 image frames. 
7. Pass in the updated image patch array into a 3D-CNN model and output a single boolean value.
8. Append this boolean value to an array of booleans, where each element in the array corresponds to      a helmet and represents whether a helmet was involved in a collision or not for that frame.
9. After iterating through each helmet detected in the image, compare the final array of booleans with the corresponding labels array. 
