import torch
import pandas

path = 'ultralytics/yolov5'
model = torch.hub.load(
    path, 'custom', path='D:/Users/Puthikratanak Dam/cs1430_final_project/CS1430-Final-Project/results/yolov5_model/train/exp/weights/best.pt', force_reload=True)

img = 'D:/Users/Puthikratanak Dam/cs1430_final_project/CS1430-Final-Project/data/images/57502_000480_Endzone_frame0495.jpg'

results = model(img)

# results.print()
# results.show()
# results.save()
# results.crop()


df = results.pandas().xyxy[0]
df.insert(0, "img_name", img)
print(df)
