import pandas as pd
import pickle

labels_df = pd.read_csv('../../data/train_labels.csv')

img_fram_dict = {}
print("df len:", len(labels_df))

new_df = labels_df.loc[:, ['video', 'frame']]

# create dictionary mapping img names to frame_num
for index, row in labels_df.iterrows():
    # print(index)
    # print(row)

    row['image'] = (row['video'])[:-4] + '_frame' + str(row['frame'])

    # TODO: what is 'image'?
    img_fram_dict[row['image']] = row['frame']

with open("data.pkl", "wb") as handle:
    pickle.dump(img_fram_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
