from ultralytics import YOLO
from PIL import Image

# # Load a model
# model = YOLO("yolo11n.pt")  # load an official model

model = YOLO("runs/detect/train3/weights/best.pt")

color_map = {
  "-1": "#ffffff",
  0: "#000000",
  1: "#1E93FF",
  2: "#F93C31",
  3: "#4FCC30",
  4: "#FFDC00",
  5: "#999999",
  6: "#E53AA3",
  7: "#FF851B",
  8: "#87D8F1",
  9: "#921231",
}
import json
import numpy as np
train_json_path = "/home/tiendung/Downloads/arc-prize-2025/arc-agi_training_challenges.json"
train = json.load(open(train_json_path))
# convert to iterable
train = list(train.items())
counter = 0
for key, item in train:
    img_np = np.array(item['train'][0]['input'])

    # apply color map
    img_np_color = np.zeros((*img_np.shape, 3), dtype=np.uint8)
    for k, v in color_map.items():
        img_np_color[img_np == int(k)] = tuple(int(v.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))

    # ## scale to 0-255
    # img_np_color = img_np / 10 * 255
    
    # convert to PIL image
    img = Image.fromarray(img_np_color)

    # resize image
    img = img.resize((640, 640), Image.Resampling.BOX)

    results = model(img)[0]  # predict on an image
    np_img = results.plot()
    img = Image.fromarray(np_img)

    img.show()  # or use OpenCV, PIL, etc. to show/save the image
    counter += 1
    if counter == 10:
        break