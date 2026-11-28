import torch
from dbtw.detectors import yolox

weights = torch.load(
    "weights/yolox_s.pt",
    map_location="cpu"
)

for i in range(3):
    for param in ("weight", "bias"):
        key = f"bbox_head.multi_level_conv_cls.{i}.{param}"
        weights[key] = weights[key][0:1].clone()
        print(key, weights[key].shape)

model = yolox.build(num_classes=1)
model.load_state_dict(weights, strict=True)

torch.save(weights, "weights/yolox_s_person.pt")

print("Single-class checkpoint verified and saved.")