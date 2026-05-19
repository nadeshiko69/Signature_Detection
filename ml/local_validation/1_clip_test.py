import torch
import clip
from PIL import Image
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

with open('labels.txt', 'r') as file:
    labels = [line.strip() for line in file.readlines()]
text = clip.tokenize(labels).to(device)

# 入力画像読み込み
image = preprocess(Image.open('signature_sample/mushi_1.jpg')).unsqueeze(0).to(device)

# 推論
with torch.no_grad():
    # image_features = model.encode_image(image)
    # text_features = model.encode_text(text)
    logits_per_image, _ = model(image, text)
    probs = logits_per_image.softmax(dim=-1).cpu().numpy()

print("Label probabilities:", probs)
print("maybe : " + labels[np.argmax(probs[0])])