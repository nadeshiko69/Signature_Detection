from torch import from_numpy
import numpy as np
from PIL import Image
import os
import random

def create_dataset(dir_path:str):
    dataset_images = []
    dataset_labels = []

    labels = os.listdir(dir_path)
    for label in labels:
        images = os.listdir(os.path.join(dir_path, label))
        for image in images:
            image_path = os.path.join(dir_path, label, image)
            dataset_images.append(image_path)
            dataset_labels.append(label)
    return dataset_images, dataset_labels

class Dataset:
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        anchor = self.calculate_tensor(self.image_paths[index])

        # Positive, Negative選択
        pos_person = self.labels[index]
        neg_person = random.choice(list(set(self.labels) - {pos_person})) # Positive以外からランダム
        pos_index = random.choice([i for i, label in enumerate(self.labels) if label == pos_person and i != index])
        neg_index = random.choice([i for i, label in enumerate(self.labels) if label == neg_person])

        positive = self.calculate_tensor(self.image_paths[pos_index])
        negative = self.calculate_tensor(self.image_paths[neg_index])
        return anchor, positive, negative


    def calculate_tensor(self, image_path):
        image = np.array(Image.open(image_path).convert('L')) # (H, W) ※カラー想定ならconvert('RGB')
        tensor = from_numpy(image).float() # (1, H, W)
        return tensor.unsqueeze(0) # (1, H, W)