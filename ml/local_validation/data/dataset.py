from torch import from_numpy
import numpy as np
from PIL import Image
import os
import random

IMAGE_SIZE = (224, 224)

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

def split_by_person(image_paths, labels, val_ratio=0.2, seed=42):
    random.seed(seed)
    persons = list(set(labels))
    n_persons = len(persons)
    if n_persons < 2:
        raise ValueError("train/val 分割には最低2人以上のデータが必要です")

    random.shuffle(persons)
    n_val = max(1, int(n_persons * val_ratio))
    if n_persons >= 3:
        n_val = max(2, n_val)  # val で negative を作るため最低2人
    n_val = min(n_val, n_persons - 1)  # train が空にならないよう調整
    val_persons = set(persons[:n_val])

    train_paths, train_labels = [], []
    val_paths, val_labels = [], []

    for path, label in zip(image_paths, labels):
        if label in val_persons:
            val_paths.append(path)
            val_labels.append(label)
        else:
            train_paths.append(path)
            train_labels.append(label)

    return train_paths, train_labels, val_paths, val_labels

class Dataset:
    def __init__(self, image_paths, labels, seed=None):
        self.image_paths = image_paths
        self.labels = labels
        self.seed = seed

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        rng = random.Random(self.seed + index) if self.seed is not None else random

        anchor = self.calculate_tensor(self.image_paths[index])

        # Positive, Negative選択
        pos_person = self.labels[index]
        neg_person = rng.choice(list(set(self.labels) - {pos_person})) # Positive以外からランダム
        pos_index = rng.choice([i for i, label in enumerate(self.labels) if label == pos_person and i != index])
        neg_index = rng.choice([i for i, label in enumerate(self.labels) if label == neg_person])

        positive = self.calculate_tensor(self.image_paths[pos_index])
        negative = self.calculate_tensor(self.image_paths[neg_index])
        return anchor, positive, negative


    def calculate_tensor(self, image_path):
        image = Image.open(image_path).convert('L').resize(IMAGE_SIZE)
        arr = np.array(image, dtype=np.float32) / 255.0
        tensor = from_numpy(arr)
        return tensor.unsqueeze(0) # (1, H, W)