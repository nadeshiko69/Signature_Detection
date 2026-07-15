from torch import from_numpy
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF
import os
import random

IMAGE_SIZE = (224, 224)

# 署名向けの控えめな augmentation（train のみ）
AUGMENT_DEGREES = 3
AUGMENT_TRANSLATE = 0.05
AUGMENT_SCALE = (0.95, 1.05)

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

def split_by_person(image_paths, labels, val_ratio=0.3, seed=42):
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
    def __init__(self, image_paths, labels, seed=None, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.seed = seed
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        rng = random.Random(self.seed + index) if self.seed is not None else random

        pos_person = self.labels[index]
        neg_person = rng.choice(list(set(self.labels) - {pos_person}))
        pos_index = rng.choice(
            [i for i, label in enumerate(self.labels) if label == pos_person and i != index]
        )
        neg_index = rng.choice(
            [i for i, label in enumerate(self.labels) if label == neg_person]
        )

        anchor_img = self._load_image(self.image_paths[index])
        positive_img = self._load_image(self.image_paths[pos_index])
        negative_img = self._load_image(self.image_paths[neg_index])

        if self.augment:
            # anchor / positive は同一人物なので同じ変形を適用
            shared_affine = self._sample_affine_params(random)
            anchor = self._image_to_tensor(anchor_img, shared_affine)
            positive = self._image_to_tensor(positive_img, shared_affine)
            # negative は変形なし（別人物の距離学習を安定させる）
            negative = self._image_to_tensor(negative_img)
        else:
            anchor = self._image_to_tensor(anchor_img)
            positive = self._image_to_tensor(positive_img)
            negative = self._image_to_tensor(negative_img)

        return anchor, positive, negative

    def _load_image(self, image_path):
        return Image.open(image_path).convert('L').resize(IMAGE_SIZE)

    def _sample_affine_params(self, rng):
        return {
            'angle': rng.uniform(-AUGMENT_DEGREES, AUGMENT_DEGREES),
            'translate': (
                int(rng.uniform(-AUGMENT_TRANSLATE, AUGMENT_TRANSLATE) * IMAGE_SIZE[0]),
                int(rng.uniform(-AUGMENT_TRANSLATE, AUGMENT_TRANSLATE) * IMAGE_SIZE[1]),
            ),
            'scale': rng.uniform(*AUGMENT_SCALE),
            'shear': [0.0, 0.0],
        }

    def _apply_affine(self, image, params):
        return TF.affine(image, fill=255, **params)

    def _image_to_tensor(self, image, affine_params=None):
        if self.augment and affine_params is not None:
            image = self._apply_affine(image, affine_params)
        arr = np.array(image, dtype=np.float32) / 255.0
        if self.augment:
            # 2値署名: 補間で入ったグレーを再2値化
            arr = (arr > 0.5).astype(np.float32)
        return from_numpy(arr).unsqueeze(0)

    def calculate_tensor(self, image_path):
        return self._image_to_tensor(self._load_image(image_path))