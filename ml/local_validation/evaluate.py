from torch import norm
import torch

from data.dataset import Dataset


def build_val_pairs(val_labels):
    label_to_indices = {}
    for i, label in enumerate(val_labels):
        label_to_indices.setdefault(label, []).append(i)

    pairs = []
    for indices in label_to_indices.values():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pairs.append((indices[i], indices[j], True))

    labels = list(label_to_indices.keys())
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            for idx_a in label_to_indices[labels[i]]:
                for idx_b in label_to_indices[labels[j]]:
                    pairs.append((idx_a, idx_b, False))

    return pairs


def pair_accuracy(model, val_paths, pairs, threshold, device):
    if not pairs:
        return 0.0

    dataset = Dataset(val_paths, [""] * len(val_paths))
    model.eval()
    correct = 0

    with torch.no_grad():
        for idx_a, idx_b, is_same in pairs:
            img_a = dataset.calculate_tensor(val_paths[idx_a]).unsqueeze(0).to(device)
            img_b = dataset.calculate_tensor(val_paths[idx_b]).unsqueeze(0).to(device)

            embed_a = model(img_a)
            embed_b = model(img_b)
            dist = norm(embed_a - embed_b, p=2).item()

            predicted_same = dist < threshold
            if predicted_same == is_same:
                correct += 1

    return correct / len(pairs)
