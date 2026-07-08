
from trainer import Trainer
from triplet_loss import TripletLoss
from model import Model
from data.dataset import Dataset, create_dataset, split_by_person
from data.data_loader import DataLoaderFactory
from torch import optim, cuda

def create_model():
    model = Model()
    image_path, labels = create_dataset("./signature_sample")
    train_paths, train_labels, val_paths, val_labels = split_by_person(image_path, labels)

    print(f"train 人物数: {len(set(train_labels))}, 画像数: {len(train_paths)}")
    print(f"val   人物数: {len(set(val_labels))}, 画像数: {len(val_paths)}")
    print(f"重複人物: {set(train_labels) & set(val_labels)}")

    train_dataset = Dataset(train_paths, train_labels, augment=False)
    val_dataset = Dataset(val_paths, val_labels, seed=42, augment=False)
    train_loader = DataLoaderFactory().create_dataloader(train_dataset)
    val_loader = DataLoaderFactory(shuffle=False).create_dataloader(val_dataset)

    calc_loss = TripletLoss()
    if list(model.parameters()):
        opt = optim.Adam(model.parameters(), lr=1e-4)
    else:
        opt = None

    device = "cuda" if cuda.is_available() else "cpu"
    trn = Trainer(
        model,
        train_loader,
        calc_loss,
        opt,
        device=device,
        val_dataloader=val_loader,
        val_paths=val_paths,
        val_labels=val_labels,
        pair_threshold=0.7,
    )
    trn.train(epochs=30)
    
if __name__ == "__main__":
    create_model()


'''
Val Pair Acc（ペア照合精度）            高いほど良い
Train vs Val の差（過学習）             差が大きいほど過学習
Val Loss（検証損失）                    下がっているか、後半で上がっていないか
Train Acc（Val Triplet Acc）           参考程度（高すぎ＋Val 低い＝要注意）
Val Acc（Val Triplet Acc）             参考程度（厳しすぎて低く出やすい）
'''