
from torch import nn, Tensor, save, load

class Model(nn.Module):
    # ネットワーク層や埋め込み次元、正規化など初期化
    def __init__(self, embed_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), # カラー想定ならin_channel=3
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embed_dim),
        )
    # 入力テンソルxから埋め込みベクトルを出力する
    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return nn.functional.normalize(x, p=2, dim=1)

    def save_model(self, path):
        save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(load(path))
