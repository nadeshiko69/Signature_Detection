import torch

from evaluate import build_val_pairs, pair_accuracy


class Trainer:
    def __init__(
        self,
        model,
        dataloader,
        loss_fn,
        optimizer,
        device,
        val_dataloader=None,
        val_paths=None,
        val_labels=None,
        pair_threshold=0.7,
        model_save_path="model_best.pth",
    ):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.val_dataloader = val_dataloader
        self.val_paths = val_paths
        self.val_labels = val_labels
        self.pair_threshold = pair_threshold
        self.model_save_path = model_save_path
        self.val_pairs = (
            build_val_pairs(val_labels)
            if val_paths is not None and val_labels is not None
            else None
        )
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.best_val_pair_acc = -1.0
        self.best_epoch = 0

    def _run_epoch(self, dataloader, margin, train=True):
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0
        total_acc = 0

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for anchor, positive, negative in dataloader:
                anchor = anchor.to(self.device)
                positive = positive.to(self.device)
                negative = negative.to(self.device)

                anchor_embed = self.model(anchor)
                positive_embed = self.model(positive)
                negative_embed = self.model(negative)

                loss = self.loss_fn.calculate_loss(
                    anchor_embed, positive_embed, negative_embed, margin=margin
                )
                acc = self.loss_fn.calculate_accuracy(
                    anchor_embed, positive_embed, negative_embed, margin=margin
                )

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item()
                total_acc += acc.item()

        avg_loss = total_loss / len(dataloader)
        avg_acc = total_acc / len(dataloader)
        return avg_loss, avg_acc

    def validate(self, margin=0.5):
        return self._run_epoch(self.val_dataloader, margin, train=False)

    def evaluate_pair_accuracy(self):
        return pair_accuracy(
            self.model,
            self.val_paths,
            self.val_pairs,
            self.pair_threshold,
            self.device,
        )

    def train(self, epochs=10):
        margin = 0.5

        for epoch in range(epochs):
            train_loss, train_acc = self._run_epoch(
                self.dataloader, margin, train=True
            )

            if self.val_dataloader is not None:
                val_loss, val_acc = self.validate(margin=margin)
                val_pair_acc = self.evaluate_pair_accuracy()
                print(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                    f"Val Pair Acc: {val_pair_acc:.4f}"
                )

                if (
                    self.model_save_path is not None
                    and val_pair_acc > self.best_val_pair_acc
                ):
                    self.best_val_pair_acc = val_pair_acc
                    self.best_epoch = epoch + 1
                    self.model.save_model(self.model_save_path)
                    print(
                        f"  -> Best model saved: {self.model_save_path} "
                        f"(epoch {self.best_epoch}, Val Pair Acc: {val_pair_acc:.4f})"
                    )
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"Loss: {train_loss:.4f}, Triplet Acc: {train_acc:.4f}"
                )

        if self.model_save_path is not None and self.best_epoch > 0:
            self.model.load_model(self.model_save_path)
            print(
                f"\nBest epoch: {self.best_epoch}, "
                f"Val Pair Acc: {self.best_val_pair_acc:.4f} "
                f"-> loaded {self.model_save_path}"
            )
