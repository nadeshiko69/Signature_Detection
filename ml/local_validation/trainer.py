import torch


class Trainer:
    def __init__(
        self,
        model,
        dataloader,
        loss_fn,
        optimizer,
        device,
        val_dataloader=None,
    ):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.val_dataloader = val_dataloader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device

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

    def train(self, epochs=10):
        margin = 0.5

        for epoch in range(epochs):
            train_loss, train_acc = self._run_epoch(
                self.dataloader, margin, train=True
            )

            if self.val_dataloader is not None:
                val_loss, val_acc = self.validate(margin=margin)
                print(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                )
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}, "
                    f"Loss: {train_loss:.4f}, Triplet Acc: {train_acc:.4f}"
                )
