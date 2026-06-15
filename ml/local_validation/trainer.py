class Trainer:
    def __init__(
        self, 
        model,
        dataloader,
        loss_fn,
        optimizer,
        device
    ):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device

    def train(self, epochs=10):
        self.model.train()

        for epoch in range(epochs):
            total_loss = 0
            total_acc = 0
            margin = 0.5

            for anchor, positive, negative in self.dataloader:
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

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                total_acc += acc.item()

            avg_loss = total_loss / len(self.dataloader)
            avg_acc = total_acc / len(self.dataloader)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Triplet Acc: {avg_acc:.4f}")