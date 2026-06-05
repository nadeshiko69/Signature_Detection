from torch import Tensor, norm, relu

class TripletLoss:
    def __init__(self):
        pass

    def calculate_loss(self, anchor:Tensor, positive: Tensor, negative:Tensor, margin:float):
        pos_dist = norm(anchor - positive, p=2, dim=1)
        neg_dist = norm(anchor - negative, p=2, dim=1)
        loss = relu(pos_dist - neg_dist + margin)
        return loss.mean()

    def calculate_accuracy(self, anchor: Tensor, positive: Tensor, negative: Tensor, margin: float):
        pos_dist = norm(anchor - positive, p=2, dim=1)
        neg_dist = norm(anchor - negative, p=2, dim=1)
        correct = (neg_dist > pos_dist + margin).float()
        return correct.mean()