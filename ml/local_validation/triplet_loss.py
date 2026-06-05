from torch import Tensor, norm, relu

class TripletLoss:
    def __init__(self):
        pass

    def calculate_loss(self, anchor:Tensor, positive: Tensor, negative:Tensor, margin:float):
        pos_dist = norm(anchor - positive, p=2)
        neg_dist = norm(anchor - negative, p=2)
        loss = relu(pos_dist - neg_dist + margin)
        return loss