
from trainer import Trainer
from triplet_loss import TripletLoss
from model import Model
from data.dataset import Dataset, create_dataset
from data.data_loader import DataLoaderFactory
from torch import optim, cuda

def create_model():
    model = Model()
    image_path, labels = create_dataset("./signature_sample")
    dataset = Dataset(image_path, labels)
    data_loader = DataLoaderFactory().create_dataloader(dataset)
    calc_loss = TripletLoss()
    if list(model.parameters()):
        opt = optim.Adam(model.parameters(), lr=1e-4)
    else:
        opt = None

    if cuda.is_available():
        trn = Trainer(model, data_loader, calc_loss, opt, device="cuda")
    else:
        trn = Trainer(model, data_loader, calc_loss, opt, device="cpu")
    trn.train(epochs=30)

    trn.model.save_model("model.pth")
    
if __name__ == "__main__":
    create_model()
