import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

device = torch.device("cuda")

model = nn.Sequential(
    nn.Linear(784, 768), nn.ReLU(),
    nn.Linear(768, 256), nn.ReLU(),
    nn.Linear(256, 10),
).to(device)

loader = DataLoader(
    MNIST("/tmp/mnist", train=True, download=True, transform=ToTensor()),
    batch_size=512, shuffle=True, num_workers=4, pin_memory=True,
)

optimizer = torch.optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    epoch = 0
    while True:
        epoch += 1
        total_loss = 0.0
        for X, y in loader:
            X = X.view(-1, 784).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}  loss={total_loss:.4f}")
