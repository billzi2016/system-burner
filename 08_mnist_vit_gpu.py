import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

device = torch.device("cuda")

class PatchEmbed(nn.Module):
    def __init__(self, patch_size=7, emb_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(1, emb_dim, patch_size, patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)

class ViT(nn.Module):
    def __init__(self, patch_size=7, emb_dim=128, depth=6, heads=8, mlp_dim=256):
        super().__init__()
        n_patches = (28 // patch_size) ** 2
        self.patch_embed = PatchEmbed(patch_size, emb_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, emb_dim))
        layer = nn.TransformerEncoderLayer(emb_dim, heads, mlp_dim, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth)
        self.head = nn.Linear(emb_dim, 10)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.transformer(x)
        return self.head(x[:, 0])

model = ViT().to(device)

loader = DataLoader(
    MNIST("/tmp/mnist", train=True, download=True, transform=ToTensor()),
    batch_size=256, shuffle=True, num_workers=4, pin_memory=True,
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    epoch = 0
    while True:
        epoch += 1
        total_loss = 0.0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}  loss={total_loss:.4f}")
