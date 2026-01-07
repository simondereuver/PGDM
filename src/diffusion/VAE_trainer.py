import VAE
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets

EPOCHS = 500
BATCH_SIZE = 64
DEVICE = "cpu"
print(DEVICE)

vae = VAE.VAE3D().to(DEVICE)
optimizer = optim.Adam(vae.parameters(), lr=1e-4)
"""
Create dataset to train on
"""
########### Dummy Dataset ##############
data_train = torch.rand((1024, 3, 27, 27, 27))
data_test = torch.rand((256, 3, 27, 27, 27))

start = 0
end = BATCH_SIZE

N = data_train.shape[0]
for epoch in range(EPOCHS):
    perm = torch.randperm(N)  # shuffle each epoch
    epoch_loss = 0.0

    for start in range(0, N, BATCH_SIZE):
        end = start + BATCH_SIZE
        idx = perm[start:end]

        x = data_train[idx].to(DEVICE)

        x_hat, mu, logvar = vae(x)
        loss = VAE.vae_loss(x_hat, x, mu, logvar)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch}: loss = {epoch_loss / (N // BATCH_SIZE):.4f}")

###### Save Model ######
#torch.save(vae, "path.pt")
