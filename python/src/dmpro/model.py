"""Checkpoint-compatible convolutional autoencoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder1D(nn.Module):
    """Encode and decode probe bins with the original layer names and shapes."""

    def __init__(self, bin_size, encodings_size=128,
                 latent_act="sigmoid", latent_norm="batch"):
        super().__init__()
        assert latent_act in ("sigmoid", "softplus"), latent_act
        assert latent_norm in ("batch", "feature", "none"), latent_norm
        self.latent_act = latent_act
        self.latent_norm = latent_norm
        self.kernel_size = 3
        self.bin_size = bin_size
        self.encoded_size = encodings_size
        for _ in range(3):
            self.bin_size = (self.bin_size + 2 - self.kernel_size) // 2 + 1
        self.enc1 = nn.Conv1d(1, 32, self.kernel_size, stride=2, padding=1)
        self.enc2 = nn.Conv1d(32, 64, self.kernel_size, stride=2, padding=1)
        self.enc3 = nn.Conv1d(64, 128, self.kernel_size, stride=2, padding=1)
        self.fc_enc1 = nn.Linear(128 * self.bin_size, 2048)
        self.fc_enc2 = nn.Linear(2048, encodings_size)
        self.fc_dec1 = nn.Linear(encodings_size, 2048)
        self.fc_dec2 = nn.Linear(2048, 128 * self.bin_size)
        self.dec1 = nn.ConvTranspose1d(
            128, 64, self.kernel_size, stride=2, padding=1, output_padding=1)
        self.dec2 = nn.ConvTranspose1d(
            64, 32, self.kernel_size, stride=2, padding=1, output_padding=1)
        self.dec3 = nn.ConvTranspose1d(
            32, 1, self.kernel_size, stride=2, padding=1, output_padding=1)

    def encode(self, x):
        x = F.relu(self.enc1(x))
        x = F.relu(self.enc2(x))
        x = F.relu(self.enc3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc_enc1(x))
        encoded = self.fc_enc2(x)
        if self.latent_norm == "batch":
            # The legacy normalization includes the sample dimension.
            encoded = torch.layer_norm(encoded, encoded.shape)
        elif self.latent_norm == "feature":
            encoded = F.layer_norm(encoded, encoded.shape[-1:])
        if self.latent_act == "sigmoid":
            return torch.sigmoid(encoded)
        return F.softplus(encoded)

    def decode(self, encoded):
        x = F.relu(self.fc_dec1(encoded))
        x = F.relu(self.fc_dec2(x))
        x = x.view(x.size(0), 128, self.bin_size)
        x = F.relu(self.dec1(x))
        x = F.relu(self.dec2(x))
        return torch.sigmoid(self.dec3(x))

    def forward(self, x):
        return self.decode(self.encode(x))
