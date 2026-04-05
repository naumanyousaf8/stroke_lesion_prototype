import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(16,16,3,padding=1),
            nn.ReLU()
        )

        self.pool = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1),
            nn.ReLU()
        )

        # Decoder
        self.up = nn.ConvTranspose2d(32,16,2,2)

        self.dec = nn.Sequential(
            nn.Conv2d(32,16,3,padding=1),
            nn.ReLU()
        )

        # Output
        self.out = nn.Conv2d(16,1,1)

    def forward(self,x):
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x3 = self.enc2(x2)
        x4 = self.up(x3)

        x = torch.cat([x4, x1], dim=1)
        x = self.dec(x)

        return torch.sigmoid(self.out(x))