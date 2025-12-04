import torch.nn as nn
"""Hatalı ürün verisi yoksa veya hatalar öngörülemezse (bilinmeyen bir yabancı cisim vb.),
 Autoencoder devreye girer.
"""
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder,self).__init__()
# Girdi: 3 x 224 x 224
        self.encoder = nn.Sequential(
            # Girdi: 3 x 224 x 224
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1), # -> 32 x 112 x 112
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # -> 64 x 56 x 56
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # -> 128 x 28 x 28
            nn.ReLU()
            # Burası bizim Latent Space'imiz (Bottleneck). Veri en sıkışık halinde.
        )
    # --- DECODER (Çırağın Pişirmesi) ---
        # ConvTranspose2d ile boyutları tekrar büyütüyoruz (Upsampling).
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid() # Piksel değerlerini 0 ile 1 arasına sıkıştırır (Görüntü formatı)
        )

    def forward(self,x):
        latent=self.encoder(x)
        reconstructed=self.decoder(latent)
        return reconstructed