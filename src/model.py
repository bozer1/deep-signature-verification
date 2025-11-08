import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()

        # 🧱 Convolutional feature extractor
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3),
            nn.ReLU(),
        )

        # 🧩 Dinamik flatten boyutu hesapla (giriş 155x220'e göre)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 155, 220)
            out = self.cnn(dummy)
            flatten_dim = out.view(1, -1).size(1)
            print(f"[INFO] Flatten dimension: {flatten_dim}")

        # 🧠 Fully connected embedding extractor
        self.fc = nn.Sequential(
            nn.Linear(flatten_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )

    def forward_once(self, x):
        """Tek bir imza görüntüsünden embedding çıkarır"""
        x = self.cnn(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)  # normalize edilmiş embedding
        return x

    def forward(self, input1, input2):
        """İki imzayı aynı ağdan geçirip feature’larını döndürür"""
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        return output1, output2
