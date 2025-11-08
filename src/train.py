import torch
from torch.utils.data import DataLoader
from dataset import SignaturePairDataset
from model import SiameseNetwork
import torch.nn.functional as F
from tqdm import tqdm
import os

# ==============================
# Contrastive Loss tanımı
# ==============================
class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive Loss — Siamese Network için
    Aynı kişi: düşük mesafe, farklı kişi: margin kadar uzaklık
    """
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2)
        loss_contrastive = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +
            (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )
        return loss_contrastive

# ==============================
# Eğitim döngüsü
# ==============================
def train_model():
    print("🚀 Eğitim başlıyor...")

    # Dataset + DataLoader
    dataset = SignaturePairDataset("data/cedar_split/train")

    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

    # Model
    model = SiameseNetwork()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"🟢 Training on {device}")

    # Kayıtlı model varsa kaldır
    if os.path.exists("signature_model.pth"):
        os.remove("signature_model.pth")

    # Optimizasyon ve loss
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    num_epochs = 15
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for img1, img2, label in loop:
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)

            # Forward
            output1, output2 = model(img1, img2)

            # Loss
            loss = criterion(output1, output2, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f}")

    # Model kaydet
    torch.save(model.state_dict(), "signature_model.pth")
    print("✅ Eğitim tamamlandı ve model kaydedildi: signature_model.pth")

# ==============================
# Ana çalıştırma
# ==============================
if __name__ == "__main__":
    train_model()
