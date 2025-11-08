import torch
import cv2
from PIL import Image
import torchvision.transforms as T
from model import SiameseNetwork
import numpy as np
import os

# ============================
# 1️⃣ Cihaz seçimi
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🟢 Test cihazı: {device}")

# ============================
# 2️⃣ Modeli yükle
# ============================
model = SiameseNetwork().to(device)
if not os.path.exists("signature_model.pth"):
    raise FileNotFoundError("signature_model.pth bulunamadı. Lütfen önce train.py ile modeli eğit.")

model.load_state_dict(torch.load("signature_model.pth", map_location=device))
model.eval()
print("✅ Model başarıyla yüklendi.\n")

# ============================
# 3️⃣ Transform işlemi
# ============================
transform = T.Compose([
    T.Resize((155, 220)),
    T.ToTensor(),
])

# ============================
# 4️⃣ Yardımcı fonksiyon
# ============================
def preprocess_image(path):
    """Bir imza dosyasını yükler, uygun formata çevirir ve tensöre dönüştürür."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"❌ Görsel okunamadı: {path}")

    img = Image.fromarray(img)
    img = transform(img).unsqueeze(0).to(device)
    return img

# ============================
# 5️⃣ Benzerlik kontrol fonksiyonu
# ============================
def verify_signatures(path1, path2, threshold=0.5):
    """İki imza arasında benzerlik kontrolü yapar."""
    img1 = preprocess_image(path1)
    img2 = preprocess_image(path2)

    with torch.no_grad():
        out1 = model.forward_once(img1)
        out2 = model.forward_once(img2)
        distance = torch.nn.functional.pairwise_distance(out1, out2).item()

    # Normalize edilmiş bir benzerlik skoru (isteğe bağlı)
    similarity = np.exp(-distance)  # küçük distance => yüksek similarity

    print(f"🔹 {os.path.basename(path1)} ↔ {os.path.basename(path2)}")
    print(f"   Euclidean distance: {distance:.3f}")
    print(f"   Similarity score: {similarity:.3f}")

    if distance < threshold:
        print("✅ Aynı kişiye ait imzalar (Benzer)\n")
    else:
        print("❌ Farklı kişilere ait imzalar (Benzer değil)\n")

# ============================
# 6️⃣ Test örnekleri
# ============================

# Aynı kişi (Hindi)
verify_signatures(
    "data/real/H-S-12-G-05.tif",
    "data/real/H-S-12-G-10.tif",
    threshold=0.45
)

# Aynı kişi (CEDAR)
verify_signatures(
    "data/real/original_10_1.png",
    "data/real/original_10_10.png",
    threshold=0.45
)

# Farklı kişiler
verify_signatures(
    "data/real/H-S-12-G-05.tif",
    "data/real/B-S-29-G-15.tif",
    threshold=0.45
)

# Gerçek vs Sahte
verify_signatures(
    "data/real/H-S-12-G-05.tif",
    "data/forged/H-S-12-F-04.tif",
    threshold=0.45
)
