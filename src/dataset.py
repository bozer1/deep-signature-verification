import os
import random
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class SignaturePairDataset(Dataset):
    """
    CEDAR (.png) + BHSig260-Hindi (.tif) datasetlerini destekleyen
    ikili imza veri seti sınıfı.
    Dönen her örnek (img1, img2, label) formatında olur:
        label = 1 → Aynı kişi
        label = 0 → Farklı kişi
    """

    def __init__(self, root_dir, transform=None):
        self.real_dir = os.path.join(root_dir, "real")
        self.forged_dir = os.path.join(root_dir, "forged")

        valid_exts = (".png", ".tif", ".tiff", ".jpg", ".jpeg")

        # --- Gerçek imzalar ---
        self.real_images = sorted([
            f for f in os.listdir(self.real_dir)
            if f.lower().endswith(valid_exts)
            and (f.startswith("original_") or f.startswith("H-S-"))
        ])

        # --- Sahte imzalar ---
        self.forged_images = sorted([
            f for f in os.listdir(self.forged_dir)
            if f.lower().endswith(valid_exts)
            and (f.startswith("forgeries_") or f.startswith("H-S-"))
        ])

        # --- Görsel dönüştürme (augmentasyon) ---
        self.transform = transform or T.Compose([
            T.ToPILImage(),
            T.Resize((155, 220)),
            T.RandomRotation(3),
            T.RandomAffine(degrees=0, translate=(0.02, 0.02)),
            T.ToTensor(),
        ])

        print(f"✅ Yüklendi: {len(self.real_images)} gerçek, {len(self.forged_images)} sahte imza bulundu.")

    # ============================================
    def __len__(self):
        return len(self.real_images)

    # ============================================
    def __getitem__(self, idx):
        """
        Rastgele seçilen bir imza çifti döndürür.
        Yaklaşık 50% positive (aynı kişi), 50% negative (farklı kişi).
        """
        p = random.random()

        # -------------------- #
        # 1. Aynı kişi (positive pair)
        # -------------------- #
        if p < 0.5:
            img1_path = os.path.join(self.real_dir, self.real_images[idx])
            img2_path = os.path.join(self.real_dir, random.choice(self.real_images))

            # Aynı kişiye ait olana kadar dene
            while self._get_person_id(img1_path) != self._get_person_id(img2_path):
                img2_path = os.path.join(self.real_dir, random.choice(self.real_images))

            label = 1

        # -------------------- #
        # 2. Farklı kişi (negative pair)
        # -------------------- #
        else:
            img1_path = os.path.join(self.real_dir, self.real_images[idx])

            # %50 ihtimalle sahte imzayla eşleştir, %50 başka kişiyle
            if random.random() < 0.5 and len(self.forged_images) > 0:
                img2_path = os.path.join(self.forged_dir, random.choice(self.forged_images))
            else:
                img2_path = os.path.join(self.real_dir, random.choice(self.real_images))
                while self._get_person_id(img1_path) == self._get_person_id(img2_path):
                    img2_path = os.path.join(self.real_dir, random.choice(self.real_images))
            label = 0

        # -------------------- #
        # 3. Görselleri oku
        # -------------------- #
        img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            print(f"[!] Uyarı: {img1_path if img1 is None else ''} veya {img2_path if img2 is None else ''} okunamadı.")
            return self.__getitem__(random.randint(0, len(self.real_images) - 1))

        # -------------------- #
        # 4. Transform uygula
        # -------------------- #
        img1 = self.transform(img1)
        img2 = self.transform(img2)

        return img1, img2, torch.tensor([label], dtype=torch.float32)

    # ============================================
    def _get_person_id(self, path: str) -> str:
        """
        Dosya adından kişi kimliğini çıkarır.
        - CEDAR: original_10_1.png → kişi_id = 10
        - Hindi: H-S-12-G-05.tif → kişi_id = 12
        """
        name = os.path.basename(path)

        if name.startswith("original_"):
            # CEDAR → original_10_1.png
            parts = name.split("_")
            return parts[1] if len(parts) > 1 else name

        elif name.startswith("H-S-"):
            # Hindi → H-S-12-G-05.tif
            parts = name.split("-")
            return parts[2] if len(parts) > 2 else name

        else:
            return name
