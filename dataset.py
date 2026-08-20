"""
Dataset برای خواندن جفت (تصویر, ماسک) از پوشه‌های images/ و masks/
انتظار می‌رود هر تصویر در images/ یک فایل هم‌نام با پسوند _mask در masks/ داشته باشد.
مثال:
    images/R1-1-20X.png
    masks/R1-1-20X_mask.png
"""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class MineralDataset(Dataset):
    def __init__(self, images_dir, masks_dir, patch_size=256, transform=None, mask_suffix="_mask"):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.patch_size = patch_size
        self.transform = transform
        self.mask_suffix = mask_suffix

        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        self.image_files = sorted([
            f for f in os.listdir(images_dir) if f.lower().endswith(exts)
        ])
        if len(self.image_files) == 0:
            raise RuntimeError(f"هیچ تصویری در {images_dir} پیدا نشد.")

        # بررسی وجود ماسک متناظر برای هر تصویر
        self.pairs = []
        for img_name in self.image_files:
            stem, _ = os.path.splitext(img_name)
            mask_name = None
            for ext in exts:
                candidate = f"{stem}{mask_suffix}{ext}"
                if os.path.exists(os.path.join(masks_dir, candidate)):
                    mask_name = candidate
                    break
            if mask_name is None:
                print(f"⚠ هشدار: ماسک متناظر برای '{img_name}' پیدا نشد و رد شد.")
                continue
            self.pairs.append((img_name, mask_name))

        if len(self.pairs) == 0:
            raise RuntimeError(
                "هیچ جفت (تصویر, ماسک) معتبری پیدا نشد. "
                "اسم فایل‌ها را چک کنید (باید هم‌نام با پسوند _mask باشند)."
            )
        print(f"✓ {len(self.pairs)} جفت (تصویر, ماسک) پیدا شد.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # تک‌کاناله، مقادیر = شماره کلاس

        # ریسایز به سایز ثابت (سریع‌ترین راه برای batch یکنواخت)
        image = image.resize((self.patch_size, self.patch_size), Image.BILINEAR)
        mask = mask.resize((self.patch_size, self.patch_size), Image.NEAREST)  # NEAREST مهم است تا مقادیر کلاس خراب نشود

        image_np = np.array(image, dtype=np.float32) / 255.0  # نرمال‌سازی به [0,1]
        mask_np = np.array(mask, dtype=np.int64)  # مقادیر صحیح کلاس

        if self.transform:
            augmented = self.transform(image=image_np, mask=mask_np)
            image_np = augmented["image"]
            mask_np = augmented["mask"]

        image_t = torch.from_numpy(image_np).permute(2, 0, 1).float()  # (C,H,W)
        mask_t = torch.from_numpy(mask_np).long()  # (H,W)

        return image_t, mask_t


def compute_class_weights(dataset, n_classes):
    """
    محاسبه وزن هر کلاس بر اساس فراوانی پیکسلی، برای مقابله با عدم تعادل داده.
    کلاس‌های کم‌نمونه (مثل کوولیت) وزن بیشتری برای loss می‌گیرند.
    """
    counts = np.zeros(n_classes, dtype=np.int64)
    for _, mask in dataset:
        mask_np = mask.numpy()
        for c in range(n_classes):
            counts[c] += (mask_np == c).sum()

    counts = np.clip(counts, 1, None)  # جلوگیری از تقسیم بر صفر
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)
