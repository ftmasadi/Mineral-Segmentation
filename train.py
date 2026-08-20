"""
اسکریپت اصلی آموزش U-Net برای بخش‌بندی کانی‌ها
اجرا: python train.py
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader, random_split

from model import UNet
from dataset import MineralDataset, compute_class_weights
from losses import CombinedLoss


CLASS_NAMES = [
    "background/gangue",  # 0
    "chalcopyrite",        # 1
    "pyrite",               # 2
    "chalcocite",           # 3
    "covellite",             # 4
    "bornite",               # 5
    "gangue",                 # 6  -- در صورت نیاز اصلاح کنید تا با ترتیب کلاس‌های QuPath شما یکی باشد
]
N_CLASSES = len(CLASS_NAMES)


def iou_score(preds, targets, n_classes, smooth=1e-6):
    """محاسبه mean IoU روی یک batch"""
    ious = []
    preds = preds.view(-1)
    targets = targets.view(-1)
    for c in range(n_classes):
        pred_c = (preds == c)
        target_c = (targets == c)
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        if union == 0:
            continue  # این کلاس در این batch حضور ندارد
        ious.append((intersection + smooth) / (union + smooth))
    return sum(ious) / len(ious) if ious else 0.0


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"استفاده از دستگاه: {device}")

    full_dataset = MineralDataset(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        patch_size=args.patch_size,
    )

    # تقسیم آموزش/اعتبارسنجی (۸۵٪ / ۱۵٪)
    val_size = max(1, int(0.15 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    print(f"آموزش: {train_size} نمونه | اعتبارسنجی: {val_size} نمونه")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    print("محاسبه وزن کلاس‌ها برای مدیریت عدم تعادل داده...")
    class_weights = compute_class_weights(full_dataset, N_CLASSES).to(device)
    print("وزن‌های کلاس:", class_weights.cpu().numpy())

    model = UNet(n_channels=3, n_classes=N_CLASSES).to(device)
    criterion = CombinedLoss(N_CLASSES, class_weights=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)
                val_loss += loss.item() * images.size(0)
                preds = torch.argmax(logits, dim=1)
                val_iou += iou_score(preds, masks, N_CLASSES) * images.size(0)
        val_loss /= len(val_loader.dataset)
        val_iou /= len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val mIoU: {val_iou:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_iou": val_iou,
                "class_names": CLASS_NAMES,
            }, ckpt_path)
            print(f"  ✓ مدل بهتر پیدا شد و ذخیره شد: {ckpt_path}")

    print("آموزش تمام شد.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", type=str, default="images")
    parser.add_argument("--masks_dir", type=str, default="masks")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train(args)
