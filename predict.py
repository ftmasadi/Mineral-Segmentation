"""
اجرای مدل آموزش‌دیده روی یک تصویر جدید و ساخت نقشه بخش‌بندی‌شده + گزارش درصد کانی‌ها
اجرا: python predict.py --image path/to/image.png --checkpoint checkpoints/best_model.pth
"""
import argparse
import numpy as np
import torch
from PIL import Image

from model import UNet

# رنگ‌های نمایشی برای هر کلاس -- فقط برای دیدن خروجی، اثری در محاسبات ندارد
PALETTE = {
    0: (255, 255, 255),   # background/gangue
    1: (0, 200, 180),      # chalcopyrite
    2: (220, 30, 30),       # pyrite
    3: (40, 160, 40),        # chalcocite
    4: (200, 60, 220),        # covellite
    5: (20, 20, 20),           # bornite
    6: (40, 90, 220),           # gangue
}


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    n_classes = len(class_names)

    model = UNet(n_channels=3, n_classes=n_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = Image.open(args.image).convert("RGB")
    orig_size = image.size
    image_resized = image.resize((args.patch_size, args.patch_size), Image.BILINEAR)
    image_np = np.array(image_resized, dtype=np.float32) / 255.0
    image_t = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(image_t)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # ساخت تصویر رنگی از نقشه پیش‌بینی‌شده
    color_map = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for cls_id, rgb in PALETTE.items():
        color_map[pred == cls_id] = rgb
    result_img = Image.fromarray(color_map).resize(orig_size, Image.NEAREST)
    result_img.save(args.output)
    print(f"نقشه بخش‌بندی‌شده ذخیره شد در: {args.output}")

    # گزارش عددی درصد هر کانی
    total_pixels = pred.size
    print("\n--- گزارش درصد کانی‌ها ---")
    for cls_id, name in enumerate(class_names):
        pct = (pred == cls_id).sum() / total_pixels * 100
        print(f"{name}: {pct:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--output", type=str, default="prediction.png")
    parser.add_argument("--patch_size", type=int, default=256)
    args = parser.parse_args()

    predict(args)
