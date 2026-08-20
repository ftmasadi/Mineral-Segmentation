"""
گزارش مهندسی مینرالوژی — خروجی جداگانه از predict.py
این اسکریپت نقشه بخش‌بندی‌شده (خروجی predict.py) را می‌گیرد و طبق شرح خدمات فاز ۴ تولید می‌کند:
    - جمع‌بندی گروه‌های کانی‌شناسی (فلزی / غیرفلزی / اکسیدی)
    - درجه آزادی کانی‌ها (Liberation Degree)
    - محاسبه تقریبی Cu، Fe، S بر اساس استوکیومتری
    - فایل خروجی استاندارد (JSON) قابل استفاده در تحلیل‌های مهندسی

اجرا:
    python mineralogy_report.py --image path/to/image.png --checkpoint checkpoints/best_model.pth --output report.json
"""
import argparse
import json
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from model import UNet
from mineral_properties import MINERAL_PROPERTIES

BACKGROUND_CLASSES = {0, 6}  # کلاس‌هایی که "کانی هدف" محسوب نمی‌شوند (پس‌زمینه/گانگ)


def get_segmentation_mask(image_path, checkpoint_path, patch_size, device):
    """اجرای مدل و برگرداندن نقشه پیش‌بینی‌شده (آرایه اعداد کلاس)"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    n_classes = len(class_names)

    model = UNet(n_channels=3, n_classes=n_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_resized = image.resize((patch_size, patch_size), Image.BILINEAR)
    image_np = np.array(image_resized, dtype=np.float32) / 255.0
    image_t = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(image_t)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    return pred, class_names


def compute_group_summary(mask, n_classes):
    """جمع‌بندی درصد پیکسلی هر گروه کانی‌شناسی (فلزی/غیرفلزی/باطله)"""
    total = mask.size
    group_totals = {"metallic": 0, "non_metallic": 0, "oxide": 0, "gangue": 0}
    per_mineral = {}

    for cls_id in range(n_classes):
        props = MINERAL_PROPERTIES.get(cls_id)
        if props is None:
            continue
        pct = float((mask == cls_id).sum()) / total * 100
        per_mineral[props["name_fa"]] = round(pct, 3)
        group = props["group"]
        if group in group_totals:
            group_totals[group] += pct

    group_totals = {k: round(v, 3) for k, v in group_totals.items()}
    return per_mineral, group_totals


def compute_liberation_degree(mask, n_classes):
    """
    درجه آزادی هر کانی: درصد سطح آن کانی که به‌صورت دانه مستقل (بدون همسایگی
    با کانی هدف دیگر) در تصویر است، در مقابل بخشی که با کانی دیگر ترکیب/قفل شده.
    روش: هر ناحیه پیوسته (connected component) از یک کلاس را جدا می‌کنیم،
    مرز آن را با ۱ پیکسل گسترش می‌دهیم و کلاس‌های همسایه را بررسی می‌کنیم.
    اگر تنها همسایه، پس‌زمینه/گانگ باشد -> دانه «آزاد».
    اگر همسایه کانی هدف دیگری باشد -> دانه «قفل‌شده/ترکیبی».

    توجه: این یک تخمین دوبعدی بر مبنای تصویر مقطع است (Liberation کلاسیک عموماً
    نیازمند تحلیل استریولوژیک سه‌بعدی دارد)؛ برای گزارش مهندسی نهایی باید توسط
    کارشناس مینرالوژی صحه‌گذاری شود.
    """
    liberation = {}
    structure = np.ones((3, 3), dtype=int)  # همسایگی ۸-اتصالی

    for cls_id in range(n_classes):
        if cls_id in BACKGROUND_CLASSES:
            continue
        binary = (mask == cls_id)
        if binary.sum() == 0:
            continue

        labeled, n_components = ndimage.label(binary, structure=structure)
        free_area = 0
        locked_area = 0

        for comp_id in range(1, n_components + 1):
            component_mask = (labeled == comp_id)
            dilated = ndimage.binary_dilation(component_mask, structure=structure)
            border = dilated & ~component_mask
            neighbor_classes = set(mask[border].tolist())
            neighbor_classes.discard(cls_id)

            # اگر همسایه‌ها فقط پس‌زمینه/گانگ باشند -> آزاد
            is_free = neighbor_classes.issubset(BACKGROUND_CLASSES)
            area = component_mask.sum()
            if is_free:
                free_area += area
            else:
                locked_area += area

        total_area = free_area + locked_area
        liberation_pct = (free_area / total_area * 100) if total_area > 0 else 0.0
        props = MINERAL_PROPERTIES[cls_id]
        liberation[props["name_fa"]] = {
            "liberation_degree_percent": round(liberation_pct, 2),
            "n_grains": int(n_components),
        }

    return liberation


def compute_stoichiometry(per_mineral_pct, n_classes):
    """
    تخمین درصد وزنی Cu، Fe، S بر اساس درصد سطحی هر کانی، چگالی و فرمول شیمیایی.
    توجه: این یک تقریب است — درصد سطحی معادل درصد حجمی فرض شده (فرض استاندارد
    استریولوژی مقطع صاف) و سپس با چگالی به درصد وزنی نسبی تبدیل می‌شود.
    برای دقت تحلیلی بالا، باید با نتایج آزمایش شیمیایی (مثل ICP یا XRF) اعتبارسنجی شود.
    """
    weighted_mass = 0.0
    Cu_mass = 0.0
    Fe_mass = 0.0
    S_mass = 0.0

    for cls_id in range(n_classes):
        props = MINERAL_PROPERTIES.get(cls_id)
        if props is None:
            continue
        pct_area = per_mineral_pct.get(props["name_fa"], 0.0) / 100.0
        mass_contribution = pct_area * props["density"]  # وزن نسبی متناسب با حجم*چگالی
        weighted_mass += mass_contribution
        Cu_mass += mass_contribution * props["Cu_frac"]
        Fe_mass += mass_contribution * props["Fe_frac"]
        S_mass += mass_contribution * props["S_frac"]

    if weighted_mass == 0:
        return {"Cu_wt_percent": 0.0, "Fe_wt_percent": 0.0, "S_wt_percent": 0.0}

    return {
        "Cu_wt_percent": round(Cu_mass / weighted_mass * 100, 3),
        "Fe_wt_percent": round(Fe_mass / weighted_mass * 100, 3),
        "S_wt_percent": round(S_mass / weighted_mass * 100, 3),
    }


def generate_report(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask, class_names = get_segmentation_mask(args.image, args.checkpoint, args.patch_size, device)
    n_classes = len(class_names)

    per_mineral_pct, group_totals = compute_group_summary(mask, n_classes)
    liberation = compute_liberation_degree(mask, n_classes)
    stoichiometry = compute_stoichiometry(per_mineral_pct, n_classes)

    report = {
        "image": args.image,
        "mineral_percentages": per_mineral_pct,
        "group_summary_percent": group_totals,
        "liberation_degree": liberation,
        "stoichiometry_estimate": stoichiometry,
        "notes": (
            "درجه آزادی و استوکیومتری تخمین دوبعدی/سطحی هستند و باید توسط "
            "کارشناس مینرالوژی/زمین‌شناسی صحه‌گذاری شوند."
        ),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"✓ گزارش مهندسی مینرالوژی ذخیره شد: {args.output}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--output", type=str, default="mineralogy_report.json")
    parser.add_argument("--patch_size", type=int, default=256)
    args = parser.parse_args()

    generate_report(args)
