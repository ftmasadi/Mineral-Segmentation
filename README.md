# بخش‌بندی معنایی کانی‌ها با U-Net

پروژه آموزش شبکه U-Net برای بخش‌بندی پیکسلی کانی‌ها (کالکوپیریت، پیریت، کالکوسیت، کوولیت، بورنیت، گانگ) در تصاویر میکروسکوپی مقاطع نازک/صیقلی.

## ساختار پروژه
```
mineral-segmentation/
├── images/           # تصاویر خام میکروسکوپی (خروجی export از QuPath)
├── masks/            # ماسک‌های تک‌کاناله متناظر (خروجی export از QuPath)
├── checkpoints/       # مدل‌های ذخیره‌شده حین آموزش
├── model.py           # معماری U-Net
├── dataset.py           # کلاس Dataset برای خواندن جفت (تصویر, ماسک)
├── losses.py             # Loss ترکیبی Dice + CrossEntropy وزن‌دار
├── train.py                # اسکریپت آموزش
├── predict.py                # اجرای مدل روی تصویر جدید + گزارش درصد کانی‌ها
└── requirements.txt
```

## نام‌گذاری فایل‌ها (مهم)
هر تصویر در `images/` باید یک ماسک هم‌نام با پسوند `_mask` در `masks/` داشته باشد:
```
images/R1-1-20X.png
masks/R1-1-20X_mask.png
```
این دقیقاً همان خروجی اسکریپت Groovy است که در QuPath استفاده کردیم.

## نصب
```bash
pip install -r requirements.txt
```

## آموزش مدل
```bash
python train.py --images_dir images --masks_dir masks --epochs 50 --batch_size 4
```
بهترین مدل به‌طور خودکار در `checkpoints/best_model.pth` ذخیره می‌شود.

## دو خروجی جداگانه (طبق شرح خدمات)

### ۱) خروجی بخش‌بندی خام — `predict.py`
```bash
python predict.py --image path/to/new_image.png --checkpoint checkpoints/best_model.pth --output result.png
```
خروجی: تصویر نقشه رنگی بخش‌بندی‌شده + درصد ساده هر کانی در ترمینال.

### ۲) گزارش کامل مهندسی مینرالوژی — `mineralogy_report.py`
```bash
python mineralogy_report.py --image path/to/new_image.png --checkpoint checkpoints/best_model.pth --output report.json
```
خروجی: فایل JSON استاندارد شامل:
- درصد سطحی هر کانی
- جمع‌بندی گروه‌های کانی‌شناسی (فلزی / غیرفلزی / اکسیدی / گانگ)
- درجه آزادی هر کانی (بر پایه تحلیل connected-component و همسایگی دانه‌ها)
- تخمین درصد وزنی Cu، Fe، S بر اساس استوکیومتری و چگالی (`mineral_properties.py`)

⚠️ توجه: مقادیر درجه آزادی و استوکیومتری در این نسخه **تخمین دوبعدی/سطحی** هستند (بر پایه مقطع صاف تصویر، نه حجم سه‌بعدی واقعی نمونه) و باید قبل از استفاده در گزارش رسمی توسط کارشناس مینرالوژی/زمین‌شناسی صحه‌گذاری شوند. فرمول‌های شیمیایی و چگالی‌های کانی‌ها در `mineral_properties.py` قابل ویرایش‌اند.

## نکات مهم فنی
- **کلاس‌ها**: ترتیب و اسم کلاس‌ها در `train.py` (متغیر `CLASS_NAMES`) باید دقیقاً با ترتیب کلاس‌هایی که در QuPath annotation زدید یکی باشد.
- **عدم تعادل داده**: کلاس‌های کم‌نمونه (مثل کوولیت) به‌صورت خودکار وزن بیشتری در تابع loss می‌گیرند (`compute_class_weights` در `dataset.py`).
- **حداقل داده**: برای نتیجه قابل‌قبول حداقل چند ده تصویر annotation‌شده توصیه می‌شود؛ با تعداد کمتر هم می‌توان pipeline را تست کرد و بعداً داده اضافه کرد.

## استفاده در Google Colab
فایل `train_colab.ipynb` را باز کنید — شامل کلون کردن این ریپو و اجرای مستقیم آموزش روی GPU رایگان کولب است.
