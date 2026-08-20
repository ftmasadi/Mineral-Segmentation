"""
U-Net برای بخش‌بندی معنایی کانی‌ها در تصاویر میکروسکوپی
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """دو لایه Conv پشت‌سرهم + BatchNorm + ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool + DoubleConv برای مسیر encoder"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Upsample + concat با skip connection + DoubleConv برای مسیر decoder"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # هم‌اندازه کردن در صورت اختلاف ابعاد فرد
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                     diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net استاندارد.
    n_classes = تعداد کلاس‌های کانی + ۱ کلاس پس‌زمینه
    مثال شما: پس‌زمینه/گانگ، کالکوپیریت، پیریت، کالکوسیت، کوولیت، بورنیت -> n_classes=6 یا 7 بسته به تعریف
    """
    def __init__(self, n_channels=3, n_classes=7, base_ch=64):
        super().__init__()
        self.inc = DoubleConv(n_channels, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)
        self.down4 = Down(base_ch * 8, base_ch * 16)

        self.up1 = Up(base_ch * 16, base_ch * 8)
        self.up2 = Up(base_ch * 8, base_ch * 4)
        self.up3 = Up(base_ch * 4, base_ch * 2)
        self.up4 = Up(base_ch * 2, base_ch)

        self.outc = nn.Conv2d(base_ch, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)  # خروجی: (B, n_classes, H, W) -- logits خام


if __name__ == "__main__":
    # تست سریع شکل ورودی/خروجی
    model = UNet(n_channels=3, n_classes=7)
    dummy = torch.randn(2, 3, 256, 256)
    out = model(dummy)
    print("Input:", dummy.shape, "-> Output:", out.shape)
