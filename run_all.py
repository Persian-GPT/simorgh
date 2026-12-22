# همه‌ی مرحله‌ها پشت‌سرهم: آماده‌سازی داده، توکنایزر، آموزش
# اگه وسطش قطع شد، همین رو دوباره اجرا کن؛ مرحله‌های تموم‌شده رد می‌شن.
import argparse

import config  # noqa: F401  (تنظیم ترمینال برای فارسی)
import prepare
import tokenizer
import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="اجرای کامل از داده‌ی خام تا مدل")
    parser.add_argument("--fresh", action="store_true", help="آموزش رو از صفر شروع کن")
    args = parser.parse_args()

    print("=== مرحله ۱ از ۳: آماده‌سازی داده ===", flush=True)
    prepare.main()
    print("\n=== مرحله ۲ از ۳: توکنایزر ===", flush=True)
    tokenizer.main()
    print("\n=== مرحله ۳ از ۳: آموزش مدل ===", flush=True)
    train.main(fresh=args.fresh)
