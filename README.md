# Youtab Intent Model | شروع از اینجا

[English design](DESIGN-18-EN.md) · [Architecture](ARCHITECTURE.en.md) · [Roadmap](ROADMAP.en.md) · [Codex](CODEX-START.en.md) · [مجوز فارسی](LICENSE.fa.md) · [امنیت](.github/SECURITY.fa.md)

[English README](README.en.md) · [English instructions](AGENTS.en.md) · [English task list](TODO.en.md)

**Copyright © 2026 Youtab B.V. All rights reserved.** [Proprietary license](LICENSE).

YIM is an offline Rust research project for Persian, Dutch and English speech and text. This repository contains source code, specifications and synthetic examples. Local model files, corpora and training outputs are excluded. [Security policy](.github/SECURITY.md).

## شرح نسخهٔ اولیه پیش از ادغام

> بستهٔ مشخصات و دستور شروع پروژه مستقل YIM برای Codex. شامل کد اجرا، داده یا وزن نیست. هیچ مدل آموزش ندیده و اعداد عملکرد هدف‌اند.

## نسخهٔ ادغام‌شده

بستهٔ مشخصات و دستور شروع پروژه مستقل YIM برای Codex. شامل کد اولیه Rust و مثال است. وزن‌ها جدا هستند. آموزش YIM شروع نشده و اعداد عملکرد هدف‌اند.

## تصمیم نهایی مالک

آموزش صوت را از checkpoint اصلی FP32 تلگرام شروع کن. آموزش مرجع، ذخیره وزن مادر و ارزیابی پایه با FP32 انجام شود. پیشنهاد قبلی تبدیل پیش از آموزش در بخش ۳ با این تصمیم جایگزین شده است. FP16 تنها نسخهٔ مشتق برای ارزیابی استنتاج است. FP8 آزمایشی است. INT4 و INT8 در مسیر اصلی مجاز نیستند. هیچ وزن بازیابی‌شده از مدل کوانتایزشده را اصلی اعلام نکن.

## ترتیب مطالعه

1. [متن کامل طرح، مثال‌ها، اهداف و منابع](DESIGN-18-FA.md) شامل ۱۸ بخش و جمع‌بندی. ارجاعات چت به پیوند و فرمول‌ها به Markdown تبدیل شده‌اند.
2. [معماری اجرایی و اصلاحات](ARCHITECTURE.md) برای تفسیر تصمیم‌های جدید مقدم است.
3. [مسیر ساخت](ROADMAP.md) و [فهرست کار](TODO.md) برای پیگیری اجرا.
4. [دستور شروع Codex](CODEX-START.md) را در پروژه به Codex بده.

فقط در ریشه تعیین‌شده پروژه کار کن. نام YIM موقت است. هیچ وابستگی به سیمرغ یا LLM عمومی ایجاد نکن. فارسی، هلندی و انگلیسی هم‌اولویت‌اند. دامنه استدلال درباره مسائل تازه محدود است و خروجی ناشناخته پذیرفته می‌شود. هیچ نمره‌ای بدون اندازه‌گیری تأیید نشود.

## وضعیت فعلی

قراردادهای سه‌زبانه و اعتبارسنجی محلی تکمیل شده‌اند. [شواهد M01](docs/M01.fa.md)، [مرجع عددی M02 و بررسی وزن‌ها](docs/M02.fa.md) و [تطبیق نسخه‌ها](docs/import.fa.md) را ببینید. متن بعدی سابقهٔ شروع پروژه است.

### سابقهٔ نسخهٔ ZIP

## وضعیت M01 — در حال اجرا

ابتدا AGENTS.md را بخوان. از کد موجود ادامه بده. هر دو سند پیگیری ۱۸ محور و ۱۳ تحویل داخلی دارند. پس از تنظیم مسیرهای محلی پروژه، cargo test --locked و در PowerShell دستور زیر را اجرا کن.

```powershell
Get-Content -Raw -Encoding UTF8 examples/invoice.json | cargo run --locked --quiet
```

CLI فقط IR برچسب‌خورده را از stdin می‌گیرد و ساختار پایه را کنترل می‌کند. هیچ ابزار یا مدلی اجرا نمی‌کند. روی Linux، fmt --check، check، clippy با رد هشدار، سه تست قرارداد و smoke پذیرش فاکتور و رد ورودی ناقص و مجوز جعلی موفق شدند. ممیزی جامع امنیت، اجرای ویندوز، آموزش و سنجش مدل انجام نشده‌اند. برای تکمیل M01 تبدیل نمونه یادآور به IR، شواهد span، انواع پارامتر، اعتبار فهرست نیت‌ها و آزمون‌های امنیتی باقی مانده‌اند.

فایل weights.json مشخصات دانلود جداگانه است. مسیر checkpoint نسبت به resources/TinyASR است. از فایل محلی موجود با hash صحیح استفاده کن. نام دانلودی فایل هلندی فقط برای تشخیص آسان است. آن را خارج از فهرست آموزش در بخش ارزیابی پروژه نگه دار. وجود نوع F32 به تنهایی اصالت آموزش را ثابت نمی‌کند.
