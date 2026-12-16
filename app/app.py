"""Streamlit web app for Arabic-Indic handwritten number recognition."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from models import MODEL_FILES, load_checkpoint  # noqa: E402
from pipeline import NumberRecognizer, to_arabic  # noqa: E402

MODEL_LABELS = {"Custom CNN": "custom", "ResNet18 (transfer)": "transfer"}


@st.cache_resource(max_entries=2)
def get_recognizer(key: str) -> NumberRecognizer:
    path = ROOT / "models" / MODEL_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run `python src/train.py --model both` first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(key, str(path), device)
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28, device=device))  # warm up CUDA kernels once
    return NumberRecognizer(model, device)


def pil_to_bgr(img: Image.Image, rotate_deg: int) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if rotate_deg:
        img = img.rotate(-rotate_deg, expand=True)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def show_result(title: str, res) -> None:
    st.subheader(title)
    if not res.digits:
        st.warning("لم يتم اكتشاف أرقام واضحة في الصورة. جرّب إضاءة أوضح أو تباين أعلى.")
        st.image(
            res.binary,
            caption="Binary mask",
            alt="Preprocessed black-and-white mask with no detected digit regions",
            clamp=True,
            width="stretch",
        )
        return

    avg_conf = float(np.mean(res.confidences)) * 100
    c1, c2, c3 = st.columns([2, 2, 1.5])
    c1.metric("الرقم بالعربية (Arabic-Indic)", res.arabic)
    c2.metric("الرقم بالإنجليزية (Western)", res.digits)
    c3.metric("متوسط الثقة / الزمن", f"{avg_conf:.1f}% · {res.ms:.1f} ms")

    col1, col2 = st.columns(2)
    col1.image(
        cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB),
        caption=f"Detected digits ({len(res.boxes)})",
        alt=f"Input photo annotated with {len(res.boxes)} boxes predicting {res.digits}",
        width="stretch",
    )
    col2.image(
        res.binary,
        caption="Preprocessed binary mask",
        alt="Thresholded white-on-black foreground mask used for contour segmentation",
        clamp=True,
        width="stretch",
    )

    st.markdown("**الأرقام المقصوصة (`28×28`):**")
    per_row = min(len(res.crops), 10)
    for start in range(0, len(res.crops), per_row):
        cols = st.columns(per_row)
        for offset, col in enumerate(cols):
            idx = start + offset
            if idx >= len(res.crops):
                break
            d, conf = res.digits[idx], res.confidences[idx] * 100
            col.image(
                res.crops[idx],
                alt=f"Normalized digit {idx + 1} predicted as {d} with {conf:.0f}% confidence",
                clamp=True,
                width=72,
            )
            col.caption(f"**{to_arabic(d)}** ({d}) · {conf:.0f}%")


st.set_page_config(page_title="Arabic-Indic number recognition", page_icon=":material/pin:", layout="wide")
st.title(":material/pin: Arabic-Indic handwritten number recognition")
st.caption("قراءة الأرقام العربية الهندية المكتوبة بخط اليد (٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩) ومقارنة Custom CNN و ResNet18")

with st.sidebar:
    st.header("الإعدادات")
    model_choice = st.radio(
        "اختر الموديل",
        ["Custom CNN", "ResNet18 (transfer)", "Compare Both"],
        key="model_choice",
    )
    source = st.segmented_control(
        "مصدر الصورة",
        ["رفع صورة", "الكاميرا"],
        default="رفع صورة",
        key="input_source",
    ) or "رفع صورة"
    rotate_deg = st.segmented_control(
        "تدوير الصورة (درجة)",
        [0, 90, 180, 270],
        default=0,
        key="rotate_deg",
    ) or 0
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    st.info(f"Device: `{dev_name}`")

uploaded = (
    st.file_uploader(
        "ارفع صورة رقم مكتوب بخط اليد",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="uploader",
    )
    if source == "رفع صورة"
    else st.camera_input("صوّر الرقم المكتوب بخط اليد أمام الكاميرا", key="camera")
)

if uploaded is None:
    st.info("ارفع صورة أو استخدم الكاميرا لبدء التعرّف على الرقم.")
else:
    bgr = pil_to_bgr(Image.open(uploaded), rotate_deg=int(rotate_deg))
    if model_choice == "Compare Both":
        res_c = get_recognizer("custom").predict_image(bgr)
        res_t = get_recognizer("transfer").predict_image(bgr)
        if res_c.digits and res_c.digits == res_t.digits:
            st.success(f"الموديلان متفقان على النتيجة: **{res_c.arabic}** (`{res_c.digits}`)")
        elif res_c.digits or res_t.digits:
            st.warning(f"اختلاف بين الموديلين — Custom CNN: `{res_c.digits}` | ResNet18: `{res_t.digits}`")
        show_result("Custom CNN (Residual)", res_c)
        st.divider()
        show_result("ResNet18 (transfer)", res_t)
    else:
        show_result(model_choice, get_recognizer(MODEL_LABELS[model_choice]).predict_image(bgr))
