"""StudyReady: detect stationery in one image and compare counts with a checklist."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("STUDYREADY_MODEL", ROOT / "models" / "final.pt"))
TARGETS = ("ballpen", "notebook", "eraser")
LABELS = {"ballpen": "Bút bi", "notebook": "Vở", "eraser": "Tẩy"}


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO26n…")
def load_model(path: str) -> YOLO:
    return YOLO(path)


def normalize_name(value: object) -> str:
    return "".join(char for char in str(value).lower() if char.isalnum())


def class_to_target(names: dict[int, str] | list[str]) -> dict[int, str]:
    items = names.items() if isinstance(names, dict) else enumerate(names)
    aliases = {
        "ballpen": {"ballpen", "ballpoint", "ballpointpen", "pen"},
        "notebook": {"notebook"},
        "eraser": {"eraser"},
    }
    mapping: dict[int, str] = {}
    for class_id, name in items:
        normalized = normalize_name(name)
        for target, variants in aliases.items():
            if normalized in variants:
                mapping[int(class_id)] = target
    return mapping


st.set_page_config(page_title="StudyReady", page_icon="🎒", layout="centered")
st.title("🎒 StudyReady")
st.caption("Chụp hoặc tải ảnh đồ dùng để kiểm tra checklist trước khi đi học.")

if not MODEL_PATH.is_file():
    st.error(f"Chưa tìm thấy trọng số mô hình: `{MODEL_PATH}`")
    st.info(
        "Đặt checkpoint YOLO26n tại đường dẫn trên hoặc cấu hình đường dẫn khác bằng "
        "biến môi trường `STUDYREADY_MODEL`."
    )
    st.stop()

uploaded = st.file_uploader("Chọn ảnh đồ dùng", type=("jpg", "jpeg", "png", "webp"))
use_example = st.checkbox("Thử ảnh mẫu validation")
st.subheader("Checklist cần mang")
columns = st.columns(3)
required = {
    target: column.number_input(
        LABELS[target], min_value=0, max_value=20, value=1, step=1, key=f"required_{target}"
    )
    for target, column in zip(TARGETS, columns)
}
confidence = st.slider("Độ tin cậy tối thiểu", min_value=0.05, max_value=0.95, value=0.80, step=0.05)

image = None
if use_example:
    example_path = ROOT / "docs" / "demo" / "input-example.jpg"
    if example_path.is_file():
        image = Image.open(example_path).convert("RGB")
        st.caption("Ảnh mẫu lấy từ validation của Stationary Items Dataset v8.")
    else:
        st.error("Không tìm thấy ảnh mẫu trong `docs/demo/input-example.jpg`.")
elif uploaded is not None:
    image = Image.open(uploaded).convert("RGB")

if image is not None:
    model = load_model(str(MODEL_PATH))
    mapping = class_to_target(model.names)
    if set(mapping.values()) != set(TARGETS):
        st.error(f"Mô hình không có đủ ba lớp StudyReady. Nhãn hiện có: {model.names}")
        st.stop()

    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    counts = {target: 0 for target in TARGETS}
    if result.boxes is not None:
        for class_id in result.boxes.cls.tolist():
            target = mapping.get(int(class_id))
            if target is not None:
                counts[target] += 1
    missing = {target: max(int(required[target]) - counts[target], 0) for target in TARGETS}

    st.subheader("Kết quả nhận diện")
    image_col, count_col = st.columns((3, 2))
    image_col.image(result.plot()[:, :, ::-1], caption="Ảnh với bounding box", use_container_width=True)
    for target in TARGETS:
        count_col.metric(LABELS[target], f"{counts[target]} / {int(required[target])}")
        if missing[target]:
            count_col.warning(f"Còn thiếu {missing[target]} {LABELS[target].lower()}")
        else:
            count_col.success("Đủ")

    if all(value == 0 for value in missing.values()):
        st.success("Checklist đã đủ theo những gì nhìn thấy trong ảnh.")
    else:
        st.warning("Checklist còn thiếu đồ. Hãy kiểm tra các món được liệt kê ở trên.")

st.caption("Vật bị che khuất hoặc nằm ngoài khung hình có thể không được nhận diện.")
