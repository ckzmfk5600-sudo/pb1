import json

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# ── 페이지 설정 ─────────────────────────────────────────
st.set_page_config(page_title="혈구 판독 도우미", layout="wide")

IMG_SIZE = 96        # 학습 때와 같은 크기
CONF_MIN = 0.60      # 1위 확률이 이보다 낮으면 판독 보류
GAP_MIN = 0.15       # 1위와 2위 차이가 이보다 작으면 판독 보류
MIN_SIDE = 28        # 이보다 작은 사진은 차단
DARK_MAX = 40        # 평균 밝기가 이보다 낮으면 차단

CELL_INFO = {
    "호염기구": "과립이 짙은 보라색으로 핵을 가릴 만큼 많음",
    "호산구": "주황 · 붉은 굵은 과립, 핵이 보통 2엽",
    "적혈모구": "적혈구가 되기 전 단계, 둥글고 진한 핵",
    "미성숙 과립구": "골수구 · 후골수구 등 호중구가 되기 전 단계",
    "림프구": "작고 둥근 핵이 세포 대부분을 차지",
    "단핵구": "가장 큰 백혈구, 강낭콩 · 접힌 모양의 핵",
    "호중구": "가장 흔한 백혈구, 핵이 3~5엽으로 나뉨",
    "혈소판": "핵이 없는 작은 조각",
}


# ── 모델 불러오기 (한 번만) ──────────────────────────────
@st.cache_resource
def load_models():
    model = keras.models.load_model("blood_model.keras")
    with open("class_names.json", encoding="utf-8") as f:
        names = json.load(f)
    return model, names


model, NAMES = load_models()


# ── 예측 함수 (Colab 셀 10과 같음) ───────────────────────
def preprocess(img):
    """PIL 사진 → (1, 96, 96, 3), 0~1"""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return (np.array(img) / 255.0)[np.newaxis, ...]


def predict_blood(img):
    """PIL 사진 → {세포 이름: 확률} (8종류, 합 1)"""
    p = model.predict(preprocess(img), verbose=0)[0]
    return {name: float(v) for name, v in zip(NAMES, p)}


# ── 안전 함수 ───────────────────────────────────────────
def is_grayscale(img, tol=12):
    """R · G · B 차이가 거의 없으면 흑백 (12주차 함수 그대로)"""
    a = np.array(img.convert("RGB")).astype(int)
    return (np.abs(a[..., 0] - a[..., 1]).mean() < tol
            and np.abs(a[..., 1] - a[..., 2]).mean() < tol)


def check_image(img):
    """판독하면 안 되는 사진이면 안내 문구, 괜찮으면 None"""
    if min(img.size) < MIN_SIDE:
        return f"사진이 너무 작습니다 (가로 · 세로 {MIN_SIDE}픽셀 이상)."
    if is_grayscale(img):
        return "흑백 사진입니다. 혈액 도말 현미경 컬러 사진만 올려 주세요."
    if np.array(img.convert("L")).mean() < DARK_MAX:
        return "사진이 너무 어둡습니다. 밝게 찍은 현미경 사진을 올려 주세요."
    return None


def judge(result):
    """1위 · 2위 확률로 판독 / 판독 보류 결정"""
    ranked = sorted(result.items(), key=lambda t: -t[1])
    (n1, p1), (n2, p2) = ranked[0], ranked[1]
    sure = p1 >= CONF_MIN and (p1 - p2) >= GAP_MIN
    return ranked, sure


# ── 화면 ───────────────────────────────────────────────
st.title("혈구 판독 도우미")
st.caption("수업용 시제품입니다. 결과는 진단이 아닌 참고용이며, "
           "최종 판독은 임상병리사 · 의사가 합니다.")

with st.sidebar:
    st.header("사용 방법")
    st.markdown(
        "1. 혈액 도말 현미경 **컬러** 사진을 올립니다\n"
        "2. 세포 1개가 가운데 오도록 자른 사진이 좋습니다\n"
        "3. 1위 세포와 상위 3개 후보를 확인합니다"
    )
    st.divider()
    st.subheader("판독 기준")
    st.markdown(
        f"- 1위 확률 **{CONF_MIN*100:.0f}% 이상**이고\n"
        f"- 1위와 2위 차이 **{GAP_MIN*100:.0f}%p 이상**이면 판독\n"
        "- 아니면 **판독 보류** (전문가 확인 권장)"
    )
    st.divider()
    st.caption("데이터: BloodMNIST (MedMNIST v2) · 모델: MobileNetV2 전이학습")

tab1, tab2 = st.tabs(["판독", "세포 종류 안내"])

with tab1:
    up = st.file_uploader("혈액 도말 현미경 사진 (PNG · JPG)",
                          type=["png", "jpg", "jpeg"])
    if up is None:
        st.info("왼쪽 사용 방법을 참고해 사진을 올려 주세요.")
        st.stop()

    img = Image.open(up)
    c1, c2 = st.columns([1, 2])
    c1.image(img, caption="올린 사진", use_container_width=True)

    problem = check_image(img)
    if problem:
        c2.error(problem)
        st.stop()

    result = predict_blood(img)
    ranked, sure = judge(result)
    top_name, top_p = ranked[0]

    with c2:
        st.metric("1위 세포", top_name, f"{top_p*100:.1f}%", delta_color="off")
        if sure:
            st.success(f"판독: **{top_name}** — {CELL_INFO.get(top_name, '')}")
        else:
            st.warning(f"판독 보류 — 1위 {top_name} {top_p*100:.1f}% · "
                       f"2위 {ranked[1][0]} {ranked[1][1]*100:.1f}%")
            st.info("판단이 애매한 사진입니다. 재검사를 권장하며, "
                    "선임 임상병리사나 진단검사의학과 전문의에게 확인하세요.")

        st.subheader("상위 3개 후보")
        for name, p in ranked[:3]:
            st.write(f"{name} {p*100:.1f}%")
            st.progress(p)

    with st.expander("8종류 전체 확률 보기"):
        st.dataframe(
            {"세포": [n for n, _ in ranked],
             "확률(%)": [round(p * 100, 1) for _, p in ranked]},
            hide_index=True,
        )

with tab2:
    st.subheader("앱이 구별하는 혈구 8종류")
    for name in NAMES:
        st.markdown(f"- **{name}**: {CELL_INFO.get(name, '')}")
    st.caption("미성숙 과립구 · 단핵구 · 호중구는 모양이 비슷해 "
               "모델이 가장 자주 헷갈리는 세포입니다 (평가 혼동행렬 기준).")
