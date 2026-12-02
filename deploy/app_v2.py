"""AgeVision v2 - Streamlit demo.

BIM435_Final klasörünün İÇİNE koyun ve oradan çalıştırın:
    streamlit run app_v2.py

Beklenen düzen:
    BIM435_Final/app_v2.py
    BIM435_Final/AgeVision_v2/agevision_v2.py
    BIM435_Final/models/v2/...
    BIM435_Final/assets/yunet.onnx
İsteğe bağlı ("en benzer eğitim yüzleri" için): ~/Downloads/X.npy, y.npy, feat_ViT-B-16.npy
"""
import hashlib
import os
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "AgeVision_v2"))
from agevision_v2 import AgeVisionV2  # noqa: E402

st.set_page_config(page_title="AgeVision v2", page_icon="🧓", layout="wide")

ZS_AGES = np.arange(1, 91)
ZS_TEMPLATES = ["a photo of a {} year old person.",           # Deney 29'daki üç şablon
                "a photo of a person who is {} years old.",
                "a close-up photo of the face of a {} year old."]
ZS_SCALES = [25, 50, 100]
RIDGE_ALPHA = 1000.0       # Deney 29: valA'da seçilen
KNN_K, KNN_TAU = 20, 0.02  # Deney 28: valA'da seçilen
MIX_W_MLP = 0.85           # Deney 28: MLP + kNN karışımında MLP payı
# Deney 27/28/29 valB kaynak dengeli MAE (sohbette paylaşılan gerçek çıktılar)
VALB = {"zs": 8.139, "lin": 5.342, "mlp": 4.951, "knn": 5.621, "mix": 4.938, "cnn": 7.564, "final": 4.922}

# Colab Deney 27, kilitli test kümesi (bir kez çalıştırıldı). Sohbette paylaşılan gerçek çıktılar.
KNOWN_TEST = pd.DataFrame([
    ["CLIP zero-shot (eğitimsiz)", None, None, None, None, None, "Ölçülmedi, Colab hücresiyle ölçülecek"],
    ["CLIP linear probe", None, None, None, None, None, "Ölçülmedi, Colab hücresiyle ölçülecek"],
    ["CNN V2 Multi-Domain", 6.802, 7.321, 7.220, 33.4, 49.7, ""],
    ["CLIP ViT-B/16 + MLP", 4.826, 4.804, 4.942, 44.9, 64.1, ""],
    ["Ensemble (W=0.95)", 4.794, 4.778, 4.922, 44.9, 64.2, ""],
    ["AgeVision v2 final (kalibrasyonlu)", 4.804, 4.786, 4.891, 44.6, 63.8, ""],
], columns=["Model", "Overall MAE", "Domain MAE", "Yaş dengeli MAE", "±3 yıl (%)", "±5 yıl (%)", "Not"])
KNOWN_GROUPS = pd.DataFrame({
    "Yaş grubu": ["0-12", "13-19", "20-25", "26-29", "30-39", "40-49", "50-59", "60-69", "70+"],
    "Final MAE": [1.76, 3.99, 3.83, 3.31, 4.67, 6.01, 6.24, 6.90, 7.31],
    "CNN MAE": [4.82, 9.04, 5.58, 5.09, 5.85, 6.90, 7.43, 8.70, 11.58],
})


# ---------- model ve veri (bir kez yüklenir) ----------
@st.cache_resource(show_spinner="Model yükleniyor (ilk açılış 1-2 dk sürebilir)...")
def load_model():
    return AgeVisionV2(model_dir=os.path.join(BASE, "models", "v2"),
                       yunet_path=os.path.join(BASE, "assets", "yunet.onnx"))


@st.cache_resource(show_spinner="Zero-shot metin özellikleri hesaplanıyor (bir kez)...")
def zero_shot_text_features(_av, template):
    import open_clip
    import torch
    tok = open_clip.get_tokenizer(_av.cfg["clip_model"])
    with torch.no_grad():
        t = _av.clip.encode_text(tok([template.format(a) for a in ZS_AGES]).to(_av.dev)).float()
        t = t / t.norm(dim=-1, keepdim=True)
    return t.cpu().numpy()


def ridge_fit(Z, y, w, alpha):
    """sklearn.linear_model.Ridge(alpha).fit(Z, y, sample_weight=w) ile aynı çözüm (kesişimli)."""
    zm, ym = (w @ Z) / w.sum(), float(w @ y) / w.sum()
    Zc, yc = Z - zm, y - ym
    Zw = Zc * w[:, None]
    A = Zw.T @ Zc
    A[np.diag_indices_from(A)] += alpha
    coef = np.linalg.solve(A, Zw.T @ yc)
    return coef, ym - zm @ coef


@st.cache_resource(show_spinner="Eğitim verisi yükleniyor ve doğrusal model kuruluyor (bir kez)...")
def load_train_bank(x_path, y_path, f_path, tr_path, csv_path, _mu, _sd):
    """Deney 28/29 ile aynı kurulum: yalnızca train indeksleri; ridge kaynak dengeli ağırlıkla."""
    bank = {"error": None, "ridge": None, "ridge_note": ""}
    for p in (x_path, y_path, f_path, tr_path):
        if not os.path.exists(p):
            bank["error"] = (f"`{p}` bulunamadı (canlı sürümde ~575 MB'lık eğitim verisi yüklü değil; "
                             "bu bölüm yalnız yerel kurulumda çalışır)")
            return bank
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path).reshape(-1).astype("float32")
    feat = np.load(f_path).astype("float32")
    tr = np.load(tr_path).astype(int)
    if not (len(X) == len(y) == len(feat)) or tr.max() >= len(y):
        bank["error"] = f"dosyalar uyumsuz: X {X.shape}, y {y.shape}, özellik {feat.shape}, train max {tr.max()}"
        return bank
    F = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    bank.update(X=X, tr=tr, Ftr=F[tr], ytr=y[tr])
    # Doğrusal model (linear probe): standardize CLIP özellikleri + ridge, kaynak dengeli ağırlık
    if not os.path.exists(csv_path):
        bank["ridge_note"] = f"`{csv_path}` yok, kaynak (UTKFace/AgeDB/APPA) ağırlıkları uygulanamadı"
        return bank
    src = pd.read_csv(csv_path)["source"].astype(str).values
    if len(src) != len(y):
        bank["ridge_note"] = f"final_dataset.csv satır sayısı ({len(src)}) y ile ({len(y)}) uyuşmuyor"
        return bank
    s = src[tr]
    counts = pd.Series(s).value_counts()
    w = np.array([len(s) / (len(counts) * counts[k]) for k in s], dtype="float64")
    Z = ((feat[tr] - _mu) / _sd).astype("float64")
    bank["ridge"] = ridge_fit(Z, y[tr].astype("float64"), w, RIDGE_ALPHA)
    return bank


def to_bgr(file):
    """Yüklenen dosyayı BGR numpy dizisine çevirir; telefon fotoğraflarındaki EXIF dönmesini düzeltir."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def filter_faces(faces, min_area_ratio=0.2, overlap=0.5):
    """Hatalı kutuları ele: en büyüğün %20'sinden küçük olanlar ve daha büyük bir kutunun
    içine büyük ölçüde (alanının yarısından fazlası) giren kutular."""
    if not faces:
        return faces
    biggest = faces[0][2] * faces[0][3]  # detect() büyükten küçüğe sıralı döner
    kept = []
    for f in faces:
        x, y, w, h = f[:4]
        if w * h < min_area_ratio * biggest:
            continue
        inside = False
        for k in kept:
            kx, ky, kw, kh = k[:4]
            iw = max(0, min(x + w, kx + kw) - max(x, kx))
            ih = max(0, min(y + h, ky + kh) - max(y, ky))
            if iw * ih > overlap * w * h:
                inside = True
                break
        if not inside:
            kept.append(f)
    return kept


def draw_boxes(bgr, faces, selected):
    out = bgr.copy()
    t = max(2, int(round(max(out.shape[:2]) / 300)))
    for i, f in enumerate(faces):
        x, y, w, h = [int(round(v)) for v in f[:4]]
        color = (0, 200, 0) if i == selected else (0, 165, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
        cv2.putText(out, str(i + 1), (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, t * 0.5, color, t)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def detailed_predict(av, rgb_crop):
    """AgeVisionV2.predict_face ile birebir aynı hesap, ama her alt modelin çıktısını da döndürür."""
    x64 = cv2.resize(rgb_crop, (64, 64), interpolation=cv2.INTER_AREA)
    feat = av._clip_feature(x64)                       # (1, D), L2 normalize, flip toplamlı
    z = ((feat - av.mu) / av.sd).astype("float32")
    heads = [float(h.predict(z, verbose=0).ravel()[0]) for h in av.heads]
    p_clip = float(np.mean(heads))
    xc = x64[None].astype("float32")
    cnn_a = float(av.cnn.predict(xc, verbose=0).ravel()[0])
    cnn_b = float(av.cnn.predict(xc[:, :, ::-1, :].copy(), verbose=0).ravel()[0])
    p_cnn = (cnn_a + cnn_b) / 2
    c = av.cfg
    raw = c["w_clip"] * p_clip + (1 - c["w_clip"]) * p_cnn
    full = (raw - c["deshrink_a"]) / c["deshrink_b"]
    age = float(np.clip(c["alpha"] * full + (1 - c["alpha"]) * raw, 1, 100))
    return {"age": age, "clip": p_clip, "cnn": p_cnn, "uncalibrated": raw, "heads": heads,
            "cnn_orig": cnn_a, "cnn_flip": cnn_b, "feat": feat[0], "crop": rgb_crop, "x64": x64}


def zero_shot(av, feat, template, scale):
    T = zero_shot_text_features(av, template)
    logits = scale * (T @ feat)                        # 100 = CLIP'in kendi ölçeği
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return float((p * ZS_AGES).sum()), p


if "results" not in st.session_state:
    st.session_state.results = []      # gerçek yaşı girilmiş tahminler
if "pred_cache" not in st.session_state:
    st.session_state.pred_cache = {}   # aynı yüz için tekrar tekrar tahmin yapmamak için

st.title("AgeVision v2 — Yüzden Yaş Tahmini")
st.caption("CLIP ViT-B/16 + MLP başlık ve Multi-Domain CNN topluluğu, YuNet ile yüz bulma.")

try:
    av = load_model()
except Exception as e:  # dosya yolu / kurulum hatasını anlaşılır göster
    st.error(f"Model yüklenemedi: {e}\n\nKlasör düzenini ve `pip install` adımlarını kontrol edin.")
    st.stop()

# ---------- kenar çubuğu ----------
st.sidebar.header("Fotoğraf")
source = st.sidebar.radio("Kaynak", ["Dosya yükle", "Kamera"], horizontal=True)
if source == "Dosya yükle":
    file = st.sidebar.file_uploader("JPG / PNG seçin", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Fotoğraf çekin")

with st.sidebar.expander("Eğitim verisi dosyaları (benzer yüzler için)"):
    dl = os.path.expanduser("~/Downloads")
    x_path = os.path.expanduser(st.text_input("X.npy", os.path.join(dl, "X.npy")))
    y_path = os.path.expanduser(st.text_input("y.npy", os.path.join(dl, "y.npy")))
    f_path = os.path.expanduser(st.text_input("CLIP özellikleri", os.path.join(dl, f"feat_{av.cfg['clip_model']}.npy")))
    tr_path = os.path.expanduser(st.text_input("train_idx.npy", os.path.join(dl, "train_idx.npy")))
    csv_path = os.path.expanduser(st.text_input("final_dataset.csv", os.path.join(dl, "final_dataset.csv")))
with st.sidebar.expander("Zero-shot ayarı"):
    zs_template = st.selectbox("Şablon", ZS_TEMPLATES)
    zs_scale = st.selectbox("Ölçek", ZS_SCALES, index=2)
    st.caption("valB 8,139 değeri Deney 29'da valA'da seçilen şablon/ölçekle ölçüldü "
               "(secimler.json). Aynı sayıyla karşılaştırmak için onu seçin.")

tab_pred, tab_detail, tab_known = st.tabs(["🎯 Tahmin", "🔬 Model detayları", "📊 Bilinen test sonuçları"])

out, true_age, name = None, None, None
with tab_pred:
    if file is None:
        st.info("Soldan bir fotoğraf yükleyin ya da kamerayı seçin.")
    else:
        data = file.getvalue()
        key = hashlib.md5(data).hexdigest() + "_v2det"
        name = getattr(file, "name", "kamera.jpg")
        bgr = to_bgr(file)
        faces = filter_faces(av.detect(bgr))

        if not faces:
            st.warning("Bu fotoğrafta yüz bulunamadı. Yüzün net, önden ve yeterince büyük göründüğü "
                       "bir fotoğraf deneyin (çok karanlık, bulanık veya yandan çekilmiş olmasın).")
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width="stretch")
        else:
            idx = 0
            if len(faces) > 1:
                idx = st.sidebar.selectbox(
                    f"{len(faces)} yüz bulundu, hangisi?", range(len(faces)),
                    format_func=lambda i: f"Yüz {i + 1}" + (" (en büyük)" if i == 0 else ""))

            col_img, col_res = st.columns([3, 2])
            with col_img:
                st.image(draw_boxes(bgr, faces, idx), caption=f"{name} — yeşil kutu: seçili yüz",
                         width="stretch")

            ck = (key, idx)
            if ck not in st.session_state.pred_cache:
                with st.spinner("Tahmin ediliyor..."):
                    st.session_state.pred_cache[ck] = detailed_predict(av, av.crop(bgr, faces[idx]))
            out = st.session_state.pred_cache[ck]

            with col_res:
                st.image(out["crop"], caption="Modele giren kırpılmış yüz", width=200)
                st.markdown(f"<div style='font-size:64px;font-weight:700;line-height:1.1'>"
                            f"{out['age']:.1f} yaş</div>", unsafe_allow_html=True)
                st.caption("Nihai tahmin (CLIP + CNN ağırlıklı, kalibre edilmiş)")
                c1, c2 = st.columns(2)
                c1.metric("CLIP tahmini", f"{out['clip']:.1f}")
                c2.metric("CNN tahmini", f"{out['cnn']:.1f}")
                st.caption(f"İki model arasındaki fark: {abs(out['clip'] - out['cnn']):.1f} yıl. "
                           "Ayrıntı için 'Model detayları' sekmesine bakın.")

                st.divider()
                true_age = st.number_input("Gerçek yaş (isteğe bağlı)", min_value=0, max_value=120,
                                           value=None, step=1, key=f"true_{key}_{idx}")
                if true_age is not None:
                    err = out["age"] - true_age
                    st.metric("Hata", f"{abs(err):.1f} yıl",
                              delta=f"{err:+.1f} ({'fazla' if err > 0 else 'az'} tahmin)",
                              delta_color="off")
                    if st.button("Tabloya ekle", type="primary"):
                        st.session_state.results.append({
                            "dosya": name, "yüz": idx + 1, "gerçek": int(true_age),
                            "tahmin": round(out["age"], 2), "clip": round(out["clip"], 2),
                            "cnn": round(out["cnn"], 2), "hata": round(err, 2),
                            "mutlak_hata": round(abs(err), 2)})
                        st.success("Eklendi.")

    # ---------- oturum tablosu ----------
    if st.session_state.results:
        st.divider()
        st.subheader("Gerçek fotoğraf testi (bu oturum)")
        df = pd.DataFrame(st.session_state.results)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fotoğraf sayısı", len(df))
        m2.metric("MAE (nihai)", f"{df['mutlak_hata'].mean():.2f}")
        m3.metric("MAE (yalnız CLIP)", f"{(df['clip'] - df['gerçek']).abs().mean():.2f}")
        m4.metric("MAE (yalnız CNN)", f"{(df['cnn'] - df['gerçek']).abs().mean():.2f}")
        st.dataframe(df, width="stretch", hide_index=True)
        b1, b2 = st.columns([1, 1])
        b1.download_button("CSV indir", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="agevision_gercek_test.csv", mime="text/csv")
        if b2.button("Son satırı sil"):
            st.session_state.results.pop()
            st.rerun()

# ---------- model detayları ----------
with tab_detail:
    if out is None:
        st.info("Önce 'Tahmin' sekmesinde yüz içeren bir fotoğraf yükleyin.")
    else:
        c = av.cfg
        st.subheader("Bu yüz için her modelin tahmini")
        NA = float("nan")

        try:
            zs_age, zs_p = zero_shot(av, out["feat"], zs_template, zs_scale)
            zs_note = f"Hiç eğitilmedi. '{zs_template.format('X')}', X=1..90, ölçek {zs_scale}"
        except Exception as e:
            zs_age, zs_p, zs_note = NA, None, f"Hesaplanamadı: {e}"

        bank = load_train_bank(x_path, y_path, f_path, tr_path, csv_path, av.mu, av.sd)
        q = out["feat"] / (np.linalg.norm(out["feat"]) + 1e-8)
        lin_age, knn_age, nn, sim = NA, NA, None, None
        if bank["error"]:
            lin_note = knn_note = f"Hesaplanamadı: {bank['error']}"
        else:
            if bank["ridge"] is not None:
                coef, icpt = bank["ridge"]
                z = (out["feat"] - av.mu) / av.sd
                lin_age = float(z @ coef + icpt)
                lin_note = f"Standardize CLIP özellikleri üstünde ridge (alpha={RIDGE_ALPHA:g}), kaynak dengeli"
            else:
                lin_note = f"Hesaplanamadı: {bank['ridge_note']}"
            sim_all = bank["Ftr"] @ q
            nn = np.argsort(-sim_all)[:KNN_K]
            sim = sim_all[nn]
            wk = np.exp((sim - sim[0]) / KNN_TAU)
            knn_age = float((wk * bank["ytr"][nn]).sum() / wk.sum())
            knn_note = f"Eğitim kümesinde en benzer {KNN_K} yüzün benzerlik ağırlıklı (tau={KNN_TAU}) yaş ortalaması"
        mix_age = MIX_W_MLP * out["clip"] + (1 - MIX_W_MLP) * knn_age

        OUT_ = "Karar dışı / karşılaştırma"
        rows = [
            ["CLIP zero-shot", zs_age, OUT_, zs_note, VALB["zs"]],
            ["CLIP + doğrusal model (ridge)", lin_age, OUT_, lin_note, VALB["lin"]],
        ]
        for hname, p in zip(c["heads"], out["heads"]):
            rows.append([f"CLIP + MLP ({hname.replace('clip_head_', '').replace('.keras', '')})", p,
                         "MLP ortalamasına girer", "Bizim eğittiğimiz MLP başlığı, tek seed", NA])
        rows += [
            ["CLIP + MLP (ortalama)", out["clip"], f"Karışımda ağırlık {c['w_clip']:.2f}", "İki seed'in ortalaması", VALB["mlp"]],
            [f"CLIP kNN (k={KNN_K})", knn_age, OUT_, knn_note, VALB["knn"]],
            [f"MLP + kNN (MLP payı {MIX_W_MLP})", mix_age, OUT_,
             f"{MIX_W_MLP}·MLP + {1 - MIX_W_MLP:.2f}·kNN", VALB["mix"]],
            ["CNN Multi-Domain (orijinal)", out["cnn_orig"], "CNN ortalamasına girer", "64x64 girdi", NA],
            ["CNN Multi-Domain (aynalı)", out["cnn_flip"], "CNN ortalamasına girer", "Yatay çevrilmiş görüntü (TTA)", NA],
            ["CNN Multi-Domain (ortalama)", out["cnn"], f"Karışımda ağırlık {1 - c['w_clip']:.2f}",
             "Orijinal + aynalı ortalaması", VALB["cnn"]],
            [f"Karışım (W={c['w_clip']:.2f})", out["uncalibrated"], "Kalibrasyondan önce",
             f"{c['w_clip']:.2f}·MLP + {1 - c['w_clip']:.2f}·CNN", NA],
            ["AgeVision v2 nihai", out["age"], "EKRANDAKİ SONUÇ",
             f"Ortalamaya yönelme düzeltmesi (a={c['deshrink_a']:.2f}, b={c['deshrink_b']:.3f}, alpha={c['alpha']})",
             VALB["final"]],
        ]
        det = pd.DataFrame(rows, columns=["Model", "Tahmin (yaş)", "Nihai karardaki rolü", "Açıklama",
                                          "valB dengeli MAE"])
        det["Tahmin (yaş)"] = det["Tahmin (yaş)"].astype(float).round(1)
        if true_age is not None:
            det.insert(2, "Hata (yıl)", (det["Tahmin (yaş)"] - true_age).round(1))
            st.caption(f"Gerçek yaş: {true_age}. Hata = tahmin − gerçek (pozitif: fazla tahmin).")
        st.dataframe(det, width="stretch", hide_index=True,
                     column_config={"valB dengeli MAE": st.column_config.NumberColumn(format="%.3f")})
        st.caption("valB dengeli MAE: doğrulama kümesinin dokunulmamış yarısında, UTKFace/AgeDB/APPA-REAL "
                   "MAE'lerinin ortalaması (Deney 27-29). Boş olanlar ayrı ölçülmedi. "
                   "'Karar dışı' satırlar nihai tahmini değiştirmez.")

        chart = det.dropna(subset=["Tahmin (yaş)"]).set_index("Model")[["Tahmin (yaş)"]]
        if true_age is not None:
            chart["Gerçek yaş"] = float(true_age)
        st.bar_chart(chart, horizontal=True, stack=False)

        if zs_p is not None:
            with st.expander("Zero-shot olasılık dağılımı (CLIP yaşı metinle eşleştirince)"):
                st.area_chart(pd.DataFrame({"olasılık": zs_p}, index=pd.Index(ZS_AGES, name="yaş")))
                st.caption("Hiç yaş verisiyle eğitilmemiş CLIP'in yaş bilgisinin ne kadarını 'bildiğini' gösterir.")

        st.divider()
        st.subheader("Eğitim kümesinden en benzer yüzler (kNN'nin baktığı yüzler)")
        if bank["error"]:
            st.warning(f"Bu bölüm gösterilemedi: {bank['error']}. Yolları kenar çubuğundaki "
                       "'Eğitim verisi dosyaları' bölümünden düzeltin.")
        else:
            cols = st.columns(5)
            for col, j, sj in zip(cols, nn[:5], sim[:5]):
                col.image(np.asarray(bank["X"][bank["tr"][j]]), width=96)
                col.caption(f"{bank['ytr'][j]:.0f} yaş · benzerlik {sj:.3f}")
            st.caption(f"İlk 5 komşu gösteriliyor; kNN tahmini {KNN_K} komşuyla hesaplandı "
                       f"(yaş aralığı {bank['ytr'][nn].min():.0f}–{bank['ytr'][nn].max():.0f}). "
                       "Not: komşu aynı kişinin başka fotoğrafı olabilir.")

# ---------- bilinen test sonuçları ----------
with tab_known:
    st.subheader("Kilitli test kümesi sonuçları (Colab, Deney 27)")
    st.caption("Test kümesi UTKFace + AgeDB + APPA-REAL, 64x64. Domain MAE = üç kaynağın MAE ortalaması; "
               "yaş dengeli MAE = yaş gruplarının MAE ortalaması.")
    st.dataframe(KNOWN_TEST, width="stretch", hide_index=True)
    st.subheader("Yaş grubuna göre MAE (test)")
    st.dataframe(KNOWN_GROUPS, width="stretch", hide_index=True)
    st.bar_chart(KNOWN_GROUPS.set_index("Yaş grubu"), stack=False)
