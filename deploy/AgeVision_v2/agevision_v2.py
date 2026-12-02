"""AgeVision v2 inference (Mac / yerel).

Klasör düzeni (BIM435_Final içinde):
  models/v2/agevision_v2_config.json
  models/v2/scaler_mu.npy, scaler_sd.npy
  models/v2/clip_head_seed42.keras, clip_head_seed7.keras
  models/v2/cnn_v2_multidomain.keras
  assets/yunet.onnx

Kurulum (.venv içinde):  pip install open_clip_torch
İlk çalıştırmada CLIP ağırlıkları internetten indirilir (ViT-L-14 ~900 MB).

Kullanım:
  from agevision_v2 import AgeVisionV2
  av = AgeVisionV2()
  print(av.predict_path('foto.jpg'))
"""
import json
import os

# Canlı sürüm: Keras modelleri TensorFlow yerine PyTorch arka ucuyla yüklenir (sonuçlar aynı,
# bellek ve kurulum boyutu çok daha küçük). KERAS_BACKEND, keras import edilmeden önce ayarlanmalı.
os.environ.setdefault("KERAS_BACKEND", "torch")

import cv2
import keras
import numpy as np
import open_clip
import torch
import torch.nn.functional as F

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class AgeVisionV2:
    def __init__(self, model_dir="models/v2", yunet_path="assets/yunet.onnx", margin=1.4, score_threshold=0.6):
        self.cfg = json.load(open(f"{model_dir}/agevision_v2_config.json"))
        self.margin = margin
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.clip, _, _ = open_clip.create_model_and_transforms(
            self.cfg["clip_model"], pretrained=self.cfg["clip_pretrained"])
        self.clip = self.clip.to(self.dev).eval()
        self.mu = np.load(f"{model_dir}/scaler_mu.npy")
        self.sd = np.load(f"{model_dir}/scaler_sd.npy")
        self.heads = [keras.models.load_model(f"{model_dir}/{h}", compile=False) for h in self.cfg["heads"]]
        self.cnn = keras.models.load_model(f"{model_dir}/{self.cfg['cnn']}", compile=False)
        self.det = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), score_threshold, 0.3, 5000)

    # ---------- yüz bulma ve kırpma ----------
    def detect(self, bgr, max_side=640):
        """YuNet büyük çözünürlükte (ör. 4000x3000 selfie) kadrajı dolduran yüzü parçalara bölüyor.
        Bu yüzden tespiti en uzun kenarı ~max_side olan küçültülmüş kopyada yapıp
        kutu + landmark koordinatlarını orijinal ölçeğe geri çeviriyoruz."""
        h, w = bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        img = bgr if s == 1.0 else cv2.resize(bgr, (int(round(w * s)), int(round(h * s))),
                                              interpolation=cv2.INTER_AREA)
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        if faces is None:
            return []
        faces = faces.copy()
        faces[:, :14] /= s  # x, y, w, h + 5 landmark (x, y); son sütun skor
        return sorted(faces.tolist(), key=lambda f: f[2] * f[3], reverse=True)  # büyükten küçüğe

    def crop(self, bgr, face, margin=None):
        """YuNet kutusunun merkezinden, en uzun kenar x margin boyutunda kare kırpma (RGB döner)."""
        m = self.margin if margin is None else margin
        x, y, w, h = face[:4]
        cx, cy, s = x + w / 2, y + h / 2, max(w, h) * m
        x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
        x1, y1 = int(round(cx + s / 2)), int(round(cy + s / 2))
        P = int(s) + 2
        big = cv2.copyMakeBorder(bgr, P, P, P, P, cv2.BORDER_REPLICATE)
        c = big[y0 + P:y1 + P, x0 + P:x1 + P]
        return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)

    # ---------- tahmin ----------
    @torch.no_grad()
    def _clip_feature(self, x64):
        b = torch.from_numpy(x64[None]).permute(0, 3, 1, 2).float() / 255.0
        b = F.interpolate(b, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        b = ((b - CLIP_MEAN) / CLIP_STD).to(self.dev)
        f = self.clip.encode_image(b) + self.clip.encode_image(torch.flip(b, dims=[3]))
        return F.normalize(f.float(), dim=-1).cpu().numpy()

    def predict_face(self, rgb_crop):
        # Eğitim verisiyle aynı yol: 64x64'e küçült, sonra CLIP için 224'e büyüt
        x64 = cv2.resize(rgb_crop, (64, 64), interpolation=cv2.INTER_AREA)
        z = ((self._clip_feature(x64) - self.mu) / self.sd).astype("float32")
        p_clip = float(np.mean([h.predict(z, verbose=0).ravel()[0] for h in self.heads]))
        xc = x64[None].astype("float32")
        p_cnn = float((self.cnn.predict(xc, verbose=0).ravel()[0]
                       + self.cnn.predict(xc[:, :, ::-1, :].copy(), verbose=0).ravel()[0]) / 2)
        c = self.cfg
        raw = c["w_clip"] * p_clip + (1 - c["w_clip"]) * p_cnn
        full = (raw - c["deshrink_a"]) / c["deshrink_b"]
        age = float(np.clip(c["alpha"] * full + (1 - c["alpha"]) * raw, 1, 100))
        return {"age": age, "clip": p_clip, "cnn": p_cnn, "uncalibrated": raw}

    def predict_bgr(self, bgr, face_index=0, margin=None):
        faces = self.detect(bgr)
        if not faces:
            return None
        crop = self.crop(bgr, faces[min(face_index, len(faces) - 1)], margin)
        out = self.predict_face(crop)
        out["n_faces"] = len(faces)
        out["crop"] = crop
        return out

    def predict_path(self, path, **kw):
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        out = self.predict_bgr(bgr, **kw)
        if out is not None:
            out.pop("crop")
        return out
