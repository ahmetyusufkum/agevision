# AgeVision v2 — Streamlit Community Cloud'a canlıya alma

Bu klasör (deploy/) tek başına bir GitHub deposunun kökü olacak. Toplam ~22 MB, en büyük dosya 14,7 MB:
Git LFS gerekmez, GitHub web arayüzünden sürükle-bırak ile yüklenebilir.

## 1. GitHub deposu (5 dk)
1. github.com > sağ üst "+" > **New repository**. Ad: `agevision`. **Public** seçin
   (Community Cloud ücretsiz planda public depo en sorunsuz yol). "Create repository".
2. Açılan sayfada **"uploading an existing file"** bağlantısına tıklayın.
3. Finder'da `BIM435_Final/deploy` klasörünü açın, **Cmd+Shift+.** ile gizli dosyaları gösterin,
   klasörün İÇİNDEKİ her şeyi (`app_v2.py`, `requirements.txt`, `AgeVision_v2/`, `models/`, `assets/`,
   `.streamlit/`, `.gitignore`) seçip tarayıcıya sürükleyin. Klasör yapısı korunur.
4. "Commit changes".

## 2. Streamlit Community Cloud (5 dk + ilk kurulum ~5-10 dk)
1. share.streamlit.io > **Continue with GitHub** ile giriş, istenen izinleri onaylayın.
2. **Create app** > "Deploy a public app from GitHub".
3. Repository: `<kullanıcı-adınız>/agevision`, Branch: `main`, Main file path: `app_v2.py`.
4. **Advanced settings** > Python version: **3.13**. Save.
5. App URL'yi isterseniz değiştirin (ör. `agevision-bim435`) > **Deploy**.

İlk açılışta paketler kurulur (torch büyük olduğu için birkaç dakika), sonra CLIP ViT-B/16
ağırlıkları (~600 MB) Hugging Face'ten bir kez indirilir. "Model yükleniyor" yazısı 1-2 dk sürebilir.

## Bilinmesi gerekenler
- Bellek: konteynerde ölçülen tepe kullanım ~1,85 GB (modeller yüklü + bir tahmin). Community Cloud
  sınırı yaklaşık 2,7 GB; aynı anda çok kişi açarsa sınır aşılabilir.
- Uygulama birkaç gün kimse açmazsa uyur. **Sunumdan önce linki açıp uyandırın** (1-2 dk).
- "Eğitim kümesinden en benzer yüzler" ve ridge/kNN satırları canlıda çalışmaz: X.npy vb. ~575 MB
  eğitim verisi depoda yok. Nihai tahmin, CLIP, CNN, zero-shot ve test sonuçları sekmesi çalışır.
- Fark: canlı sürümde Keras modelleri TensorFlow yerine PyTorch arka ucuyla yüklenir. Aynı girdide
  çıktılar TF ile aynı (en büyük fark 0,00002 yıl).
- Kurulum hata verirse: "Manage app" > loglar. Torch kurulumunda disk/süre sorunu olursa bana yazın,
  CPU-only torch sürümüne geçiririz.
