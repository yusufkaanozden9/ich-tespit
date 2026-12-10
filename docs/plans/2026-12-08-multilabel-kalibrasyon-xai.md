# Geliştirme planı (revize): çok etiketli karar, epidural zayıflığı, aşırı öğrenme, doğrulanmış Grad-CAM

Tarih: 2026-12-08. Bu planı başka bir oturum (Fable) uygulayacak. Kullanıcı Colab'da eğitimi kendisi çalıştıracak.
Revizyonun dayanağı ilk tam eğitimin gerçek çıktıları: `stage1/log.jsonl`, `stage2/test_report.json`,
`stage2/test_predictions.csv` (111.156 test kesiti, 3.201 seri) ve `gradcam_examples.png`.

## 0. İlk eğitimde neler çıktı (ölçülmüş)

**Test özeti:**

| | wlogloss | AUC any | EDH | IPH | IVH | SAH | SDH | seri AUC any |
|---|---|---|---|---|---|---|---|---|
| Aşama 1 | 0.0738 | 0.983 | 0.970 | 0.990 | 0.996 | 0.974 | 0.974 | 0.9825 |
| Aşama 1+2 | **0.0595** | 0.986 | 0.973 | 0.991 | 0.996 | 0.979 | 0.979 | 0.9825 |

Bulgular (test_predictions.csv analizinden):

1. **Kanal sırası hatası — düzeltildi.**
   - Sorun: `preprocess.py` (beyin, subdural, kemik) sırasındaki diziyi BGR'ymiş gibi kaydediyor. `SliceDataset` okurken kanalları
     ters çeviriyor. Sonuçta model **(kemik, subdural, beyin)** sırasıyla eğitildi. DICOM'dan çalışan `Predictor` ise
     (beyin, subdural, kemik) veriyordu, yani demo modele ters kanallarla giriş yapıyordu.
   - Düzeltme: `Predictor.model_inputs()` eklendi ve `test_dicom_path_matches_training_channel_order` testi yazıldı.
     Model eğitildiği sırayla çalışmaya devam ediyor, yeniden eğitim gerekmiyor.
   - Notebook 03 figürü de kemik penceresini "beyin" diye gösteriyordu, o da düzeltildi.
   - **HF Space'e `ich/` klasörü yeniden yüklenmeli.** Bunu notebook 03'ün son hücreleri yapıyor.
2. **Görseldeki "tek sınıf, 1.00" model hatası değil, figür kodunun hatasıydı.**
   - Başlık sadece `argmax` alt tipini yazıyordu.
   - Örnekler `p2_any`'ye göre en emin 6 kesitten seçilmişti, yani seçim yanlılığı vardı.
   - Model 6 sigmoid çıkışlı ve çok etiketli.
3. **Yine de çok etiketli eksik sayım var.**
   - Kanamalı kesitlerde gerçek ortalama alt tip sayısı 1.37. Model 0.5 eşiğinde ortalama 1.08 alt tip tahmin ediyor.
   - ≥2 alt tipli 4.286 test kesitinde tüm alt tipleri bulma oranı sadece **%47**.
   - En iyi F1 eşikleri (aşama 2): EDH 0.14, IPH 0.30, IVH 0.38, SAH 0.38, SDH 0.44, any 0.46. 0.5 sabit eşiği alt tipler için
     fazla yüksek. → **T1 birinci öncelik.**
4. **Kalibrasyon:**
   - Aşama 1 `any`'yi abartıyor: ortalama tahmin 0.173, gerçek oran 0.135, ECE 0.038. Bu, dengeli epoch kaynaklı önsel
     kaymasının ta kendisi.
   - Aşama 2 ise neredeyse kalibre: ECE `any` 0.0055, alt tipler ≤0.004.
   - → T3 küçüldü: kalibrasyonu ölçüp raporlamak yeterli. Platt opsiyonel, sadece holdout'ta iyileştirirse.
5. **En zayıf nokta epidural (EDH).**
   - Kesit AP 0.27, seri AP 0.34. 0.5 eşiğinde recall %13.
   - EDH kesitlerinde modelin ortalama `p_subdural` değeri 0.47. Model epiduralı **subdural ile karıştırıyor** (ikisi de
     kafatasına bitişik kanama).
   - Testte sadece 56 EDH serisi var, güven aralığı geniş olacak.
6. **Aşama 1 aşırı öğreniyor.**
   - Val wlogloss en iyi değerine epoch 2'de ulaşıyor (0.0802). Epoch 7'de 0.0974'e çıkıyor.
   - EDH val AUC 0.956'dan 0.893'e düşüyor.
   - `best.pt` epoch 2 (EMA). 8 epoch'un 5'i boşa gitti.
   - Sebep: dengeli örneklemede pozitifler her epoch tekrar görülüyor ve LR uzun süre yüksek kalıyor. → **T6 artık zorunlu.**
7. Aşama 2 kesit loss'unu belirgin düşürüyor (0.0738 → 0.0595), ama **seri düzeyi `any` AUC'yi artırmıyor** (0.9825 = 0.9825).
   Hiyerarşi çelişkisi (alt tip > any + 0.05) aşama 1'de %0.45, aşama 2'de %1.8. → T5.
8. Grad-CAM örneklerinde 3. ve 5. örneğin haritası frontal kafatası/saçlı deri bölgesinde yoğunlaşıyor. Görüntü yanlış
   pencereyle çizildiği için gözle hüküm verilemiyor. Nicel kontrol (T4) şart.

## Değişmez kurallar (uygulayan oturum için)

- `best.pt` ve `seq_best.pt` mevcut haliyle yüklenebilir kalmalı:
  - state_dict anahtarları değişmemeli;
  - yeni ckpt alanları opsiyonel olmalı;
  - eski ckpt'de yoksa varsayılan, mevcut davranış olmalı.
- Kanal sırası: modele giriş her zaman `SliceDataset` sırası, yani (kemik, subdural, beyin) × 3 kesit. Yeni kod DICOM/görüntü
  yolundan giriş üretiyorsa `Predictor.model_inputs()` kullanmalı.
- **Test seti bir kez kullanılır.** Eşik, kalibrasyon ve model seçimi aşama-2 holdout'unda (val kovası 82-84) yapılır.
  Aşama-1 model seçimi val'de yapılır. İlk test raporu zaten görüldü. Yeni denemeler de val/holdout ile seçilmeli, teste
  bakılarak ayar yapılmamalı.
- Kullanıcının yerel makinesinde eğitim veya veri işleme çalışmaz. Yerelde yalnızca `pytest -q` çalışır (CPU'da, sentetik veriyle).
  Her yeni modülün testi olmalı. Şu an 21 test var ve hepsi geçiyor.
- Notebook'lar `scripts/make_notebooks.py` ile üretilir. `.ipynb` dosyasını elle düzenleme.
- Commit'ler `main`'e push edilir. `docs/COLAB_REHBERI.md` Türkçe tutulur, README İngilizce.

## Görevler (öncelik sırasıyla)

### T1. Çok etiketli karar katmanı — `ich/decision.py` (yeni) · yeniden eğitim yok

- `tune_thresholds(y, p, mode)`: sınıf başına eşik taraması (0.01-0.99), holdout'ta yapılır.
  - `f1`: F1'i en yükseğe çıkaran eşik.
  - `sens`: `any` için duyarlılık ≥ 0.95, alt tipler için ≥ 0.80 sağlayan en yüksek eşik.
  - İki çalışma noktası da `thresholds.json` içine yazılır.
- Hiyerarşi kuralı: `any` kararı için `max(p_any, max p_alt)` kullanılır. Ham olasılıklar değişmez. Çelişki oranı raporlanır.
- Seri düzeyi: `p_seri = max_kesit p`. Seri eşikleri ayrıca ayarlanır (`series` anahtarı).
- `train_seq.py` sonunda holdout'ta eşikler ayarlanır ve dosya `seq_best.pt` yanına yazılır. `Predictor` dosya varsa okur.
- Kabul ölçütü: test raporunda tahmin edilen etiket sayısı gerçeğe yaklaşmalı (1.08 → ~1.3). ≥2 alt tipli kesitlerde tüm alt
  tipleri bulma oranı %47'nin belirgin üstüne çıkmalı.

### T2. Çok etiketli metrikler + güven aralığı — `ich/metrics.py` · yeniden eğitim yok

`multilabel_report(y, p, thr)` şunları üretsin:
- Sınıf başına precision, recall, specificity, F1 ve **AP**.
- Makro ve mikro F1, exact-match, Hamming loss.
- Etiket kardinalitesi: gerçek ve tahmin.
- ≥2 alt tipli kesitlerde tüm alt tipleri bulma oranı.
- **Karışıklık matrisi:** gerçek alt tip satırlarda, tahmin edilen alt tipler sütunlarda. EDH→SDH karışmasını gösterir.
- Seri düzeyinde aynı metrikler.
- **Hasta düzeyinde bootstrap ile %95 güven aralığı** (1000 tekrar), AUC, AP ve F1 için.

`test_report.json` dosyasına `multilabel`, `confusion`, `ci95` ve `calibration` (ECE/Brier) anahtarları eklenir.
Mevcut anahtarlar korunur.

İlk analizi yeniden üretmek için `scripts/analyze_predictions.py <test_predictions.csv>` yazılsın. CPU'da saniyeler sürer.
Notebook 03'te de çalışır.

### T3. Kalibrasyon raporu — `ich/calibration.py` (yeni) · küçük

- Sınıf başına ECE (15 kova), Brier skoru ve güvenilirlik diyagramı (PNG). Aşama 1 ve aşama 2 için ayrı ayrı.
- Aşama 1'de önsel kayması düzeltmesini göster: `logit + log(π/(1-π)) - log(π_tr/(1-π_tr))`. Burada `π_tr` dengeli epoch'taki
  pozitif oranı. Ne kadar düzelttiği raporlanır. README için iyi bir açıklama olur.
- Platt ölçekleme yalnızca holdout wlogloss'u düşürürse `calibration.json` dosyasına yazılır ve `Predictor` tarafından uygulanır.

### T4. Grad-CAM: her pozitif sınıf için harita + nicel doğrulama — `ich/xai.py` (yeni) · yeniden eğitim yok

- `Predictor.gradcam(..., layer="last"|"mid")`: son katman 384 px'te 12×12 kalıyor, `mid` stride-16 bir bloğa hook takar
  (timm'de doğrula). Opsiyonel olarak HiResCAM.
- Nicel kontroller (~500 test pozitif kesiti):
  1. **Kafa içi enerji oranı:** CAM kütlesinin kafatası içi yumuşak dokuya (HU 0-100, kemik hariç) düşen payı. Ayrıca
     kafatası/saçlı deri payı ayrı raporlanır. Bulgu 8'i doğrudan test eder.
  2. **Model rastgeleleştirme sağlamlık testi** (Adebayo 2018): son bloklar rastgeleleştirilir, orijinal CAM ile Spearman korelasyonu
     ölçülür.
  3. Sınıfa duyarlılık: aynı kesitte farklı sınıfların CAM'leri birbirinden ne kadar farklı.
- Yeni örnek ızgarası:
  - Örnekler rastgele seçilir: TP, FN ve çok etiketli vakalar. **En emin 6 değil.**
  - Beyin penceresi kullanılır.
  - Her örnekte gerçek etiket kümesi ve eşikli tahmin kümesi, her pozitif sınıf için ayrı CAM.
  - EDH→SDH karışması örnekleri ayrı bir panelde gösterilir.
- Çıktılar `xai_report.json` ve PNG dosyaları.

### T5. Seri düzeyi aşama 2 iyileştirmesi — `ich/model.py`, `ich/train_seq.py` · ucuz (dakikalar)

- `SeqModel`'e opsiyonel **seri başlığı** ekle (`series_head=True`): attention-pooling + 6 çıkış. Bu başlık seri etiketiyle
  (`max` kesit etiketi) eğitilir. Loss = kesit loss + λ·seri loss.
- Eski ckpt'de `series_head` yoksa False kabul edilir, yükleme bozulmaz.
- Seçim holdout'ta yapılır. Seri AUC/AP yükselmezse kapalı bırakılır ve sonuç "denendi" diye raporlanır.
- Hiyerarşi cezası (opsiyonel): `relu(σ(z_alt) - σ(z_any))`.

### T6. Aşama-1 yeniden eğitimi: aşırı öğrenme + epidural — `ich/train_slice.py`, `ich/dataset.py` · Colab ~3-5 saat

Yeni bayraklar. Varsayılanları mevcut davranış olmalı ki eski komut aynı sonucu versin:
- `--drop-path` (timm `drop_path_rate`). Öneri 0.2.
- `--class-oversample "epidural:3"`: `epoch_indices` içinde EDH pozitif kesitleri epoch başına k kez alınır. Deterministik kalmalı,
  resume bozulmamalı.
- `--loss {bce,asl}`: Asymmetric Loss (γ-=4, γ+=0, clip 0.05).
- `--early-stop N`: val wlogloss N epoch iyileşmezse durur. `last.pt` epoch sonunda yine yazılır.
- Önerilen deney (tek koşu, Colab bütçesi sınırlı):
  `--epochs 4 --drop-path 0.2 --class-oversample epidural:3 --neg-ratio 2 --out .../stage1_v2`
  Kısa cosine programı aşırı öğrenmeyi sınırlar. Daha fazla negatif önsel kaymasını azaltır.
- Seçim **val**'de yapılır: wlogloss ve EDH AP v1'den (epoch 2) iyiyse v2 kullanılır. Ardından notebook 03 v2 ile yeniden
  çalışır ve test raporu son kez üretilir.
- v1 ve v2'nin val eğrileri (`log.jsonl`) README'de karşılaştırılır. Aşırı öğrenme bulgusu ve çözümü portföy hikâyesinin
  parçasıdır.
- Notebook 02'ye `STAGE1_OUT`/`EXTRA_ARGS` değişkenleri eklenir. Notebook 03'e de hangi stage1 klasörünün kullanılacağı
  parametre olarak verilir.

### T7. Dış doğrulama: CQ500 + BHX kutuları — `notebooks/04_external_cq500.ipynb`, `ich/external.py` · opsiyonel, ~2 saat

- **CQ500** (qure.ai):
  - ~491 çekim, çekim düzeyi etiketler (3 radyolog, çoğunluk oyu). ICH/IPH/IVH/SDH/EDH/SAH sınıflarıyla birebir örtüşüyor.
  - Lisans CC BY-NC-SA 4.0. İndirme bağlantısını ve boyutunu doğrula.
  - Hasta hasta indir → işle → sil. İlerleme Drive'daki bir JSON'da tutulur.
  - Seri seçimi: yumuşak doku kernel, ~5 mm aksiyel.
  - DICOM yolu kullanıldığı için `Predictor.model_inputs()` zorunlu.
- **BHX** (PhysioNet `bhx-brain-bounding-box`, CQ500 üzerine kanama kutuları):
  - Lisansı PhysioNet sayfasında doğrula. AWS kaydı CC BY-SA 4.0 diyor. Kullanılan sürüm rapora yazılır.
  - Kutular SOPInstanceUID ile eşlenir.
  - `preprocess_series(..., return_boxes=True)` seçeneği eklenir. Varsayılan dönüş değeri aynı kalır. Bununla kutular 384 px
    uzayına taşınır.
  - Metrikler: pointing game ve kutu içi CAM enerjisi.
- Rapor: RSNA testiyle yan yana AUC/AP, RSNA eşikleriyle duyarlılık/özgüllük ve güven aralığı.

### T8. Arayüz, README, notebook'lar

- `app/app.py`:
  - "Tespit edilen kanamalar" listesi: eşiği geçen tüm sınıflar. Çalışma noktası seçilebilir (yüksek duyarlılık / F1).
  - Pozitif her sınıf için CAM seçici. `argmax` kalkar.
  - Kesit grafiğinde eşik çizgileri.
- README:
  - Sonuç tablosu ilk test sonuçlarıyla dolduruldu. T1-T6 sonrası şunlar eklenir: AP, F1@eşik, duyarlılık/özgüllük, %95 GA,
    ECE, seri düzeyi sonuçlar.
  - Yeni bölümler: "What went wrong and what I fixed" (kanal sırası, aşırı öğrenme, EDH→SDH karışması), "Are the heatmaps
    faithful?", "External validation" (T7 yapılırsa).
- Notebook 03:
  - `train_seq` eşikleri yazar, sonra `analyze_predictions`, güvenilirlik diyagramı, XAI raporu ve yeni ızgara çalışır.
  - HF'ye `thresholds.json` (ve varsa `calibration.json`) da yüklenir.
  - **Space'e güncel `ich/` yüklenir** (kanal düzeltmesi için).

## Uygulama sırası

1. T2 → T1 → T3. Sentetik testler: ayrılabilir veride F1=1, hiyerarşi kuralı, ECE hesabı, bootstrap'ın hastaya göre örneklemesi.
2. T4. Sahte modelle CAM şekli, enerji oranı ∈ [0,1], rastgeleleştirme testi.
3. T5. Eski `seq_best.pt` biçimi yüklenmeye devam etmeli, bunun testi yazılır.
4. T6. `epoch_indices` oversample'ın deterministik olduğu ve varsayılanın eski çıktıyla birebir aynı kaldığı testlerle gösterilir.
5. T8. Uygulama eski ckpt ile `thresholds.json` olmadan da çalışmalı.
6. T7, kullanıcı isterse.

## Kullanıcının Colab'da yapacakları

1. Fable T1-T5 ve T8'i bitirince: notebook 03 → **Run all**. Mevcut v1 modelle, ~1 saat. Yeni rapor, ızgara ve Space güncellemesi
   burada.
2. Notebook 02'yi v2 ayarlarıyla çalıştır (T6, ~3-5 saat, kaldığı yerden devam edebilir).
3. v2 val'de daha iyiyse notebook 03'ü v2 klasörüyle tekrar **Run all**. Son test raporu bu olur.
4. (Opsiyonel) Notebook 04 → CQ500 dış testi.

## Kaynaklar

- RSNA 2019 ICH yarışması: https://www.rsna.org/rsnai/ai-image-challenge/rsna-intracranial-hemorrhage-detection-challenge-2019
- BHX: https://physionet.org/content/bhx-brain-bounding-box/1.1/ · https://registry.opendata.aws/bhx-brain-bounding-box/
- Zayıf denetimli ICH lokalizasyonu (Grad-CAM + BHX): https://arxiv.org/abs/2105.00781
- Adebayo ve ark. 2018 "Sanity Checks for Saliency Maps" · Ridnik ve ark. 2021 "Asymmetric Loss" · Guo ve ark. 2017
  "On Calibration of Modern Neural Networks" · Draelos & Carin 2020 "HiResCAM"

## Durum (2026-12-10)

- T1–T4 Colab'da gerçek veriyle çalıştı (v1 modeli, eval-only):
  - F1 eşikleri (holdout'ta ayarlandı): tahmin edilen tip sayısı 1.08 → 1.30 (gerçek 1.37). Çok tipli kesitlerde hepsinin bulunma oranı %46.8 → %60.6.
  - EDH duyarlılığı 0.13 → 0.35 (eşik 0.11). AP değişmedi (0.265): sıralama sorunu eşikle düzelmez → T6.
  - XAI (son katman): IPH/IVH/SAH ısısı kafa içinde (medyan %77–90). EDH'de medyan %89'u kafa dışında (n=9). SDH'de %26'sı dışarıda.
    Rastgeleleştirme Spearman ≈ 0, yani test geçti. Orta katmanla tekrar kontrol notebook 3'e eklendi.
- T6 kodu hazır: `--drop-path`, `--class-oversample`, `--loss asl`, `--early-stop`, val log'unda `ap_*`. Notebook 2 v2 için ayarlı.

## Durum (2026-12-11)

- T6 tamamlandı. v2 val'de seçildi (wlogloss 0.0779 < 0.0802). Testte aşama 1 0.0714, aşama 1+2 0.0597 (v1 0.0595). EDH değişmedi.
- XAI kesinleşti (son katman, kategori başına 80'e kadar kesit, lift = ısı payı / alan payı):
  - IPH/IVH/SAH/SDH kafa içi lift 2.3–3.2.
  - **EDH kafa içi 0.56, dışı 1.11.** Kafatası dışına bakıyor, büyük olasılıkla saçlı deri şişliği kısayolu.
  - Orta katman haritaları neredeyse düz, bu kontrol için işe yaramıyor.
- HF Gradio Space PRO istiyor (402). Demo Colab'da `gradio.live` ile çalışıyor.
- T8 README bölümleri yazıldı. Kalan: T5 (opsiyonel), T7 (CQ500 dış doğrulama, opsiyonel).
