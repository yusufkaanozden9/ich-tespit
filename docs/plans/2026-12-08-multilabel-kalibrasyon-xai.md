# Geliştirme planı: çok etiketli karar, kalibrasyon, doğrulanmış Grad-CAM, dış test

Tarih: 2026-12-08. Bu planı başka bir oturum (Fable) uygulayacak. Kullanıcı eğitimi Colab'da kendisi çalıştıracak.

## 0. Çıkış noktası: elimizde ne var, eksik ne?

Bu planın tetikleyicisi bir görsel. Görsel başka bir çalışmaya ait (ESR AI Blog, "Evaluation of techniques to improve a deep learning
algorithm for the automatic detection of intracranial haemorrhage…"). Orada modelin her BT görüntüsü için yalnızca tek bir
sınıf ve `1.00` olasılık bastığı görülüyor. Gerçek etiketler ise 2-3 kanama tipi içeriyor. Bizim modelin bu sorunlardan
hangilerini taşıdığına bakalım:

| Görseldeki sorun | Bizim kodda durum |
|---|---|
| Tek sınıf tahmini (softmax/argmax) | **Model zaten çok etiketli.** `SliceModel` 6 sigmoid çıkış veriyor, loss `weighted_bce`. **Ama karar katmanı yok.** Eşik yok, "hangi kanamalar var?" listesi çıkmıyor. `app/app.py:82` Grad-CAM'i yalnızca `argmax` alt tip için çiziyor. Yani arayüz görseldeki hatayı tekrarlıyor. |
| %100 güven / kalibrasyon | **Ölçülmüyor.** Üstelik aşama 1 dengeli epoch'larla eğitiliyor (tüm pozitifler + 1.5× negatif, pozitif oranı ~%40). Gerçek oran ~%14. Bu **önsel kayması (prior shift)** yüzünden aşama-1 olasılıkları sistematik olarak fazla yüksek çıkacak. Aşama 2 doğal dağılımda eğitildiği için bunu kısmen düzeltir, ama ölçülmeden bilinemez. |
| Grad-CAM gerçekten kanamaya mı bakıyor? | **Doğrulanmıyor.** Haritalar yalnızca gösteriliyor. Kafatası kenarına ya da artefakta bakıp bakmadığını gösteren bir kontrol yok. |
| Yalnızca 6 örnekle değerlendirme | Test raporu sadece AUC ve wlogloss içeriyor. Eşikli metrik (F1, duyarlılık), güven aralığı ve dış veri seti yok. |

Hedef: portföyde "model çok etiketli, kalibre, açıklamaları nicel olarak doğrulanmış ve başka hastanenin verisinde test edilmiş"
diyebilmek.

## Değişmez kurallar (uygulayan oturum için)

- **Aşama-1 eğitimi şu an Colab'da çalışıyor olabilir.** `ich/train_slice.py` varsayılanlarına, `SliceModel` state_dict
  anahtarlarına ve `last.pt` biçimine dokunma. Dokunursan kaldığı yerden devam etme bozulur. T6 yeni bayraklar ekler ama
  varsayılan davranış birebir aynı kalmalı.
- **Test seti bir kez kullanılır.** Eşikler, kalibrasyon ve model seçimi yalnızca aşama-2 holdout'unda (val kovası 82-84) yapılır.
  Test sadece son raporda kullanılır.
- Kullanıcının yerel makinesinde eğitim veya veri işleme çalışmaz. Yerelde yalnızca `pytest -q` çalışır (CPU'da, sentetik veriyle,
  saniyeler içinde). Her yeni modülün sentetik bir testi olmalı.
- Notebook'lar `scripts/make_notebooks.py` ile üretilir. `.ipynb` dosyasını elle düzenleme, üreteci değiştirip yeniden üret.
- Commit'ler `main`'e push edilir (kullanıcı onaylı akış). `docs/COLAB_REHBERI.md` Türkçe tutulur, README İngilizce.

## Görevler

Öncelik sırasına göre. T1-T4 ve T7 yeniden eğitim gerektirmez: aşama 1 bitince notebook 03'te çalışırlar.

### T1. Çok etiketli karar katmanı: sınıf başına eşik — `ich/decision.py` (yeni)

- `tune_thresholds(y, p, mode)` her sınıf için ayrı eşik seçer. Holdout'ta 0.01-0.99 arası taranır.
  - `mode="f1"`: F1'i en yükseğe çıkaran eşik.
  - `mode="sens"`: `any` için hedef duyarlılık (varsayılan 0.95). Bu, klinik tarama çalışma noktasıdır.
  - Sonuçta iki çalışma noktası da `thresholds.json` içine yazılır.
- Hiyerarşi tutarlılığı: bir alt tip pozitifse `any` de pozitif olmalı. Bunun için karar anında
  `p_any_eff = max(p_any, max(p_alt))` kullanılır, olasılıklar değiştirilmez. Kaç örnekte çeliştiği raporlanır.
- **Seri düzeyi karar:** `p_seri[c] = max_kesit p[c]`. Seri düzeyi için eşikler ayrıca ayarlanır (`series` anahtarı). Kesit ve seri
  eşikleri farklıdır.
- `train_seq.py` sonunda holdout tahminleriyle eşikleri ayarla ve `thresholds.json` dosyasını `seq_best.pt` yanına yaz.
  `Predictor` dosyayı varsa okusun.

### T2. Çok etiketli metrikler + güven aralığı — `ich/metrics.py`

`multilabel_report(y, p, thr)` şunları üretsin:
- Sınıf başına precision, recall (duyarlılık), specificity, F1 ve **AP (PR-AUC)**. Epidural gibi nadir sınıflarda AUC yanıltıcı olur,
  AP daha dürüst bir ölçü.
- Makro ve mikro F1, exact-match oranı, Hamming loss.
- **Etiket kardinalitesi:** gerçek ortalama etiket sayısı ile tahmin edilen ortalama sayı. Görseldeki "hep tek sınıf" hatasını
  doğrudan ölçer.
- **≥2 alt tipli örnekler:** tüm alt tiplerin bulunduğu oran ve en az birinin kaçırıldığı oran.
- **Hasta düzeyinde bootstrap ile %95 güven aralığı:** 1000 tekrar, hasta ID'ye göre yeniden örnekleme. AUC, AP ve F1 için hesaplanır.
  Aynı hastanın kesitleri bağımsız olmadığı için kesit düzeyinde bootstrap yapılmaz.

`test_report.json` dosyasına `stage1`/`stage2` altında `multilabel` ve `ci95` anahtarları eklensin. Mevcut anahtarlar
korunsun.

### T3. Kalibrasyon — `ich/calibration.py` (yeni)

- Ölçümler: sınıf başına ECE (15 kova), Brier skoru ve güvenilirlik diyagramı (matplotlib PNG).
- Düzeltme: holdout'ta sınıf başına **Platt ölçekleme** (`sigmoid(a*logit + b)`, 2 parametre/sınıf, LBFGS) ve karşılaştırma için
  sınıf başına sıcaklık. Holdout wlogloss'unu düşüren seçilir. Kalibrasyon eşik ayarından **önce** yapılır. Eşikler
  kalibre olasılıklar üzerinde ayarlanır.
- Aşama-1 ham olasılıkları için önsel kayması düzeltmesini ayrıca raporla. Bu, portföyde iyi bir açıklama olur.
  Formül: `logit' = logit + log(π_gerçek/(1-π_gerçek)) - log(π_eğitim/(1-π_eğitim))`.
- Parametreler `calibration.json` dosyasına yazılır. `Predictor.predict_series` `p_final` değerini kalibre edilmiş olarak
  döndürür. Ham olasılık da `p_raw` olarak kalır.
- Rapor: test setinde kalibrasyon öncesi ve sonrası ECE/Brier, aşama 1 ve aşama 2 ayrı ayrı.

### T4. Grad-CAM: her pozitif sınıf için ayrı harita + nicel doğrulama — `ich/inference.py`, `ich/xai.py` (yeni)

- `Predictor.gradcam(inp, class_idx, layer="last"|"mid")`:
  - EfficientNetV2-S son öznitelik haritası 384 px'te 12×12'dir, kaba kalır.
  - `"mid"` seçeneği stride-16 bir bloğa (24×24) hook takar. Blok `bb.blocks[-2]` olabilir, timm'de doğrula.
  - Varsayılan `"last"` kalsın.
- Opsiyonel olarak HiResCAM ekle (gradyan × aktivasyon, uzamsal ortalama almadan). Grad-CAM'e göre daha sadık haritalar üretir.
- **Nicel doğrulama** (`ich/xai.py`, test pozitiflerinden ~500 kesit, notebook 03'te çalışır):
  1. **Beyin içi enerji oranı:** CAM kütlesinin kafatası içi yumuşak dokuya (HU 0-100, `head_mask` içi, kemik hariç) düşen kısmı.
     Düşük oran, modelin kafatası kenarına ya da artefakta baktığını gösterir.
  2. **Model rastgeleleştirme sağlamlık testi** (Adebayo ve ark. 2018): son blokların ağırlıkları rastgeleleştirilir, CAM'ler yeniden
     hesaplanır ve orijinalle Spearman korelasyonu ölçülür. Korelasyon yüksekse harita modeli değil görüntüyü yansıtıyor demektir.
  3. T5 yapılırsa BHX kutularıyla **pointing game** ve kutu içi enerji oranı.
- Çıktılar `xai_report.json` ve bir örnek ızgarası PNG'si. Izgarada her örnek için **gerçek etiket kümesi, tahmin kümesi ve her
  pozitif sınıf için bir CAM** gösterilir. Başarısız örnekler de dahil edilir: kaçırılan alt tip ve yanlış pozitif.

### T5. Dış doğrulama: CQ500 + BHX kutuları — `notebooks/04_external_cq500.ipynb`, `ich/external.py` (yeni)

- **CQ500** (qure.ai): Hindistan'daki farklı merkezlerden ~491 BT çekimi, DICOM formatında.
  - Etiketler `reads.csv` içinde, 3 radyoloğun okuması. Çoğunluk oyu esas alınır.
  - Kapsanan sınıflar ICH, IPH, IVH, SDH, EDH, SAH. Yani bizim 6 sınıfla birebir örtüşüyor.
  - Lisans CC BY-NC-SA 4.0: ticari olmayan kullanım serbest. Veri yeniden dağıtılmaz, sadece sonuçlar yayınlanır.
  - İndirme bağlantısını ve boyutunu (~25-30 GB zip) uygulamadan önce doğrula.
  - Colab'da hasta hasta indirilir, işlenir ve silinir. Disk sınırı nedeniyle tümü aynı anda tutulmaz.
- **Seri seçimi:** her çekimde ince/kalın ve kemik/yumuşak doku kernel serileri var. Seri adı veya ConvolutionKernel bilgisine bakılarak
  **yumuşak doku, ~5 mm kalınlıkta aksiyel** seri seçilir. RSNA da buna benzer.
- **Seri düzeyi değerlendirme:** CQ500 etiketi çekim düzeyindedir. Raporlanacaklar: sınıf başına AUC ve AP, RSNA holdout eşikleriyle
  duyarlılık ve özgüllük, bootstrap güven aralığı. RSNA test sonucuyla yan yana konur, bu da alan kaymasının ölçüsü olur.
- **BHX** (PhysioNet `bhx-brain-bounding-box`, CQ500 üzerine kanama kutuları):
  - Lisans PhysioNet sayfasında doğrulanmalı. AWS kaydı CC BY-SA 4.0 diyor.
  - Hangi sürümün kullanıldığı (1.1 mi, temiz alt küme mi) rapora yazılır.
  - Kutular SOPInstanceUID ile eşlenir.
  - **Kırpma koordinatları gerekiyor.** `windowing.preprocess_series` için `return_boxes=True` seçeneği ekle. Varsayılan dönüş
    değeri değişmesin. Bu seçenekle her seri için `(y0, x0, side)` ve ölçek döner, BHX kutuları 384 px uzayına taşınır.
  - Metrikler: pointing game (CAM maksimumu kutu içinde mi) ve kutu içi CAM enerji oranı, sınıf başına.
- Tahmini Colab süresi ~1.5-2.5 saat, çoğu indirme. GPU T4.

### T6 (opsiyonel, yeniden eğitim gerektirir): model tarafı iyileştirmeler

Bunu yalnızca T2 raporu ihtiyaç gösterirse yap. Örneğin epidural recall < 0.6 ya da hiyerarşi çelişkisi > %1 ise.

- `--loss {bce,asl}`: Asymmetric Loss (Ridnik ve ark. 2021, γ-=4, γ+=0, clip 0.05). Nadir pozitifli çok etiketli problemlere uygun.
- `--hier-weight λ`: `relu(p_alt - p_any)` için ceza terimi.
- `--ls` için az miktarda label smoothing (0.05). Aşırı güveni azaltır.
- Bayrakların varsayılanları mevcut davranış olmalı: `bce`, `0` ve `0`. Yeni deney ayrı bir `--out` (`stage1_asl`) ile çalışır.
  Holdout wlogloss/AP iyileşmezse README'de "denendi, işe yaramadı" diye raporlanır. Negatif sonuç da portföy değeridir.

### T7. Arayüz + README

- `app/app.py`:
  - "Tespit edilen kanamalar" listesi: eşiği geçen tüm sınıflar, kalibre olasılıklarıyla birlikte. Çalışma noktası seçilebilir
    olmalı (yüksek duyarlılık / dengeli F1).
  - Grad-CAM için sınıf seçici: varsayılan olarak her pozitif sınıfın haritası. `argmax` kaldırılır.
  - Kesit grafiğinde eşik çizgileri.
- `README.md`:
  - Sonuç tablosuna AP, F1@eşik, duyarlılık/özgüllük, ECE (önce/sonra) ve %95 güven aralığı eklenir.
  - Yeni bölümler: "External validation (CQ500)" ve "Are the heatmaps faithful?". Bu bölümde enerji oranı, rastgeleleştirme
    testi ve pointing game yer alır.
  - T4 ızgarasından bir figür eklenir. Bu figür kaynak görseldeki gibi olur ama doğru çok etiketli halde, başarısız örnekler de içinde.
- `docs/COLAB_REHBERI.md`: notebook 03 hücrelerinin ve notebook 04'ün Türkçe anlatımı.

### T8. Notebook'lar (`scripts/make_notebooks.py`)

- **03:** `train_seq` (eşik ve kalibrasyonu kendisi yazar), ardından metrik raporu, güvenilirlik diyagramı, XAI raporu ve örnek ızgara.
  Son olarak HF model reposuna `thresholds.json` ve `calibration.json` dosyaları da yüklenir.
- **04 (yeni):** CQ500 indir/işle, tahmin, dış rapor, BHX pointing game. `--resume` desteği olur: işlenen hastalar Drive'daki
  bir JSON'da tutulur.

## Uygulama sırası ve kabul ölçütleri

1. T2 + T3 + T1: metrikler, kalibrasyon, eşikler. Sentetik testler şunu kanıtlamalı:
   - mükemmel ayrılabilir veride F1 = 1;
   - bilinçli kaydırılmış olasılıklarda Platt sonrası ECE düşüyor;
   - hiyerarşi kuralı çalışıyor.
2. T4: sahte bir modelde CAM şekli doğru, enerji oranı [0,1] aralığında, rastgeleleştirme testi çalışıyor.
3. T7 + T8: notebook 03 güncel, uygulama yeni anahtarlar olmadan da (eski checkpoint) çalışıyor.
4. T5: sentetik DICOM ve sahte BHX kutusuyla uçtan uca test. Koordinat dönüşümü için birim testi yazılır.
5. T6: yalnızca kullanıcı isterse ve T2 sonuçları gerekçelendirirse.

Her adımdan sonra `pytest -q` yeşil olmalı. Mevcut 20 test bozulmamalı.

## Kullanıcının Colab'da yapacakları

1. Notebook 02 (aşama 1) bitsin. Bu plan onu etkilemez.
2. Notebook 03'ü yeniden **Run all**. Aşama 2, eşikler, kalibrasyon, çok etiketli rapor ve XAI hepsi burada çalışır.
   Tahmini süre ~1-1.5 saat.
3. Notebook 04'ü **Run all**. CQ500 dış testi, ~2 saat.
4. (Opsiyonel) T6 için notebook 02'yi yeni bayraklarla ayrı bir çıktıya yeniden çalıştır. ~6-8 saat.

## Kaynaklar

- RSNA 2019 ICH yarışması, ağırlıklı çok etiketli log loss: https://www.rsna.org/rsnai/ai-image-challenge/rsna-intracranial-hemorrhage-detection-challenge-2019
- BHX kanama kutuları (CQ500 üzerinde): https://physionet.org/content/bhx-brain-bounding-box/1.1/ · https://registry.opendata.aws/bhx-brain-bounding-box/
- Zayıf denetimli ICH lokalizasyonu (Grad-CAM, BHX ile değerlendirme): https://arxiv.org/abs/2105.00781
- Kaynak görselin çalışması: https://app.myesr.org/ai-blog/evaluation-of-techniques-to-improve-a-deep-learning-algorithm-for-the-automatic-detection-of-intracranial-haemorrhage-on-ct-head-imaging/
- Adebayo ve ark. 2018, "Sanity Checks for Saliency Maps" · Ridnik ve ark. 2021, "Asymmetric Loss for Multi-Label Classification" ·
  Guo ve ark. 2017, "On Calibration of Modern Neural Networks"
