# Colab Rehberi

Her adım Google Colab'da çalışır. Senin bilgisayarında hiçbir şey çalıştırman gerekmez, sadece tarayıcı yeter.

## 0. Hazırlık (bir kez, ~10 dk)
1. **Hugging Face hesabı** aç: https://huggingface.co/join
2. **Write yetkili token** oluştur: Settings → Access Tokens → *Create new token* → tür: **Write**.
   İsteğe bağlı ama önerilir: demo için ayrıca **Read** yetkili ikinci bir token oluştur.
3. Colab'da herhangi bir notebook'u aç → soldaki **anahtar (Secrets)** simgesi → `HF_TOKEN` adıyla write token'ı ekle,
   *Notebook access* anahtarını aç. (Read token'ı da `HF_READ_TOKEN` adıyla ekleyebilirsin.)
4. Notebook'ları açmak için linke tıklaman yeter:
   - [01_preprocess](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/01_preprocess.ipynb)
   - [02_train_stage1](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/02_train_stage1.ipynb)
   - [03_stage2_eval_demo](https://colab.research.google.com/github/yusufkaanozden9/ich-tespit/blob/main/notebooks/03_stage2_eval_demo.ipynb)

## 1. Ön işleme: `01_preprocess.ipynb`
- Çalışma zamanı: Colab'ın **CPU** makinesi (Runtime → Change runtime type → CPU). Bu adım GPU istemez, böylece GPU kotan eğitime kalır.
- Tüm hücreleri sırayla çalıştır. Son hücre birkaç saat sürer, ilerlemeyi şöyle yazar:
  `[shard 00012] series 5200/21744 ... offset 24.0%`
- **Koparsa:** notebook'u yeniden aç, tüm hücreleri tekrar çalıştır. Kaldığı yerden devam eder.
- Bitince HF'de `<kullanıcı>/ich-rsna-384` adında **özel** bir veri reposu olur (~29 GB, ~60 parça).

## 2. Aşama 1 eğitimi: `02_train_stage1.ipynb`
- Çalışma zamanı: **T4 GPU**.
- Veri indirme ~15-25 dk, eğitim 8 epoch × ~30 dk (toplam ~4 saat; ücretsiz kota yetmezse ertesi gün kaldığı yerden devam eder).
- Her epoch sonunda `VAL {...}` satırı çıkar. Bakılacak sayı **`wlogloss`**: düşük olan iyi.
  İlk epoch'larda ~0.10 civarı, sonra düşmesi beklenir.
- **Koparsa / GPU kotası biterse:** sonra tüm hücreleri tekrar çalıştır. Veri yeniden iner, eğitim kaldığı adımdan sürer.
- Çıktılar Drive'da: `MyDrive/ich/stage1/` (`best.pt`, `last.pt`, `log.jsonl`).

## 3. Aşama 2 + test + demo: `03_stage2_eval_demo.ipynb`
- Çalışma zamanı: **T4 GPU**. Toplam ~40 dk.
- Test sonuç tablosu ve Grad-CAM örnekleri (`MyDrive/ich/gradcam_examples.png`) çıkar.
- Modeli `<kullanıcı>/ich-detector` reposuna yükler (**özel** başlar).
- Son hücre demoyu Colab içinde açar ve bir `gradio.live` linki verir. HF'de Gradio Space barındırmak artık PRO
  üyelik istiyor (402 hatası), bu yüzden Space kullanılmıyor.

## 4. Portföy için son dokunuşlar
- `test_report.json`'daki sayıları README'deki sonuç tablosuna yaz.
- `gradcam_examples.png`'yi repoya ekleyip README'de göster.
- README'ye demo linkini ekle.

## Sık karşılaşılan sorunlar
| Belirti | Çözüm |
|---|---|
| `CUDA out of memory` | 2. notebook'ta `--bs 32` yerine `--bs 24` |
| Eğitim çok yavaş (`img/s` < 60) | Runtime → Change runtime type'ta T4 GPU seçili mi kontrol et. |
| `401 Unauthorized` | `HF_TOKEN` secret'ı eksik, yanlış ya da write yetkisi yok |
| Disk doldu | Colab disk ~78 GB. Veri ~29 GB (parçalar açıldıkça silinir). Başka dosyaları sil. |


## 4 · Dış doğrulama (CQ500)

- `04_cq500_external` notebook'unu GitHub linkinden aç, T4 GPU seç ve Run all de.
- 491 tarama tek tek indirilir, tahmin edilir ve silinir. Drive'a sadece `cq500_<sürüm>/predictions.csv` ve rapor yazılır.
- Kopma olursa tekrar Run all de. Kaldığı taramadan devam eder.
- `VERSION` hangi modelin kullanılacağını seçer (`v2` veya `v3`).
