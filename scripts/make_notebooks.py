"""Generate the Colab notebooks in notebooks/ (run: python scripts/make_notebooks.py)."""
import json
import os

REPO_URL = "https://github.com/yusufkaanozden9/ich-tespit.git"
OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


SETUP = code(f"""
# Kurulum: Drive, repo, paketler, Hugging Face girişi
from google.colab import drive, userdata
drive.mount('/content/drive')
import os, subprocess
if not os.path.exists('/content/ich-tespit'):
    subprocess.run(['git', 'clone', '{REPO_URL}', '/content/ich-tespit'], check=True)
else:
    subprocess.run(['git', '-C', '/content/ich-tespit', 'pull'], check=True)
%cd /content/ich-tespit
print('kod sürümü:', subprocess.run(['git', 'log', '-1', '--format=%h %s'], capture_output=True, text=True).stdout)
%pip install -q -r requirements.txt
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')   # Colab > anahtar simgesi > Secrets > HF_TOKEN (write yetkili)
from huggingface_hub import whoami
HF_USER = whoami()['name']
HF_DATA_REPO = f'{{HF_USER}}/ich-rsna-384'
DRIVE_DIR = '/content/drive/MyDrive/ich'
os.makedirs(DRIVE_DIR, exist_ok=True)
print('HF kullanıcı:', HF_USER, '| veri reposu:', HF_DATA_REPO)
""")

FETCH = code("""
# İşlenmiş veriyi HF'den indir ve aç (~29 GB, ~15-25 dk). Her yeni oturumda gerekir.
!python -m ich.data_tools fetch --hf-repo {HF_DATA_REPO} --dest /content/data
""")

nb1 = [
    md("""
# 1 · Ön işleme (bir kez)

144 GB'lık kaynak tar'ı (HF: `ianpan/rsna-intracranial-hemorrhage-16bit-png`) **indirmeden akış halinde** okur:
her seriyi sıralar → Hounsfield'e çevirir → kafayı kırpar → 3 pencere (beyin / subdural / kemik) → 384 px JPEG (kafa kırpıldığı için orijinale çok yakın).
Çıkan ~512 MB'lık parçalar senin **özel** HF veri repona yüklenir (`<kullanıcı>/ich-rsna-384`).

* Her şey Colab'da çalışır, senin bilgisayarın kullanılmaz. Bu adım GPU istemez: Colab'da *Runtime → Change runtime type → CPU* seçersen GPU kotan eğitime kalır (GPU seçili olsa da çalışır). Süre: birkaç saat.
* Bağlantı koparsa: tüm hücreleri tekrar çalıştır. İlerleme Drive'daki `state.json`'da; kaldığı yerden devam eder.
* Gerekli: Hugging Face hesabı + **write** yetkili token, Colab Secrets'a `HF_TOKEN` adıyla.
"""),
    SETUP,
    code("""
# Etiket + hasta bazlı train/val/test bölmesi -> metadata.csv (HF repoya da yüklenir, repo yoksa özel olarak açılır)
!python -m ich.data_tools make-meta --out /content/metadata.csv --hf-repo {HF_DATA_REPO}
"""),
    code("""
# Asıl iş. Kopma olursa bu hücreyi tekrar çalıştır.
!python -m ich.preprocess --state {DRIVE_DIR}/preprocess_state_384.json --hf-repo {HF_DATA_REPO} --workers 4
"""),
]

nb2 = [
    md("""
# 2 · Aşama 1 — 2.5D kesit sınıflandırıcı (GPU)

Her kesit, alt ve üst komşusuyla birlikte 9 kanal olarak (3 kesit × 3 pencere) EfficientNetV2-S'e girer;
6 çıktı: any + 5 alt tip. Her epoch'ta tüm pozitifler + 1.5 katı rastgele negatif kullanılır.

* Çalışma zamanı: **T4 GPU**.
* Checkpoint her 15 dakikada Drive'a yazılır. Kopma olursa tüm hücreleri tekrar çalıştır: veri yeniden iner,
  eğitim kaldığı adımdan devam eder.
"""),
    SETUP,
    FETCH,
    code("""
# v1 (ilk koşu): STAGE1_OUT = 'stage1', EXTRA_ARGS = '--epochs 8'
# v2 (T6): kısa program + stochastic depth + epidural 3 kat + daha çok negatif:
#     '--epochs 4 --drop-path 0.2 --class-oversample epidural:3 --neg-ratio 2 --early-stop 2'
# v3: v2 ile aynı + örneklerin yarısında kafatası dışı silinir. XAI, epidural haritasının kafatası
#     dışına baktığını gösterdi (saçlı deri şişliği kısayolu). Tek fark bu, karşılaştırma temiz kalır.
STAGE1_OUT = 'stage1_v3'
EXTRA_ARGS = '--epochs 4 --drop-path 0.2 --class-oversample epidural:3 --neg-ratio 2 --early-stop 2 --mask-outside 0.5'
print('çıktı:', f'{DRIVE_DIR}/{STAGE1_OUT}', '|', EXTRA_ARGS)
"""),
    code("""
!python -m ich.train_slice --data-root /content/data/images --meta /content/data/metadata.csv \\
    --out {DRIVE_DIR}/{STAGE1_OUT} --bs 32 --workers 2 {EXTRA_ARGS}
"""),
    code("""
# Val eğrileri: tüm koşuları karşılaştır. Seçim val'de yapılır (test'e bakılmaz).
import os, pandas as pd, matplotlib.pyplot as plt
runs = {name: pd.read_json(f'{DRIVE_DIR}/{name}/log.jsonl', lines=True)
        for name in dict.fromkeys(['stage1', 'stage1_v2', 'stage1_v3', STAGE1_OUT]) if os.path.exists(f'{DRIVE_DIR}/{name}/log.jsonl')}
cols = ['epoch', 'wlogloss', 'auc_any', 'auc_epidural', 'ap_epidural']
for name, log in runs.items():
    print(name); display(log[[c for c in cols if c in log]].round(4))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, log in runs.items():
    ax[0].plot(log.epoch, log.wlogloss, marker='o', label=name)
    ax[1].plot(log.epoch, log.auc_epidural, marker='o', label=name)
ax[0].set_title('val weighted log loss (düşük iyi)'); ax[1].set_title('val epidural AUC')
for a in ax: a.set_xlabel('epoch'); a.legend()
plt.show()
"""),
]

nb3 = [
    md("""
# 3 · Aşama 2 (seri modeli), eşikler, test raporu, demo

1. En iyi aşama-1 modeliyle val ve test serilerinin kesit özelliklerini çıkarır (Drive'da zaten varsa bu adım atlanır).
2. BiGRU'yu val özellikleri üzerinde eğitir. Aşama 1 bu kesitleri hiç görmedi. `REUSE_STAGE2 = True` ise mevcut
   `seq_best.pt` yeniden eğitilmeden kullanılır.
3. **Holdout'ta** (val kovası 82-84) her kanama tipi için ayrı eşik ve kalibrasyon ayarlanır: `thresholds.json`,
   `calibration.json`.
4. Test setinde iki aşama da raporlanır: AUC, AP, F1, duyarlılık/özgüllük, %95 güven aralığı, karışıklık tablosu
   ve kalibrasyon. Test seti eşik ayarında kullanılmaz.
5. Model ve demo HF'ye yüklenir. İkisi de **özel** başlar.
"""),
    SETUP,
    code("""
# Hangi model? VERSION = 'v2' (şu anki rapor), 'v3' (kafatası dışı maskeli deney), '' (ilk eğitim, v1)
VERSION = 'v2'
STAGE1_DIR = f'{DRIVE_DIR}/stage1' + (f'_{VERSION}' if VERSION else '')
STAGE2_DIR = f'{DRIVE_DIR}/stage2' + (f'_{VERSION}' if VERSION else '')
print('aşama 1:', STAGE1_DIR, '| aşama 2:', STAGE2_DIR)
REUSE_STAGE2 = True   # seq_best.pt varsa yeniden eğitme, sadece eşik/kalibrasyon/rapor
os.makedirs(STAGE2_DIR, exist_ok=True)
"""),
    FETCH,
    code("""
import os
if all(os.path.exists(f'{STAGE1_DIR}/feats_{s}.npz') for s in ('val', 'test')):
    print("özellikler Drive'da var, çıkarma atlandı")
else:
    !python -m ich.extract --data-root /content/data/images --meta /content/data/metadata.csv --ckpt {STAGE1_DIR}/best.pt --out {STAGE1_DIR} --splits val test --workers 2
"""),
    code("""
EXTRA = f'--eval-only {STAGE2_DIR}/seq_best.pt' if REUSE_STAGE2 and os.path.exists(f'{STAGE2_DIR}/seq_best.pt') else ''
print('mod:', 'sadece değerlendirme' if EXTRA else 'aşama 2 eğitimi')
!python -m ich.train_seq --feats-dir {STAGE1_DIR} --out {STAGE2_DIR} --meta /content/data/metadata.csv {EXTRA}
eksik = [f for f in ('thresholds.json', 'calibration.json', 'reliability_test.png', 'test_report.json')
         if not os.path.exists(f'{STAGE2_DIR}/{f}')]
assert not eksik, f'train_seq bitmedi, eksik: {eksik}. Yukarıdaki çıktıda hatayı ara (Traceback).'
print('tamam: eşikler, kalibrasyon ve yeni test raporu yazıldı')
"""),
    code("""
# Rapor: tip başına metrikler (F1 çalışma noktası), güven aralıkları, karışıklık tablosu, kalibrasyon
import json, pandas as pd
from IPython.display import Image, display
rep = json.load(open(f'{STAGE2_DIR}/test_report.json'))
assert 'multilabel' in rep['stage2'], ('test_report.json eski formatta: train_seq hücresi bu oturumda başarıyla '
                                       'çalışmadı. O hücrenin çıktısına bak.')
rows = []
for stage in ('stage1', 'stage2'):
    r = rep[stage]
    for name, c in r['multilabel']['f1']['per_class'].items():
        ci = r.get('ci95', {}).get(f'ap_{name}', [None, None])
        rows.append({'aşama': stage, 'tip': name, 'AUC': r[f'auc_{name}'], 'AP': c['ap'], 'AP %95 GA': ci,
                     'F1': c['f1'], 'duyarlılık': c['recall'], 'özgüllük': c['specificity'],
                     'eşik': r['multilabel']['f1']['thresholds'][list(r['multilabel']['f1']['per_class']).index(name)],
                     'seri AUC': r['series_auc'][name], 'seri AP': r['series_ap'][name]})
display(pd.DataFrame(rows).round(4))
for stage in ('stage1', 'stage2'):
    m = rep[stage]['multilabel']['f1']
    print(f"{stage}: wlogloss {rep[stage]['wlogloss']:.4f} | kanamalı kesitte tip sayısı gerçek {m['cardinality_true']:.2f}"
          f" / tahmin {m['cardinality_pred']:.2f} | çok tipli kesitlerde hepsi bulundu {m['multi_all_found']:.1%}")
print('\\nKarışıklık (satır = gerçek tip, sütun = o kesitlerde çağrılan tip):')
display(pd.DataFrame(rep['stage2']['confusion']).T.round(3))
display(Image(f'{STAGE2_DIR}/reliability_test.png'))
"""),
    code("""
# Grad-CAM gerçekten kanamaya mı bakıyor? (~500 rastgele kanamalı test kesiti, T4 ~10-15 dk)
# Kafa içi / kemik / kafatası dışı ısı payı, model rastgeleleştirme testi, tipler arası harita farkı
# + dürüst örnek ızgarası: doğru, kaçırılan, epidural->subdural karışan ve yanlış alarm örnekleri.
!python -m ich.xai --data-root /content/data/images --meta /content/data/metadata.csv --stage1 {STAGE1_DIR}/best.pt --stage2-dir {STAGE2_DIR} --out {STAGE2_DIR}/xai
display(Image(f'{STAGE2_DIR}/xai/example_grid.png'))
"""),
    code("""
# Aynı kontrol orta katmanda (stride 16, 24x24 harita). Son katman 12x12: kafatasına yapışık ince kanamada
# (epidural/subdural) ısı kaba hücreler yüzünden kafa dışına taşabilir. Orada da "dışarıda" kalıyorsa
# model gerçekten kafatası dışına (ör. saçlı deri şişliği) bakıyor demektir.
!python -m ich.xai --data-root /content/data/images --meta /content/data/metadata.csv --stage1 {STAGE1_DIR}/best.pt --stage2-dir {STAGE2_DIR} --out {STAGE2_DIR}/xai_mid --layer mid
import json, pandas as pd
for name in ('xai', 'xai_mid'):
    r = json.load(open(f'{STAGE2_DIR}/{name}/xai_report.json'))
    t = pd.DataFrame({t: {k: v['median'] for k, v in d.items()} for t, d in r['energy_by_true_type'].items()})
    t.loc['n'] = [d['intracranial']['n'] for d in r['energy_by_true_type'].values()]
    # lift > 1: harita o bölgeyi alanından fazla seviyor. area_*: düz (bilgisiz) bir haritanın alacağı pay.
    print(name, r['layer']); display(t.loc[['n', 'intracranial', 'area_intracranial', 'lift_intracranial',
                                            'outside', 'area_outside', 'lift_outside']].round(3))
"""),
    code("""
# Modeli Hugging Face'e yükle (ÖZEL model reposu; herkese açmak senin kararın)
# Sadece rapordaki model yüklenir: deney sürümleri (v3) HF'deki modelin üstüne yazılmaz.
REPORTED = 'v2'
if VERSION != REPORTED:
    print(f'VERSION={VERSION!r} rapordaki model değil ({REPORTED!r}): HF yüklemesi atlandı')
else:
    from huggingface_hub import HfApi
    api = HfApi()
    MODEL_REPO = f'{HF_USER}/ich-detector'
    api.create_repo(MODEL_REPO, private=True, exist_ok=True)
    files = [f'{STAGE1_DIR}/best.pt'] + [f'{STAGE2_DIR}/{f}' for f in
             ('seq_best.pt', 'thresholds.json', 'calibration.json', 'test_report.json', 'reliability_test.png',
              'xai/xai_report.json', 'xai/example_grid.png')]
    for f in files:
        if os.path.exists(f):
            api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=MODEL_REPO)
    print('Model:', f'https://huggingface.co/{MODEL_REPO}')
"""),
    md("""
## Demo (Colab içinde, ücretsiz)

HF'de Gradio Space artık ücretli (PRO). Demo bu yüzden Colab'da çalışır: aşağıdaki hücre bir `https://….gradio.live`
linki yazdırır (72 saat geçerli, Colab oturumu açık kaldıkça çalışır). Kimliksizleştirilmiş bir kafa BT serisinin DICOM
dosyalarını yükle. Durdurmak için hücreyi durdur.
"""),
    code("""
%pip install -q gradio
os.environ.update(ICH_STAGE1=f'{STAGE1_DIR}/best.pt', ICH_STAGE2=f'{STAGE2_DIR}/seq_best.pt',
                  ICH_THRESHOLDS=f'{STAGE2_DIR}/thresholds.json', ICH_CALIBRATION=f'{STAGE2_DIR}/calibration.json',
                  ICH_SHARE='1', PYTHONPATH='/content/ich-tespit')
!python app/app.py
"""),
]

nb4 = [
    md("""
# 4 · Dış doğrulama: CQ500

Model hiç görmediği bir veri setinde test edilir: Hindistan'daki hastanelerden **491 kafa BT** (CQ500,
Chilamkurthy ve ark., *Lancet* 2018). Ülke, cihaz ve çekim protokolü RSNA'dan farklı. Etiketler tarama düzeyinde,
3 radyoloğun okuması var. Burada çoğunluk (en az 2/3) kullanılır.

* Lisans: CC BY-NC-SA 4.0 (ticari olmayan kullanım). Veri Drive'a kaydedilmez. Her tarama indirilir, tahmin edilir
  ve silinir. Drive'a sadece tahmin tablosu yazılır.
* Eşikler RSNA'dakiyle aynı, CQ500'de yeniden ayarlanmaz. Böylece "başka hastanede de aynı eşik çalışır mı" sorusu
  dürüst cevaplanır.
* Ek kontrol: epidural kanaması **olmayan** ama kafatası kırığı olan taramalarda epidural skoru yükseliyor mu?
  Yükseliyorsa model epiduralde travma işaretlerine (kısayol) bakıyor demektir.
* Çalışma zamanı: **T4 GPU**, ~1-1.5 saat (~29 GB indirme). Kopma olursa Run all: kaldığı taramadan devam eder.
"""),
    SETUP,
    code("""
# Hangi model? notebook 3'teki gibi: 'v2' (raporlanan), 'v3' (maskeli deney), '' (v1)
VERSION = 'v2'
STAGE1_DIR = f'{DRIVE_DIR}/stage1' + (f'_{VERSION}' if VERSION else '')
STAGE2_DIR = f'{DRIVE_DIR}/stage2' + (f'_{VERSION}' if VERSION else '')
CQ_OUT = f'{DRIVE_DIR}/cq500' + (f'_{VERSION}' if VERSION else '_v1')
%pip install -q pylibjpeg pylibjpeg-libjpeg python-gdcm   # sıkıştırılmış DICOM'lar için
print(STAGE1_DIR, STAGE2_DIR, '->', CQ_OUT)
"""),
    code("""
!python -m ich.cq500 run --stage1 {STAGE1_DIR}/best.pt --stage2-dir {STAGE2_DIR} --out {CQ_OUT}
"""),
    code("""
!python -m ich.cq500 report --out {CQ_OUT} --stage2-dir {STAGE2_DIR}
import json, pandas as pd
r = json.load(open(f'{CQ_OUT}/cq500_report.json'))
rsna = json.load(open(f'{STAGE2_DIR}/test_report.json'))['stage2'].get('series_auc', {})
s2 = r['stage2']; f1 = s2['at_rsna_thresholds']['f1']; sens = s2['at_rsna_thresholds']['sens']
rows = []
for t, auc in s2['auc'].items():
    ci = s2.get('ci95', {}).get(f'auc_{t}')
    rows.append({'tip': t, 'pozitif tarama': r['n_positive'][t], 'CQ500 AUC': round(auc, 3),
                 'AUC %95 GA': f'[{ci[0]:.3f}-{ci[1]:.3f}]' if ci else '', 'RSNA test seri AUC': round(rsna.get(t, float('nan')), 3),
                 'AP': round(s2['ap'][t], 3),
                 'duyarlılık (F1 eşiği)': round(f1[t]['recall'], 3), 'özgüllük (F1 eşiği)': round(f1[t]['specificity'], 3),
                 'duyarlılık (yüksek duyarlılık eşiği)': round(sens[t]['recall'], 3),
                 'özgüllük (yüksek duyarlılık eşiği)': round(sens[t]['specificity'], 3)})
print(f"{r['n_scans']} tarama değerlendirildi, {r['n_failed']} başarısız")
display(pd.DataFrame(rows))
# Kısayol kontrolü: o kanama tipi OLMAYAN taramalarda, tipin skoru kafatası kırığını ne kadar ayırt ediyor (AUC)?
# no_bleed = hiç kanama olmayan taramalar (en temiz test). Bir tip diğerlerinden çok yüksekse travma işaretine bakıyor.
fr = pd.DataFrame({t: {f'{g} {k}': v[g][k] for g in v for k in ('auc', 'n_fracture', 'median_p_fracture', 'median_p_no_fracture')}
                   for t, v in r['fracture_response'].items()}).T
print('Kırık tepkisi (kısayol kontrolü):'); display(fr.round(4))
if r['failed']:
    print('Başarısız ilk 5:', r['failed'][:5])
"""),
]


def write(name, cells, gpu):
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"},
                       "colab": {"provenance": []},
                       **({"accelerator": "GPU", "gpuClass": "standard"} if gpu else {})}}
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


os.makedirs(OUT, exist_ok=True)
write("01_preprocess.ipynb", nb1, gpu=False)
write("02_train_stage1.ipynb", nb2, gpu=True)
write("03_stage2_eval_demo.ipynb", nb3, gpu=True)
write("04_cq500_external.ipynb", nb4, gpu=True)
print("ok")
