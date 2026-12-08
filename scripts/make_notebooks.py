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
!python -m ich.train_slice --data-root /content/data/images --meta /content/data/metadata.csv \\
    --out {DRIVE_DIR}/stage1 --epochs 8 --bs 32 --workers 2
"""),
    code("""
import pandas as pd, matplotlib.pyplot as plt
log = pd.read_json(f'{DRIVE_DIR}/stage1/log.jsonl', lines=True)
display(log.round(4))
log.plot(x='epoch', y='wlogloss', marker='o', title='Validation weighted log loss'); plt.show()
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
# Hangi model? İlk eğitim: stage1 / stage2. Yeni aşama-1 denemesi (T6) için örn. 'stage1_v2' / 'stage2_v2'.
STAGE1_DIR = f'{DRIVE_DIR}/stage1'
STAGE2_DIR = f'{DRIVE_DIR}/stage2'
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
"""),
    code("""
# Rapor: tip başına metrikler (F1 çalışma noktası), güven aralıkları, karışıklık tablosu, kalibrasyon
import json, pandas as pd
from IPython.display import Image, display
rep = json.load(open(f'{STAGE2_DIR}/test_report.json'))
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
# Grad-CAM: test setinde modelin en emin olduğu 6 kanamalı kesit
import numpy as np, matplotlib.pyplot as plt, cv2
from ich.inference import Predictor, stack_context
from ich.config import LABELS
pred = Predictor(f'{STAGE1_DIR}/best.pt', f'{STAGE2_DIR}/seq_best.pt')
tp = pd.read_csv(f'{STAGE2_DIR}/test_predictions.csv')
meta = pd.read_csv('/content/data/metadata.csv')
top = tp[tp['any'] == 1].sort_values('p2_any', ascending=False).head(6)
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for k, (_, r) in enumerate(top.iterrows()):
    stems = meta[meta.series_id == r.series_id].sort_values('rank').stem.tolist()
    imgs = [cv2.imread(f'/content/data/images/{r.series_id}/{s}.jpg')[..., ::-1] for s in stems]
    i = stems.index(r.stem)
    x = stack_context(imgs, pred.context)[i]   # imgs already flipped like SliceDataset
    true = [l for l in LABELS[1:] if r[l] == 1]
    cls = 1 + int(np.argmax([r[f'p2_{l}'] for l in LABELS[1:]]))
    cam = pred.gradcam(x, cls)
    brain = imgs[i][..., 2]   # model order is (bone, subdural, brain) after the flip above
    predl = [f'{l} {r[f"p2_{l}"]:.2f}' for l in LABELS[1:] if r[f'p2_{l}'] >= 0.5]
    axes[0, k].imshow(brain, cmap='gray'); axes[0, k].set_title('true: ' + ', '.join(true), fontsize=8)
    axes[1, k].imshow(brain, cmap='gray'); axes[1, k].imshow(cam, cmap='jet', alpha=0.4)
    axes[1, k].set_title('pred≥0.5: ' + ', '.join(predl) + f'\\nCAM: {LABELS[cls]}', fontsize=8)
for a in axes.flat: a.axis('off')
plt.tight_layout(); plt.savefig(f'{DRIVE_DIR}/gradcam_examples.png', dpi=120); plt.show()
"""),
    code("""
# Modeli ve demoyu Hugging Face'e yükle (ikisi de ÖZEL başlar; herkese açmak senin kararın)
from huggingface_hub import HfApi
api = HfApi()
MODEL_REPO, SPACE = f'{HF_USER}/ich-detector', f'{HF_USER}/ich-detector-demo'
api.create_repo(MODEL_REPO, private=True, exist_ok=True)
files = [f'{STAGE1_DIR}/best.pt'] + [f'{STAGE2_DIR}/{f}' for f in
         ('seq_best.pt', 'thresholds.json', 'calibration.json', 'test_report.json', 'reliability_test.png')]
for f in files:
    if os.path.exists(f):
        api.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=MODEL_REPO)
api.create_repo(SPACE, repo_type='space', space_sdk='gradio', private=True, exist_ok=True)
api.upload_folder(folder_path='app', repo_id=SPACE, repo_type='space')
api.upload_folder(folder_path='ich', path_in_repo='ich', repo_id=SPACE, repo_type='space',
                  ignore_patterns=['__pycache__/*'])
api.add_space_variable(SPACE, 'ICH_MODEL_REPO', MODEL_REPO)
# Space'in özel model reposunu okuyabilmesi için token. Güvenlik: Secrets'a ayrıca SADECE OKUMA yetkili
# bir token ekle (HF_READ_TOKEN); yoksa write token kullanılır.
try:
    read_tok = userdata.get('HF_READ_TOKEN')
except Exception:
    read_tok = None
api.add_space_secret(SPACE, 'HF_TOKEN', read_tok or os.environ['HF_TOKEN'])
print('Demo:', f'https://huggingface.co/spaces/{SPACE}')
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
print("ok")
