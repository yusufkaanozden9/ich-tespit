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
# 3 · Aşama 2 (seri modeli), test sonuçları, demo

1. En iyi aşama-1 modeliyle val + test serilerinin kesit özelliklerini çıkar.
2. BiGRU'yu val özellikleri üzerinde eğit (aşama 1 bu kesitleri hiç görmedi).
3. Test setinde iki aşamayı da raporla (test seti sadece burada, bir kez kullanılır).
4. Modeli HF model reposuna yükle, Gradio demosunu HF Space olarak kur (ikisi de **özel** başlar).
"""),
    SETUP,
    FETCH,
    code("""
!python -m ich.extract --data-root /content/data/images --meta /content/data/metadata.csv \\
    --ckpt {DRIVE_DIR}/stage1/best.pt --out {DRIVE_DIR}/stage1 --splits val test --workers 2
"""),
    code("""
!python -m ich.train_seq --feats-dir {DRIVE_DIR}/stage1 --out {DRIVE_DIR}/stage2
"""),
    code("""
import json, pandas as pd
rep = json.load(open(f'{DRIVE_DIR}/stage2/test_report.json'))
pd.DataFrame({k: v for k, v in rep.items() if isinstance(v, dict)}).round(4)
"""),
    code("""
# Grad-CAM: test setinde modelin en emin olduğu 6 kanamalı kesit
import numpy as np, matplotlib.pyplot as plt, cv2
from ich.inference import Predictor, stack_context
from ich.config import LABELS
pred = Predictor(f'{DRIVE_DIR}/stage1/best.pt', f'{DRIVE_DIR}/stage2/seq_best.pt')
tp = pd.read_csv(f'{DRIVE_DIR}/stage2/test_predictions.csv')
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
    axes[1, k].set_title('pred≥0.5: ' + ', '.join(predl) + f'\nCAM: {LABELS[cls]}', fontsize=8)
for a in axes.flat: a.axis('off')
plt.tight_layout(); plt.savefig(f'{DRIVE_DIR}/gradcam_examples.png', dpi=120); plt.show()
"""),
    code("""
# Modeli ve demoyu Hugging Face'e yükle (ikisi de ÖZEL başlar; herkese açmak senin kararın)
from huggingface_hub import HfApi
api = HfApi()
MODEL_REPO, SPACE = f'{HF_USER}/ich-detector', f'{HF_USER}/ich-detector-demo'
api.create_repo(MODEL_REPO, private=True, exist_ok=True)
for f in ['stage1/best.pt', 'stage2/seq_best.pt', 'stage2/test_report.json']:
    api.upload_file(path_or_fileobj=f'{DRIVE_DIR}/{f}', path_in_repo=os.path.basename(f), repo_id=MODEL_REPO)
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
