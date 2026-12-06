"""Shared constants."""

HF_SOURCE_REPO = "ianpan/rsna-intracranial-hemorrhage-16bit-png"
HF_SOURCE_TAR_URL = f"https://huggingface.co/datasets/{HF_SOURCE_REPO}/resolve/main/images.tar"

# Order matters: index 0 is "any". Same order as the RSNA 2019 competition.
LABELS = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
# Competition metric weights ("any" counts double).
LABEL_WEIGHTS = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# (center, width) in Hounsfield units: brain, subdural, bone.
WINDOWS = [(40, 80), (80, 200), (600, 2800)]

IMG_SIZE = 384          # stored resolution (head crop is ~400-420 px of 512, so close to native)
JPEG_QUALITY = 90

# Patient-level split by hash bucket (0-99).
SPLITS = {"train": range(0, 70), "val": range(70, 85), "test": range(85, 100)}
