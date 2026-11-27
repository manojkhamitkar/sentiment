"""SentimentScope - central configuration.

Every module (data, model, train, evaluate, predict) imports its
hyperparameters and paths from here, so the whole project is tunable
from one place.
"""
from pathlib import Path

import torch

# ------------------------------------------------------------------ paths --
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"            # cached tokenized splits
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"

# --------------------------------------------------------------- dataset ---
# Subword tokenization (BERT-based-uncased): common subword units such as
# "trans" + "##formers" instead of character-level splitting.
TOKENIZER_NAME = "bert-base-uncased"
PAD_TOKEN_ID = 0                            # [PAD] id for this tokenizer
MAX_SEQ_LEN = 128                           # truncate/pad each review to this
VOCAB_SIZE = 30522                          # bert-base-uncased vocabulary
NUM_CLASSES = 2                             # 0 = negative, 1 = positive
VAL_FRACTION = 0.1                          # held out from the train split
SEED = 42

# ---------------------------------------------------------------- model ----
D_MODEL = 128                               # embedding / transformer width
NUM_HEADS = 4                               # attention heads (D_MODEL % heads == 0)
NUM_ENCODER_LAYERS = 2
DIM_FEEDFORWARD = 256                       # feed-forward inner width
DROPOUT = 0.1
POOLING = "mean"                            # how token embeddings -> 1 vector

# ------------------------------------------------------------- training ---
BATCH_SIZE = 16
EPOCHS = 5                                  # full passes over the dataset
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

# --------------------------------------------------------------- device ----
if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICE = "mps"                         # Apple Silicon GPU
else:
    DEVICE = "cpu"
