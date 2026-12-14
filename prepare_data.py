
# prepare_data.py

from pathlib import Path
import numpy as np
import sentencepiece as spm
import tensorflow as tf
from sklearn.model_selection import train_test_split

# ------------------------------------------------
# 1. Paths
# ------------------------------------------------
DATA_RAW = Path("data/raw")
DATA_TOKENIZED = Path("data/tokenized")
TOKENIZER_DIR = Path("tokenizer")
DATA_TOKENIZED.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------
# 2. Load SentencePiece tokenizer
# ------------------------------------------------
sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_DIR/"spm_unigram.model"))

# ------------------------------------------------
# 3. Train/Validation Split of raw text
# ------------------------------------------------
text_files = sorted(DATA_RAW.glob("*.txt"))
if not text_files:
    raise RuntimeError(f"No .txt files found in {DATA_RAW}")

# If only a few files, you may split each internally.
# Here we split by file for simplicity (with random state for reproducibility).
train_files, val_files = train_test_split(text_files, test_size=0.2, random_state=42)
print("Train files:", [f.name for f in train_files])
print("Val files:", [f.name for f in val_files])

# ------------------------------------------------
# 4. Encode files into token ID streams
# ------------------------------------------------
def encode_file_list(file_list):
    all_ids = []
    for file in file_list:
        text = file.read_text(encoding="utf-8")
        ids = sp.encode(text, out_type=int)
        ids.append(sp.eos_id())
        all_ids.extend(ids)
    return np.array(all_ids, dtype=np.int32)

train_ids = encode_file_list(train_files)
val_ids = encode_file_list(val_files)
np.save(DATA_TOKENIZED/"train_ids.npy", train_ids)
np.save(DATA_TOKENIZED/"validation_ids.npy", val_ids)
print(f"Saved train_ids.npy ({train_ids.size} tokens), validation_ids.npy ({val_ids.size} tokens)")

# ------------------------------------------------
# 5. Generate (X, Y) windows
# ------------------------------------------------
def generate_windows(token_ids, context_length, stride):
    windows_X, windows_Y = [], []
    L = len(token_ids)
    for start in range(0, L - context_length + 1, stride):
        window = token_ids[start : start + context_length]
        X = window[:-1]
        Y = window[1:]
        windows_X.append(X)
        windows_Y.append(Y)
    return (np.array(windows_X, dtype=np.int32),
            np.array(windows_Y, dtype=np.int32))

# We want input and target of length 128 => use window length 129
context_length = 129
stride = 128  # non-overlapping; could use smaller stride for overlap
X_train, Y_train = generate_windows(train_ids, context_length, stride)
X_val,   Y_val   = generate_windows(val_ids, context_length, stride)
print(f"Train windows: {X_train.shape}, Val windows: {X_val.shape}")

# ------------------------------------------------
# 6. Create TensorFlow datasets
# ------------------------------------------------
train_ds = tf.data.Dataset.from_tensor_slices((X_train, Y_train))
train_ds = train_ds.shuffle(buffer_size=1000, seed=42)
train_ds = train_ds.batch(1, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, Y_val))
val_ds = val_ds.batch(1, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

# ------------------------------------------------
# 7. Inspect vocabulary (optional)
# ------------------------------------------------
vocab = []
with open(TOKENIZER_DIR/"spm_unigram.vocab", 'r', encoding='utf-8') as vf:
    for i, line in enumerate(vf):
        piece, score = line.strip().split('\t')
        vocab.append((piece, float(score)))
        if i >= 9:
            break
print("Top 10 vocab tokens:", vocab)
