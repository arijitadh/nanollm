
# train_model.py

import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

warnings.filterwarnings("ignore")

#------------------------------------------------------

from pathlib import Path
import numpy as np
import tensorflow as tf
import sentencepiece as spm
from model import GPTModel

# ------------------------------------------------------
# 1. Paths and hyperparameters
# ------------------------------------------------------
TOKENIZER_DIR = Path("tokenizer")
DATA_TOKENIZED = Path("data/tokenized")
CHECKPOINT_DIR = Path("checkpoints")

context_length = 128  # model input length
batch_size = 1
num_epochs = 5

# ------------------------------------------------------
# 2. Load SentencePiece tokenizer to get vocab size
# ------------------------------------------------------
sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_DIR/"spm_unigram.model"))
vocab_size = sp.get_piece_size()
print(f"Using vocabulary size = {vocab_size}")

# ------------------------------------------------------
# 3. Load token IDs and create windows
# ------------------------------------------------------
def generate_windows(token_ids, window_length, stride):
    X, Y = [], []
    L = len(token_ids)
    for start in range(0, L - window_length + 1, stride):
        window = token_ids[start:start+window_length]
        X.append(window[:-1])  # all but last
        Y.append(window[1:])   # all but first
    return np.array(X, dtype=np.int32), np.array(Y, dtype=np.int32)

train_ids = np.load(DATA_TOKENIZED/"train_ids.npy")
val_ids   = np.load(DATA_TOKENIZED/"validation_ids.npy")

# Window length = context_length+1 so that X and Y are each length context_length
X_train, Y_train = generate_windows(train_ids, context_length+1, stride=context_length)
X_val, Y_val     = generate_windows(val_ids, context_length+1, stride=context_length)

print(f"Train windows: {X_train.shape}, Validation windows: {X_val.shape}")

# ------------------------------------------------------
# 4. Create TensorFlow datasets
# ------------------------------------------------------
train_ds = tf.data.Dataset.from_tensor_slices((X_train, Y_train))
train_ds = train_ds.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, Y_val))
val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# ------------------------------------------------------
# 5. Instantiate and compile model
# ------------------------------------------------------
model = GPTModel(
    vocab_size=vocab_size,
    context_length=context_length,
    embedding_dim=128,
    num_heads=4,
    num_layers=2,
    ffn_dim=512,
    dropout_rate=0.1
)

model.compile(
    optimizer=tf.keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=[tf.keras.metrics.SparseCategoricalAccuracy()]
)

# ------------------------------------------------------
# 6. Forward-pass test
# ------------------------------------------------------
sample_X = X_train[:1]  # take first batch (shape = [1,128])
logits = model(sample_X, training=False)
print(f"Output logits shape: {logits.shape}")  # expect (1, 128, vocab_size)

# ------------------------------------------------------
# 7. Training (brief example)
# ------------------------------------------------------
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=CHECKPOINT_DIR/"best_model.weights.h5",
        save_weights_only=True, save_best_only=True,
        monitor="val_loss", mode="min"
    ),
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=num_epochs,
    callbacks=callbacks
)
