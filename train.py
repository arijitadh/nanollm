
# train.py (tokenization portion)

import numpy as np
from pathlib import Path
import sentencepiece as spm
from sklearn.model_selection import train_test_split

TOKENIZER_DIR = Path("tokenizer")
DATA_RAW = Path("data/raw")
DATA_TOKENIZED = Path("data/tokenized")
DATA_TOKENIZED.mkdir(parents=True, exist_ok=True)

# 1. Load tokenizer
sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_DIR/"spm_unigram.model"))

# 2. List text files and split
text_files = sorted(DATA_RAW.glob("*.txt"))
train_files, val_files = train_test_split(text_files, test_size=0.2, random_state=1234)
print(f"Train files: {[f.name for f in train_files]}")
print(f"Validation files: {[f.name for f in val_files]}")

# 3. Helper: read and encode a list of files, concatenating token IDs
def encode_files(file_list):
    all_ids = []
    for file in file_list:
        text = open(file, 'r', encoding='utf-8').read()
        ids = sp.encode(text, out_type=int)
        # Append EOS at end of each document
        ids.append(sp.eos_id())
        all_ids.extend(ids)
    return np.array(all_ids, dtype=np.int32)

# 4. Encode and save
train_ids = encode_files(train_files)
val_ids = encode_files(val_files)
np.save(DATA_TOKENIZED/"train_ids.npy", train_ids)
np.save(DATA_TOKENIZED/"validation_ids.npy", val_ids)
print(f"Saved train_ids.npy ({train_ids.size} tokens) and validation_ids.npy ({val_ids.size} tokens)")
