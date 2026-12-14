
# train_tokenizer.py
from pathlib import Path
import sentencepiece as spm

# 1. Paths
DATA_DIR = Path("data/raw")
TOKENIZER_DIR = Path("tokenizer")
TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PREFIX = TOKENIZER_DIR / "spm_unigram"

# 2. Tokenizer config
VOCAB_SIZES = [2048, 4096]  # we can train two models or choose one
MODEL_TYPE = "unigram"
CHAR_COVERAGE = 0.9995

# Use the smaller size by default; you can experiment with 4096 as well.
VOCAB_SIZE = 2048

# 3. Collect input files
text_files = sorted(DATA_DIR.glob("*.txt"))
if not text_files:
    raise RuntimeError(f"No .txt files found in {DATA_DIR}")

print(f"Found {len(text_files)} text files: {[f.name for f in text_files]}")

# 4. Train SentencePiece model
print(f"Training SentencePiece tokenizer (model_type={MODEL_TYPE}, vocab_size={VOCAB_SIZE})...")
spm.SentencePieceTrainer.train(
    input=[str(f) for f in text_files],
    model_prefix=str(MODEL_PREFIX),
    vocab_size=VOCAB_SIZE,
    model_type=MODEL_TYPE,
    character_coverage=CHAR_COVERAGE,
    unk_id=0, bos_id=1, eos_id=2, pad_id=-1,  # default specials: <unk>=0, <s>=1, </s>=2
    shuffle_input_sentence=True,
    input_sentence_size=10000000  # use all data
)
print("Tokenizer training completed.")

# 5. Load the trained tokenizer
model_file = str(MODEL_PREFIX) + ".model"
sp = spm.SentencePieceProcessor(model_file=model_file)

# 6. Display tokenizer info
print("\nTokenizer summary:")
print(f"  vocab size = {sp.get_piece_size()} (including special tokens)")
print(f"  UNK id = {sp.unk_id()}, BOS id = {sp.bos_id()}, EOS id = {sp.eos_id()}")

# 7. Test tokenization on a snippet of the first file
sample_text = open(text_files[0], "r", encoding="utf-8").read(200)
print("\nSample text snippet:", repr(sample_text[:50]), "...")
ids = sp.encode(sample_text, out_type=int)
pieces = sp.encode(sample_text, out_type=str)
print("Encoded pieces:", pieces[:10], "...")
print("Token IDs:", ids[:10], "...")
decoded = sp.decode(ids)
print("Decoded text:", repr(decoded[:50]), "...")

# 8. Show generated model and vocab files
print("\nGenerated files in 'tokenizer/':")
for file in TOKENIZER_DIR.iterdir():
    print(f"  {file.name}")



