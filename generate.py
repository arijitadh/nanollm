
# generate.py

import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

warnings.filterwarnings("ignore")

#--------------------------------------------------

import tensorflow as tf
import sentencepiece as spm
from pathlib import Path

from model import GPTModel


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

TOKENIZER_PATH = PROJECT_DIR / "tokenizer" / "spm_unigram.model"

CHECKPOINT_PATH = (
    PROJECT_DIR / "checkpoints" / "best_model.weights.h5"
)

CONTEXT_LENGTH = 128

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FFN_DIM = 512
DROPOUT_RATE = 0.1

MAX_NEW_TOKENS = 150

TEMPERATURE = 0.8
TOP_K = 30


# --------------------------------------------------
# 2. Load SentencePiece tokenizer
# --------------------------------------------------

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        f"Tokenizer not found: {TOKENIZER_PATH}"
    )

sp = spm.SentencePieceProcessor(
    model_file=str(TOKENIZER_PATH)
)

VOCAB_SIZE = sp.get_piece_size()

print(f"Tokenizer loaded. Vocabulary size: {VOCAB_SIZE}")


# --------------------------------------------------
# 3. Initialise GPT model
# --------------------------------------------------

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
    embedding_dim=EMBEDDING_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    ffn_dim=FFN_DIM,
    dropout_rate=DROPOUT_RATE
)

# Build model variables before loading weights
dummy_input = tf.zeros(
    (1, CONTEXT_LENGTH),
    dtype=tf.int32
)

_ = model(dummy_input, training=False)


# --------------------------------------------------
# 4. Load trained weights
# --------------------------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {CHECKPOINT_PATH}"
    )

model.load_weights(str(CHECKPOINT_PATH))

print("NanoLLM model weights loaded successfully.")


# --------------------------------------------------
# 5. Text generation function
# --------------------------------------------------

def generate_text(
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K
):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    # Encode prompt
    input_ids = sp.encode(
        prompt,
        out_type=int
    )

    if not input_ids:
        raise ValueError("Prompt produced no tokens.")

    generated_ids = []

    for _ in range(max_new_tokens):

        # Retain only the most recent context tokens
        context_ids = input_ids[-CONTEXT_LENGTH:]

        x = tf.constant(
            [context_ids],
            dtype=tf.int32
        )

        # Predict next token
        logits = model(
            x,
            training=False
        )

        next_token_logits = logits[0, -1, :]

        # Apply temperature
        next_token_logits = next_token_logits / temperature

        # Top-k sampling
        if top_k is not None and 0 < top_k < VOCAB_SIZE:

            top_values, top_indices = tf.math.top_k(
                next_token_logits,
                k=top_k
            )

            sampled_index = tf.random.categorical(
                tf.expand_dims(top_values, 0),
                num_samples=1
            )[0, 0]

            next_token = top_indices[sampled_index]

        else:

            sampled_index = tf.random.categorical(
                tf.expand_dims(next_token_logits, 0),
                num_samples=1
            )[0, 0]

            next_token = sampled_index

        next_token = int(next_token.numpy())

        # Stop if EOS is generated
        if next_token == sp.eos_id():
            break

        # Append generated token
        input_ids.append(next_token)
        generated_ids.append(next_token)

    # Decode generated tokens
    generated_text = sp.decode(generated_ids)

    return generated_text


# --------------------------------------------------
# 6. Interactive interface
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("             NanoLLM - Text Generation")
    print("=" * 60)

    print("\nEnter a prompt to generate text.")
    print("Type 'exit' to quit.")

    while True:

        prompt = input("\nYou: ").strip()

        if prompt.lower() in ["exit", "quit"]:
            print("NanoLLM session ended.")
            break

        if not prompt:
            continue

        print("\nNanoLLM is generating...\n")

        try:

            response = generate_text(prompt)

            print("NanoLLM:")
            print(response)

        except Exception as e:

            print(f"Generation error: {e}")


# --------------------------------------------------
# 7. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()