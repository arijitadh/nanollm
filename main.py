
# main.py
import sys
import subprocess
from pathlib import Path
import argparse

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

TOKENIZER_SCRIPT = PROJECT_DIR / "train_tokenizer.py"
PREPARE_SCRIPT = PROJECT_DIR / "prepare_data.py"
TRAIN_SCRIPT = PROJECT_DIR / "train_model.py"

TOKENIZER_MODEL = PROJECT_DIR / "tokenizer" / "spm_unigram.model"

TRAIN_IDS = PROJECT_DIR / "data" / "tokenized" / "train_ids.npy"
VAL_IDS = PROJECT_DIR / "data" / "tokenized" / "validation_ids.npy"

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"


# --------------------------------------------------
# 2. Execute individual scripts
# --------------------------------------------------

def run_script(script_path, description):

    print("\n" + "=" * 60)
    print(f"STARTING: {description}")
    print("=" * 60)

    if not script_path.exists():
        raise FileNotFoundError(
            f"Required script not found: {script_path}"
        )

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR,
        check=True
    )

    print(f"\nCOMPLETED: {description}")


# --------------------------------------------------
# 3. Main execution
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="NanoLLM - TensorFlow GPT Training Pipeline"
    )

    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Skip SentencePiece tokenizer training"
    )

    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip data preparation"
    )

    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip GPT model training"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("             NanoLLM")
    print("       TensorFlow GPT Project")
    print("=" * 60)

    print(f"\nProject directory: {PROJECT_DIR}")

    # Step 1: Train tokenizer

    if not args.skip_tokenizer:

        run_script(
            TOKENIZER_SCRIPT,
            "SentencePiece Tokenizer Training"
        )

    else:
        if not TOKENIZER_MODEL.exists():
            raise FileNotFoundError(
                "Tokenizer model not found. "
                "Run without --skip-tokenizer first."
            )

        print("\nSkipping tokenizer training.")

    # Step 2: Prepare data

    if not args.skip_prepare:

        run_script(
            PREPARE_SCRIPT,
            "Data Preparation"
        )

    else:
        if not TRAIN_IDS.exists() or not VAL_IDS.exists():
            raise FileNotFoundError(
                "Tokenized data not found. "
                "Run without --skip-prepare first."
            )

        print("\nSkipping data preparation.")

    # Step 3: Train GPT model

    if not args.skip_training:

        run_script(
            TRAIN_SCRIPT,
            "GPT Model Training"
        )

    else:
        print("\nSkipping GPT model training.")

    print("\n" + "=" * 60)
    print("          NanoLLM PIPELINE COMPLETED")
    print("=" * 60)


# --------------------------------------------------
# 4. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()
