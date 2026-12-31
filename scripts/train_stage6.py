import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.tokenizer.bpe import BPETokenizer
from mercury.training.dataset_stage6 import MercuryStage6Dataset
from mercury.training.trainer_stage6 import MercuryStage6Trainer


TRAIN_FILE = ROOT / "data/processed/stage6_train.txt"
VALIDATION_FILE = ROOT / "data/processed/stage6_validation.txt"
TOKENIZER_FILE = ROOT / "data/mercury_tokenizer_stage6.json"
CHECKPOINT_FILE = ROOT / "checkpoints/mercury_stage6_best.pt"


def load_conversations(path):
    text = path.read_text(encoding="utf-8").strip()

    return re.split(
        r'(?<=<\|end\|>)\n\n(?=<\|user\|>)',
        text
    )


def main():
    torch.manual_seed(42)

    tokenizer = BPETokenizer.load(TOKENIZER_FILE)

    train_conversations = load_conversations(TRAIN_FILE)
    validation_conversations = load_conversations(VALIDATION_FILE)

    print("MERCURY STAGE 6")
    print("================")
    print("Vocabulary:", tokenizer.vocab_size)
    print("Training conversations:", len(train_conversations))
    print("Validation conversations:", len(validation_conversations))

    train_dataset = MercuryStage6Dataset(
        train_conversations,
        tokenizer,
        block_size=128
    )

    validation_dataset = MercuryStage6Dataset(
        validation_conversations,
        tokenizer,
        block_size=128
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    trainer = MercuryStage6Trainer(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        batch_size=4,
        learning_rate=1e-4,
        device="cpu"
    )

    trainer.train(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        epochs=20,
        patience=5,
        checkpoint_path=CHECKPOINT_FILE
    )


if __name__ == "__main__":
    main()
