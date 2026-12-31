import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_stage6 import (
    load_conversations,
    TRAIN_FILE,
    VALIDATION_FILE,
    TOKENIZER_FILE
)

from mercury.tokenizer.bpe import BPETokenizer
from mercury.training.dataset_stage6 import MercuryStage6Dataset
from mercury.training.continue_stage6 import Stage6ContinuationTrainer


def main():
    tokenizer = BPETokenizer.load(TOKENIZER_FILE)

    train_dataset = MercuryStage6Dataset(
        load_conversations(TRAIN_FILE),
        tokenizer,
        block_size=128
    )

    validation_dataset = MercuryStage6Dataset(
        load_conversations(VALIDATION_FILE),
        tokenizer,
        block_size=128
    )

    trainer = Stage6ContinuationTrainer(
        checkpoint_path=ROOT / "checkpoints/mercury_stage6_padding_best.pt",
        learning_rate=2e-5,
        batch_size=4,
        device="cpu"
    )

    trainer.train(
        train_dataset,
        validation_dataset,
        epochs=20,
        checkpoint_path=ROOT / "checkpoints/mercury_stage6_padding_best.pt"
    )


if __name__ == "__main__":
    main()
