import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mercury.tokenizer.bpe import BPETokenizer
from mercury.training.trainer import MercuryTrainer

DATA_PATH = PROJECT_ROOT / "data/processed/full_training.txt"
TOKENIZER_PATH = PROJECT_ROOT / "data/mercury_tokenizer_v3.json"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/mercury_stage2.pt"

print("MERCURY STAGE 2 TRAINING")
print("======================")

corpus = DATA_PATH.read_text(encoding="utf-8")
tokenizer = BPETokenizer.load(TOKENIZER_PATH)

tokens = tokenizer.encode(corpus)

print("Vocabulary:", tokenizer.vocab_size)
print("Training tokens:", len(tokens))

trainer = MercuryTrainer(
    vocab_size=tokenizer.vocab_size,
    block_size=128,
    batch_size=4,
    learning_rate=3e-4,
    device="cpu"
)

trainer.train(tokens, epochs=30)

trainer.save_checkpoint(CHECKPOINT_PATH)

print("\nMERCURY STAGE 2 COMPLETE!")
