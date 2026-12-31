import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pathlib import Path

from mercury.tokenizer.bpe import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT / "data/processed/stage6_train.txt"
OUTPUT_FILE = ROOT / "data/mercury_tokenizer_stage6.json"

VOCAB_SIZE = 768
MIN_FREQUENCY = 2

if not TRAIN_FILE.exists():
    raise FileNotFoundError(TRAIN_FILE)

training_text = TRAIN_FILE.read_text(encoding="utf-8")

tokenizer = BPETokenizer()
tokenizer.train(
    training_text,
    vocab_size=VOCAB_SIZE,
    min_frequency=MIN_FREQUENCY
)

tokenizer.save(OUTPUT_FILE)

print("MERCURY STAGE 6 TOKENIZER")
print("========================")
print("Target vocabulary:", VOCAB_SIZE)
print("Actual vocabulary:", tokenizer.vocab_size)
print("Learned merges:", len(tokenizer.merges))
print("Special tokens:", tokenizer.special_tokens)
print("Saved:", OUTPUT_FILE)
