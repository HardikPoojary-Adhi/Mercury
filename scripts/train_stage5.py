import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.tokenizer.bpe import BPETokenizer
from mercury.training.trainer import MercuryTrainer

TOKENIZER_PATH = ROOT / "data/mercury_tokenizer_stage3.json"
TRAIN_PATH = ROOT / "data/processed/stage5_train.txt"
CHECKPOINT_PATH = ROOT / "checkpoints/mercury_stage5.pt"

tokenizer = BPETokenizer.load(TOKENIZER_PATH)

train_text = TRAIN_PATH.read_text(encoding="utf-8")
token_ids = tokenizer.encode(train_text)

print("MERCURY STAGE 5 TRAINING")
print("=======================")
print("Focus: Identity and language foundation")
print("Vocabulary:", tokenizer.vocab_size)
print("Training tokens:", len(token_ids))
print("Device: CPU")

trainer = MercuryTrainer(
    vocab_size=tokenizer.vocab_size,
    user_token_id=tokenizer.special_tokens["<|user|>"],
    mercury_token_id=tokenizer.special_tokens["<|mercury|>"],
    end_token_id=tokenizer.special_tokens["<|end|>"],
    block_size=128,
    batch_size=4,
    learning_rate=1e-4,
    device="cpu"
)

trainer.train(token_ids, epochs=20)
trainer.save_checkpoint(CHECKPOINT_PATH)

print("\nSTAGE 5 TRAINING COMPLETE")
