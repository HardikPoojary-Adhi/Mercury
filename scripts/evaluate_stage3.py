import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.brain.engine import MercuryEngine

TOKENIZER = ROOT / "data/mercury_tokenizer_stage3.json"
CHECKPOINT = ROOT / "checkpoints/mercury_stage3.pt"
VALIDATION = ROOT / "data/processed/stage3_validation.txt"

engine = MercuryEngine(
    tokenizer_path=TOKENIZER,
    checkpoint_path=CHECKPOINT
)

text = VALIDATION.read_text(encoding="utf-8")
tokens = engine.tokenizer.encode(text)

block_size = engine.model.config.context_length

if len(tokens) <= block_size:
    raise ValueError("Validation corpus is too small for evaluation.")

total_loss = 0.0
total_tokens = 0

engine.model.eval()

with torch.no_grad():
    for start in range(0, len(tokens) - block_size, block_size):
        chunk = tokens[start:start + block_size + 1]

        inputs = torch.tensor(
            [chunk[:-1]],
            dtype=torch.long,
            device=engine.device
        )

        targets = torch.tensor(
            [chunk[1:]],
            dtype=torch.long,
            device=engine.device
        )

        _, loss = engine.model(inputs, targets)

        count = targets.numel()
        total_loss += loss.item() * count
        total_tokens += count

print("\nSTAGE 3 VALIDATION")
print("==================")
print("Validation tokens:", len(tokens))
print("Evaluated tokens:", total_tokens)
print("Validation loss:", round(total_loss / total_tokens, 4))
