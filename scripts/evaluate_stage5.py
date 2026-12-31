import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.brain.engine import MercuryEngine
from mercury.training.dataset import MercuryDataset

TOKENIZER = ROOT / "data/mercury_tokenizer_stage3.json"
CHECKPOINT = ROOT / "checkpoints/mercury_stage5.pt"
VALIDATION = ROOT / "data/processed/stage5_validation.txt"

engine = MercuryEngine(
    tokenizer_path=TOKENIZER,
    checkpoint_path=CHECKPOINT
)

text = VALIDATION.read_text(encoding="utf-8")
tokens = engine.tokenizer.encode(text)

dataset = MercuryDataset(
    tokens,
    block_size=engine.model.config.context_length,
    user_token_id=engine.tokenizer.special_tokens["<|user|>"],
    mercury_token_id=engine.tokenizer.special_tokens["<|mercury|>"],
    end_token_id=engine.tokenizer.special_tokens["<|end|>"]
)

loader = DataLoader(dataset, batch_size=1)

total_loss = 0.0
total_tokens = 0

engine.model.eval()

with torch.no_grad():
    for inputs, targets in loader:
        inputs = inputs.to(engine.device)
        targets = targets.to(engine.device)

        _, loss = engine.model(inputs, targets)

        count = (targets != -100).sum().item()

        total_loss += loss.item() * count
        total_tokens += count

if total_tokens == 0:
    raise ValueError("No validation response tokens found.")

print("\nMERCURY STAGE 5 VALIDATION")
print("=========================")
print("Validation samples:", len(dataset))
print("Evaluated response tokens:", total_tokens)
print("Validation loss:", round(total_loss / total_tokens, 4))
