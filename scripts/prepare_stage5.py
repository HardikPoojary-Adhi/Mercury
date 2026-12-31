from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data/raw/mercury_stage5_identity.txt"
TRAIN_OUTPUT = ROOT / "data/processed/stage5_train.txt"
VAL_OUTPUT = ROOT / "data/processed/stage5_validation.txt"

random.seed(42)

text = SOURCE.read_text(encoding="utf-8").strip()

pairs = []
lines = text.splitlines()

current_user = None
current_mercury = None
current_role = None

for line in lines:
    if line.startswith("<|user|>") and line.endswith("<|end|>"):
        if current_user is not None and current_mercury is not None:
            pairs.append((current_user, current_mercury))

        current_user = line[len("<|user|>"):-len("<|end|>")]
        current_mercury = None
        current_role = "user"

    elif line.startswith("<|mercury|>") and line.endswith("<|end|>"):
        if current_user is None or current_role != "user":
            raise ValueError("Mercury response without matching user.")

        current_mercury = line[len("<|mercury|>"):-len("<|end|>")]
        current_role = "mercury"

    elif not line.strip():
        continue

    else:
        raise ValueError(f"Unexpected line: {line!r}")

if current_user is not None and current_mercury is not None:
    pairs.append((current_user, current_mercury))

if not pairs:
    raise ValueError("No valid conversation pairs found.")

random.shuffle(pairs)

split_index = max(1, int(len(pairs) * 0.9))

train_pairs = pairs[:split_index]
validation_pairs = pairs[split_index:]


def format_pairs(items):
    return "\n".join(
        f"<|user|>{user}<|end|>\n"
        f"<|mercury|>{response}<|end|>"
        for user, response in items
    )


train_text = format_pairs(train_pairs)
validation_text = format_pairs(validation_pairs)

TRAIN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

TRAIN_OUTPUT.write_text(train_text, encoding="utf-8")
VAL_OUTPUT.write_text(validation_text, encoding="utf-8")

print("MERCURY STAGE 5 PREPARATION")
print("==========================")
print("Total pairs:", len(pairs))
print("Training pairs:", len(train_pairs))
print("Validation pairs:", len(validation_pairs))
print("Training characters:", len(train_text))
print("Validation characters:", len(validation_text))
print("Saved:", TRAIN_OUTPUT)
print("Saved:", VAL_OUTPUT)
