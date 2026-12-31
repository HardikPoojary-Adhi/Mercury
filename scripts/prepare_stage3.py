from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data/raw/conversation_corpus_v3.txt"
TRAIN_OUTPUT = ROOT / "data/processed/stage3_train.txt"
VAL_OUTPUT = ROOT / "data/processed/stage3_validation.txt"

random.seed(42)

lines = SOURCE.read_text(encoding="utf-8").splitlines()

pairs = []
current_user = None
current_mercury = None
current_role = None


def save_pair():
    if current_user is not None and current_mercury is not None:
        pairs.append((current_user, current_mercury))


for line in lines:
    if line.startswith("User: "):
        save_pair()

        current_user = line[len("User: "):]
        current_mercury = None
        current_role = "user"

    elif line.startswith("Mercury: "):
        if current_user is None or current_role != "user":
            raise ValueError("Mercury response without matching user.")

        current_mercury = line[len("Mercury: "):]
        current_role = "mercury"

    elif current_role == "mercury" and (
        line.startswith("    ") or
        line.startswith("age = ") or
        line.startswith("if ") or
        line.startswith("This prints ")
    ):
        current_mercury += "\n" + line.strip()

    elif not line.strip():
        continue

    else:
        raise ValueError(f"Unexpected line: {line!r}")

save_pair()

if current_user is not None and current_mercury is None:
    raise ValueError("Incomplete final conversation.")

random.shuffle(pairs)

split_index = int(len(pairs) * 0.9)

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

TRAIN_OUTPUT.write_text(train_text, encoding="utf-8")
VAL_OUTPUT.write_text(validation_text, encoding="utf-8")

print("STAGE 3 DATA PREPARATION")
print("========================")
print("Total pairs:", len(pairs))
print("Training pairs:", len(train_pairs))
print("Validation pairs:", len(validation_pairs))
print("Training characters:", len(train_text))
print("Validation characters:", len(validation_text))
print("Saved:", TRAIN_OUTPUT)
print("Saved:", VAL_OUTPUT)
