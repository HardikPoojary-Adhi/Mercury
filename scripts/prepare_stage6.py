from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data/raw/mercury_stage6_language.txt"
TRAIN_OUTPUT = ROOT / "data/processed/stage6_train.txt"
VAL_OUTPUT = ROOT / "data/processed/stage6_validation.txt"

USER = "<|user|>"
MERCURY = "<|mercury|>"
END = "<|end|>"

random.seed(42)

text = SOURCE.read_text(encoding="utf-8")

if not text.strip():
    raise ValueError("Stage 6 source file is empty.")

conversations = []
messages = []
current_role = None
current_content = []

def finish_message():
    global current_role, current_content

    content = "".join(current_content).strip()

    if not content:
        raise ValueError("Empty message found.")

    messages.append((current_role, content))
    current_role = None
    current_content = []


def finish_conversation():
    global messages

    if not messages:
        return

    if messages[0][0] != USER:
        raise ValueError("Conversation must start with a user.")

    for index, (role, _) in enumerate(messages):
        expected = USER if index % 2 == 0 else MERCURY

        if role != expected:
            raise ValueError("Invalid conversation message order.")

    if messages[-1][0] != MERCURY:
        raise ValueError("Conversation must end with MERCURY.")

    conversations.append(messages)
    messages = []


for line_number, line in enumerate(text.splitlines(keepends=True), start=1):
    stripped = line.lstrip()

    if current_role is None:
        if not stripped.strip():
            finish_conversation()
            continue

        if stripped.startswith(USER):
            current_role = USER
            remainder = stripped[len(USER):]

        elif stripped.startswith(MERCURY):
            current_role = MERCURY
            remainder = stripped[len(MERCURY):]

        else:
            raise ValueError(
                f"Unexpected content outside message at line {line_number}: "
                f"{line!r}"
            )

    else:
        remainder = line

    if END in remainder:
        content, trailing = remainder.split(END, 1)

        current_content.append(content)
        finish_message()

        if trailing.strip():
            raise ValueError(
                f"Unexpected content after message at line {line_number}."
            )
    else:
        current_content.append(remainder)


if current_role is not None:
    raise ValueError("File ended before a message was closed.")

finish_conversation()

if len(conversations) < 2:
    raise ValueError("At least two conversations are required.")

random.shuffle(conversations)

split_index = max(1, int(len(conversations) * 0.9))
split_index = min(split_index, len(conversations) - 1)

train_conversations = conversations[:split_index]
validation_conversations = conversations[split_index:]


def format_conversations(items):
    output = []

    for conversation in items:
        messages_text = []

        for role, content in conversation:
            messages_text.append(f"{role}{content}{END}")

        output.append("\n".join(messages_text))

    return "\n\n".join(output)


train_text = format_conversations(train_conversations)
validation_text = format_conversations(validation_conversations)

TRAIN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

TRAIN_OUTPUT.write_text(train_text, encoding="utf-8")
VAL_OUTPUT.write_text(validation_text, encoding="utf-8")

print("MERCURY STAGE 6 PREPARATION")
print("==========================")
print("Conversations:", len(conversations))
print("Training conversations:", len(train_conversations))
print("Validation conversations:", len(validation_conversations))
print("Total messages:", sum(len(c) for c in conversations))
print("Training messages:", sum(len(c) for c in train_conversations))
print("Validation messages:", sum(len(c) for c in validation_conversations))
print("Training characters:", len(train_text))
print("Validation characters:", len(validation_text))
print("Saved:", TRAIN_OUTPUT)
print("Saved:", VAL_OUTPUT)
