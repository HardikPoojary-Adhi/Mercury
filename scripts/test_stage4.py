import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.brain.engine import MercuryEngine
from mercury.conversation.generator import MercuryGenerator

engine = MercuryEngine(
    ROOT / "data/mercury_tokenizer_stage3.json",
    ROOT / "checkpoints/mercury_stage4.pt"
)

generator = MercuryGenerator(engine)

questions = [
    "Hello!",
    "What is Python?",
    "What is gravity?",
    "Why is the sky blue?",
    "Can you explain artificial intelligence?"
]

print("\nMERCURY STAGE 4 GENERATION TEST")
print("=============================")

for question in questions:
    prompt = f"<|user|>{question}<|end|>\n<|mercury|>"

    response = generator.generate(
        prompt,
        max_new_tokens=60,
        temperature=0.7,
        top_k=20
    )

    answer = response.split("<|mercury|>")[-1]
    answer = answer.split("<|end|>")[0]

    print(f"\nUser: {question}")
    print(f"Mercury: {answer.strip()}")
