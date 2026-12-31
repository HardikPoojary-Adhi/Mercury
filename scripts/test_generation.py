import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mercury.brain.engine import MercuryEngine
from mercury.conversation.generator import MercuryGenerator


engine = MercuryEngine(
    tokenizer_path=PROJECT_ROOT / "data/mercury_tokenizer.json",
    checkpoint_path=PROJECT_ROOT / "checkpoints/mercury_stage1.pt"
)

generator = MercuryGenerator(engine)

prompts = [
    "Hello",
    "What is programming?",
    "What is artificial intelligence?"
]

print("\nMERCURY GENERATION TEST")
print("=" * 40)

for prompt in prompts:
    response = generator.generate(
        prompt,
        max_new_tokens=30,
        temperature=0.8,
        top_k=20
    )

    print(f"\nPrompt: {prompt}")
    print(f"Mercury: {response}")

print("\nGeneration test complete!")
