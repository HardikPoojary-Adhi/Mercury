import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.brain.engine import MercuryEngine
from mercury.conversation.generator import MercuryGenerator


TOKENIZER = ROOT / "data/mercury_tokenizer_stage6.json"
CHECKPOINT = ROOT / "checkpoints/mercury_stage6_forever_best.pt"


def main():
    engine = MercuryEngine(
        tokenizer_path=TOKENIZER,
        checkpoint_path=CHECKPOINT,
        device="cpu"
    )

    generator = MercuryGenerator(engine)

    print("\nMERCURY STAGE 6 — CONVERSATION TEST")
    print("Type 'exit' to stop.\n")

    while True:
        prompt = input("YOU: ").strip()

        if prompt.lower() == "exit":
            break

        if not prompt:
            continue

        response = generator.generate(
            prompt,
            max_new_tokens=80,
            temperature=0.7,
            top_k=20
        )

        print("MERCURY:", response)
        print()


if __name__ == "__main__":
    main()
