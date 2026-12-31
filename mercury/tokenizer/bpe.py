import json
import re
from collections import Counter
from pathlib import Path


class BPETokenizer:
    SPECIAL_TOKENS = ["<|user|>", "<|mercury|>", "<|end|>"]

    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []
        self.special_tokens = {}
        self.pattern = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special_tokens)

    def _segments(self, text):
        return self.pattern.findall(text)

    def _apply_merge(self, sequence, pair, new_id):
        result = []
        i = 0

        while i < len(sequence):
            if (
                i + 1 < len(sequence)
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):
                result.append(new_id)
                i += 2
            else:
                result.append(sequence[i])
                i += 1

        return result

    def train(self, texts, vocab_size=8000, min_frequency=2):
        if isinstance(texts, str):
            texts = [texts]

        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256.")

        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []
        self.special_tokens = {}

        sequences = [
            list(segment.encode("utf-8"))
            for text in texts
            for segment in self._segments(text)
            if segment
        ]

        while self.vocab_size < vocab_size:
            counts = Counter()

            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))

            if not counts:
                break

            pair, frequency = counts.most_common(1)[0]

            if frequency < min_frequency:
                break

            new_id = len(self.vocab)

            self.vocab.append(
                self.vocab[pair[0]] + self.vocab[pair[1]]
            )

            self.merges.append(pair)

            sequences = [
                self._apply_merge(sequence, pair, new_id)
                for sequence in sequences
            ]

        # Reserve dedicated IDs for conversation markers.
        for token in self.SPECIAL_TOKENS:
            self.special_tokens[token] = (
                len(self.vocab) + len(self.special_tokens)
            )

        return self

    def encode(self, text):
        result = []

        special_pattern = re.compile(
            "(" + "|".join(
                re.escape(token)
                for token in self.special_tokens
            ) + ")"
        )

        parts = special_pattern.split(text)

        for part in parts:
            if not part:
                continue

            if part in self.special_tokens:
                result.append(self.special_tokens[part])
                continue

            for segment in self._segments(part):
                sequence = list(segment.encode("utf-8"))

                for rank, pair in enumerate(self.merges):
                    sequence = self._apply_merge(
                        sequence, pair, 256 + rank
                    )

                result.extend(sequence)

        return result

    def decode(self, token_ids):
        data = bytearray()
        output = []

        reverse_special = {
            token_id: token
            for token, token_id in self.special_tokens.items()
        }

        for token_id in token_ids:
            if token_id in reverse_special:
                if data:
                    output.append(
                        data.decode("utf-8", errors="replace")
                    )
                    data.clear()

                output.append(reverse_special[token_id])

            elif 0 <= token_id < len(self.vocab):
                data.extend(self.vocab[token_id])

            else:
                raise ValueError(f"Invalid token ID: {token_id}")

        if data:
            output.append(data.decode("utf-8", errors="replace"))

        return "".join(output)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format": "mercury-bpe-v3",
            "vocab": [token.hex() for token in self.vocab],
            "merges": [list(pair) for pair in self.merges],
            "special_tokens": self.special_tokens
        }

        path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        if payload.get("format") != "mercury-bpe-v3":
            raise ValueError(
                "Unsupported tokenizer format. Expected mercury-bpe-v3."
            )

        tokenizer = cls()
        tokenizer.vocab = [
            bytes.fromhex(token)
            for token in payload["vocab"]
        ]
        tokenizer.merges = [
            tuple(pair) for pair in payload["merges"]
        ]
        tokenizer.special_tokens = payload["special_tokens"]

        if len(tokenizer.vocab) != 256 + len(tokenizer.merges):
            raise ValueError("Corrupted tokenizer vocabulary.")

        expected_ids = list(
            range(len(tokenizer.vocab),
                  len(tokenizer.vocab) + len(tokenizer.special_tokens))
        )

        if sorted(tokenizer.special_tokens.values()) != expected_ids:
            raise ValueError("Invalid special token IDs.")

        return tokenizer
