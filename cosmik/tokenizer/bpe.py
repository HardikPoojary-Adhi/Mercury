import json
import re
from collections import Counter
from pathlib import Path


class BPETokenizer:
    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []
        self.pattern = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)

    @property
    def vocab_size(self):
        return len(self.vocab)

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

            new_id = self.vocab_size

            self.vocab.append(
                self.vocab[pair[0]] + self.vocab[pair[1]]
            )

            self.merges.append(pair)

            sequences = [
                self._apply_merge(sequence, pair, new_id)
                for sequence in sequences
            ]

        return self

    def encode(self, text):
        result = []

        for segment in self._segments(text):
            sequence = list(segment.encode("utf-8"))

            for rank, pair in enumerate(self.merges):
                sequence = self._apply_merge(
                    sequence, pair, 256 + rank
                )

            result.extend(sequence)

        return result

    def decode(self, token_ids):
        data = bytearray()

        for token_id in token_ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id}")

            data.extend(self.vocab[token_id])

        return data.decode("utf-8", errors="replace")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format": "cosmik-bpe-v2",
            "vocab": [token.hex() for token in self.vocab],
            "merges": [list(pair) for pair in self.merges]
        }

        path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )
# test
    @classmethod
    def load(cls, path):
        payload = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        if payload.get("format") != "cosmik-bpe-v2":
            raise ValueError("Unsupported tokenizer format.")

        tokenizer = cls()
        tokenizer.vocab = [
            bytes.fromhex(token)
            for token in payload["vocab"]
        ]
        tokenizer.merges = [
            tuple(pair) for pair in payload["merges"]
        ]

        if len(tokenizer.vocab) != 256 + len(tokenizer.merges):
            raise ValueError("Corrupted tokenizer vocabulary.")

        return tokenizer