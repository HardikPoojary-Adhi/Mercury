import re
import torch
from torch.utils.data import Dataset


class MercuryStage6Dataset(Dataset):
    def __init__(
        self,
        conversations,
        tokenizer,
        block_size=128,
        pad_token_id=0
    ):
        if block_size < 2:
            raise ValueError("block_size must be at least 2.")

        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.samples = []

        mercury_id = tokenizer.special_tokens["<|mercury|>"]
        end_id = tokenizer.special_tokens["<|end|>"]

        for conversation_text in conversations:
            token_ids = tokenizer.encode(conversation_text)

            i = 0

            while i < len(token_ids):
                if token_ids[i] != mercury_id:
                    i += 1
                    continue

                response_start = i
                response_end = i + 1

                while (
                    response_end < len(token_ids)
                    and token_ids[response_end] != end_id
                ):
                    response_end += 1

                if response_end >= len(token_ids):
                    break

                # Include the assistant marker and response ending.
                response = token_ids[
                    response_start:response_end + 1
                ]

                # Reserve room for the response first.
                response = response[:block_size + 1]

                context_budget = (
                    block_size + 1 - len(response)
                )

                context_start = max(
                    0,
                    response_start - context_budget
                )

                context = token_ids[
                    context_start:response_start
                ]

                sample = context + response
                assistant_offset = len(context)

                if len(sample) >= 2:
                    self.samples.append(
                        (
                            torch.tensor(sample, dtype=torch.long),
                            assistant_offset
                        )
                    )

                i = response_end + 1

        if not self.samples:
            raise ValueError("No valid Stage 6 samples found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence, assistant_start = self.samples[index]

        inputs = sequence[:-1]
        targets = sequence[1:].clone()

        # Train only on MERCURY's response.
        targets[:assistant_start] = -100

        inputs = torch.nn.functional.pad(
            inputs,
            (0, self.block_size - len(inputs)),
            value=self.pad_token_id
        )

        targets = torch.nn.functional.pad(
            targets,
            (0, self.block_size - len(targets)),
            value=-100
        )

        return inputs, targets
