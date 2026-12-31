import torch
from torch.utils.data import Dataset


class MercuryDataset(Dataset):
    def __init__(
        self,
        token_ids,
        block_size=128,
        user_token_id=None,
        mercury_token_id=None,
        end_token_id=None,
        pad_token_id=0,
        newline_token_id=10
    ):
        if block_size < 2:
            raise ValueError("block_size must be at least 2.")

        if None in (user_token_id, mercury_token_id, end_token_id):
            raise ValueError("All conversation token IDs are required.")

        self.block_size = block_size
        self.pad_token_id = pad_token_id
        self.samples = []

        token_ids = list(token_ids)
        i = 0

        while i < len(token_ids):
            if token_ids[i] != user_token_id:
                i += 1
                continue

            start = i
            i += 1

            while i < len(token_ids) and token_ids[i] != end_token_id:
                i += 1

            if i >= len(token_ids):
                break

            i += 1

            while i < len(token_ids) and token_ids[i] == newline_token_id:
                i += 1

            if i >= len(token_ids) or token_ids[i] != mercury_token_id:
                continue

            assistant_start = i - start
            i += 1

            while i < len(token_ids) and token_ids[i] != end_token_id:
                i += 1

            if i >= len(token_ids):
                break

            i += 1
            sample = token_ids[start:i]

            if 2 <= len(sample) <= block_size + 1:
                self.samples.append(
                    (torch.tensor(sample, dtype=torch.long), assistant_start)
                )

        if not self.samples:
            raise ValueError("No valid conversation samples found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence, assistant_start = self.samples[index]

        inputs = sequence[:-1]
        targets = sequence[1:].clone()

        # Only train on MERCURY's response.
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
