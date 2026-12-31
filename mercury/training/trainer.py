from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mercury.brain.model import MercuryBrain, MercuryConfig
from mercury.training.dataset import MercuryDataset


class MercuryTrainer:
    def __init__(
        self,
        vocab_size,
        user_token_id,
        mercury_token_id,
        end_token_id,
        block_size=128,
        batch_size=4,
        learning_rate=3e-4,
        device="cpu"
    ):
        self.device = torch.device(device)
        self.block_size = block_size
        self.batch_size = batch_size

        self.user_token_id = user_token_id
        self.mercury_token_id = mercury_token_id
        self.end_token_id = end_token_id

        config = MercuryConfig(
            vocab_size=vocab_size,
            context_length=block_size,
            embedding_dim=128,
            num_heads=4,
            num_layers=4,
            dropout=0.1
        )

        self.model = MercuryBrain(config).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )

        self.current_epoch = 0
        self.final_loss = None

    def load_checkpoint(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(checkpoint["model_state"])

        self.current_epoch = checkpoint.get("epoch", 0)
        self.final_loss = checkpoint.get("loss")

        print(f"Loaded checkpoint: {path}")
        print(f"Previous epoch: {self.current_epoch}")
        print(f"Previous loss: {self.final_loss}")

    def train(self, token_ids, epochs=5):
        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")

        dataset = MercuryDataset(
            token_ids,
            block_size=self.block_size,
            user_token_id=self.user_token_id,
            mercury_token_id=self.mercury_token_id,
            end_token_id=self.end_token_id
        )

        print(f"Training samples: {len(dataset)}")

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        self.model.train()

        for epoch in range(epochs):
            total_loss = 0.0
            batches = 0

            for inputs, targets in loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)

                _, loss = self.model(inputs, targets)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                self.optimizer.step()

                total_loss += loss.item()
                batches += 1

            if batches == 0:
                raise RuntimeError("No training batches were produced.")

            self.final_loss = total_loss / batches
            self.current_epoch += 1

            print(
                f"Epoch {self.current_epoch} "
                f"| Loss: {self.final_loss:.4f}"
            )

        self.model.eval()
        return self.model

    def save_checkpoint(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.model.config.__dict__,
                "epoch": self.current_epoch,
                "loss": self.final_loss
            },
            path
        )

        print(f"Checkpoint saved: {path}")
