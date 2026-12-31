from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mercury.brain.model import MercuryBrain, MercuryConfig


class MercuryStage6Trainer:
    def __init__(
        self,
        vocab_size,
        block_size=128,
        batch_size=4,
        learning_rate=1e-4,
        device="cpu"
    ):
        self.device = torch.device(device)
        self.block_size = block_size
        self.batch_size = batch_size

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
        self.best_validation_loss = float("inf")

    def evaluate(self, loader):
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for inputs, targets, padding_mask in loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                padding_mask = padding_mask.to(self.device)

                _, loss = self.model(
                    inputs,
                    targets,
                    padding_mask=padding_mask
                )

                valid_tokens = (targets != -100).sum().item()

                if valid_tokens == 0:
                    continue

                total_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens

        if total_tokens == 0:
            raise ValueError("Validation dataset has no trainable tokens.")

        return total_loss / total_tokens

    def train(
        self,
        train_dataset,
        validation_dataset,
        epochs=20,
        patience=5,
        checkpoint_path="checkpoints/mercury_stage6_best.pt"
    ):
        if len(train_dataset) == 0 or len(validation_dataset) == 0:
            raise ValueError("Training and validation datasets cannot be empty.")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        stale_epochs = 0

        for epoch in range(1, epochs + 1):
            self.model.train()

            total_loss = 0.0
            total_tokens = 0

            for inputs, targets, padding_mask in train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                padding_mask = padding_mask.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)

                _, loss = self.model(
                    inputs,
                    targets,
                    padding_mask=padding_mask
                )

                if not torch.isfinite(loss):
                    raise RuntimeError("Training loss became non-finite.")

                valid_tokens = (targets != -100).sum().item()

                if valid_tokens == 0:
                    continue

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                self.optimizer.step()

                total_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens

            if total_tokens == 0:
                raise ValueError("Training dataset has no trainable tokens.")

            train_loss = total_loss / total_tokens
            validation_loss = self.evaluate(validation_loader)

            if not torch.isfinite(torch.tensor(validation_loss)):
                raise RuntimeError("Validation loss became non-finite.")

            self.current_epoch = epoch

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {validation_loss:.4f}"
            )

            if validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss
                stale_epochs = 0

                torch.save(
                    {
                        "model_state": self.model.state_dict(),
                        "optimizer_state": self.optimizer.state_dict(),
                        "config": self.model.config.__dict__,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "validation_loss": validation_loss
                    },
                    checkpoint_path
                )

                print(f"  Best checkpoint saved: {checkpoint_path}")

            else:
                stale_epochs += 1
                print(f"  No improvement: {stale_epochs}/{patience}")

            if stale_epochs >= patience:
                print("Early stopping triggered.")
                break

        print("\nStage 6 training complete.")
        print(f"Best validation loss: {self.best_validation_loss:.4f}")
        print(f"Best checkpoint: {checkpoint_path}")

        return self.model
