from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mercury.brain.model import MercuryBrain, MercuryConfig


class Stage6ContinuationTrainer:
    def __init__(
        self,
        checkpoint_path,
        learning_rate=2e-5,
        batch_size=4,
        device="cpu"
    ):
        self.device = torch.device(device)
        self.batch_size = batch_size

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        config = MercuryConfig(**checkpoint["config"])

        self.model = MercuryBrain(config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        self.start_epoch = checkpoint["epoch"]
        self.best_validation_loss = checkpoint["validation_loss"]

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

                count = (targets != -100).sum().item()

                if count:
                    total_loss += loss.item() * count
                    total_tokens += count

        if not total_tokens:
            raise ValueError("No validation tokens found.")

        return total_loss / total_tokens

    def train(
        self,
        train_dataset,
        validation_dataset,
        epochs=20,
        checkpoint_path="checkpoints/mercury_stage6_best.pt"
    ):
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

        for offset in range(1, epochs + 1):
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
                    raise RuntimeError("Non-finite training loss.")

                count = (targets != -100).sum().item()

                if not count:
                    continue

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    1.0
                )

                self.optimizer.step()

                total_loss += loss.item() * count
                total_tokens += count

            if not total_tokens:
                raise ValueError("No training tokens found.")

            train_loss = total_loss / total_tokens
            validation_loss = self.evaluate(validation_loader)

            epoch = self.start_epoch + offset

            print(
                f"Epoch {epoch:02d} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {validation_loss:.4f}"
            )

            if validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss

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

                print("  Improved checkpoint saved.")
            else:
                print("  No validation improvement.")

        print("\nContinuation complete.")
        print("Best validation loss:", self.best_validation_loss)
