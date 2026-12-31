import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mercury.tokenizer.bpe import BPETokenizer
from mercury.training.dataset_stage6 import MercuryStage6Dataset
from mercury.training.trainer_stage6 import MercuryStage6Trainer


TRAIN_FILE = ROOT / "data/processed/stage6_train.txt"
VALIDATION_FILE = ROOT / "data/processed/stage6_validation.txt"
TOKENIZER_FILE = ROOT / "data/mercury_tokenizer_stage6.json"

BEST_CHECKPOINT = ROOT / "checkpoints/mercury_stage6_padding_best.pt"
LATEST_CHECKPOINT = ROOT / "checkpoints/mercury_stage6_padding_latest.pt"


def load_conversations(path):
    text = path.read_text(encoding="utf-8").strip()
    return re.split(r'(?<=<\|end\|>)\n\n(?=<\|user\|>)', text)


def save_checkpoint(path, trainer, epoch, train_loss, validation_loss):
    torch.save(
        {
            "model_state": trainer.model.state_dict(),
            "optimizer_state": trainer.optimizer.state_dict(),
            "config": trainer.model.config.__dict__,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss
        },
        path
    )


def main():
    torch.manual_seed(42)

    tokenizer = BPETokenizer.load(TOKENIZER_FILE)

    train_conversations = load_conversations(TRAIN_FILE)
    validation_conversations = load_conversations(VALIDATION_FILE)

    train_dataset = MercuryStage6Dataset(
        train_conversations,
        tokenizer,
        block_size=128
    )

    validation_dataset = MercuryStage6Dataset(
        validation_conversations,
        tokenizer,
        block_size=128
    )

    print("MERCURY STAGE 6 - PADDING EXPERIMENT")
    print("====================================")
    print("Starting from scratch: YES")
    print("Starting epoch: 1")
    print("Vocabulary:", tokenizer.vocab_size)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Batch size: 4")
    print("Learning rate: 0.0001")
    print("Device: CPU")
    print("Early stopping: DISABLED")
    print("Press CTRL+C to stop safely.\n")

    trainer = MercuryStage6Trainer(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        batch_size=4,
        learning_rate=1e-4,
        device="cpu"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=4,
        shuffle=False
    )

    BEST_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    epoch = 0

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        trainer.optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    try:
        while True:
            epoch += 1
            trainer.model.train()

            total_loss = 0.0
            total_tokens = 0

            for inputs, targets, padding_mask in train_loader:
                inputs = inputs.to(trainer.device)
                targets = targets.to(trainer.device)
                padding_mask = padding_mask.to(trainer.device)

                trainer.optimizer.zero_grad(set_to_none=True)

                _, loss = trainer.model(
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
                    trainer.model.parameters(),
                    1.0
                )

                trainer.optimizer.step()

                total_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens

            if total_tokens == 0:
                raise RuntimeError("No training tokens found.")

            train_loss = total_loss / total_tokens
            validation_loss = trainer.evaluate(validation_loader)

            if not torch.isfinite(torch.tensor(validation_loss)):
                raise RuntimeError("Validation loss became non-finite.")

            scheduler.step(validation_loss)

            trainer.current_epoch = epoch
            trainer.best_validation_loss = min(
                best_loss, validation_loss
            )

            print(
                f"Epoch {epoch:04d} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {validation_loss:.4f} | "
                f"LR: {trainer.optimizer.param_groups[0]['lr']:.7f}",
                flush=True
            )

            save_checkpoint(
                LATEST_CHECKPOINT,
                trainer,
                epoch,
                train_loss,
                validation_loss
            )

            if validation_loss < best_loss:
                best_loss = validation_loss

                save_checkpoint(
                    BEST_CHECKPOINT,
                    trainer,
                    epoch,
                    train_loss,
                    validation_loss
                )

                print("  Best checkpoint updated.", flush=True)

    except KeyboardInterrupt:
        print("\nTraining stopped by user.")
        print("Last completed epoch:", epoch)
        print("Best validation loss:", best_loss)
        print("Latest checkpoint:", LATEST_CHECKPOINT)
        print("Best checkpoint:", BEST_CHECKPOINT)


if __name__ == "__main__":
    main()
