import torch

from mercury.brain.model import MercuryBrain, MercuryConfig
from mercury.tokenizer.bpe import BPETokenizer


class MercuryEngine:
    def __init__(
        self,
        tokenizer_path,
        checkpoint_path=None,
        device="cpu"
    ):
        self.device = torch.device(device)

        self.tokenizer = BPETokenizer.load(tokenizer_path)

        self.model = MercuryBrain(
            MercuryConfig(
                vocab_size=self.tokenizer.vocab_size
            )
        ).to(self.device)

        self.checkpoint_loaded = False

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        config = MercuryConfig(**checkpoint["config"])

        if config.vocab_size != self.tokenizer.vocab_size:
            raise ValueError("Checkpoint and tokenizer vocabulary mismatch.")

        self.model = MercuryBrain(config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.checkpoint_loaded = True
        print(f"Loaded trained brain: {path}")

    def encode(self, text):
        tokens = self.tokenizer.encode(text)

        return torch.tensor(
            [tokens],
            dtype=torch.long,
            device=self.device
        )

    def decode(self, token_ids):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().flatten().tolist()

        return self.tokenizer.decode(token_ids)

    @torch.no_grad()
    def predict(self, text):
        self.model.eval()

        tokens = self.encode(text)
        logits, _ = self.model(tokens)

        return logits
