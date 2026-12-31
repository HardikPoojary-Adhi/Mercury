import torch


class MercuryGenerator:
    def __init__(self, engine):
        self.engine = engine

        if not engine.checkpoint_loaded:
            raise RuntimeError("No trained checkpoint loaded.")

        special = engine.tokenizer.special_tokens

        self.user_token_id = special["<|user|>"]
        self.mercury_token_id = special["<|mercury|>"]
        self.end_token_id = special["<|end|>"]

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_new_tokens=60,
        temperature=0.7,
        top_k=20
    ):
        if not prompt:
            raise ValueError("Prompt cannot be empty.")

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        self.engine.model.eval()

        formatted_prompt = (
            f"<|user|>{prompt}<|end|>\n<|mercury|>"
        )

        tokens = self.engine.encode(formatted_prompt)

        generated = []

        for _ in range(max_new_tokens):
            context = tokens[:, -self.engine.model.config.context_length:]

            logits, _ = self.engine.model(context)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)

                logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            token_id = next_token.item()

            if token_id == self.end_token_id:
                break

            generated.append(token_id)

            tokens = torch.cat((tokens, next_token), dim=1)

        return self.engine.decode(generated).strip()
