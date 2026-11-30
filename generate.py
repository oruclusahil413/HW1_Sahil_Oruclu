import torch
import torch.nn.functional as F

def _sample_next_token(logits: torch.Tensor, temperature: float, top_k: int | None, top_p: float | None, gen: torch.Generator | None) -> int:
    if temperature == 0:
        return int(torch.argmax(logits, dim=-1).item())
    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.size(-1):
        top_vals, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < top_vals[..., [-1]], float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum_probs - sorted_probs) >= top_p
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        chosen = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
        return int(sorted_idx.gather(-1, chosen).item())
    chosen = torch.multinomial(probs, num_samples=1, generator=gen)
    return int(chosen.item())


@torch.no_grad()
def generate(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    seed: int | None = None,
) -> list[int]:
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError("Total sequence length exceeds model block_size")
    if max_new_tokens <= 0:
        return list(prompt_ids)
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    device = next(model.parameters()).device
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
    was_training = model.training
    model.eval()
    tokens = list(prompt_ids)
    try:
        if use_cache:
            idx = torch.tensor([tokens], dtype=torch.long, device=device)
            logits, _, past_kv = model(idx, use_cache=True)
            next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p, gen)
            tokens.append(next_tok)
            for _ in range(max_new_tokens - 1):
                idx = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                logits, _, past_kv = model(idx, past_kv=past_kv, use_cache=True)
                next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p, gen)
                tokens.append(next_tok)
        else:
            for _ in range(max_new_tokens):
                idx = torch.tensor([tokens], dtype=torch.long, device=device)
                logits, _ = model(idx)
                next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p, gen)
                tokens.append(next_tok)
    finally:
        if was_training:
            model.train()
    return tokens