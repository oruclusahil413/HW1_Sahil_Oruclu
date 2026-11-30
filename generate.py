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