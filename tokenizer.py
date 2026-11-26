import json


class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[int, int]] = []
        self.vocab = {i: bytes([i]) for i in range(256)}

    def _get_stats(self, ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids, pair, idx):
        res = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                res.append(idx)
                i += 2
            else:
                res.append(ids[i])
                i += 1
        return res

    def train(self, text: str, vocab_size: int) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        ids = list(text.encode("utf-8"))
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        for k in range(vocab_size - 256):
            stats = self._get_stats(ids)
            if not stats:
                break
            best = min(stats, key=lambda p: (-stats[p], p[0], p[1]))
            new_id = 256 + k
            ids = self._merge(ids, best, new_id)
            self.merges.append(best)
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):
            ids = self._merge(ids, pair, 256 + k)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        tok = cls()
        tok.merges = [tuple(p) for p in raw["merges"]]
        tok.vocab = {i: bytes([i]) for i in range(256)}
        for k, pair in enumerate(tok.merges):
            tok.vocab[256 + k] = tok.vocab[pair[0]] + tok.vocab[pair[1]]
        return tok
