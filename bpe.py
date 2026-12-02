"""
A small Byte-Pair Encoding (BPE) subword tokenizer, written from scratch.

How it works:
  1. Pre-split text into chunks (words, numbers, punctuation runs, whitespace),
     GPT-2 style, so merges never cross a word boundary. Whitespace before a
     word stays attached to it (" return"), and a newline plus indentation
     becomes its own chunk ("\\n        "), which helps a lot with Python code.
  2. Start from single characters (printable ASCII plus newline).
  3. Repeatedly merge the most frequent adjacent pair of tokens into a new
     token, recording each merge, until the target number of merges is reached.
Encoding replays the merges in the order they were learned. Decoding just
concatenates token strings.
"""
import json, re
from collections import Counter, defaultdict

PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+""")
BASE_CHARS = ["\n"] + [chr(i) for i in range(32, 127)]
UNK = "?"


def normalize(text):
    text = text.replace("\r\n", "\n").replace("\t", "    ")
    return "".join(c if c == "\n" or 32 <= ord(c) < 127 else UNK for c in text)


class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.vocab = BASE_CHARS + ["".join(m) for m in self.merges]
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {m: r for r, m in enumerate(self.merges)}
        self.cache = {}

    def __len__(self):
        return len(self.vocab)

    # ---------- training ----------
    @classmethod
    def train(cls, text, num_merges=4096, verbose=True):
        chunks = Counter(PATTERN.findall(normalize(text)))
        words = [list(w) for w in chunks]          # each chunk as a list of tokens
        freqs = list(chunks.values())

        pair_counts = Counter()
        where = defaultdict(set)                   # pair -> indices of words containing it
        for i, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(i)

        merges = []
        for n in range(num_merges):
            if not pair_counts:
                break
            best, count = max(pair_counts.items(), key=lambda kv: kv[1])
            if count < 2:
                break
            merges.append(best)
            new_tok = best[0] + best[1]
            for i in list(where[best]):
                w, f = words[i], freqs[i]
                # remove this word's old pair counts
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                # apply the merge inside the word
                out, j = [], 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]:
                        out.append(new_tok); j += 2
                    else:
                        out.append(w[j]); j += 1
                words[i] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(i)
            del where[best]
            if verbose and (n + 1) % 200 == 0:
                print(f"  merge {n + 1}: {new_tok!r} (freq {count})")
        return cls(merges)

    # ---------- encode / decode ----------
    def _encode_chunk(self, chunk):
        if chunk in self.cache:
            return self.cache[chunk]
        toks = list(chunk)
        while len(toks) > 1:
            pairs = [(self.ranks.get(p, 1 << 30), k) for k, p in enumerate(zip(toks, toks[1:]))]
            rank, k = min(pairs)
            if rank == 1 << 30:
                break
            toks[k:k + 2] = [toks[k] + toks[k + 1]]
        ids = [self.stoi[t] for t in toks]
        self.cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        for chunk in PATTERN.findall(normalize(text)):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    # ---------- persistence ----------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "bpe", "base_chars": BASE_CHARS, "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["merges"])


if __name__ == "__main__":
    import sys, time
    with open(sys.argv[1] if len(sys.argv) > 1 else "data/train.txt", encoding="utf-8") as f:
        text = f.read()
    t0 = time.time()
    tok = BPETokenizer.train(text, num_merges=int(sys.argv[2]) if len(sys.argv) > 2 else 4096)
    print(f"trained in {time.time() - t0:.1f}s, vocab size {len(tok)}")
    ids = tok.encode(text)
    assert tok.decode(ids) == normalize(text), "round-trip failed"
    print(f"{len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    tok.save("checkpoints/tokenizer.json")
