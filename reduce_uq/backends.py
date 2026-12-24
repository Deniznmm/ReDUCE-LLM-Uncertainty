"""LLM backends.

A backend must provide:
  greedy_trace(prompt, max_new_tokens)      -> Trace  (greedy chain-of-thought under the main view)
  view_stats(prompts, trace)                -> dict of per-token arrays (teacher-forced under K views)
  sample_answers(prompt, n, temperature, max_new_tokens) -> list[str]

The decomposition is the standard mutual-information one, applied per generated token:
  total_t    = H[ mean_k p_k(.|x_k, y_<t) ]
  aleatoric  = mean_k H[ p_k(.|x_k, y_<t) ]
  epistemic  = total - aleatoric   (= MI between the next token and the view k)
"""
import re
import zlib
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


def _ent(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def mi_decompose(P: np.ndarray):
    """P: [K, T, V] next-token distributions. Returns total[T], aleatoric[T], epistemic[T] (nats)."""
    pbar = P.mean(0)
    total = _ent(pbar)
    alea = _ent(P).mean(0)
    epi = np.maximum(total - alea, 0.0)
    return total, alea, epi


@dataclass
class Trace:
    text: str
    token_ids: List[int]
    char_ends: List[int]   # char_ends[i] = end offset (in text) of token i
    tokens: List[str]      # decoded pieces


class Backend:
    def greedy_trace(self, prompt: str, max_new_tokens: int = 256) -> Trace:
        raise NotImplementedError

    def view_stats(self, prompts: Sequence[str], trace: Trace) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def sample_answers(self, prompt: str, n: int, temperature: float = 0.7, max_new_tokens: int = 256) -> List[str]:
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Mock backend: a *test double* with known ground-truth uncertainty structure.
# Used to unit-test the pipeline end-to-end without a GPU. NOT a scientific result.
#   - evidence missing  -> numeric tokens are guessed differently in every view  (epistemic)
#   - ambiguous question-> every view splits mass between two tokens             (aleatoric)
# --------------------------------------------------------------------------------------
class MockBackend(Backend):
    V = 40

    def __init__(self, examples, seed: int = 0):
        self.reg = {ex["company"]: ex for ex in examples}
        self.seed = seed

    def _ex(self, prompt):
        for c, ex in self.reg.items():
            if c in prompt:
                return ex
        raise KeyError("mock: unknown company in prompt")

    @staticmethod
    def _has_gold(ex, prompt):
        return all(ex["sentences"][g] in prompt for g in ex["gold_evidence"])

    @staticmethod
    def _amb(prompt):
        q = re.findall(r"Question:(.*)", prompt)[-1]
        return re.search(r"FY\d{4}", q) is None

    def _values(self, ex, prompt):
        m = ex["meta"]
        a, b = m["a"], m["b"]
        hg, amb = self._has_gold(ex, prompt), self._amb(prompt)
        rng = np.random.default_rng(zlib.crc32(ex["id"].encode()) + self.seed)
        if not hg:
            a = a + int(rng.integers(5, 50))
            b = b + int(rng.integers(5, 50))
            return a, b, b - a
        if amb and zlib.crc32(ex["id"].encode()) % 2 == 0:
            return a, b, m["alt"] if m.get("alt") is not None else b - a
        return a, b, b - a

    def greedy_trace(self, prompt, max_new_tokens=256):
        ex = self._ex(prompt)
        a, b, d = self._values(ex, prompt)
        text = (f"Step 1: Operating profit in FY2025 was {a} million.\n"
                f"Step 2: Operating profit in FY2026 was {b} million.\n"
                f"Step 3: The change is {b} - {a} = {d} million.\nAnswer: {d}")
        toks = re.findall(r"\S+\s*|\s+", text)
        ends, pos = [], 0
        for t in toks:
            pos += len(t)
            ends.append(pos)
        ids = [zlib.crc32(t.strip().encode()) % self.V for t in toks]
        return Trace(text, ids, ends, toks)

    def view_stats(self, prompts, trace):
        ex = self._ex(prompts[0])
        K, T, V = len(prompts), len(trace.tokens), self.V
        P = np.zeros((K, T, V), np.float32)
        for k, p in enumerate(prompts):
            hg, amb = self._has_gold(ex, p), self._amb(p)
            for i, tok in enumerate(trace.tokens):
                t = trace.token_ids[i]
                numeric = any(c.isdigit() for c in tok)
                q = np.zeros(V)
                if (not numeric) or (hg and not amb):
                    q[t] = 1.0
                elif hg and amb:
                    q[t] += 0.5
                    q[(t + 1) % V] += 0.5
                else:
                    r = zlib.crc32(f"{k}-{i}-{ex['id']}".encode()) % V
                    q[r] += 0.7
                    q[t] += 0.3
                P[k, i] = 0.98 * q + 0.02 / V
        total, alea, epi = mi_decompose(P)
        return {"total": total, "alea": alea, "epi": epi, "h0": _ent(P[0])}

    def sample_answers(self, prompt, n, temperature=0.7, max_new_tokens=256):
        ex = self._ex(prompt)
        m = ex["meta"]
        d = m["b"] - m["a"]
        hg, amb = self._has_gold(ex, prompt), self._amb(prompt)
        rng = np.random.default_rng(zlib.crc32(prompt.encode()) + self.seed)
        out = []
        for _ in range(n):
            if hg and not amb:
                v = d if rng.random() < 0.95 else d + int(rng.integers(1, 20))
            elif hg and amb:
                v = d if rng.random() < 0.5 else (m["alt"] if m.get("alt") is not None else d + 7)
            else:
                v = d + int(rng.integers(-30, 30))
            out.append(f"Answer: {v}")
        return out


# --------------------------------------------------------------------------------------
# HuggingFace backend (real model). Requires: torch, transformers, accelerate.
# --------------------------------------------------------------------------------------
class HFBackend(Backend):
    def __init__(self, model_name: str, dtype: str = "bfloat16", use_chat: bool = True,
                 load_in_4bit: bool = False, trust_remote_code: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        kw = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            kw["torch_dtype"] = getattr(torch, dtype)
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=trust_remote_code, **kw).eval()
        self.use_chat = use_chat and getattr(self.tok, "chat_template", None) is not None
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    # ---- helpers
    def _fmt(self, prompt: str) -> str:
        if self.use_chat:
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                tokenize=False, add_generation_prompt=True)
        return prompt + "\n"

    def _enc(self, text: str):
        return self.tok(text, return_tensors="pt", add_special_tokens=not self.use_chat).to(self.model.device)

    def _make_trace(self, ids: List[int]) -> Trace:
        special = set(self.tok.all_special_ids)
        while ids and ids[-1] in special:
            ids = ids[:-1]
        text = self.tok.decode(ids, skip_special_tokens=True)
        m = re.search(r"Answer\s*:[^\n]*", text)
        end = m.end() if m else len(text)
        ends, n = [], 0
        for i in range(len(ids)):
            e = len(self.tok.decode(ids[: i + 1], skip_special_tokens=True))
            ends.append(min(e, len(text)))
            if e >= end:
                n = i + 1
                break
        else:
            n = len(ids)
        ids, ends = ids[:n], [min(e, end) for e in ends[:n]]
        text = text[:end]
        toks, prev = [], 0
        for e in ends:
            toks.append(text[prev:e])
            prev = e
        return Trace(text, ids, ends, toks)

    # ---- API
    def greedy_trace(self, prompt, max_new_tokens=256):
        torch = self.torch
        enc = self._enc(self._fmt(prompt))
        n0 = enc.input_ids.shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id)
        return self._make_trace(out[0, n0:].tolist())

    def view_stats(self, prompts, trace):
        torch = self.torch
        T = len(trace.token_ids)
        tr = torch.tensor([trace.token_ids], device=self.model.device)
        logit_views = []
        with torch.no_grad():
            for p in prompts:
                enc = self._enc(self._fmt(p))
                n0 = enc.input_ids.shape[1]
                full = torch.cat([enc.input_ids, tr], dim=1)
                lg = self.model(input_ids=full).logits[0, n0 - 1: n0 - 1 + T]
                logit_views.append(lg.half().cpu())
        tot, ale, epi, h0 = [], [], [], []
        for s in range(0, T, 16):
            P = torch.stack([l[s:s + 16] for l in logit_views]).float().softmax(-1).numpy()
            t, a, e = mi_decompose(P)
            tot.append(t); ale.append(a); epi.append(e); h0.append(_ent(P[0]))
        return {"total": np.concatenate(tot), "alea": np.concatenate(ale),
                "epi": np.concatenate(epi), "h0": np.concatenate(h0)}

    def sample_answers(self, prompt, n, temperature=0.7, max_new_tokens=256):
        torch = self.torch
        enc = self._enc(self._fmt(prompt))
        n0 = enc.input_ids.shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                                      num_return_sequences=n, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[n0:], skip_special_tokens=True) for o in out]
