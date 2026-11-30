"""Exact speculative sampling (Leviathan et al. 2023; manual §3) and target-only sampling, written once against an
abstract model runner so the same code is validated on a Markov toy and timed on the real Qwen models.

Round (proposal length gamma): the draft proposes x_1..x_g ~ q sequentially; the target scores the last committed
token plus all proposals in ONE forward pass, giving p_1..p_{g+1}; proposal i is accepted with prob min(1, p/q); on
the first rejection a token is drawn from the normalised positive residual [p - q]_+; if all are accepted a bonus token
is drawn from p_{g+1}. Caches are then cropped so each model holds exactly the committed tokens (the draft may lag
by one token after a fully accepted round; that token is fed at the start of the next round).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


class Runner:
    """Interface: committed-token cache with feed/crop. probs rows are next-token distributions after each token."""
    length: int

    def reset(self) -> None: ...

    def prefill(self, tokens: list[int]) -> None: ...

    def feed(self, tokens: list[int]) -> torch.Tensor: ...

    def crop(self, n: int) -> None: ...


class HFRunner(Runner):
    def __init__(self, model, temperature: float = 1.0):
        self.model, self.T = model, temperature
        self.reset()

    def reset(self):
        from transformers import DynamicCache
        self.cache = DynamicCache()
        self.length = 0

    @torch.no_grad()
    def prefill(self, tokens):
        self.model.model(input_ids=torch.tensor([tokens], device="cuda"), past_key_values=self.cache, use_cache=True)
        self.length += len(tokens)

    @torch.no_grad()
    def feed(self, tokens):
        assert len(tokens) > 0, "feed() called with no new tokens; caller must check runner.length first"
        out = self.model(input_ids=torch.tensor([tokens], device="cuda"), past_key_values=self.cache, use_cache=True)
        self.length += len(tokens)
        return torch.softmax(out.logits[0].float() / self.T, dim=-1)

    def crop(self, n):
        if n < self.length:
            self.cache.crop(n)
            self.length = n


class MarkovRunner(Runner):
    """First-order Markov 'model': next-token distribution = table[previous token]; start symbol = table row -1."""

    def __init__(self, table: torch.Tensor):
        self.table = table
        self.reset()

    def reset(self):
        self.length = 0

    def prefill(self, tokens):
        self.length += len(tokens)

    def feed(self, tokens):
        self.length += len(tokens)
        return self.table[torch.tensor(tokens)]

    def crop(self, n):
        self.length = min(self.length, n)


@dataclass
class GenStats:
    rounds: int = 0
    proposed: int = 0
    examined: int = 0
    accepted: int = 0
    bonus: int = 0
    residual: int = 0
    draft_forwards: int = 0
    target_forwards: int = 0
    accepted_per_round: list = field(default_factory=list)
    t_prefill: float = 0.0
    t_draft: float = 0.0
    t_verify: float = 0.0
    t_accept: float = 0.0
    t_cache: float = 0.0
    t_total: float = 0.0
    eos: bool = False
    hit_cap: bool = False


def _sample(probs: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(probs, 1, generator=gen))


def _sync(cuda: bool):
    if cuda:
        torch.cuda.synchronize()


def speculative_generate(target: Runner, draft: Runner, prompt: list[int], gamma: int, max_new: int,
                         gen: torch.Generator, eos: set[int] | None = None, residual_mode: str = "residual",
                         cuda: bool = True) -> tuple[list[int], GenStats]:
    """Returns (new tokens, stats). residual_mode='p' is the deliberately WRONG sampler used as a negative control."""
    st = GenStats()
    eos = eos or set()
    target.reset()
    draft.reset()
    _sync(cuda)
    t0 = time.perf_counter()
    target.prefill(prompt[:-1])
    draft.prefill(prompt[:-1])
    _sync(cuda)
    st.t_prefill = time.perf_counter() - t0
    seq = list(prompt)
    out: list[int] = []
    while len(out) < max_new:
        g = min(gamma, max_new - len(out))
        st.rounds += 1
        # ---- draft proposals
        _sync(cuda)
        t = time.perf_counter()
        xs, qs = [], []
        pending = seq[draft.length:]
        for _ in range(g):
            q = draft.feed(pending)[-1]
            st.draft_forwards += 1
            x = _sample(q, gen)
            xs.append(x)
            qs.append(q)
            pending = [x]
        _sync(cuda)
        st.t_draft += time.perf_counter() - t
        # ---- one target verification pass over last committed token + proposals
        t = time.perf_counter()
        base = len(seq)
        ps = target.feed(seq[target.length:] + xs)[-(g + 1):]
        st.target_forwards += 1
        _sync(cuda)
        st.t_verify += time.perf_counter() - t
        # ---- accept / residual / bonus
        t = time.perf_counter()
        new, a = [], 0
        for i in range(g):
            st.examined += 1
            p_x, q_x = ps[i][xs[i]], qs[i][xs[i]]
            u = torch.rand(1, generator=gen, device=ps.device)
            if u < torch.clamp(p_x / q_x, max=1.0):
                new.append(xs[i])
                a += 1
                if xs[i] in eos:
                    break
            else:
                r = torch.clamp(ps[i] - qs[i], min=0) if residual_mode == "residual" else ps[i]
                new.append(_sample(r / r.sum() if r.sum() > 0 else ps[i], gen))
                st.residual += 1
                break
        else:
            new.append(_sample(ps[g], gen))
            st.bonus += 1
        st.proposed += g
        st.accepted += a
        st.accepted_per_round.append(a)
        _sync(cuda)
        st.t_accept += time.perf_counter() - t
        # ---- commit + cache rollback/advance
        t = time.perf_counter()
        if eos and any(x in eos for x in new):
            new = new[: next(i for i, x in enumerate(new) if x in eos) + 1]
            st.eos = True
        seq += new
        out += new
        target.crop(base + a)                # target holds committed tokens except the newest one
        draft.crop(min(draft.length, base + a))
        _sync(cuda)
        st.t_cache += time.perf_counter() - t
        if st.eos:
            break
    if len(out) > max_new:
        out = out[:max_new]
    st.hit_cap = not st.eos and len(out) >= max_new
    _sync(cuda)
    st.t_total = time.perf_counter() - t0
    return out, st


def target_only_generate(target: Runner, prompt: list[int], max_new: int, gen: torch.Generator,
                         eos: set[int] | None = None, cuda: bool = True) -> tuple[list[int], GenStats]:
    st = GenStats()
    eos = eos or set()
    target.reset()
    _sync(cuda)
    t0 = time.perf_counter()
    target.prefill(prompt[:-1])
    _sync(cuda)
    st.t_prefill = time.perf_counter() - t0
    seq, out = list(prompt), []
    while len(out) < max_new:
        t = time.perf_counter()
        p = target.feed(seq[target.length:])[-1]
        st.target_forwards += 1
        x = _sample(p, gen)
        _sync(cuda)
        st.t_verify += time.perf_counter() - t
        seq.append(x)
        out.append(x)
        if x in eos:
            st.eos = True
            break
    st.hit_cap = not st.eos
    _sync(cuda)
    st.t_total = time.perf_counter() - t0
    return out, st


def stats_dict(st: GenStats, n_out: int) -> dict:
    d = {k: v for k, v in st.__dict__.items()}
    d["output_tokens"] = n_out
    d["accept_rate_examined"] = st.accepted / st.examined if st.examined else None
    d["accept_rate_proposed"] = st.accepted / st.proposed if st.proposed else None
    d["mean_accepted_per_verification"] = st.accepted / st.rounds if st.rounds else None
    d["target_passes_per_output_token"] = st.target_forwards / n_out if n_out else None
    d["host_overhead_s"] = st.t_total - st.t_prefill - st.t_draft - st.t_verify - st.t_accept - st.t_cache
    d["tokens_per_s"] = n_out / st.t_total if st.t_total else None
    return d
