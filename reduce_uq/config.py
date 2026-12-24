from dataclasses import dataclass, asdict


@dataclass
class Cfg:
    # --- views (posterior samples approximated by prompt/context ensembles) ---
    n_views: int = 5            # K views: evidence order shuffles x instruction x exemplar set
    p_drop: float = 0.0         # optional evidence dropout inside views (0 = off, see README)
    # --- retrieval / context ---
    ctx_k1: int = 4             # first-pass context size (cheap)
    ctx_k2: int = 10            # second-pass context size (after "retrieve" action)
    # --- generation ---
    max_new_tokens: int = 256
    ans_samples: int = 4        # samples per view for answer-level baselines
    temperature: float = 0.7
    # --- aggregation ---
    numeric_only: bool = True   # aggregate token uncertainty over numeric tokens only
    agg: str = "max"            # "max" or "mean" over steps
    # --- routing utility ---
    cost_retrieve: float = 0.15
    wrong_penalty: float = 2.0
    # --- conformal ---
    alpha: float = 0.1
    seed: int = 0

    def to_dict(self):
        return asdict(self)
