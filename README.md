<div align="center">

# ReDUCE

### Step-level **Re**asoning **D**ecomposition of **U**ncertainty for **C**alibrated **E**scalation

*Is the LLM wrong because it **doesn't know**, or because the question **can't be answered**? Those need different fixes.*

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-4%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

</div>

**[Watch the 54-second presentation](assets/ReDUCE_presentation.mp4)**

---

## Why

Most LLM uncertainty scores give a single number. For financial QA that number hides two very different situations:

| | Epistemic ("I lack evidence") | Aleatoric ("the question is ambiguous") |
|---|---|---|
| Cause | Missing / mis-ordered context, model ignorance | Ambiguous question or document |
| Reducible? | **Yes**, by retrieving more evidence | **No**, only by clarifying or abstaining |
| Right action | **Retrieve** | **Abstain / ask** |

ReDUCE decomposes uncertainty **per reasoning step**, checks the decomposition with **causal interventions**, and uses it to **route** each question: *answer*, *retrieve more*, or *abstain*. Numeric answers also get **conformal intervals** whose width adapts to uncertainty.

## How it works

```mermaid
flowchart LR
    Q[Question + evidence] --> T[One greedy CoT trace]
    T --> V["Teacher-force under K prompt views<br/>(evidence order x paraphrase x exemplars)"]
    V --> D["Per-step decomposition<br/>total = H[mean p_k]<br/>aleatoric = mean H[p_k]<br/>epistemic = total - aleatoric"]
    D --> R{Router}
    R -->|low| A[Answer]
    R -->|high epistemic| E[Retrieve more evidence]
    R -->|high aleatoric| X[Abstain]
    D --> C[Uncertainty-adaptive conformal interval]
```

The decomposition is the mutual-information split of the next-token distribution across K prompt "views", a posterior-sample proxy in the spirit of Bayesian in-context learning. Values are averaged per step over numeric tokens, then aggregated over steps (max or mean).

## Validated by intervention, not just correlation

| Intervention | Expected effect |
|---|---|
| `add_gold` (insert gold evidence) | epistemic falls, aleatoric flat |
| `drop_gold` (remove gold evidence) | epistemic rises |
| `ambiguate` (make the question ambiguous) | aleatoric rises |

If a real model does not show these directions, the decomposition is not doing what it claims. Report that.

## Quickstart

```bash
git clone https://github.com/Deniznmm/ReDUCE-LLM-Uncertainty.git
cd ReDUCE-LLM-Uncertainty
pip install -r requirements.txt
python -m pytest -q tests                                          # no GPU needed
python run_experiment.py --backend mock --n 300 --out out_mock     # pipeline smoke test
python run_experiment.py --backend hf --model Qwen/Qwen2.5-7B-Instruct \
       --data data/yours.jsonl --out out_hf                        # real model
```

Data format (JSONL): `{"id","question","sentences":[...],"gold_evidence":[idx],"answer":number}`. Without `--data`, a synthetic operating-profit-change generator is used.

## Project layout

| Path | Purpose |
|---|---|
| `reduce_uq/backends.py` | `MockBackend` (test double) and `HFBackend`, `mi_decompose` |
| `reduce_uq/decompose.py` | views, per-step aggregation |
| `reduce_uq/router.py` | answer / retrieve / abstain policies |
| `reduce_uq/conformal.py` | split-conformal intervals |
| `reduce_uq/interventions.py` | add_gold / drop_gold / ambiguate |
| `reduce_uq/baselines.py` | self-consistency, answer-level MI, mean token entropy |
| `run_experiment.py` | end-to-end runner, writes `report.md`, `results.json`, `records.json`, `steps.jsonl` |

## Honest status and limitations

- **The mock backend is a test double with built-in uncertainty structure. Its numbers only show that the code runs. They are not scientific evidence.** A sample mock report is in [`assets/mock_report.md`](assets/mock_report.md).
- **`HFBackend` has not been run yet** (no GPU/model in the build environment). Try a small model first.
- Epistemic here is a **proxy** (sensitivity to prompt/context variation), not a proof of parameter-posterior uncertainty.
- Keep `p_drop = 0` unless ablating, since dropping evidence conflates "relies on a sentence" with "does not know".
- Use 1000+ examples for stable conformal coverage. The answer parser expects a final `Answer: <number>` line.

## Related work

This is an independent project, **not affiliated with or endorsed by** the authors or their institutions. It is related to, and inspired by:

- I. S. Jayasekera, J. Si, F. Valdettaro, W. Chen, A. A. Faisal, Y. Li. **Variational Uncertainty Decomposition for In-Context Learning.** NeurIPS 2025. [arXiv:2509.02327](https://arxiv.org/abs/2509.02327) · [NeurIPS page](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0343104ddbfc48f35f06aaae88980e48-Abstract-Conference.html). They split in-context-learning uncertainty into epistemic and aleatoric parts using variational auxiliary queries. ReDUCE differs by working per reasoning step of a chain of thought, validating with interventions, and linking the split to decisions.
- T. Papamarkou et al. **Position: Bayesian Deep Learning is Needed in the Age of Large-Scale AI.** ICML 2024. [arXiv:2402.00809](https://arxiv.org/abs/2402.00809)
- Group pages: [Yingzhen Li (Imperial College London)](https://www.imperial.ac.uk/people/yingzhen.li) · [Shavindra Jayasekera](https://shavi-jay.github.io)

## Citation

```bibtex
@software{reduce_llm_uncertainty,
  author = {NoorMohammadzadehMaleki, Deniz},
  title  = {ReDUCE: Step-level epistemic/aleatoric uncertainty decomposition of LLM reasoning},
  year   = {2026},
  url    = {https://github.com/Deniznmm/ReDUCE-LLM-Uncertainty}
}

@inproceedings{jayasekera2025vud,
  author    = {Jayasekera, I. Shavindra and Si, Jacob and Valdettaro, Filippo and Chen, Wenlong and Faisal, A. Aldo and Li, Yingzhen},
  title     = {Variational Uncertainty Decomposition for In-Context Learning},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
  note      = {arXiv:2509.02327}
}
```

## License

MIT. See [LICENSE](LICENSE).
