# ReDUCE results (mock, n=300)

Accuracy pass1 0.447, pass2 0.860

## Error detection (test)
| method | AUROC(error) | AURC | acc@80%cov |
|---|---|---|---|
| ReDUCE epistemic (step-level) | 0.937 | 0.339 | 0.458 |
| ReDUCE aleatoric (step-level) | 0.863 | 0.316 | 0.406 |
| ReDUCE total (E+A) | 0.977 | 0.272 | 0.458 |
| mean token entropy (main view) | 0.861 | 0.317 | 0.406 |
| self-consistency disagreement | 0.957 | 0.307 | 0.458 |
| answer-level total | 0.990 | 0.266 | 0.469 |
| answer-level epistemic | 0.959 | 0.297 | 0.469 |
| answer-level aleatoric | 0.978 | 0.270 | 0.458 |

## Routing (test; utility = +1 correct, -lambda wrong, 0 abstain, -cost per retrieval)
| method | utility | accuracy_all | answer_rate | risk_answered | retrieve_rate |
|---|---|---|---|---|---|
| answer_always (pass1) | -0.875 | 0.375 | 1.000 | 0.625 | 0.000 |
| retrieve_always (pass2) | 0.425 | 0.858 | 1.000 | 0.142 | 1.000 |
| abstain on self-consistency | 0.217 | 0.250 | 0.267 | 0.062 | 0.000 |
| total-uncertainty router | 0.647 | 0.750 | 0.750 | 0.000 | 0.683 |
| ReDUCE decomposed router | 0.650 | 0.733 | 0.733 | 0.000 | 0.558 |

## Conformal intervals (test)
| method | coverage | median_rel_width | n |
|---|---|---|---|
| constant-width | 0.867 | 1.215 | 120 |
| uncertainty-adaptive (ReDUCE) | 0.867 | 0.296 | 120 |

## Interventions (paired deltas; expected pattern in 'expected')
| intervention | n | expected | dE mean (p) | dA mean (p) |
|---|---|---|---|---|
| add_gold | 69 | epi down, alea flat | -1.050 (p=2.09e-13) | -0.429 (p=2.44e-11) |
| drop_gold | 120 | epi up, alea flat | +0.448 (p=2.17e-10) | +0.180 (p=1.47e-08) |
| ambiguate | 90 | epi flat, alea up | +0.000 (p=nan) | +0.285 (p=7.07e-10) |
