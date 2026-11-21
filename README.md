# MH-Guard: Unsupervised Role-Aware Detection of Malicious Agents in LLM-Based Multi-Agent Systems under Division of Labor

Anonymous code release accompanying an anonymous submission. This repository contains the complete experiment and engine code
behind the paper: the role-specialized multi-agent system (MAS) built on MARBLE's database-incident environment, the four attacks
on the division of labour, the data-collection runners, the feature pipeline, the MH-Guard detector with its training, scoring and
alert code, the corrected BlindGuard and G-Safeguard ports, the BlindGuard-benchmark regeneration scripts, the evaluators, and the
scripts that turn evaluator outputs into the paper's numbers and figures.

**Data and checkpoints.** The collected interaction data were generated with a paid model API and the paper reports them as our runs.
This repository contains one validation block of the dataset in the format every detector reads (`data/sample_block/`, five
episodes: the normal episode and its four attacked episodes) and the 100 task definitions; the full logs (1,900 training, validation
and calibration episodes and 600 test episodes) are available to the reviewers and, on request, to researchers, and readers can
regenerate them with their own API key (`docs/REPRODUCE.md` gives the cost and time we measured). The frozen fits of the paper (the
five seeds of MH-Guard, improved BlindGuard and G-Safeguard) are published as release assets of this repository. `reference_results/`
holds the evaluator summaries behind every number of the paper and the paired significance tests
(`reference_results/significance_tests_20261121/`), so a reproduction can be compared line by line. `docs/PAPER_MAP.md` names, for
each equation and section of the paper, the module and function that implement it.

## Layout

| path | content |
|---|---|
| `src/mhguard/` | detector: views over interaction graphs (`view_v2`), the P8J1 model, corruption, losses, scorers, conformal alert, training driver (`p8j1`), canonical data pipeline |
| `src/phase2/` | engine side: MARBLE adapter, evidence channels, DB lifecycle, provider transports with cost reservation, the experiment bindings (`efd_v2`: P4 design and attack registry, P11, P12 test-set, P13 relaunch, parallel streams) |
| `scripts/phase2/` | collection runners and stream planners, runtime builders (`build_*_runtime.py`), BlindGuard-benchmark generation |
| `scripts/p5p7/`, `scripts/p8/` | canonical tables, embedding cache and feature views; training, evaluation, analyses, paper numbers |
| `scripts/paper/` | figures of the paper and the terminology check |
| `experiments/baseline_repro/` | the PI-MMLU regeneration (860 attacked and 400 normal graphs) |
| `configs/phase2/` | prompts, tool ACL, attack texts, the frozen collection designs, split, numeric portfolios, compose overrides |
| `patches/` | the patch series applied to the pinned MARBLE, BlindGuard checkouts and to the MARBLE runtime clones |
| `.research/local/context/`, `.research/local/frozen_sources/` | the pilot designs the engine binds to and byte-identical copies of the engine sources the r3 design is digest-bound to (tracked subtrees; the runtime clones you build under `.research/local/` are ignored) |
| `docs/` | `SETUP.md`, `REPRODUCE.md`, `DATA_FLOW.md`, `BASELINES.md`, `PAPER_MAP.md` (equation and section -> module), the pre-registrations (`docs/prereg/`), method notes |
| `data/sample_block/` | one validation block of the role-specialized dataset in the canonical format, with its attack labels |
| `reference_results/` | evaluator summaries of our runs (role-specialized MAS test set, BlindGuard benchmarks, remediation study) and the significance tests |
| `tests/` | unit tests of the feature pipeline, model, scorers and engine bindings (synthetic fixtures, no API) |

## Reproduction in one paragraph

Clone the three pinned upstream repositories into the repository root (`docs/SETUP.md`), build the runtime clones from the patch
series, generate or load the collection designs, run the collection with your own key (`scripts/phase2/run_p4_collection.py`,
`run_p11_rcv2_collection.py`, `run_p12_dtest_collection.py`, `run_p13_relaunch_collection.py`), build the canonical tables and
feature views (`scripts/p5p7/`), train the detectors (`scripts/p8/run_p8_stage.py`, `scripts/p8/p8_component_cube_train.py`),
evaluate (`scripts/p8/rerun_all_test.sh`), and extract the paper's numbers and figures (`scripts/p8/paper_numbers_handoff.py`,
`scripts/paper/make_figures.py`). The BlindGuard benchmarks are regenerated with the authors' code through
`scripts/phase2/bg_suite_generate.py` and `experiments/baseline_repro/`. Every step and its measured cost are in `docs/REPRODUCE.md`.

Model generation is not deterministic, so a reproduction will differ from our numbers by amounts comparable to the validation-to-test
differences we observed (at most about 0.12 on the quantities of the paper's tables; `docs/REPRODUCE.md`, last section).

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). MARBLE (MIT) and BlindGuard (Apache-2.0) are used at pinned commits and patched by the
files in `patches/`; G-Safeguard carries no license file and is therefore not redistributed, only cloned by you.
