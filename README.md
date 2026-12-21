# ChemOnt-FaithBench

Code, benchmark and results for the paper **"Beyond Classification Accuracy: Reasoning Faithfulness, Tool Use and Reasoning Mode in LLM-Based Chemical Ontology Annotation"** (Yanming Xiong, Computational Systems Biology, Tufts University, Fall 2026).

▶ [Watch the 2-minute video](https://youtu.be/AaX65tRTcGQ)

Can a large language model assign a molecule to its ChemOnt class, and is the structure it states actually the molecule's structure? The benchmark has 992 molecules from COCONUT in 32 ChemOnt classes, stratified by how familiar a molecule is likely to be to a model. Each molecule comes with a frozen RDKit oracle for its functional groups and ring states and with the set of classes that its skeleton supports, so every answer is scored on both the class and the stated structure.

## Main results

DeepSeek-V4.1-Flash, 992 molecules per condition. Strict accuracy is exact agreement with the ClassyFire class; hallucination is the share of answers that state a functional group the molecule does not have.

| | Input | Paradigm | Strict, thinking on | Strict, thinking off | Hallucination, thinking on |
| --- | --- | --- | --- | --- | --- |
| G1 | SMILES | prompt | 0.746 | 0.567 | 15.0% |
| G2 | SMILES | static RDKit report | 0.740 | 0.548 | 3.2% |
| G3 | SMILES | tool-calling agent | 0.711 | 0.581 | 0.1% |
| G4 | SMILES + IUPAC name | prompt | 0.737 | 0.641 | 15.3% |
| G5 | SMILES + IUPAC name | static RDKit report | 0.744 | 0.630 | 4.3% |
| G6 | SMILES + IUPAC name | tool-calling agent | 0.754 | 0.645 | 0.1% |

- Tools fix the stated structure, not the class.
- Thinking is the largest factor (+10 to +19 points). With thinking off, the IUPAC name helps in all three paradigms; with thinking on, it helps only the agent.
- 96% of the wrong answers have a valid stated structure (functional groups and ring states; ring fusion is not checked). Of 50 wrong answers reviewed by hand, 35 fit ChemOnt's own definition of the predicted class.

![Accuracy by condition](figures/accuracy.png)

Captions for all figures are in [figures/captions.md](figures/captions.md).

## Where to find what

| Paper | Code | Data and output |
| --- | --- | --- |
| §4 Datasets and preprocessing | `pipeline/` | `benchmark/`, `notebooks/01_benchmark.ipynb` |
| §5.1 Model, runs, baselines | `llm/`, `baselines/` | `results/baselines.csv` |
| §5.2 Experimental design (prompts, tools, output) | `llm/prompts.py`, `llm/agent.py`, `llm/schema.py`, `chem/tools.py` | |
| §5.3 Structural oracle | `chem/fg_vocab.py`, `eval/oracle_vs_classyfire.py` | `notebooks/02_functional_groups.ipynb` |
| §5.4 Metrics and the acceptable set | `eval/metrics.py`, `chem/class_rules.py` | `notebooks/03_class_rules.ipynb` |
| §5.5 Controls, probes, ablation | `llm/run.py`, `pipeline/random_smiles.py` | |
| §5.6 Statistics | `eval/summary.py`, `eval/report.py` | |
| §6 Results | `eval/figures.py`, `eval/fg_conventions.py`, `eval/error_review.py` | `results/`, `figures/`, `notebooks/04_results.ipynb` |
| Appendix B Case studies | `eval/case_studies.py` | `figures/case_studies.md`, `results/case_studies.csv` |

### Benchmark files

| File in `benchmark/` | Content |
| --- | --- |
| `benchmark_v1.csv` | The 992 molecules: SMILES, IUPAC name, reference labels, tier, complexity |
| `benchmark_v1_random_smiles.csv` | One random SMILES per molecule |
| `benchmark_v1_rules.csv` | Rule matches and the acceptable set A(m) of each molecule |
| `label_flags.csv` | 13 molecules with a doubtful reference label |
| `candidate_classes.csv`, `cross_source_pairs.csv` | Class admission statistics; class pairs on which COCONUT and HMDB disagree |
| `hmdb_substituents.csv` | ClassyFire substituents that HMDB lists for the 331 Known-human molecules |
| `audit/` | Manual audits with their verdicts |

The benchmark, the functional-group vocabulary and the class rules are frozen as version 1. The `*.manifest.json` files record seeds, versions and input checksums.

### Result files

`results/<run>_<table>.csv`, with the runs `main` (thinking on), `effort_none` (thinking off), `random_smiles` and `rerun` (G1 and G3 repeated on all molecules). The tables are described in `eval/report.py`. `err_within` and `err_outside` are the shares of wrong answers within and outside the acceptable set A(m).

## Setup

Python 3.14 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Then download the ChemOnt 2.1 ontology (`ChemOnt_2_1.obo`) from the [ClassyFire downloads page](http://classyfire.wishartlab.com/downloads) and save it as `Datasets/ChemOnt/ChemOnt_2_1.obo` in the repository (`Datasets/` is ignored by git). Almost all of the code needs it for the class hierarchy. To keep the data elsewhere, set `CHEMONT_FAITHBENCH_DATA` to the folder that replaces `Datasets/`; a `Datasets/` folder next to the repository is also found.

Run all commands from the repository root with `uv run`, for example `uv run python -m eval.error_review --summary`.

## Reproducing the results

**Tables and figures.** Download the cached model responses, `runs-v1.0.zip`, from the [v1.0 release](https://github.com/koala1113/ChemOnt-FaithBench/releases/tag/v1.0) and unzip it in the repository root, which creates `runs/` with `main.jsonl`, `effort_none.jsonl`, `random_smiles.jsonl` and `rerun.jsonl`. Then:

```bash
uv run python -m eval.all
```

This takes under a minute and rewrites `results/` and `figures/`. On the same system the output is byte-identical between runs. On another system the last digits of some p-values can differ.

**Model runs.** These call the paid DeepSeek API (about US$16 for the whole study at off-peak prices) and need `DEEPSEEK_API_KEY` in the environment or in `.env`. Sampling is not deterministic, so new runs will differ slightly from the cached ones.

```bash
uv run python -m llm.run --out runs/main.jsonl --sample all
uv run python -m llm.run --out runs/main.jsonl --sample noise --conditions G1 G4 G3 --repeats 3
uv run python -m llm.run --out runs/effort_none.jsonl --sample all --effort none
uv run python -m llm.run --out runs/effort_none.jsonl --sample noise --conditions G1 G4 G3 --repeats 3 --effort none
uv run python -m llm.run --out runs/random_smiles.jsonl --sample all --conditions G1 G3 --variant random
uv run python -m llm.run --out runs/rerun.jsonl --sample all --conditions G1 G3 --repeats 2
```

In the study, `rerun.jsonl` started from the G1 and G3 records of `main.jsonl`, so only the missing repeats were requested.

**Benchmark.** Only needed to rebuild the frozen files. Download COCONUT, HMDB and ChEBI into the same data folder; the expected file names are in `paths.py`. Notebooks 01 and 03 also need the processed tables from the first four commands.

```bash
uv run python -m pipeline.parse_coconut
uv run python -m pipeline.parse_hmdb
uv run python -m pipeline.parse_chebi
uv run python -m pipeline.build_benchmark clean
uv run python -m pipeline.build_benchmark candidates
uv run python -m pipeline.build_benchmark sample --force
uv run python -m pipeline.random_smiles --force
uv run python -m chem.class_rules
uv run python -m pipeline.label_flags
uv run python -m baselines.run_baselines
```

## Data sources

- [COCONUT 2.0](https://coconut.naturalproducts.net), full CSV release, December 2026
- [HMDB 5.0](https://hmdb.ca), serum and urine metabolites
- [ChemOnt 2.1 / ClassyFire](http://classyfire.wishartlab.com)
- [ChEBI](https://www.ebi.ac.uk/chebi), release 258

The raw dumps are not redistributed.

## License

The code is released under the [MIT License](LICENSE). The data in `benchmark/` and `results/`
are not covered by it. They are derived from the sources below and are provided for
**non-commercial use only**:

- **COCONUT 2.0**: CC0.
- **HMDB 5.0** (Wishart et al., 2022): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  We extracted ClassyFire substituents and HMDB IDs for the benchmark molecules and computed
  class-agreement statistics.
- **ClassyFire / ChemOnt 2.1** (Djoumbou Feunang et al., 2016): freely available; commercial use
  or redistribution requires permission from the authors.
- **ChEBI** release 258 (<https://www.ebi.ac.uk/chebi>):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used to assign tiers and drug flags.

Model answers quoted in `benchmark/audit/` and `figures/case_studies.md` were generated by
DeepSeek and may contain errors.
