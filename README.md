# Fault Localization in LLM-Based Multi-Agent Systems

This repository contains the code, notebooks, prepared data, and experiment outputs for my TU Delft bachelor research project on failure attribution in LLM-based multi-agent systems.

The project compares direct whole-trace LLM judging with scope-guided methods for predicting the responsible agent and decisive failure step in failed multi-agent execution traces from the Who&When benchmark.

## Repository structure

```text
src/                         Core implementation
notebooks/                   Experiment notebooks
data/processed/              Prepared Who&When traces
outputs/scopes/              Scope-selection outputs
outputs/localization/        Final attribution outputs
tests/                       Unit tests
````

## Setup

Create a Python environment and install the requirements:

```bash
pip install -r requirements.txt
```

Create a local `.env` file with your OpenAI API key:

```bash
OPENAI_API_KEY=your_key_here
```

The default model is `gpt-4.1-mini`. To override it, set either `WHO_WHEN_MODEL` or `OPENAI_MODEL` in `.env`.

Do not commit `.env` to GitHub.

## Running the notebooks

The notebooks are intended to be run in this order:

```text
00_prepare_who_when.ipynb
01_direct_whole_trace.ipynb
02_random_scope.ipynb
03_generic_llm_scope.ipynb
05_easd_scope.ipynb
06_source_candidate_pool_scope.ipynb
04_compare_current_methods.ipynb
```

The LLM-based notebooks call the OpenAI API and may incur token costs.

## Notes

The reported experiments use the Who&When Hand-Crafted subset, temperature `0`, and a scope budget of five selected reference steps.

Gold labels are excluded from rendered prompts and are used only for evaluation.


