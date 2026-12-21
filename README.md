# What changes when an activation edit improves a language model's verification score?

Recorded measurements and offline statistical replay for the paired verification experiments. The files in [replay/](replay/) correspond to Supplementary material 1. This repository does not contain the manuscript, the historical supplement, model weights, or a pipeline for new model inference.

## Run the checks

Use Python 3.10 or later in a clean environment. From the repository root:

```sh
python -m pip install numpy scipy
python -B replay/replay.py
```

The replay verifies [SHA256SUMS](replay/SHA256SUMS), reconstructs the prompts and labels, and checks the statistical comparisons against recorded estimates. Do not run with Python optimizations (-O). No GPU, model credentials or network access are needed after the dependencies are installed.

## Scope

The analysis unit is a film pair. The two Gemma configurations use the same 246 pairs. The Qwen4 first-token comparison uses 246 pairs; the full-reply analysis uses the first 128 of them. The two answer mappings reverse the support code. Labels follow the supplied years, including when the assignments are exchanged. They are not independent assessments of real-world film facts.

- [File guide and definitions](replay/README.txt)
- [Source selection and reconstruction](replay/MATERIALS.txt)
- [Protocols and comparison families](replay/protocols.txt)
- [Guide to the intervention test](replay/Fig1_guide.pdf)

Source material is derived from the film comparison questions in Ho et al., [2WikiMultiHopQA](https://aclanthology.org/2020.coling-main.580/). Refer to the original source for provenance and terms. This release does not change any third-party rights.

The measurements support checks conditional on the stored fits and responses. A change in a score is not necessarily a change in the generated decision. The historical experiments in Supplementary material 2 are not pooled with these records.
