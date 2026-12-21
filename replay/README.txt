SUPPLEMENTARY MATERIAL 1 | Neurocomputing
What changes when an activation edit improves a language model's verification score?

Reproduce the new comparisons on CPU
-----------------------------------
Extract the entire archive and run "python replay.py" in Python 3.10+ with NumPy and SciPy.
Do not use Python -O. No model, network access, environment secrets, GPU or installation script
is required. The program verifies the SHA-256 inventory before reading, and checks regenerated
statistics against estimates.json. It does not train a model or run fresh inference.
The estimation unit is a film pair. A and B identify the code for evidence support.
The first 128 source groups are a subset of the 246, not additional sources.

Files
-----
Fig1_guide.pdf          Enlarged intervention panel and map to specific tables and records.
MATERIALS.txt           Selection, mapping, prompt reconstruction, projections and file details.
source_ledger.csv       Ordered pool of 481 IDs, roles, exclusions and links to result groups.
material_spec.json      Prompt fields, templates, normalization keys, snapshot and input hashes.
materials.py            Offline checks of the ledger, 3,936 input texts and labels, and side tasks.
audit.py                Helpers for prompt-level checks and paired tests, called by replay.py.
replay.py               Main entry point: run after extracting the full archive.
gemma_trials.csv        7,872 Gemma prompt records. The margins in this file are A minus B.
tie_transitions.csv     The 13 changes for Gemma 2B under the positive edit versus no edit.
gemma_primary.csv       Table 2 paired tests, including raw and Holm-adjusted p values.
baseline_by_source.csv  Signed edit minus baseline, per film pair, oriented to support.
baseline_summary.csv    Retrospective summaries by model, mapping, projection, class and sign.
gemma_sources.csv       2 models x 2 mappings x 246 groups. Same prompts in both models.
qwen_sources.csv        2 mappings x 246 groups. Behavior = first generated token.
strict_sources.csv      2 mappings x 128 groups. Behavior = strict text scoring.
continuations.jsonl     2,048 Qwen4 records, each saved once for four arms, at most 8 tokens.
endpoint_pairs.csv      256 source x mapping records reconstructed from those continuations.
preservation.csv        Counts across two mappings, one row per model, task and group.
estimates.json          Full-precision estimates, intervals and descriptive counts.
frozen_fits.json        Feature IDs, means, scales, coefficients, 9B stability summary and hashes.
                        The five fold sets are included; the 200 bootstrap fits are summarized
                        by mean Jaccard and per-feature frequencies, not individual refits.
protocols.txt           Study sequence, prespecified families, exploratory analyses, and file map.
SHA256SUMS              Digests of all other members.

Reading the continuation records
---------------------------------
rid is the fixed zero-based prompt index. gid is the source group. m=0 means code A indicates
support, m=1 means code B indicates support. y=1 means the candidate meets the comparison.
For base (no edit), pos, neg and r0 (first random positive), arrays are:
[actual first A/B code or empty, decoded text, whether a stop token was
encountered within the token budget, generated token count]. Leading whitespace and newlines are retained.
The opening example is rid 1272 (group 79, mapping B). No evaluator fills in truncated text.
The released records permit rescoring but do not redistribute benchmark paragraphs or model weights.

Measures
--------
Each row in gemma_sources.csv, qwen_sources.csv and strict_sources.csv summarizes eight
candidate prompts. All three use margins oriented to support. The hp_ columns refer to
float64 final code projection only, raw_ to native logits. Splus and Sminus are the signed
half-differences on supported and contradicted candidates. D = Splus - Sminus; C = their mean.
_random averages the eight same-span directions; _adj subtracts that average. The random
behavioral control r0_pos is ONE fixed direction. The two uses of random are different.
Initial and final refer to counts correct; fix, loss, and net count corrections, newly
incorrect replies, and their difference, respectively. Invalid outputs stay in denominators.
valid_wrong counts parseable but incorrect replies. same_correct_stop_gain counts new
strict credits for unchanged correct codes going from no stop at eight tokens to a stop
within eight tokens; same_correct_stop_loss counts the converse. See Sect. 5.5.
gap_ fields in endpoint_pairs.csv use percentage points per source. gap_difference equals
gap_strict minus gap_first. gap_same_net and gap_change_net partition gap_strict, not
gap_difference. These partitions are post hoc. Each arm is compared with its own baseline
code on that input; the random contribution is then subtracted.
Per-source values and the estimates.json group means are not independent observations.
A numerical interval of zero width when every group has zero events does not establish equivalence.

What is outside this replay
---------------------------
The source tables are sufficient for the reported paired comparisons, conditional on the
stored measurements, not for regenerating every forward pass, auditing pretraining overlap,
validating a naturally occurring error mechanism or estimating performance under other prompts.
Supplementary material 2 concerns older experiments with different settings and numbering. Do not
pool them. No labels inferred by a model judge are used in the current film comparisons.
