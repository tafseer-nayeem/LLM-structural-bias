<h1 align="center">English (US) as Default</h1>

<p align="center"><strong><a href="https://arxiv.org/abs/2604.04204">How Does “English (US)” Become the Default? Triangulating Structural Bias Across the LLM Pipeline</a></strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/ICLR-2027-302B72" alt="Accepted at ICLR 2027">
  <a href="https://arxiv.org/abs/2604.04204"><img src="https://img.shields.io/badge/arXiv-2604.04204-B31B1B" alt="Paper on arXiv"></a>
  <a href="https://tafseer-nayeem.github.io/LLM-structural-bias/"><img src="https://img.shields.io/badge/Project-Website-08736B" alt="Project website"></a>
  <a href="https://huggingface.co/datasets/tafseer-nayeem/ame-bre-structural-bias"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-976616" alt="Hugging Face dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-334155" alt="Code license: Apache 2.0"></a>
</p>

## What happens when a user simply asks for English?

A writer can ask for an answer in English without choosing a regional variety. The model still makes a choice. Across eleven models developed in six countries, American English was the most common default on both formal and conversational questions.

The reach of US media and technology influences which English conventions circulate online. As schools and public agencies adopt language models, those conventions can become institutional defaults. Using British English as a reference, we trace the American English advantage across **data exposure, representation and generation** to identify where developers can intervene.

<p align="center">
  <a href="assets/figure_1_pipeline.jpg"><img src="assets/figure_1_pipeline.jpg" alt="Figure 1: data exposure, representation, and generation across the LLM pipeline" width="780"></a>
</p>

<p align="center"><em>Figure 1. The study traces the AmE default from training data through model representation to generated text. Select the figure for a larger view.</em></p>

## Where does the preference emerge?

| Question | Finding | Explore |
| :--- | :--- | :--- |
| What do models read? | American forms occur more often in all six pretraining corpora and all 21 post-training datasets. | [Data audit](data_audit/) |
| Which words take more tokens? | Across ten tokenizers, British vocabulary choices require 12.66% to 18.72% more tokens on average. | [Tokenization](representation/tokenization/) |
| Does the gap persist at equal token counts? | All twelve checkpoints assign higher average prediction cost to British spellings. The gap widens after post-training in each of six model families. | [Prediction costs](representation/) |
| How much control do users have? | Asking Llama 3.3 for British English lowers the American share from 69% to 30% on conversational questions, but from 74.67% to 47.33% on formal questions. | [Generation results](https://tafseer-nayeem.github.io/LLM-structural-bias/#generation) |

### How much does the source matter?

Using British English as the reference, we measured the American share of regional expressions and classified whole passages separately. The gap varies even between sources that use edited prose.

| Pretraining source (Table 1) | Spelling | Vocabulary | Passages |
| --- | ---: | ---: | ---: |
| Book Corpus | 86.81% | 75.00% | 79.90% |
| Wikipedia | 72.94% | 61.43% | 72.18% |
| C4 | 75.12% | 67.00% | 73.67% |
| RefinedWeb | 77.34% | 68.35% | 74.04% |
| RedPajama sample | 76.03% | 66.05% | 72.38% |
| Dolma sample | 77.30% | 67.77% | 75.13% |

**Tokenizer origins.** UK-developed StableLM-2 split every regional form at the same boundaries as GPT-4. All 100,256 shared base tokens had identical IDs. When comparing developers across six countries, we track vocabulary origins separately so that a reused tokenizer does not count as an independent design (Tables 10–11).

## Following OLMo from training data to answers

OLMo’s public training records let us examine each stage within one model family. The preference is visible in the training text and persists even when the two versions of a sentence take exactly the same number of tokens.

| Stage | What we observed in OLMo-7B |
| :--- | :--- |
| Pretraining | In Dolma, American forms account for 77.30% of spelling occurrences and 67.77% of vocabulary occurrences. |
| Post-training | American forms account for 82.69% of regional occurrences in UltraFeedback Binarized. |
| Tokenization | British spellings require 4.07% more tokens on average. The gap reaches 17.09% for vocabulary choices. |
| Prediction | With equal sentence lengths in tokens, the loss gap rises from 0.178 per token in the base model to 0.263 after instruction tuning, a 47.8% increase. |
| Generation | With no regional instruction, 73.83% of Natural Questions answers and 73.67% of ELI5 answers align with American English. Requesting British English reduces those shares to 48.00% and 44.55%, respectively. |

[Explore the OLMo case study](https://tafseer-nayeem.github.io/LLM-structural-bias/#olmo) · [Checkpoint configurations](representation/contextual_asymmetry/configs/)

## How does regional usage carry over from training text to model responses?

The [regional lexicon](resources/) lets us compare 1,813 alternatives, such as *apartment* and *flat*. Regional preferences also appear in how people combine words, as in *on the weekend* and *at the weekend*.

[DIALIGN](dialign/) weighs phrase frequencies across a passage to estimate how closely it follows American or British usage. Applying the same measure to training documents and generated answers lets us compare regional preferences at both stages. On 1,500 news passages, DIALIGN achieved **93.18% accuracy** and **93.38 F1**. [Explore the method](https://tafseer-nayeem.github.io/LLM-structural-bias/#method).

## What changes for users?

- **Writing and public services.** A school or government office may need to edit model responses to follow local conventions even after specifying the desired variety.
- **Token budgets.** More tokens leave less room for text in a context window and can increase per-token charges.
- **Evaluation.** A system that ranks answers by likelihood can favor a familiar spelling even when the alternatives convey the same meaning.

## Quick start

Each package has its own requirements and instructions. Commands in the documentation are written relative to the repository root.

## Full AmE--BrE resource

The full 1,813-pair AmE–BrE variant resource is available on [Hugging Face](https://huggingface.co/datasets/tafseer-nayeem/ame-bre-structural-bias). Download it into this repository with:

```bash
pip install datasets
python resources/fetch_ame_bre_resource.py \
  --repo-id tafseer-nayeem/ame-bre-structural-bias
```

This writes:

```text
resources/AmE_BrE_variations.json
```

Paper-scale scripts use that path by default. The local checks below use the small example resource and do not require network access.

## Quick checks

```bash
bash data_audit/scripts/run_offline_checks.sh
bash representation/tokenization/scripts/run_example_checks.sh
PYTHONPATH=dialign/src python -m unittest discover dialign/tests
```

The checks use local example data and do not download a corpus or model.

## Access to gated resources

For gated resources, request access from the provider and authenticate locally with `hf auth login`. Use `hf auth whoami` to check the active account. Keep credentials outside this repository.

## Citation

```bibtex
@inproceedings{nayeem2027englishdefault,
  title = {How Does ``{English (US)}'' Become the Default? Triangulating Structural Bias Across the {LLM} Pipeline},
  author = {Nayeem, Mir Tafseer and Rafiei, Davood},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  eprint = {2604.04204},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2604.04204}
}
```
