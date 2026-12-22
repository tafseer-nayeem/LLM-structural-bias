# Representation analyses

## Does the gap persist when both sentences use the same number of tokens?

Yes. Across six model families, British spellings have higher mean loss even after controlling for sentence token count. In each family, the gap is larger for the post-trained checkpoint.

| Family | Base | Post-trained |
| :--- | ---: | ---: |
| Llama | 0.191 | 0.266 |
| StableLM | 0.217 | 0.417 |
| Ministral | 0.217 | 0.238 |
| Gemma | 0.232 | 0.345 |
| Falcon3 | 0.302 | 0.418 |
| **OLMo** | **0.178** | **0.263** |

Table 12 of the camera-ready paper. Values are British minus American negative log-likelihood per token. For OLMo, the 95% bootstrap intervals are [0.172, 0.185] for the base model and [0.251, 0.275] after instruction tuning.

## Do the variants preserve meaning?

Across the twelve checkpoints and 803 distinct spelling pairs in Table 14, the mean final-layer cosine similarity was 0.987 for regional alternatives, 0.918 for character perturbations and 0.793 for unrelated controls. The models represent the two versions similarly even when they assign different probabilities to them.

- [Tokenization](tokenization/): measure the number of pieces a tokenizer creates for each variant.
- [Contextual analysis](contextual_asymmetry/): compare representations and prediction costs, including instructions for OLMo alone.
- [OLMo case study](https://tafseer-nayeem.github.io/LLM-structural-bias/#olmo): follow the pattern from training text through generated answers.
