# DIALIGN

DIALIGN estimates how closely a passage follows American or British English usage. The same scoring method lets us compare regional patterns in pretraining documents and generated answers.

## How the score works

DIALIGN compares the relative frequencies of distinct two- to five-word phrases in the two varieties.

For an n-gram \(g\), the signed log ratio and divergence are

```text
r(g) = log2(f_AmE(g) / f_Ref-BrE(g))
d(g) = |f_AmE(g) - f_Ref-BrE(g)| / (f_AmE(g) + f_Ref-BrE(g)).
```

The weight is `d(g)` multiplied by `1.5` when the n-gram contains a curated variant marker. Its contribution is `abs(r(g)) * weight`. Positive and negative contributions are accumulated separately and normalized to sum to one.

For example, *on the weekend* and *at the weekend* express the same idea. Each phrase contributes to the passage score according to how strongly its use differs between the two varieties.

## Validation

![DIALIGN evaluation on US and UK news passages](../assets/dialign-eval.webp)

Figure 2. The evaluation uses 750 HuffPost descriptions and 750 BBC summaries from XL-Sum. DIALIGN achieved **93.18% accuracy** and **93.38 F1**. The source publications supply the reference labels. [Explore the examples](https://tafseer-nayeem.github.io/LLM-structural-bias/#method).

## Setup

**Frequency source:** The implementation queries the American and British English corpora through the Google Books Ngram API. For case-insensitive requests, it uses the aggregate `(All)` series once when available, avoiding double counting capitalization variants.

From the repository root:

```bash
pip install -r dialign/requirements.txt
python -m nltk.downloader stopwords averaged_perceptron_tagger_eng maxent_ne_chunker_tab words
```

NLTK releases before 3.9 may use `averaged_perceptron_tagger` and `maxent_ne_chunker` instead.

## Score text

```bash
python dialign/scripts/run_dialign.py \
  --text "The programme was held in the city centre."
```

Frequencies are stored in `dialign/.cache/ngram_frequencies.sqlite3`. The local store is shared by every analysis that uses DIALIGN, avoids repeated requests, and is not committed to the repository. Transport failures raise an error rather than being recorded as zero-frequency observations.

The reported method treats repeated occurrences of the same n-gram within one text as one piece of evidence. Results include the number of candidate n-grams and the number with nonzero directional contribution. The returned top contributors are diagnostic details and are not reused as global weights.
