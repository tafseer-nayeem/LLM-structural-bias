# Resources

The AmE--BrE variant resource is released as a Hugging Face dataset rather than duplicated in the code archive.

[Browse the 1,813 variant pairs on Hugging Face](https://huggingface.co/datasets/tafseer-nayeem/ame-bre-structural-bias)

| Contrast | Pairs | American example | British example |
| --- | ---: | --- | --- |
| Spelling | 1,431 | color | colour |
| Vocabulary | 382 | elevator | lift |

The files supply a numeric identifier and two strings: `_id`, `ame`, and `bre`. The counts above describe the study categories (Table 5). [DIALIGN](../dialign/) handles multiword regional patterns separately.

Dataset ID:

```text
tafseer-nayeem/ame-bre-structural-bias
```

To download the full resource into this directory:

```bash
pip install datasets
python resources/fetch_ame_bre_resource.py \
  --repo-id tafseer-nayeem/ame-bre-structural-bias
```

This creates:

```text
resources/AmE_BrE_variations.json
```

The runnable paper-scale scripts use this path by default. You can also pass a custom path with the relevant command-line option, for example `--variant-file`.

`example_AmE_BrE_variations.json` is only for local execution checks.
