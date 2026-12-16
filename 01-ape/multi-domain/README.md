# Multi-domain MOF prompt engineering

This workflow generates and evaluates extraction prompts for conductive, magnetic, and catalytic metal–organic frameworks. The shared [JSON template](config/template.json), [domain profiles](config/profiles.json), and [seed prompt](config/seed.txt) define the initial extraction task. The selected prompts are in [prompts](prompts).

Run the commands from the repository root with Python 3.9 or later. The workflow prompts for the API key when `MOF_MINERPROMPT_API_KEY` is unset. Set `MOF_MINERPROMPT_API_URL` to use another compatible endpoint.

| Stage | Version or model ID |
| --- | --- |
| PDF and supporting information to Markdown | MinerU `2.1.11` |
| Prompt generation (`--generator`) | `deepseek-v4-pro` |
| Literature extraction (`--extractor`) | `deepseek-flash` |

Convert PDFs to Markdown with MinerU before running `prepare_batch.py`. In the manifest, point `main` and `si` to the converted Markdown files.

## Run batch extraction

Supply a manifest with one entry per article. Set `domain` to `conductive`, `magnetic`, or `catalytic`. Use `main` for the path to the article Markdown and `si` for an optional array of supplementary file paths. Source paths are relative to the manifest. See the [demo manifest](../../05-demo/ape/batch-manifest.json) for the input format.

```bash
python 01-ape/multi-domain/prepare_batch.py --manifest 05-demo/ape/batch-manifest.json --output run/ape-input.json
python 01-ape/multi-domain/run_ape.py batch --input run/ape-input.json --output run/ape-output.json
python 01-ape/multi-domain/check_batch.py --input run/ape-input.json --extractions run/ape-output.json --output run/ape-checked.json
```

The batch command uses the packaged prompts by default. Its `MOF_name` array is converted to the batch output structure, and the original model response is saved in `raw`. To use prompts from a new optimization run, pass the optimization output directory with `--prompts`. The check command groups claims by source paper and material and records whether each quotation matches the referenced text block.

For a replay using saved model output, see the [batch demo](../../README.md#1-ape-extraction).

## Optimize prompts on your dataset

Create a JSON array with one object per paper. Use unique `id` values and a supported `domain`. For each selected domain, include separate papers labeled `development` and `holdout` in `split`. Put the source text in `blocks`, with a `block_id` and `text` for each block. Add the reference annotations in `gold`. Each annotation uses `material`, `property`, `value`, `unit`, `terms` for required condition text, and `origin` with a value or `null`. A paper can also include a DOI in `doi`.

```bash
python 01-ape/multi-domain/run_ape.py optimize --input my-annotations.json --output run/ape-optimization --domain conductive --rounds 2 --repeats 2
```

The workflow extracts the development papers with the seed prompt, passes field discrepancies to the prompt generator, and scores its candidates on the development set. It evaluates the selected candidate on the holdout set and saves the selected prompt and evaluation results in the output directory. Use `--rounds 0` to evaluate the seed on both sets with the extractor alone.

F1 matches annotated properties one-to-one and counts unmatched predictions for those properties as false positives. A measurement outside the annotated properties also counts as a false positive when its reference is invalid or the cited text lacks the reported value.
