# Technical reference

This page holds the exact details behind the [README](../README.md): every command and option, the model settings, the fine-tuning settings and the full scoring rules. For a gentle, step-by-step explanation, start with [00_START_HERE.md](00_START_HERE.md) instead.

**Contents**
- [Running the scripts](#running-the-scripts)
- [Model and pipeline](#model-and-pipeline)
- [Fine-tuning settings](#fine-tuning-settings)
- [Scoring rules](#scoring-rules)
- [Data handling](#data-handling)
- [Dataset notes](#dataset-notes)
- [Replicating on another machine](#replicating-on-another-machine)

---

## Running the scripts

Run every command from the project folder.
- Each run writes to `outputs/<run>/` and `results/<run>/`, under its own name.
- If a run is interrupted, rerunning the same command resumes it.
- If any setting differs from the run's saved `run_config.json`, the script stops and asks for a new run name.
- Long runs were started as `caffeinate -s -i <command>`, so that the Mac stays awake. Keep it on power with the lid open.

### The final model on the test split

This is what produced the headline result:

```bash
.venv/bin/python src/run_model.py --split test --run test_final --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
.venv/bin/python src/evaluate.py --split test --run test_final
```

### New receipts (no labels needed)

Put the images in any folder. JPG, PNG, WEBP, BMP and TIFF are read; convert iPhone HEIC photos to JPG first.

```bash
.venv/bin/python src/run_model.py --images-dir ~/Desktop/new_receipts --run new_receipts --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
```

- The JSON for each image is written to `outputs/new_receipts/<image name>.json`, and the raw text to `outputs/new_receipts/raw/`.
- Without labels there is nothing to score, so `evaluate.py` is not used.
- For Indian receipts there is an experimental instruction, `src/prompt_ft_india.txt`. It adds rules for the 15-character GSTIN, CGST + SGST tax lines and item names split over two lines. It has not been scored, because no labelled Indian receipts exist yet.

### Fine-tuning, then scoring each epoch on dev100

The scoring is shown for epoch 2; epoch 1 is the same with `epoch1` in place of `epoch2`.

```bash
.venv/bin/python src/make_finetune_data.py --prompt-file src/prompt_ft.txt    # writes finetune/
.venv/bin/python src/finetune.py --out models/lora_v1 --epochs 2               # about 7 hours
.venv/bin/python src/run_model.py --split train --run dev100_lora_v1_ep2 --names-file src/dev100.txt --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
.venv/bin/python src/evaluate.py --split train --run dev100_lora_v1_ep2 --names-file src/dev100.txt
```

### The exact options of every run

| Run | `run_model.py` options | `evaluate.py` options |
|---|---|---|
| train_baseline | `--split train --no-clean` | `--split train` |
| dev100_prompt_v2 | `--split train --names-file src/dev100.txt --prompt-file src/prompt_v2.txt` | `--split train --names-file src/dev100.txt` |
| dev100_lora_v1_ep1 | `--split train --names-file src/dev100.txt --adapter models/lora_v1/epoch1 --prompt-file src/prompt_ft.txt` | `--split train --names-file src/dev100.txt` |
| dev100_lora_v1_ep2 | `--split train --names-file src/dev100.txt --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt` | `--split train --names-file src/dev100.txt` |
| test_final | `--split test --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt` | `--split test` |

Notes on these options:
- **train_baseline** was run before the cleanup step existed. `--no-clean` reproduces how it was parsed.
- **`--names-file`** in `evaluate.py` writes to `results/<run>/` unless `--res-dir` is given. To score train_baseline on dev100 only, add `--res-dir` with a separate folder, so that `results/train_baseline` keeps the full 600-receipt scores.
- **Quick trials:** `run_model.py` accepts `--limit N` or `--names receipt2 receipt7`, and `evaluate.py --partial` scores only the receipts a run attempted.

### Checking the labels

`src/check_labels.py` runs automatic checks on a split's labels and writes a list of flags to look at. It never changes a label.

```bash
.venv/bin/python src/check_labels.py --split train --out metadata/label_recheck_flags.csv
```

It checks formats (dates, GST numbers, amounts), arithmetic (quantity × unit price = amount, items + tax = total), the labelling rules, spelling consistency across receipts of the same shop, and places where the model reads a value differently. The second label check of 2026-11-03 used it; see `metadata/label_fix_summary.md`.

### Tracing one receipt

Any receipt can be traced end to end by its name. For example, receipt634 of the final test run (also shown in [`examples/`](../examples/)):

| Stage | Location |
|---|---|
| Input image | `test/receipt_images/receipt634.jpg` |
| Model output | `outputs/test_final/receipt634.json` (raw text in `outputs/test_final/raw/receipt634.txt`) |
| Label | `test/receipt_labeled_text/receipt634.json` |
| Score | `results/test_final/per_receipt.csv`, the rows for receipt634 |
| Mistakes only | `results/test_final/errors.csv` |

`test/` and `outputs/` are kept on the original Mac, not on GitHub. `results/` is on GitHub.

---

## Model and pipeline

- **Weights:** Qwen3-VL-4B-Instruct, from the official Qwen organisation page on Hugging Face (Apache 2.0 license). Every run uses the 8-bit MLX conversion.
- **Images:**
  - rotated upright from the EXIF data and converted to RGB;
  - scaled down to at most about 1 megapixel, with sides that are multiples of 32, which gives at most 1,024 image tokens;
  - never scaled up.
- **Decoding:** greedy (temperature 0) with at most 2,048 output tokens, so runs are repeatable.
- **Prompt:** the fine-tuned model gets the one-sentence instruction in `src/prompt_ft.txt`. It learned the label conventions from the training labels. The runs without fine-tuning used the longer rule-based prompts `prompt_v1.txt` and `prompt_v2.txt`.
- **Output check:**
  - The answer must be JSON with exactly the 8 keys, and every line item must have exactly description, quantity, unit_price and amount.
  - An invalid answer gets no `receiptN.json`. Its raw text is always kept in `raw/`.
- **Cleanup:** from prompt_v2 on, valid answers go through a formatting-only cleanup (`clean_values` in `run_model.py`). It removes:
  - currency symbols and tax letters from amounts ("RM6.69" becomes "6.69");
  - label text before the GST number ("GST REG #");
  - registration numbers in brackets after the company name;
  - "@ price" or "##" after item names.

  A key the model leaves out becomes null, and the string "null" becomes null. No train label contains any of the removed text. train_baseline was scored without cleanup.
- **Adapter check:** mlx-vlm skips adapter weights whose names don't match, without any error. So `run_model.py` checks that all 504 adapter tensors are in the model before the first image, and stops if not.
- **Speed:** about 21 s per receipt for the test run, 2.2 hours for 370 receipts, with peak memory 6.4 GB.

---

## Fine-tuning settings

| Setting | Value |
|---|---|
| Method | LoRA on the language model. The vision encoder and the 8-bit base weights stay frozen. |
| Layers | The q, k, v, o, gate, up and down projections of all 36 language-model layers (252 layers) |
| Rank, alpha, dropout | 16, 32 (scale 2.0), 0 |
| Trainable parameters | 33.03 million (0.74% of the model) |
| Training data | 498 train receipts: the train split minus dev100, and minus receipt443, receipt729 and receipt796, which have near-duplicates in test |
| Target | The receipt's label JSON (compact, same key order). Loss is computed on the answer tokens only. |
| Length | 2 epochs, 250 optimizer steps; batch 1 with gradient accumulation 4 |
| Optimizer | AdamW, no weight decay, seed 0. Learning rate 1e-4 after 10 warm-up steps, then cosine decay to 1e-5. |
| Memory and time | Gradient checkpointing. Peak 17.2 GB, so macOS used swap on the 16 GB Mac. About 97 s per optimizer step (4 receipts), 7 hours in total. |
| Validation loss (dev100) | 0.0224 after epoch 1, 0.0181 after epoch 2 |
| Choice | Epoch 2, which had the higher dev100 overall accuracy (97.29% vs 96.14%) and line-item F1 (84.98% vs 80.14%) |

What `models/lora_v1/` holds on the original Mac:
- `epoch1/` and `epoch2/`: the adapter after each epoch (132 MB each).
- `adapters.safetensors`: the final adapter, identical to `epoch2/`.
- `last/`: a safety copy written every 25 steps.
- `train_log.csv`: the loss per optimizer step and the validation loss per epoch. **On GitHub.**
- `train_config.json`: the training settings. **On GitHub.**

What `finetune/valid.jsonl` holds: the dev100 receipts except receipt729, a test near-duplicate that is kept out of every fine-tuning file. That leaves 99.

---

## Scoring rules

These rules were fixed before the first run and are applied the same way to the model output and the label. The overall accuracy rule was added on 2026-10-31, when the target was agreed with the manager; no other rule changed.

- **Overall accuracy (the headline; target above 90%):** the average over the 7 single-value fields.
  - Company, address and tax_number also count as correct when their letters and digits match after all spaces and punctuation are removed. So "27,JALAN" equals "27, JALAN.", but every letter and digit must still be right.
  - Date and amounts use the rules below.
- **Exact accuracy:** the same 7-field average, with punctuation counted.
  - For text fields (company, address, tax_number), extra spaces and letter case are ignored.
- **95%-similar accuracy:** the same average, but text fields count as correct when they are at least 95% similar (rapidfuzz ratio). This also forgives one or two misread letters in long text, so it is reported only as a secondary number.
- **Amounts:** compared as decimal numbers, so "9.000" equals "9.00". Thousands commas are ignored and the sign is kept.
- **Dates:** compared as calendar dates, so "11/05/2018" equals "11 MAY 2018". Dates are read day first; 2-digit years are expanded and month names are recognised.
- **Missing values:**
  - Null only matches null, and an empty string counts as a value.
  - A model value where the label is null counts as a hallucination.
  - A null where the label has a value counts as a miss.
- **Invalid output:** a receipt whose output is not valid JSON counts as wrong on every field.
- **Line items:**
  - Each label item is paired with at most one predicted item: the most similar description, with the amount as tie-break.
  - An item is correct when its description is at least 95% similar and its quantity, unit price and amount are all equal.
  - Precision is correct items over predicted items. Recall is correct items over label items.
  - A receipt's line items are right only when every item is correct and there are no extra items.
- **All 8 fields right:** the 7 single-value fields under the exact rule, plus fully correct line items.

### What each results file holds

| File | One row per | Contents |
|---|---|---|
| `summary.csv` | metric | every headline number of the run |
| `per_field.csv` | field | exact, overall and 95%-similar accuracy, plus null, hallucination and miss counts |
| `per_receipt.csv` | receipt and field | label, prediction, and whether they match under each rule |
| `errors.csv` | mistake | only the fields that are wrong under the exact rule |
| `line_items.csv` | receipt | label items, predicted items, correct items, and whether the whole list is right |

---

## Data handling

- **Local only:** all processing ran on one Apple Silicon Mac, and no receipt was sent to an online model or API. The only download was the model weights, from the official Qwen organisation page on Hugging Face (checksums in the README's Setup).
- **Test labels:** first read by the scoring of test_final, after the model was frozen. The prompt, the cleanup and the epoch were all chosen on train receipts or dev100, and nothing was changed after the test run. Re-scoring the saved outputs, for example to replicate the result, changes nothing.
- **Training data:** fine-tuning never saw dev100 or the three train receipts that have near-duplicates in test.
- **Dataset terms:** the receipts come from the public SROIE benchmark (ICDAR 2019). Its terms of use have not been confirmed, so check them before using the data or the fine-tuned adapter beyond internal evaluation. This is also why the images and labels are not on GitHub.

---

## Dataset notes

- **Labels:** the labels used are the corrected ones. All 970 were checked against their images on 2026-10-30, and 437 receipts were corrected (279 train, 158 test). A second, tool-assisted check on 2026-11-03 corrected 10 more train labels.
  - Every change, with the old value, the new value and the reason, is in `metadata/label_fix_log.csv`.
  - The rules used are in `metadata/label_fix_summary.md`.
- **Mapping files** in `metadata/`:
  - `image_mapping.csv`: the original SROIE file name of each receipt.
  - `split_mapping.csv`: the train/test assignment.
  - `labeled_text_sources.csv`: where each original label came from.
- **Duplicates:** three train/test pairs are near-duplicates.
  - receipt443 and receipt442 are the same receipt.
  - receipt796 and receipt249 are the same receipt.
  - receipt729 and receipt746 are consecutive receipts with identical content.

  All of them stay in the dataset. The three train receipts are left out of the fine-tuning data, so the test score is not inflated.
- **Address spacing:** address labels are not consistent about the space after a comma; both "27,JALAN" and "27, JALAN" occur. Most exact-rule address mismatches come from this kind of spacing or punctuation difference, which is why the headline rule ignores spaces and punctuation.
- **Known label limitations:**
  - receipt531 and receipt948 have blanked item names.
  - receipt663 has a faded date.
  - receipt580 has an unclear digit in its GST number.

---

## Replicating on another machine

**On an Apple Silicon Mac**, after the README's Setup, and with `test/` copied from the original Mac, run the final model on the test split under a new run name and score it:

```bash
.venv/bin/python src/run_model.py --split test --run test_final_check --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
.venv/bin/python src/evaluate.py --split test --run test_final_check
```

- Compare `results/test_final_check/summary.csv` with `results/test_final/summary.csv`.
- With the same checksums and package versions, the outputs should be the same or very nearly the same. A different Apple chip or macOS version can change a few outputs slightly, through floating-point differences.

**On Linux** (Ubuntu 22.04 or newer, Intel or AMD), `.venv/bin/pip install -r requirements.txt` installs MLX's CPU version. Every package has a ready-made Linux build for Python 3.13.
- **Scoring and checks:** run as on the Mac.
- **Running the model:** it starts, with the same code, model and adapter, but it is far too slow to use. In a test that imitated this setup on the Mac, MLX used one CPU core and had not finished one receipt after 36 minutes of processor time.
- **Fine-tuning:** not practical on a CPU.

The step-by-step Ubuntu setup is in [08_replicate_and_use.md](08_replicate_and_use.md).

**On any computer, including Windows,** the scores can be recomputed from saved outputs (`outputs/` and `test/` copied from the original Mac). Only rapidfuzz is needed:

```bash
python -m venv .venv
.venv/bin/pip install rapidfuzz==3.14.6        # Windows: .venv\Scripts\pip install rapidfuzz==3.14.6
.venv/bin/python src/evaluate.py --split test --run test_final --res-dir results_check/test_final
```

This gives the same numbers as `results/test_final/`, without running the model.

Running the model at a useful speed without an Apple Silicon Mac needs a different runtime, for example a PyTorch version, which is not part of this project yet. An earlier version of this project measured 4 to 6 minutes per receipt with PyTorch on an Intel Core i5 CPU.
