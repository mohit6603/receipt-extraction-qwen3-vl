# Receipt Extraction with a Fine-Tuned Qwen3-VL

**Turn a picture of a shop receipt into clean, structured data, automatically.**

You give it a receipt image. It gives back one JSON file with the shop name, date, address, tax number, every item bought, the total, the tax and the service charge.

![Python 3.13](https://img.shields.io/badge/Python-3.13-blue)
![Model: Qwen3-VL-4B](https://img.shields.io/badge/Model-Qwen3--VL--4B-purple)
![Fine-tuning: LoRA](https://img.shields.io/badge/Fine--tuning-LoRA-orange)
![Runs on: Apple Silicon (MLX)](https://img.shields.io/badge/Runs%20on-Apple%20Silicon%20(MLX)-black)
![Test accuracy: 96.22%](https://img.shields.io/badge/Test%20accuracy-96.22%25-brightgreen)

```mermaid
flowchart LR
    A["🧾 Receipt image<br/>scan or photo"] --> B["🤖 Qwen3-VL-4B<br/>+ fine-tuned adapter"]
    B --> C["📄 JSON with 8 fields<br/>company, date, address,<br/>tax number, line items,<br/>total, tax, service charge"]
```

| | |
|---|---|
| **Result** | **96.22%** of fields correct on 370 receipts the model had never seen (target: above 90%) |
| **Model** | Qwen3-VL-4B-Instruct, a free vision-language AI model, taught with 498 example receipts (LoRA fine-tuning) |
| **Hardware** | One MacBook Air (Apple M5, 16 GB). Everything runs offline; no receipt is sent to any online service |
| **Speed** | About 21 seconds per receipt |

---

## Contents

1. [Example: one receipt from start to finish](#1-example-one-receipt-from-start-to-finish)
2. [All evaluation scores](#2-all-evaluation-scores)
3. [How it works](#3-how-it-works)
4. [Project structure](#4-project-structure)
5. [Setup and usage](#5-setup-and-usage)
6. [Dataset](#6-dataset)
7. [Known limitations](#7-known-limitations)
8. [Learn more](#8-learn-more)

---

## 1. Example: one receipt from start to finish

This is **receipt634** from the test set. The model never saw it during training. All three files are in [`examples/`](examples/).

<table>
<tr>
<th>Input: the receipt image</th>
<th>Output: what the model wrote</th>
</tr>
<tr>
<td valign="top">
<img src="examples/receipt634.jpg" alt="Sample receipt from Uroko Japanese Cuisine" width="330">
</td>
<td valign="top">

```json
{
  "company": "UROKO JAPANESE CUISINE SDN BHD",
  "date": "20/03/2018",
  "address": "22A-1, JALAN 17/54, SECTION 17, 46400 PETALING JAYA, SELANGOR.",
  "tax_number": "001126838272",
  "line_items": [
    { "description": "KO NABE INANIWA UDON",
      "quantity": 1, "unit_price": "24.00", "amount": "24.00" },
    { "description": "GREEN TEA",
      "quantity": 1, "unit_price": "1.00",  "amount": "1.00" },
    { "description": "GYOZA 5PCS",
      "quantity": 1, "unit_price": "15.00", "amount": "15.00" },
    { "description": "GARLIC CHAHAN",
      "quantity": 1, "unit_price": null,    "amount": "6.00" }
  ],
  "total": "53.00",
  "tax_amount": "3.00",
  "service_charge": "4.00"
}
```

</td>
</tr>
</table>

Notice what the model handled on its own:
- It ignored the handwriting at the top.
- It joined "KO NABE INANIWA" and "UDON", which are printed on two lines, into one item name.
- It took the **Grand Total** (53.00), not the subtotal (46.00).
- It left `unit_price` empty for GARLIC CHAHAN, because no price is printed after the "@".

### How this receipt was scored

The model's answer is compared with the **label**: the correct answer, written and checked by a person ([`examples/receipt634_label.json`](examples/receipt634_label.json)).

| Field | Correct answer (label) | Model answer | Exact match | Overall match |
|---|---|---|:---:|:---:|
| company | UROKO JAPANESE CUISINE SDN BHD | UROKO JAPANESE CUISINE SDN BHD | ✅ | ✅ |
| date | 20/03/2018 | 20/03/2018 | ✅ | ✅ |
| address | 22A-1, JALAN 17/54, SECTION 17, 46400 PETALING JAYA, SELANGOR | 22A-1, JALAN 17/54, SECTION 17, 46400 PETALING JAYA, SELANGOR**.** | ❌ extra full stop | ✅ |
| tax_number | 001126838272 | 001126838272 | ✅ | ✅ |
| total | 53.00 | 53.00 | ✅ | ✅ |
| tax_amount | 3.00 | 3.00 | ✅ | ✅ |
| service_charge | 4.00 | 4.00 | ✅ | ✅ |

| Line item | Quantity | Unit price | Amount | Correct? |
|---|:---:|:---:|:---:|:---:|
| KO NABE INANIWA UDON | 1 | 24.00 | 24.00 | ✅ |
| GREEN TEA | 1 | 1.00 | 1.00 | ✅ |
| GYOZA 5PCS | 1 | 15.00 | 15.00 | ✅ |
| GARLIC CHAHAN | 1 | (none) | 6.00 | ✅ |

**This receipt's scores:**

| Measure | Score | Why |
|---|---|---|
| Overall accuracy | **7 / 7 = 100%** | Every field is right once spaces and punctuation are ignored |
| Exact accuracy | 6 / 7 = 85.7% | The address has one extra full stop, copied from the printed "SELANGOR." |
| Line items | 4 / 4 correct, precision 100%, recall 100% | Every item, quantity, price and amount matches, with no extra items |
| All 8 fields right (strict) | ❌ No | This strictest measure uses exact matching, so the full stop counts against it |
| Valid JSON | ✅ Yes | |
| Time, size, memory | 22.5 s, 670 tokens in (instruction + image), 275 tokens out, 6.35 GB peak | |

This one example shows why the project reports more than one accuracy number. A full stop is a real difference in the text, but for most uses the answer is correct. So the **overall** rule, which ignores spaces and punctuation, is the headline number. The **exact** rule is reported next to it.

---

## 2. All evaluation scores

All numbers below are from the **final test**. It ran **once**, on **370 receipts** that were never used for training or for choosing settings. The raw numbers are in [`results/test_final/`](results/test_final/).

### 2.1 Headline numbers

| Measure | Score | What it means |
|---|---|---|
| **Overall accuracy** | **96.22%** | Out of every 100 single-value fields (company, date, address, tax number, total, tax, service charge), about 96 are right. Spaces and punctuation are ignored, but every letter and digit must match. **This is the headline number.** |
| Exact accuracy | 92.47% | The same, but every comma and full stop must match too |
| 95%-similar accuracy | 97.45% | The same, but text that is at least 95% similar counts as right (forgives 1 or 2 misread letters in a long address) |
| Valid JSON | 99.73% | 369 of 370 answers were well-formed JSON with the 8 fields |
| Line-item precision | 83.53% | Of the items the model listed, the share that were fully right (name, quantity, unit price and amount) |
| Line-item recall | 83.30% | Of the items printed on the receipts, the share the model got fully right |
| Line-item F1 | 83.42% | One number combining precision and recall |
| Receipts with every line item right | 75.95% | The whole item list is right, with nothing missing and nothing extra |
| Receipts with all 8 fields right (strict) | 44.32% | Every field exact, including punctuation, and every line item right. A very strict measure |
| Average wrong fields per receipt | 0.77 | Out of 8 fields, under the exact rule |

**How certain is 96.22%?** Resampling the 370 receipts 20,000 times (a bootstrap) gives a 95% range of **95.29% to 97.07%** for overall accuracy, and 91.39% to 93.47% for exact accuracy. Both ranges are above the 90% target.

### 2.2 Accuracy for each field

| Field | Overall | Exact | 95% similar | Label empty → model also empty | Model made up a value | Model missed a value |
|---|---:|---:|---:|---:|---:|---:|
| company | 95.14% | 92.43% | 96.22% | – | 0 | 0 |
| date | 98.92% | 98.92% | 98.92% | – | 0 | 0 |
| address | 87.84% | 64.32% | 95.14% | – | 0 | 0 |
| tax_number | 94.59% | 94.59% | 94.86% | 15 of 15 | 0 | 0 |
| total | 98.65% | 98.65% | 98.65% | – | 0 | 0 |
| tax_amount | 98.92% | 98.92% | 98.92% | 15 of 15 | 0 | 0 |
| service_charge | 99.46% | 99.46% | 99.46% | 352 of 353 | 0 | 1 |
| line_items (whole list right) | 75.95% | 75.95% | 75.95% | – | 0 | 1 |

- **The model never made up a value.** Whenever a field was empty in the label, the model left it empty too. The one exception in the table is receipt81, whose answer was not valid JSON, so it counts as wrong everywhere.
- **It left out a real value only twice:** one service charge and one line-item list.
- **Address is the weakest field.** Most exact-rule mistakes are a comma or a space, which is why exact (64%) and overall (88%) differ so much there.

### 2.3 Line items in detail

When the model's item is paired with the correct item, how often is each part right?

| Part of the line item | Accuracy |
|---|---:|
| Description (item name, at least 95% similar) | 91.27% |
| Quantity | 98.97% |
| Unit price | 94.46% |
| Amount | 96.62% |

### 2.4 Mistakes per receipt

```mermaid
pie showData
    title Test receipts by number of wrong fields, out of 7 (overall rule)
    "No mistakes" : 289
    "1 wrong field" : 69
    "2 wrong fields" : 11
    "Invalid JSON, all wrong" : 1
```

- **289 of 370 receipts (78.1%)** have all 7 single-value fields right.
- **The one invalid answer (receipt81):** the model left out one item's amount and broke the JSON, so it counts as wrong on every field.

### 2.5 How each step improved the model

Every choice was made on **dev100**: 100 training receipts that were held back from fine-tuning and used as a practice exam. The test set was used only once, at the very end.

```mermaid
xychart-beta
    title "Overall accuracy at each step (%)"
    x-axis ["1 Base model", "2 Better prompt", "3 Fine-tuned, epoch 1", "4 Fine-tuned, epoch 2", "5 Final test"]
    y-axis "Overall accuracy (%)" 85 --> 100
    bar [91.00, 91.86, 96.14, 97.29, 96.22]
```

| Run | Receipts | Setup | Valid JSON | Overall | Exact | 95% similar | Line-item F1 | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| train_baseline | train, 600 | base model, prompt v1, no cleanup | 99.83% | 90.02% | 86.64% | 92.07% | 36.11% | 22 s per receipt |
| train_baseline, dev100 only | train, 100 | same outputs, scored on dev100 | 100% | 91.00% | 87.57% | 93.43% | 31.00% | step 1 in the chart |
| dev100_prompt_v2 | train, 100 | base model, prompt v2, cleanup | 100% | 91.86% | 87.86% | 94.43% | 47.99% | best without fine-tuning |
| dev100_lora_v1_ep1 | train, 100 | fine-tuned (epoch 1), cleanup | 100% | 96.14% | 92.43% | 97.14% | 80.14% | |
| dev100_lora_v1_ep2 | train, 100 | fine-tuned (epoch 2), cleanup | 100% | **97.29%** | 94.14% | 98.14% | 84.98% | best on every measure, **chosen** |
| **test_final** | **test, 370** | fine-tuned (epoch 2), cleanup | 99.73% | **96.22%** | 92.47% | 97.45% | 83.42% | **final result**, run once |

Fine-tuning mattered most for line items: **line-item F1 went from 48% to 85%** on dev100.

| Field (dev100, overall rule) | Better prompt, no fine-tuning | Fine-tuned (epoch 2) |
|---|---:|---:|
| company | 86% | 98% |
| date | 97% | 98% |
| address | 83% | 94% |
| tax_number | 87% | 95% |
| total | 93% | 99% |
| tax_amount | 97% | 98% |
| service_charge | 100% | 99% |

> A note on `train_baseline`: its saved scores were computed before a second label check on 2026-11-03, which corrected 10 train labels. With the corrected labels it scores 89.98% instead of 90.02%. The dev100 and test scores do not change.

---

## 3. How it works

### 3.1 The data and how it is split

```mermaid
flowchart TD
    A["970 receipts from SROIE<br/>Malaysian shops, mostly scanned<br/>every label checked by hand against its image"] --> B["Train: 600 receipts"]
    A --> C["Test: 370 receipts<br/>🔒 locked away until the very end"]
    B --> D["Fine-tuning set: 498<br/>the model learns from these"]
    B --> E["dev100: 100<br/>practice exam to compare versions"]
    B --> F["2 left out<br/>near-copies of test receipts"]
```

Keeping the test receipts locked away means the final score shows how the model does on receipts it has truly never seen.

### 3.2 The five steps of the project

```mermaid
flowchart LR
    S1["1️⃣ Run the base model<br/>with a long instruction"] --> S2["2️⃣ Improve the instruction<br/>and add a cleanup step"]
    S2 --> S3["3️⃣ Fine-tune with LoRA<br/>2 passes over 498 receipts"]
    S3 --> S4["4️⃣ Pick the better epoch<br/>on dev100"]
    S4 --> S5["5️⃣ Final test<br/>once, on 370 receipts"]
```

### 3.3 What happens to one image

This is what [`src/run_model.py`](src/run_model.py) does for every receipt:

```mermaid
flowchart TD
    A["Receipt image"] --> B["Prepare the image<br/>turn upright, convert to RGB,<br/>shrink to at most ~1 megapixel"]
    P["Short instruction<br/>src/prompt_ft.txt"] --> C
    B --> C["Qwen3-VL-4B, 8-bit<br/>+ fine-tuned LoRA adapter<br/>greedy decoding, repeatable"]
    C --> D["Raw text answer<br/>saved in raw/"]
    D --> E{"Is it valid JSON<br/>with all 8 fields?"}
    E -- Yes --> F["Cleanup<br/>remove 'RM', tax letters,<br/>'GST REG #' and similar"]
    F --> G["✅ receiptN.json"]
    E -- No --> H["❌ No JSON file<br/>counted as wrong on every field"]
```

### 3.4 Fine-tuning with LoRA

Training the whole model would need far more memory than a laptop has. **LoRA** keeps the original model frozen and trains a small add-on, called an **adapter**, instead. The adapter has 33 million numbers, which is only 0.74% of the model's size.

```mermaid
flowchart LR
    subgraph Frozen["Original Qwen3-VL-4B: frozen, never changed"]
        V["Vision part<br/>reads the image"] --> L["Language part<br/>36 layers, writes the answer"]
    end
    T["498 receipts + their<br/>correct JSON answers"] --> A["LoRA adapter<br/>33 million trainable numbers"]
    A -. "small corrections<br/>added to every layer" .-> L
```

Training took about 7 hours on the MacBook Air: 2 epochs (full passes over the 498 receipts), 250 training steps. The loss is how wrong the model's answers still are, so lower is better. It fell steadily:

```mermaid
xychart-beta
    title "Training loss, averaged over every 25 steps"
    x-axis "Training step" [25, 50, 75, 100, 125, 150, 175, 200, 225, 250]
    y-axis "Loss" 0 --> 0.08
    line [0.0732, 0.0331, 0.0364, 0.0295, 0.0308, 0.0119, 0.0096, 0.0099, 0.0099, 0.0086]
```

The loss on dev100, which was never trained on, was 0.0224 after epoch 1 and 0.0181 after epoch 2. The full log is in [`models/lora_v1/train_log.csv`](models/lora_v1/train_log.csv).

### 3.5 How answers are scored

This is what [`src/evaluate.py`](src/evaluate.py) does:

```mermaid
flowchart TD
    A["Model answer, JSON"] --> C["Compare field by field"]
    B["Correct answer, label"] --> C
    C --> D["7 single-value fields<br/>company, date, address, tax number,<br/>total, tax amount, service charge"]
    C --> E["Line items<br/>pair each correct item with<br/>the most similar predicted item"]
    D --> F["Overall accuracy<br/>ignores spaces and punctuation"]
    D --> G["Exact accuracy<br/>punctuation counts"]
    D --> H["95%-similar accuracy<br/>forgives 1 or 2 misread letters"]
    E --> I["Precision, recall, F1<br/>and receipts with every item right"]
```

Some fair-comparison rules:
- Amounts are compared as numbers ("9.000" = "9.00").
- Dates are compared as dates ("11/05/2018" = "11 MAY 2018").
- An empty field only matches an empty field.

The full rules are in the [technical reference](docs/technical_reference.md#scoring-rules).

---

## 4. Project structure

```
receipt-extraction-qwen3-vl/
├── README.md                    you are here
├── requirements.txt             exact Python package versions
├── src/                         all the code
│   ├── run_model.py             image  ──► model ──► JSON  (one file per receipt)
│   ├── evaluate.py              JSON vs label ──► scores
│   ├── make_finetune_data.py    builds the training examples
│   ├── finetune.py              LoRA fine-tuning on the Mac
│   ├── check_labels.py          automatic checks that flag suspicious labels
│   ├── prompt_v1.txt            first instruction (base model)
│   ├── prompt_v2.txt            improved instruction (base model)
│   ├── prompt_ft.txt            one-line instruction for the fine-tuned model
│   ├── prompt_ft_india.txt      experimental instruction for Indian receipts (not scored)
│   └── dev100.txt               names of the 100 practice-exam receipts
├── examples/                    one full test receipt: image, label, model output
├── results/                     every score of every run
│   ├── test_final/              ◄── the final result
│   ├── dev100_lora_v1_ep2/
│   ├── dev100_lora_v1_ep1/
│   ├── dev100_prompt_v2/
│   └── train_baseline/
├── models/
│   ├── download_retry.sh        downloads the official model weights
│   └── lora_v1/                 training log and settings (the adapter itself is not on GitHub)
├── metadata/                    label corrections log, labelling rules, mapping to SROIE files
└── docs/                        the whole project explained step by step in simple language
```

Each `results/<run>/` folder has the same five files:

| File | What it holds |
|---|---|
| `summary.csv` | all headline numbers of the run |
| `per_field.csv` | accuracy for each field |
| `per_receipt.csv` | for every receipt and field: the label, the model's answer, and whether they match |
| `errors.csv` | only the mistakes, which are easy to review |
| `line_items.csv` | for every receipt: label items, predicted items and correct items |

**Not on GitHub** (see [`.gitignore`](.gitignore)):
- the receipt images and labels (`train/`, `test/`);
- the per-receipt model answers (`outputs/`);
- the training examples (`finetune/`);
- the model weights and the fine-tuned adapter and its checkpoints (`models/`).

They are too large for git: the model alone is 4.8 GB, and each adapter checkpoint is 132 MB, over GitHub's 100 MB file limit. The dataset files are also left out because the dataset's terms of use are not confirmed (see [Dataset](#6-dataset)).

---

## 5. Setup and usage

### What you need

- An **Apple Silicon Mac** (M1 or newer). The model runs on [MLX](https://github.com/ml-explore/mlx), which uses the fast GPU only on Apple Silicon.
- **16 GB** of memory for fine-tuning; running the model needs about 7 GB.
- About **20 GB** of free disk space.
- **Python 3.13**.

On Linux the packages install and the scoring works, but the model runs on the CPU only and is far too slow to use. See [08_replicate_and_use.md](docs/08_replicate_and_use.md).

### Install

```bash
git clone https://github.com/mohit6603/receipt-extraction-qwen3-vl.git
cd receipt-extraction-qwen3-vl
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Get the model

```bash
# 1. Download the official weights from Hugging Face (8.3 GB)
.venv/bin/hf download Qwen/Qwen3-VL-4B-Instruct --local-dir models/Qwen3-VL-4B-Instruct
#    (bash models/download_retry.sh does the same, and retries until the files are complete)

# 2. Convert to 8-bit MLX format (4.8 GB), which every run uses
.venv/bin/mlx_vlm.convert --hf-path models/Qwen3-VL-4B-Instruct --mlx-path models/Qwen3-VL-4B-Instruct-8bit -q --q-bits 8

# 3. Check the files
shasum -a 256 models/Qwen3-VL-4B-Instruct/model-0000*-of-00002.safetensors
shasum -a 256 models/Qwen3-VL-4B-Instruct-8bit/model.safetensors
```

Expected checksums. If the 8-bit checksum differs, the conversion is not identical and a few answers may differ slightly.

| File | sha256 |
|---|---|
| `Qwen3-VL-4B-Instruct/model-00001-of-00002.safetensors` | `30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9` |
| `Qwen3-VL-4B-Instruct/model-00002-of-00002.safetensors` | `046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6` |
| `Qwen3-VL-4B-Instruct-8bit/model.safetensors` | `b3d9193e10e795bc09572ddbf779c3cdb9e1d7e6c42556f5e15d0d048bf4e55f` |

**The fine-tuned adapter** (`models/lora_v1/epoch2/`) is not on GitHub. Either copy it from the original Mac, or retrain it with the commands in the [technical reference](docs/technical_reference.md#fine-tuning-then-scoring-each-epoch-on-dev100), which takes about 7 hours.

### Run it on your own receipts

Put your receipt images (JPG, PNG, WEBP, BMP or TIFF) in a folder, then:

```bash
.venv/bin/python src/run_model.py --images-dir ~/Desktop/my_receipts --run my_receipts \
    --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
```

You get one JSON file per image in `outputs/my_receipts/`, with the same name as the image.

### Reproduce the final score

This needs the `test/` folder from the original Mac:

```bash
.venv/bin/python src/run_model.py --split test --run test_final_check --adapter models/lora_v1/epoch2 --prompt-file src/prompt_ft.txt
.venv/bin/python src/evaluate.py --split test --run test_final_check
```

Then compare `results/test_final_check/summary.csv` with `results/test_final/summary.csv`.

Every command and option used in the project is listed in the [technical reference](docs/technical_reference.md#running-the-scripts).

---

## 6. Dataset

- **Source:** the receipts come from **SROIE**, the public ICDAR 2019 receipt benchmark: 970 Malaysian shop and restaurant receipts, mostly scanned. One sample is in [`examples/`](examples/).
- **Labels corrected by hand:** all 970 labels were checked against their images, and 437 receipts were corrected. A second, tool-assisted check corrected 10 more train labels. Every change, with the old value, the new value and the reason, is in [`metadata/label_fix_log.csv`](metadata/label_fix_log.csv). The labelling rules are in [`metadata/label_fix_summary.md`](metadata/label_fix_summary.md).
- **Mapping to the original files:** [`metadata/image_mapping.csv`](metadata/image_mapping.csv) gives the original SROIE file name of every receipt, and [`metadata/split_mapping.csv`](metadata/split_mapping.csv) gives its train or test assignment.
- **Not included here:** the images and labels are not in this repository. The terms of use of SROIE have not been confirmed, so check them before using the data or the fine-tuned adapter beyond internal evaluation.

---

## 7. Known limitations

- **Only one kind of receipt has been measured.** The test receipts come from the same collection as the training receipts: Malaysian, mostly scanned, with 12-digit GST numbers. Accuracy on other receipts has not been measured. That includes other countries, phone photos, handwriting and other languages. The model still returns JSON for those, but expect lower accuracy, especially for tax numbers and line items. Before quoting a number for a new kind of receipt, label 30 to 50 of them and score them.
- **Address is the weakest field:** 87.84% overall, and 64.32% exact.
- **Line items are harder than single fields:** 75.95% of test receipts have every item right.
- **Apple Silicon only, for now.** Running the model at a useful speed on other machines would need a PyTorch version, which is not part of this project yet.

---

## 8. Learn more

The [`docs/`](docs/) folder explains the whole project in simple words, with no machine-learning background needed:

| # | Chapter |
|---|---|
| 0 | [Start here](docs/00_START_HERE.md) |
| 1 | [The problem and the data](docs/01_problem_and_data.md) |
| 2 | [How the model works](docs/02_how_the_model_works.md) |
| 3 | [Step 1: running the model](docs/03_step1_running_the_model.md) |
| 4 | [Step 2: scoring](docs/04_step2_scoring.md) |
| 5 | [Step 3: better prompts](docs/05_step3_better_prompts.md) |
| 6 | [Step 4: fine-tuning](docs/06_step4_fine_tuning.md) |
| 7 | [Step 5: final test and results](docs/07_step5_final_test_and_results.md) |
| 8 | [Replicate and use](docs/08_replicate_and_use.md) |
| 9 | [Glossary](docs/09_glossary.md) |
| 10 | [Questions your manager may ask](docs/10_questions_your_manager_may_ask.md) |
| – | [Technical reference](docs/technical_reference.md): every command, setting and scoring rule |
