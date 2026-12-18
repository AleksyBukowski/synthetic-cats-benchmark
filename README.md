# Synthetic Training Images for an Underrepresented Cat Breed

**Author:** Aleksy Bukowski, album number: 502831

Project for the course
[Synthetic Data Generation with Diffusion Models](https://patrykbart.github.io/teaching/synthetic-data-generation-with-diffusion-models/),
built on the course starter repository.

> **Question:** Can images generated with diffusion models improve recognition of
> an underrepresented class in an image classifier? Here: Egyptian Mau, with 15
> training photos against 70 for each of the other seven cat breeds.
>
> **Answer:** not beyond what oversampling and ordinary augmentation already
> give. The best synthetic methods reach 0.740–0.747 Egyptian Mau test recall
> against 0.727 for augmentation, a difference smaller than one test photo, and
> I recommend augmentation for this task.

## Where to find what

| File | What it holds |
| --- | --- |
| [`REPORT.md`](REPORT.md) ([PDF](REPORT.pdf)) | the technical report (four pages): question, methods, results, recommendation |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | the experiment log: one section per meeting with every setting, command, table, plot, choice and test result |
| [`meetings/meeting1.ipynb`](meetings/meeting1.ipynb) … [`meeting5.ipynb`](meetings/meeting5.ipynb) | the analysis of each meeting; they rebuild every table and plot in `evidence/` |
| [`evidence/`](evidence/) | tables (CSV) and plots used in the log and the report |
| [`pools/`](pools/) | every generated pool: `manifest.jsonl` (one line per attempt with its seed and settings), `pool.json` and `contact-sheet.jpg` |
| [`runs/`](runs/) | every training run: `results.json` (validation), `test-results.json` (chosen runs) and per-seed predictions |
| [`src/synthdata/balance.py`](src/synthdata/balance.py) | my `oversample()` and `augment()`; the rest of `src/` is the course code |

## Reproducing the results

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the
repository and run:

```bash
uv sync --locked      # Python 3.12 environment from uv.lock (PyTorch with CUDA 12.8)
uv run synth-data     # downloads Oxford-IIIT Pet (about 800 MB) into data/ and checks the split
uv run pytest         # checks the course code
```

**Without a GPU (tables and plots only).** The runs, manifests and contact
sheets are committed, so every notebook runs from them without generating or
training anything:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace meetings/meeting5.ipynb
```

(the same for `meeting1` to `meeting4`), or open the notebooks in VS Code with
the `.venv` kernel.

**From scratch (GPU).** Run the command blocks of Meetings 1–4 in
[`EXPERIMENTS.md`](EXPERIMENTS.md), in order: `synth-generate` makes each pool,
`synth-train` trains five seeds on it and `synth-test` tests the chosen runs.
Meeting 5 needs no new runs. Generation and training were done on an RTX 5080
(about 2 minutes per pool of 110 images and about 1 minute per run of five
seeds). Generated images, downloaded data and model weights are not committed;
each manifest records the seed and settings needed to recreate every image.

## The fixed experiment

- **Data:** eight cat breeds of Oxford-IIIT Pet, split in `data/split.csv`: 70
  training photos per breed and 15 for Egyptian Mau; 20 validation and 30 test
  photos per breed.
- **Budget:** every method adds exactly 55 Egyptian Mau training examples.
- **Classifier:** EfficientNet-B0 pretrained on ImageNet, fine-tuned for 8
  epochs, seeds 0–4.
- **Metrics:** Egyptian Mau recall and macro-F1 over all eight breeds.
- **Rule:** every choice is made on the validation photos and written down
  before testing; only the chosen runs are tested.

## Commands

| Command | What it does |
| --- | --- |
| `uv run synth-train --name NAME --method METHOD` | trains 5 seeds, saves `runs/NAME/` |
| `uv run synth-generate --name NAME --prompt PROMPT [options]` | makes a pool of images in `pools/NAME/` |
| `uv run synth-test --run NAME` | evaluates the saved models of a run on the test photos |

`--method` is `real`, `oversample`, `augment`, or `synthetic` with `--pool NAME`.
Run any command with `--help` for all options.
