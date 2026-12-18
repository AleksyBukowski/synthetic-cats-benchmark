# Synthetic Training Images for an Underrepresented Cat Breed: Do They Beat Oversampling and Augmentation?

*Technical report — Synthetic Data Generation with Diffusion Models. Repository:
github.com/AleksyBukowski/synthetic-cats-benchmark; details, commands and every intermediate result in `EXPERIMENTS.md`
and `meetings/meeting1–5.ipynb`.*

## Abstract

A classifier for eight cat breeds sees 70 training photos of every breed but only 15 of Egyptian Mau. I compared
two classical ways of adding 55 Egyptian Mau training examples, oversampling and augmentation, with five ways of
generating them with Stable Diffusion 1.5: text-to-image, img2img and IP-Adapter from the training photos, and
inpainting and outpainting of the training photos. Every method kept everything else fixed and was chosen on the
validation photos and tested once. On the test photos, the best synthetic methods reach 0.740–0.747 Egyptian Mau
recall against 0.727 for augmentation and 0.700 for oversampling. The differences are smaller than one test photo, and
95 % intervals from resampling the test photos all contain zero. Outpainting is worse than both baselines. Synthetic
data did not lower macro-F1, and the generated cats confused fewer Bengals with Egyptian Mau. It cost a GPU, model
downloads, a sweep of several pools per method and 29–44 % visibly failed images. **I recommend rejecting synthetic
data for this task as it stands and using augmentation**, which achieves the same recall for free.

## 1. Question and fixed protocol

*Can images made by diffusion models improve recognition of Egyptian Mau, an underrepresented breed, beyond
oversampling and ordinary augmentation, without harming the other seven breeds?*

The course repository fixes the experiment for everyone:

- **Data:** eight cat breeds of Oxford-IIIT Pet, one fixed split. Training has 70 photos per breed and 15 for
  Egyptian Mau; validation 20 and test 30 per breed.
- **Budget:** every method adds exactly 55 Egyptian Mau examples, so the class reaches 70.
- **Classifier:** EfficientNet-B0 (ImageNet weights), fine-tuned for 8 epochs, five seeds (0–4) per run.
- **Metrics:** Egyptian Mau recall (main), macro-F1 over all eight breeds (to catch harm to the others).
- **Decision rule:** all choices are made on validation and written down before testing. Only the chosen runs are
  tested, once, and a test result never changes a choice.

With 20 validation and 30 test photos of Egyptian Mau, one photo is worth 0.05 and 0.033 recall. This resolution is
the main limit of every comparison below.

## 2. Methods

| Meeting | Method | What was varied (5 seeds per pool) | Run chosen on validation |
|---|---|---|---|
| 1 | oversampling: repeat the 15 photos as evenly as possible | — | `m1-oversample` |
| 1 | augmentation: random crop, flip, ±15° rotation, colour jitter | moderate vs strong transforms | `m1-augment` (moderate) |
| 2 | text-to-image, SD 1.5 | guidance 2 / 7.5 / 15, steps 5 / 10 / 30, 1 vs 4 prompts | 4 varied prompts |
| 3 | img2img from the training photos | strength 0.3 / 0.5 / 0.7 / 0.9 | strength 0.7 |
| 3 | IP-Adapter from the training photos | scale 0.3 / 0.5 / 0.7 / 1.0 | scale 0.3 |
| 4 | inpainting: real cat kept, background repainted | 1 vs 4 background scenes | 1 scene (sofa) |
| 4 | outpainting: photo shrunk, surroundings painted | scale 1.25 / 1.5 / 2.0 | scale 1.25 |

Each pool has 110 images, and each training seed draws a different 55. The base prompt was *"a photo of an Egyptian
Mau cat, silver coat with random dark spots, green eyes, at home"*. It names the breed's spotted (not striped) coat
and asks for an ordinary pet photo. In total 19 pools (2,090 generation attempts) and 23 training runs were made.

## 3. What the generated images look like

Each meeting's contact sheets were inspected and the failures named:

- **Text-to-image:** about a third of the base pool has a **striped tabby coat** instead of spots. Others have
  leopard-like blotches, impossible anatomy, or exaggerated ears and neon eyes. Low guidance gave realistic but
  **generic tabbies** (and watermark-like text). High guidance exaggerated every feature. Single-prompt pools
  repeated the same head close-up.
- **img2img:** at strength 0.3 the images are **near copies**, including a **photographer's signature**. At 0.7–0.9
  the cat is redrawn in Stable Diffusion's style. **IP-Adapter** at high scales copied the photos' **studio style**
  (backdrops, lighting) and degraded into over-sharpened textures.
- **Inpainting:** the cat's pixels are **exactly identical** to the training photo (measured difference 0 inside the
  outline). Failures are the **coat pattern spreading into the background** (leopard-print sofas) and **extra cat
  bodies**. **Outpainting** often turns a cat-show photo into a **picture inside a frame**.
- **Safety checker:** it blocked 15 of 2,090 attempts (0.7 %). They are kept in the manifests.

## 4. Results

**Validation.** Every synthetic pool except outpainting scored above oversampling (0.67). Most were at or above
augmentation (0.73): text-to-image 0.76–0.81, img2img 0.74–0.80 (rising with strength), IP-Adapter 0.71–0.75 (best at
the weakest scale), inpainting 0.72, outpainting 0.62–0.65. Generation settings changed the images much more than the
classifier: within Meeting 2 all six pools were within one validation photo of each other.

**Test** (5 seeds; differences as mean, seed range, and 95 % paired bootstrap over the 30 test photos):

| Method | Egyptian Mau recall, mean (range) | Macro-F1 | vs oversampling | vs augmentation |
|---|---|---|---|---|
| imbalanced (no added data) | 0.507 (0.433–0.633) | 0.857 | | |
| oversampling | 0.700 (0.667–0.733) | 0.880 | | −0.027 (−0.093, +0.020) |
| augmentation | 0.727 (0.700–0.733) | 0.884 | +0.027 (−0.020, +0.093) | |
| text-to-image (M2) | 0.727 (0.700–0.733) | 0.887 | +0.027 (−0.027, +0.087) | +0.000 (−0.073, +0.073) |
| img2img 0.7 (M3) | 0.740 (0.700–0.767) | 0.885 | +0.040 (−0.027, +0.113) | +0.013 (−0.040, +0.067) |
| IP-Adapter 0.3 (M3) | 0.747 (0.700–0.767) | 0.889 | +0.047 (−0.027, +0.127) | +0.020 (−0.053, +0.087) |
| inpainting (M4) | 0.747 (0.733–0.767) | 0.889 | +0.047 (0.000, +0.100) | +0.020 (−0.013, +0.060) |
| outpainting 1.25 (M4) | 0.667 (0.600–0.700) | 0.875 | −0.033 (−0.087, +0.007) | −0.060 (−0.140, +0.007) |

![Differences from the baselines on the test photos](evidence/final-differences.png)

All methods that add images clearly beat the imbalanced data. **No synthetic method is demonstrably better than
augmentation:** the best gain is +0.020, less than one test photo, and every interval contains zero. Against
oversampling the synthetic methods gain +0.027 to +0.047, the same advantage augmentation has, and this is not
confirmed either. Outpainting is below both baselines. Macro-F1 never drops. One difference is consistent on both
splits: the generated cats of Meetings 2–3 called **0–3 of 150 Bengal test photos** Egyptian Mau, against **7** with
augmentation and inpainting (4–5 vs 12–13 of 100 on validation). Bengal is the breed Egyptian Mau is most often
confused with.

## 5. Discussion

**Did the validation ranking hold?** Partly (Spearman 0.67). The three baselines, which were not selected from
several candidates, had almost identical validation and test values (0.49 → 0.51, 0.67 → 0.70, 0.73 → 0.73). The runs
picked as the best of several pools dropped: the Meeting 2 pool (best of 6) from 0.79 to 0.73, and img2img 0.7 (best
of 4) from 0.80 to 0.74. This is the expected selection effect. With 20 validation photos, the best of six pools is
partly the luckiest, and its validation score overestimates it. Inpainting, chosen from two nearly equal pools, did
not drop.

![From validation to test](evidence/final-val-vs-test.png)

**Five course questions.**
1. *Does a synthetic method beat the baselines on test?* No, not demonstrably (section 4).
2. *Which Meeting 2 setting mattered most?* Guidance. It changed the images most and was the only setting that
   changed the classifier's behaviour: at guidance 2 it called many more Bengals Egyptian Mau (Bengal recall 0.74
   instead of 0.82–0.84), and guidance 15 gave the lowest recall. Steps (DPM converges by 10 steps) and prompt
   variety changed nothing measurable.
3. *How close to the real photos should synthetic images be?* Not very close. Near copies scored like augmentation,
   which they resemble, and even copied a signature. Images that keep only the rough layout and redraw the cat
   (img2img 0.7–0.9), or are only weakly steered by the photo (IP-Adapter 0.3), worked best. What helps is the
   breed's appearance, not the photo's pose, background or style.
4. *New cats or new backgrounds?* New framing does not help. Validation favoured new cats over new backgrounds (0.80
   vs 0.72). On test, inpainting equals the best new-cat run (0.747), so the data cannot decide. A shortcut check
   found no sign that the single-sofa inpainting pool taught "sofa → Egyptian Mau": all false positives were
   grey-spotted Bengals, none on a sofa.
5. *Cost?* Oversampling and augmentation cost only training (≈1 min for five seeds). One synthetic pool takes
   83–126 s on an RTX 5080 (≈1 s per image), 3.2–4.4 GB of GPU memory and a 3–6 GB model download. Finding a usable
   setting took 5–8 pools per meeting (≈34 min of generation in total). Safety-blocked attempts were 0–3.6 % per
   chosen pool, but visibly failed images 29–44 % (counted over all 110 attempts of each chosen pool: text-to-image
   44 %, outpainting 41 %, img2img, IP-Adapter and inpainting 29–31 %; every failed image is listed in
   `evidence/final-visible-failures.csv`).

## 6. Recommendation and limitations

| Layer | Evidence |
|---|---|
| Result | Best synthetic runs: +0.013 to +0.020 Egyptian Mau recall over augmentation, +0.040 to +0.047 over oversampling. |
| Uncertainty | Gain over augmentation: −0.033 to +0.067 seed by seed, about −0.05 to +0.09 when resampling the test photos. The validation lead shrank on test. |
| Trade-off | Macro-F1 did not drop; fewer Bengals called Egyptian Mau; GPU time, downloads, a sweep per method and 29–44 % failed images. |
| Decision | **Reject for this task as it stands, and use augmentation.** Revisit only with an evaluation that can resolve one- or two-photo differences. |

This is a null result for the main question, not a negative one: synthetic data never hurt, but it never measurably
helped beyond free augmentation. **Limitations:** 20/30 Egyptian Mau photos per split; five seeds share one test set;
one classifier and one generator family (Stable Diffusion 1.5); visible failures judged by eye (one definition for all pools); a
fixed budget of 55 (more synthetic images were not tried, by design).

## Reproducibility

`uv sync --locked`, `uv run synth-data`, then the command blocks of Meetings 1–4 in `EXPERIMENTS.md`. All runs
(`runs/*/results.json`, `test-results.json`), pool manifests and contact sheets are committed. The five notebooks
rebuild every table and figure without a GPU. Generated images and model weights stay local, and each manifest
records the seed and settings needed to recreate every image.
