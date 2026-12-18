# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?
- **Full analysis:** [`meetings/meeting1.ipynb`](meetings/meeting1.ipynb) (all
  tables, plots and checks below are made there).
- **How `oversample()` works:** 55 = 3 × 15 + 10, so every one of the 15 Egyptian
  Mau training photos is repeated 3 times and 10 photos chosen at random with the
  seeded `rng` get a 4th copy; the list is then shuffled. This is the most even
  split possible (no photo is used more than once more than another).
  **Check:** for seeds 0–4 the result always has 55 names, all from the 15
  training photos, all 15 used (5 × 3 times, 10 × 4 times), and the same seed
  gives the same list; the `added` lists in `runs/m1-oversample/seed-*/run.json`
  show the same counts.
- **How `augment()` works, and why these transforms:** a random rotation (± 15°),
  a random crop of 50–100 % of the area resized back to the original size, a
  horizontal flip and a colour jitter (brightness, contrast, saturation 0.3, hue
  0.05). Every training image also gets `train.py`'s light transform (crop of
  75–100 %, flip, small jitter) afterwards, so `augment()` adds clearly stronger
  changes on top of it, while keeping the whole cat and its spotted coat
  recognisable. **Check:** the output is a PIL image of the same size, and a grid
  of augmented copies ([`evidence/m1-augment-variants.png`](evidence/m1-augment-variants.png))
  shows that the cat stays recognisable. Examples of both methods:
  [`evidence/m1-examples.png`](evidence/m1-examples.png).
- **Variant tried:** a **strong** `augment()` (rotation ± 30°, crop 25–100 %,
  jitter 0.5 / hue 0.15, greyscale 20 % of the time), selected with
  `SYNTH_AUGMENT=strong` and trained as `m1-augment-strong`. Its copies are more
  varied, but some show only a patch of fur without the head, or are grey.
- **Commands:**

  ```bash
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment --tag augment=moderate
  SYNTH_AUGMENT=strong uv run synth-train --name m1-augment-strong --method augment --tag augment=strong
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  ```

- **Results on validation** (20 photos per breed; one Egyptian Mau photo = 0.05):

  | Seed | real: Mau recall | oversample | augment | augment-strong | real: macro-F1 | oversample | augment | augment-strong |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 0.45 | 0.65 | 0.70 | 0.75 | 0.861 | 0.885 | 0.886 | 0.879 |
  | 1 | 0.50 | 0.60 | 0.70 | 0.70 | 0.857 | 0.878 | 0.861 | 0.873 |
  | 2 | 0.50 | 0.65 | 0.70 | 0.75 | 0.869 | 0.885 | 0.879 | 0.892 |
  | 3 | 0.40 | 0.75 | 0.85 | 0.85 | 0.840 | 0.912 | 0.905 | 0.893 |
  | 4 | 0.60 | 0.70 | 0.70 | 0.80 | 0.859 | 0.911 | 0.898 | 0.906 |
  | **mean** | **0.49** | **0.67** | **0.73** | **0.77** | **0.857** | **0.894** | **0.886** | **0.889** |
  | std | 0.074 | 0.057 | 0.067 | 0.057 | 0.010 | 0.016 | 0.017 | 0.013 |

  ![Validation results, every seed](evidence/m1-validation.png)

- **What I see:** with only 15 training photos the classifier recognises about
  half of the Egyptian Mau photos (0.49, seeds 0.40–0.60), while the other breeds
  are at 0.85–1.00; most of its misses are **Bengal** (26 of 51), then Russian
  Blue and Abyssinian. **Oversampling** raises Mau recall to 0.67 and macro-F1
  from 0.857 to 0.894; every oversampling seed is at or above the best imbalanced
  seed, so this is more than seed noise. **Augmentation** reaches 0.73 (macro-F1
  0.886); it is 0.06 above oversampling, about one validation photo, but the seed
  ranges overlap (0.60–0.75 vs 0.70–0.85), so the two are not clearly different.
  The gain partly costs Bengal, mostly with augmentation: Bengal photos predicted
  as Egyptian Mau rise from 1 of 100 (real) to 6 (oversampling) and 12
  (augmentation), and Bengal recall drops from 0.85 to 0.83 and 0.75; macro-F1
  still rises. **Effect of the variant:** strong augmentation is 0.04 above
  moderate (0.77 vs 0.73), less than one photo, with the same seed range and the
  same macro-F1 (0.889 vs 0.886), and Bengal recall slightly lower (0.73) — no
  evidence that stronger is better, probably because the copies that lose the
  cat's head or colours carry less information about the breed.
- **Choice (made on validation, before testing):** the **moderate** `augment()` is
  kept, so `m1-augment` is the augmentation baseline. The strong variant
  (`m1-augment-strong`) was 0.04 higher in mean Egyptian Mau recall, less than one
  validation photo, with the same seed range (0.70–0.85), so there is no evidence
  that it is better; and some of its copies no longer show a recognisable cat. The
  three runs tested are `m1-real`, `m1-oversample` and `m1-augment`.
- **Test results of the three baselines** (30 photos per breed; one Egyptian Mau
  photo = 0.033):

  | Seed | real: Mau recall | oversample | augment | real: macro-F1 | oversample | augment |
  |---|---|---|---|---|---|---|
  | 0 | 0.433 | 0.700 | 0.733 | 0.846 | 0.875 | 0.883 |
  | 1 | 0.533 | 0.667 | 0.700 | 0.858 | 0.877 | 0.878 |
  | 2 | 0.500 | 0.733 | 0.733 | 0.865 | 0.891 | 0.882 |
  | 3 | 0.433 | 0.700 | 0.733 | 0.846 | 0.883 | 0.899 |
  | 4 | 0.633 | 0.700 | 0.733 | 0.868 | 0.874 | 0.878 |
  | **mean** | **0.507** | **0.700** | **0.727** | **0.857** | **0.880** | **0.884** |
  | std | 0.083 | 0.024 | 0.015 | 0.010 | 0.007 | 0.009 |

  ![Test results, every seed](evidence/m1-test.png)

  The test photos confirm the validation picture. Imbalanced data gives 0.507
  (13–19 of 30 photos), again mostly missed as Bengal (44 of 74 misses).
  Oversampling (0.700) and augmentation (0.727) are both clearly better, with
  every seed above every imbalanced seed, and macro-F1 rises from 0.857 to 0.880
  and 0.884. Augmentation is ahead of oversampling by 0.027, less than one test
  photo, with overlapping seed ranges, so on test, too, the two are not clearly
  different; the order of the means is the same as on validation. The Bengal cost
  is also there: Bengal photos predicted as Egyptian Mau go from 0 of 150 to 1
  (oversampling) and 7 (augmentation).

## Meeting 2 — Text-to-image generation

- **Full analysis:** [`meetings/meeting2.ipynb`](meetings/meeting2.ipynb).
- **Question:** Which text-to-image generation settings give useful Egyptian Mau
  training images?
- **Setting changed in each pool (one at a time):** the base pool `m2-base` uses
  Stable Diffusion 1.5, one prompt, 30 steps, guidance 7.5, the DPM scheduler and
  seed 1000. Each other pool changes one of these:

  | Pool | Changed | Value (base) |
  |---|---|---|
  | `m2-guidance-2` | guidance | 2 (7.5) |
  | `m2-guidance-15` | guidance | 15 (7.5) |
  | `m2-steps-5` | steps | 5 (30) |
  | `m2-steps-10` | steps | 10 (30) |
  | `m2-prompts-varied` | prompt | 4 varied prompts (1) |

  Base prompt: *a photo of an Egyptian Mau cat, silver coat with random dark
  spots, green eyes, at home*. It names the breed's spotted (not striped) silver
  coat and green eyes, and asks for an ordinary pet photo. The four varied prompts
  keep the breed description but change the scene and pose (lying on a sofa,
  sitting in a garden, walking on the floor, playing with a toy) and use both
  silver and bronze coats.
- **Commands:**

  ```bash
  P="a photo of an Egyptian Mau cat, silver coat with random dark spots, green eyes, at home"
  uv run synth-generate --name m2-base --prompt "$P"
  uv run synth-generate --name m2-guidance-2 --prompt "$P" --guidance 2
  uv run synth-generate --name m2-guidance-15 --prompt "$P" --guidance 15
  uv run synth-generate --name m2-steps-5 --prompt "$P" --steps 5
  uv run synth-generate --name m2-steps-10 --prompt "$P" --steps 10
  uv run synth-generate --name m2-prompts-varied \
    --prompt "a photo of an Egyptian Mau cat lying on a sofa, silver coat with random dark spots, green eyes" \
    --prompt "a photo of an Egyptian Mau cat sitting in a garden, bronze coat with random dark spots, green eyes" \
    --prompt "a full-body photo of an Egyptian Mau cat walking on the floor, silver coat with random dark spots" \
    --prompt "a photo of an Egyptian Mau cat playing with a toy indoors, bronze coat with random dark spots"
  uv run synth-train --name m2-base --method synthetic --pool m2-base --tag changed=base --tag guidance=7.5 --tag steps=30 --tag prompt=single
  uv run synth-train --name m2-guidance-2 --method synthetic --pool m2-guidance-2 --tag changed=guidance --tag guidance=2 --tag steps=30 --tag prompt=single
  uv run synth-train --name m2-guidance-15 --method synthetic --pool m2-guidance-15 --tag changed=guidance --tag guidance=15 --tag steps=30 --tag prompt=single
  uv run synth-train --name m2-steps-5 --method synthetic --pool m2-steps-5 --tag changed=steps --tag guidance=7.5 --tag steps=5 --tag prompt=single
  uv run synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag changed=steps --tag guidance=7.5 --tag steps=10 --tag prompt=single
  uv run synth-train --name m2-prompts-varied --method synthetic --pool m2-prompts-varied --tag changed=prompt --tag guidance=7.5 --tag steps=30 --tag prompt=varied
  uv run synth-test --run m2-prompts-varied
  ```

- **Contact sheets:** [base](pools/m2-base/contact-sheet.jpg),
  [guidance 2](pools/m2-guidance-2/contact-sheet.jpg),
  [guidance 15](pools/m2-guidance-15/contact-sheet.jpg),
  [steps 5](pools/m2-steps-5/contact-sheet.jpg),
  [steps 10](pools/m2-steps-10/contact-sheet.jpg),
  [varied prompts](pools/m2-prompts-varied/contact-sheet.jpg). Every pool has
  110 attempts. One attempt of `m2-guidance-2` was blocked by the safety checker
  and is kept in the manifest (109 usable). Failure types found (image indices on
  the contact sheets):

  | Failure type | Examples |
  |---|---|
  | Stripes instead of spots (a tabby, not an Egyptian Mau) — about a third of the base sheet | base #5, #7, #8, #14, #20–#22 |
  | Wrong spot pattern: large blotches, dense leopard or dalmatian spots | base #1, #3, #19 |
  | Impossible anatomy or artefacts: stretched body, orange blob, two cats merged, cat fused with a toy | base #11, #13; guidance 2 #4; varied #3, #11 |
  | Exaggerated features: huge pink ears, neon-green eyes, thin Oriental head (strongest with guidance 15) | guidance 15 #0, #6, #21 |
  | Generic tabby, not recognisably an Egyptian Mau (guidance 2) | guidance 2 #6, #12, #16, #18 |
  | Text or watermark | guidance 2 #17, #23 |
  | Soft, low-detail images (5 steps) | steps 5 #7, #13, #20 |
  | Repeated framing: front-facing head close-ups, always silver, always indoors | base #4, #5, #14, #16, #17, #20–#22 |
  | Bengal-like cats: bronze coats with rosette-like spots | varied #19, #23 |

  No painting or cartoon images appeared, because the default negative prompt
  works. Examples of each type next to convincing images:

  ![Failure types](evidence/m2-failures.jpg)

  The same seeds under every setting (one row per pool):
  [`evidence/m2-same-seeds.jpg`](evidence/m2-same-seeds.jpg).
- **Results on validation** (mean of 5 seeds, with the seed range; every seed is
  in [`evidence/m2-validation.csv`](evidence/m2-validation.csv)):

  | Run | Mau recall | Macro-F1 | Bengal recall | Bengal → Mau (of 100) |
  |---|---|---|---|---|
  | m1-real | 0.49 (0.40–0.60) | 0.857 | 0.85 | 1 |
  | m1-oversample | 0.67 (0.60–0.75) | 0.894 | 0.83 | 6 |
  | m1-augment | 0.73 (0.70–0.85) | 0.886 | 0.75 | 12 |
  | m2-base | 0.79 (0.75–0.85) | 0.902 | 0.83 | 4 |
  | m2-guidance-2 | 0.81 (0.80–0.85) | 0.894 | 0.74 | 12 |
  | m2-guidance-15 | 0.76 (0.70–0.80) | 0.895 | 0.83 | 5 |
  | m2-steps-5 | 0.80 (0.75–0.85) | 0.901 | 0.82 | 5 |
  | m2-steps-10 | 0.80 (0.75–0.85) | 0.907 | 0.84 | 5 |
  | m2-prompts-varied | 0.79 (0.75–0.90) | 0.902 | 0.84 | 4 |

  ![All pools next to the baselines](evidence/m2-validation.png)

  One plot per comparison: [guidance](evidence/m2-guidance.png),
  [steps](evidence/m2-steps.png), [prompt](evidence/m2-prompt.png).
- **What I see:** every synthetic pool beats both Meeting 1 baselines on average
  (0.76–0.81 against 0.67 and 0.73). Against oversampling this is clear: 29 of the
  30 pool seeds are at or above its best seed. Against augmentation the gap is
  about one photo and the seed ranges overlap, so it is not clearly different.
  Unlike augmentation, the synthetic images mostly do not cost Bengal (Bengal
  recall 0.82–0.84, 4–5 Bengals called Egyptian Mau), and macro-F1 is as high as
  or higher than with either fix. The generation settings change the images much
  more than the classifier: all pools are within one photo of each other. Guidance
  2 has the highest mean but is the exception on Bengal (0.74, 12 Bengals called
  Egyptian Mau). Its generic-tabby images seem to make the classifier call more
  spotted or striped cats Egyptian Mau. Guidance 15, with exaggerated images, has
  the lowest mean (0.76). 5, 10 and 30 steps give the same recall, and 5 steps
  generates in a quarter of the time. Four varied prompts give the same recall as
  one prompt, with more varied images.
- **Pool I take forward, and why (decided on validation, before testing):**
  **`m2-prompts-varied`**. On validation all six pools are within 0.05 (one photo)
  of each other in Egyptian Mau recall, so no pool wins on the main metric alone.
  `m2-prompts-varied` ties the best pools (0.79 mean recall, 0.902 macro-F1) and
  has the smallest cost to Bengal (Bengal recall 0.84, 4 of 100 Bengal photos
  called Egyptian Mau). Its contact sheet is the only one that removes the
  "repeated framing" failure (varied poses, scenes and coat colours). Guidance 2
  has the highest mean (0.81), but only by a third of a photo, and it gets there
  by calling more Bengals Egyptian Mau (Bengal recall 0.74) with images that are
  often generic tabbies, so it is not chosen.
- **Its test result, compared with the baselines** (30 photos per breed; one
  Egyptian Mau photo = 0.033; every seed in [`evidence/m2-test.csv`](evidence/m2-test.csv)):

  | Run | Mau recall (seeds) | Mean | Macro-F1 | Bengal recall | Bengal → Mau (of 150) |
  |---|---|---|---|---|---|
  | m1-real | 0.433 0.533 0.500 0.433 0.633 | 0.507 | 0.857 | 0.93 | 0 |
  | m1-oversample | 0.700 0.667 0.733 0.700 0.700 | 0.700 | 0.880 | 0.90 | 1 |
  | m1-augment | 0.733 0.700 0.733 0.733 0.733 | 0.727 | 0.884 | 0.86 | 7 |
  | **m2-prompts-varied** | 0.733 0.733 0.733 0.700 0.733 | **0.727** | **0.887** | **0.92** | **0** |

  ![Test: chosen pool and baselines](evidence/m2-test.png)

  On the test photos `m2-prompts-varied` recognises Egyptian Mau exactly as well
  as augmentation (0.727, same range) and less than one photo better than
  oversampling (0.700), so it is **not better** than the classical fixes on the
  main metric. Its validation lead over augmentation (0.79 vs 0.73) did not hold.
  That gap was about one photo, within the seed spread. Where it does differ is
  the other breeds: no Bengal is called Egyptian Mau (7 with augmentation), Bengal
  recall stays at 0.92 (0.86 with augmentation), and macro-F1 is the highest of
  the four (0.887). So it gives the same Egyptian Mau recall as augmentation with
  less harm to Bengal. The Egyptian Mau photos it still misses are mostly called
  Bengal (24 of 150) and Russian Blue (12).

## Meeting 3 — Generation from training photos

- **Question:** How close to the real photos should the synthetic images be?
- **Full analysis:** [`meetings/meeting3.ipynb`](meetings/meeting3.ipynb).
- **img2img strength values and IP-Adapter scale values tried:** strength 0.3,
  0.5, 0.7, 0.9 and IP-Adapter scale 0.3, 0.5, 0.7, 1.0. Both sweeps use the
  Meeting 2 base prompt (*a photo of an Egyptian Mau cat, silver coat with random
  dark spots, green eyes, at home*) and all 15 training photos in turn. The four
  prompts of `m2-prompts-varied` describe specific scenes and coats, which would
  contradict the source photo (img2img keeps its pose and background), so the
  breed-only base prompt is used instead.
- **Commands:**

  ```bash
  P="a photo of an Egyptian Mau cat, silver coat with random dark spots, green eyes, at home"
  for s in 0.3 0.5 0.7 0.9; do
    uv run synth-generate --name m3-strength-$s --mode img2img --strength $s --prompt "$P"
    uv run synth-train --name m3-strength-$s --method synthetic --pool m3-strength-$s --tag mode=img2img --tag strength=$s
  done
  for s in 0.3 0.5 0.7 1.0; do
    uv run synth-generate --name m3-ip-$s --mode ip-adapter --ip-adapter-scale $s --prompt "$P"
    uv run synth-train --name m3-ip-$s --method synthetic --pool m3-ip-$s --tag mode=ip-adapter --tag scale=$s
  done
  uv run synth-test --run m3-strength-0.7
  uv run synth-test --run m3-ip-0.3
  ```

- **Contact sheets** (every image next to its source photo):
  img2img [0.3](pools/m3-strength-0.3/contact-sheet.jpg),
  [0.5](pools/m3-strength-0.5/contact-sheet.jpg),
  [0.7](pools/m3-strength-0.7/contact-sheet.jpg),
  [0.9](pools/m3-strength-0.9/contact-sheet.jpg); IP-Adapter
  [0.3](pools/m3-ip-0.3/contact-sheet.jpg),
  [0.5](pools/m3-ip-0.5/contact-sheet.jpg),
  [0.7](pools/m3-ip-0.7/contact-sheet.jpg),
  [1.0](pools/m3-ip-1.0/contact-sheet.jpg). The same three training photos
  under every setting:

  ![Same source photos in both sweeps](evidence/m3-examples.jpg)

  - **img2img 0.3:** near copies of the photo. Even the photographer's signature
    of Egyptian_Mau_124 ("©Chanan") is copied (#5, #20).
  - **img2img 0.5:** same pose and background, cat redrawn with larger, sharper
    spots, sometimes leopard-like blotches (#14, #21). The signature is still
    there as a scribble.
  - **img2img 0.7:** rough layout and colours of the photo, but the cat is redrawn
    in Stable Diffusion's style. Spots partly become stripes or blotches, the ears
    grow, and bronze cats become silver. The signature disappears.
  - **img2img 0.9:** new images like the Meeting 2 base pool (close-ups, big ears,
    stripes); only the background tone of the photo remains.
  - **IP-Adapter 0.3:** new poses and scenes with a clearly spotted coat. The
    source's colour comes through only sometimes.
  - **IP-Adapter 0.5–1.0:** the photo's backdrop colours, lighting and even the
    scene are copied (the fence of Egyptian_Mau_134), with denser
    dalmatian-like spots and signature-like marks. At 1.0 the images degrade into
    over-sharpened, noisy textures. A few attempts were safety-blocked (1 at 0.7,
    3 at 1.0).
- **Results on validation** (mean of 5 seeds with the seed range; every seed in
  [`evidence/m3-validation.csv`](evidence/m3-validation.csv)):

  | Run | Mau recall | Macro-F1 | Bengal recall | Bengal → Mau (of 100) |
  |---|---|---|---|---|
  | m1-oversample | 0.67 (0.60–0.75) | 0.894 | 0.83 | 6 |
  | m1-augment | 0.73 (0.70–0.85) | 0.886 | 0.75 | 12 |
  | m2-prompts-varied | 0.79 (0.75–0.90) | 0.902 | 0.84 | 4 |
  | m3-strength-0.3 | 0.74 (0.65–0.80) | 0.893 | 0.81 | 7 |
  | m3-strength-0.5 | 0.77 (0.65–0.85) | 0.903 | 0.82 | 6 |
  | m3-strength-0.7 | 0.80 (0.75–0.85) | 0.906 | 0.82 | 5 |
  | m3-strength-0.9 | 0.80 (0.75–0.85) | 0.905 | 0.84 | 5 |
  | m3-ip-0.3 | 0.75 (0.65–0.80) | 0.895 | 0.84 | 4 |
  | m3-ip-0.5 | 0.71 (0.65–0.80) | 0.894 | 0.87 | 2 |
  | m3-ip-0.7 | 0.72 (0.65–0.80) | 0.893 | 0.86 | 2 |
  | m3-ip-1.0 | 0.72 (0.65–0.80) | 0.890 | 0.84 | 4 |

  ![img2img sweep](evidence/m3-img2img.png)
  ![IP-Adapter sweep](evidence/m3-ip-adapter.png)

- **What I see:** in img2img, the further from the photo the better. Egyptian
  Mau recall rises from 0.74 (strength 0.3) to 0.77 (0.5) and 0.80 (0.7 and 0.9).
  Each step alone is within the seed spread, but the trend runs one way across
  the sweep. The near copies at 0.3 do about as well as augmentation, which they
  resemble. In IP-Adapter the weakest influence of the photo is best: 0.75 at
  scale 0.3, then 0.71–0.72. Models trained on IP-Adapter pools predict Egyptian
  Mau less often, which keeps Bengal safe but misses more Egyptian Maus. The best
  img2img pools are level with the Meeting 2 pool (0.80 vs 0.79), and no
  IP-Adapter pool reaches it.
- **How close to the real photos should the synthetic images be?** Not very
  close. Near copies (img2img 0.3) add little that the 15 photos and augmentation
  do not already give: the same pose, background and even the photographer's
  signature. They score like augmentation. Images that keep only the rough layout
  and colours of a photo and redraw the cat (img2img 0.7), or new images (0.9),
  help most. With IP-Adapter, a strong reference copies the photo's *style*
  (studio backdrops, lighting, signature-like marks) and degrades the images
  instead of adding variety, while the weakest reference (new poses and scenes,
  spotted coat) works best. The useful part of the photos is the breed's
  appearance, not their pose, background or style.
- **Best run of each mode (chosen on validation, before testing):**
  **img2img: `m3-strength-0.7`.** It ties with strength 0.9 (both 0.80 mean
  Egyptian Mau recall, seed range 0.75–0.85, macro-F1 0.906 vs 0.905), so the
  contact sheets decide. Strength 0.7 still uses the training photo (rough
  layout and colours) while redrawing the cat, which is the point of this mode,
  whereas 0.9 hardly differs from the Meeting 2 text-only images. It is also
  cheaper (21 instead of 27 denoising steps). **IP-Adapter: `m3-ip-0.3`**, the
  best of its sweep (0.75 against 0.71–0.72) and the least degraded images.
- **Test results** (30 photos per breed, one Egyptian Mau photo = 0.033; every
  seed in [`evidence/m3-test.csv`](evidence/m3-test.csv)):

  | Run | Mau recall (seeds) | Mean | Macro-F1 | Bengal recall | Bengal → Mau (of 150) |
  |---|---|---|---|---|---|
  | m1-real | 0.433 0.533 0.500 0.433 0.633 | 0.507 | 0.857 | 0.93 | 0 |
  | m1-oversample | 0.700 0.667 0.733 0.700 0.700 | 0.700 | 0.880 | 0.90 | 1 |
  | m1-augment | 0.733 0.700 0.733 0.733 0.733 | 0.727 | 0.884 | 0.86 | 7 |
  | m2-prompts-varied | 0.733 0.733 0.733 0.700 0.733 | 0.727 | 0.887 | 0.92 | 0 |
  | **m3-strength-0.7** | 0.767 0.700 0.767 0.700 0.767 | **0.740** | 0.885 | 0.89 | 3 |
  | **m3-ip-0.3** | 0.767 0.767 0.733 0.700 0.767 | **0.747** | 0.889 | 0.91 | 0 |

  ![Test: chosen runs of Meetings 1–3](evidence/m3-test.png)

  On the test photos both chosen runs are marginally above augmentation and the
  Meeting 2 pool (0.740 and 0.747 against 0.727). That is less than one test
  photo, with overlapping seed ranges, so the photo-based images are not clearly
  better than augmentation or text-to-image. The validation ranking did not hold
  either: `m3-ip-0.3` was below the Meeting 2 pool on validation and is
  marginally the highest on test. Neither run costs Bengal much (0 and 3 Bengals
  called Egyptian Mau, against 7 with augmentation), and macro-F1 (0.889, 0.885)
  is level with Meeting 2 and augmentation.

## Meeting 4 — Editing training photos

- **Question:** Does the classifier need new cats or new backgrounds?
- **Full analysis:** [`meetings/meeting4.ipynb`](meetings/meeting4.ipynb).
- **Background prompts and outpainting scales tried:** inpainting with one scene
  (`m4-background-one`: *a photo of an Egyptian Mau cat with a spotted coat on a
  sofa in a living room*) and with four scenes in turn (`m4-backgrounds`: the
  same sofa scene, *…on green grass in a garden*, *…on a wooden kitchen floor*,
  *…on a bed with a white blanket*). The prompts name no coat colour, because the
  cat's own pixels decide it. Outpainting at scale 1.25, 1.5 and 2.0 with the base
  prompt of Meetings 2 and 3. Inpainting starts from 14 photos (Egyptian_Mau_165
  is skipped, its annotation marks no cat).
- **Commands:**

  ```bash
  C="a photo of an Egyptian Mau cat with a spotted coat"
  P="a photo of an Egyptian Mau cat, silver coat with random dark spots, green eyes, at home"
  uv run synth-generate --name m4-background-one --mode inpaint --prompt "$C on a sofa in a living room"
  uv run synth-generate --name m4-backgrounds --mode inpaint --prompt "$C on a sofa in a living room" \
    --prompt "$C on green grass in a garden" --prompt "$C on a wooden kitchen floor" --prompt "$C on a bed with a white blanket"
  for s in 1.25 1.5 2.0; do uv run synth-generate --name m4-outpaint-$s --mode outpaint --outpaint-scale $s --prompt "$P"; done
  uv run synth-train --name m4-background-one --method synthetic --pool m4-background-one --tag mode=inpaint --tag scenes=1
  uv run synth-train --name m4-backgrounds --method synthetic --pool m4-backgrounds --tag mode=inpaint --tag scenes=4
  for s in 1.25 1.5 2.0; do uv run synth-train --name m4-outpaint-$s --method synthetic --pool m4-outpaint-$s --tag mode=outpaint --tag scale=$s; done
  uv run synth-test --run m4-background-one
  uv run synth-test --run m4-outpaint-1.25
  ```

- **Contact sheets:** [inpaint, one scene](pools/m4-background-one/contact-sheet.jpg),
  [inpaint, four scenes](pools/m4-backgrounds/contact-sheet.jpg),
  [outpaint 1.25](pools/m4-outpaint-1.25/contact-sheet.jpg),
  [1.5](pools/m4-outpaint-1.5/contact-sheet.jpg),
  [2.0](pools/m4-outpaint-2.0/contact-sheet.jpg).

  ![The same photos under every edit](evidence/m4-examples.jpg)

  **The cat is unchanged.** I measured the pixel difference to the source photo
  instead of only looking at it. Inside the cat's outline it is exactly 0 in
  every inpainted image, and on the background about 77 grey levels on average
  ([`evidence/m4-cat-unchanged.csv`](evidence/m4-cat-unchanged.csv)). Editing
  failures, counted on the contact sheets (first 24 attempts of each pool):

  | Failure | How often (of 24) |
  |---|---|
  | Coat pattern spreads into the background (leopard-print sofas, spotted blankets) | inpaint one scene 6, four scenes 4 |
  | A second cat or an extra body | 3 in each inpainted pool |
  | Photo becomes a picture or sits inside a frame | outpaint 1.25: 8, 1.5: 10, 2.0: 7 |
  | Safety checker blocks the image | of all 110 per pool: 3, 3, 4, 0, 0 |

  ![Editing failures and good examples](evidence/m4-failures.jpg)

  The frames appear almost only around the cat-show photos with plain studio
  backdrops (Egyptian_Mau_119, 123, 124, 144, 147, 192). Home photos are
  extended into believable rooms, windows and gardens. The single-scene pool is
  very uniform (almost always a beige or grey sofa).
- **Results on validation** (mean of 5 seeds with the seed range; every seed in
  [`evidence/m4-validation.csv`](evidence/m4-validation.csv)):

  | Run | Mau recall | Macro-F1 | Bengal recall | Bengal → Mau (of 100) |
  |---|---|---|---|---|
  | m1-oversample | 0.67 (0.60–0.75) | 0.894 | 0.83 | 6 |
  | m1-augment | 0.73 (0.70–0.85) | 0.886 | 0.75 | 12 |
  | m2-prompts-varied | 0.79 (0.75–0.90) | 0.902 | 0.84 | 4 |
  | m3-strength-0.7 | 0.80 (0.75–0.85) | 0.906 | 0.82 | 5 |
  | m3-ip-0.3 | 0.75 (0.65–0.80) | 0.895 | 0.84 | 4 |
  | m4-background-one | 0.72 (0.65–0.80) | 0.883 | 0.75 | 13 |
  | m4-backgrounds | 0.72 (0.65–0.75) | 0.879 | 0.72 | 17 |
  | m4-outpaint-1.25 | 0.65 (0.55–0.75) | 0.885 | 0.81 | 7 |
  | m4-outpaint-1.5 | 0.64 (0.60–0.75) | 0.881 | 0.81 | 7 |
  | m4-outpaint-2.0 | 0.62 (0.60–0.70) | 0.877 | 0.79 | 7 |

  ![Meeting 4 pools next to all earlier methods](evidence/m4-validation.png)

- **What I see:** on validation, new backgrounds help less than new cats. Both
  inpainted pools reach 0.72, the level of augmentation and below the Meeting 2
  pool and img2img 0.7 (0.79–0.80), and one scene or four makes no difference.
  New framing helps least: outpainting gives 0.62–0.65, at or below oversampling,
  and gets slightly worse as the cat gets smaller. Inpainting costs Bengal like
  augmentation (13–17 Bengals called Egyptian Mau, against 4–5 with generated
  cats). It shows the same 14 real cats over and over, only in new surroundings,
  while generated cats add new individuals.
- **Shortcut check:** if the classifier had learned "sofa → Egyptian Mau" from
  `m4-background-one`, it would call more cats of *other* breeds Egyptian Mau,
  especially cats on sofas. It does not. Every validation photo the inpainting
  runs wrongly call Egyptian Mau is a Bengal (no other breed is ever affected),
  and none of those Bengals is on a sofa (a cat tree, a floor, a box, stairs, a
  lawn). What they share is a grey or silver spotted coat, so the classifier
  confuses the cat, not the background. The single-scene pool makes no more of
  these mistakes than the four-scene pool (13 vs 17 of 700).
  ![Bengal photos called Egyptian Mau](evidence/m4-false-positives.jpg)
- **Best run of each mode (chosen on validation, before testing):**
  **inpaint: `m4-background-one`.** It ties with the four-scene pool on Egyptian
  Mau recall (0.72) and is marginally better on every guardrail: macro-F1 0.883
  vs 0.879, Bengal recall 0.75 vs 0.72, 13 vs 17 Bengals called Egyptian Mau. The
  shortcut check found no sign that its uniform sofa backgrounds were learned.
  **outpaint: `m4-outpaint-1.25`**, the best of the three scales on Egyptian Mau
  recall (0.65 vs 0.64 and 0.62) and macro-F1 (0.885).
- **Test results** (30 photos per breed, one Egyptian Mau photo = 0.033; every
  seed in [`evidence/m4-test.csv`](evidence/m4-test.csv)):

  | Run | Mau recall (seeds) | Mean | Macro-F1 | Bengal recall | Bengal → Mau (of 150) |
  |---|---|---|---|---|---|
  | m1-real | 0.433 0.533 0.500 0.433 0.633 | 0.507 | 0.857 | 0.93 | 0 |
  | m1-oversample | 0.700 0.667 0.733 0.700 0.700 | 0.700 | 0.880 | 0.90 | 1 |
  | m1-augment | 0.733 0.700 0.733 0.733 0.733 | 0.727 | 0.884 | 0.86 | 7 |
  | m2-prompts-varied | 0.733 0.733 0.733 0.700 0.733 | 0.727 | 0.887 | 0.92 | 0 |
  | m3-strength-0.7 | 0.767 0.700 0.767 0.700 0.767 | 0.740 | 0.885 | 0.89 | 3 |
  | m3-ip-0.3 | 0.767 0.767 0.733 0.700 0.767 | 0.747 | 0.889 | 0.91 | 0 |
  | **m4-background-one** | 0.767 0.733 0.733 0.733 0.767 | **0.747** | 0.889 | 0.88 | 7 |
  | **m4-outpaint-1.25** | 0.700 0.600 0.633 0.700 0.700 | **0.667** | 0.875 | 0.90 | 2 |

  ![Test: chosen runs of Meetings 1–4](evidence/m4-test.png)

  Inpainting does better on test than on validation. `m4-background-one`
  reaches 0.747, level with the best earlier run (`m3-ip-0.3`) and less than one
  photo above augmentation and the Meeting 2 pool. On validation it was 0.07–0.08
  below the Meeting 2 pool and img2img 0.7. The validation advantage of new cats
  over new backgrounds therefore does not hold on the test photos, and none of
  these methods is clearly better than augmentation. Outpainting is the weakest
  synthetic method on both splits (0.667 on test, about one photo below
  oversampling, with the lowest macro-F1). Inpainting calls 7 Bengals Egyptian
  Mau, like augmentation. **Answer to the question:** new framing does not help
  beyond oversampling. Between new backgrounds and new cats, validation favours
  new cats and test shows no difference. With 20 and 30 Egyptian Mau photos per
  split, a difference of one or two photos cannot be resolved.

## Final comparison

- **Full analysis:** [`meetings/meeting5.ipynb`](meetings/meeting5.ipynb); technical
  report: [`REPORT.md`](REPORT.md). No new runs or tests were needed.
- **Runs chosen in Meetings 1–4:** `m1-real`, `m1-oversample`, `m1-augment`
  (Meeting 1); `m2-prompts-varied` (Meeting 2); `m3-strength-0.7`, `m3-ip-0.3`
  (Meeting 3); `m4-background-one`, `m4-outpaint-1.25` (Meeting 4).
- **Results** (test, 30 Egyptian Mau photos, one photo = 0.033; 5 seeds; every
  value in [`evidence/final-table.csv`](evidence/final-table.csv)). Differences
  are given as the mean, then the seed-by-seed range, then a 95 % interval from
  resampling the 30 Egyptian Mau test photos (10,000 times, paired). The seeds
  share the same 30 photos, so the seed range alone understates the uncertainty.

  | Method | Mau recall: mean ± std (range) | Macro-F1 | Bengal → Mau (of 150) | vs oversampling | vs augmentation |
  |---|---|---|---|---|---|
  | imbalanced | 0.507 ± 0.083 (0.433–0.633) | 0.857 | 0 | | |
  | oversampling | 0.700 ± 0.024 (0.667–0.733) | 0.880 | 1 | | −0.027 [−0.033, 0] (−0.093, +0.020) |
  | augmentation | 0.727 ± 0.015 (0.700–0.733) | 0.884 | 7 | +0.027 [0, +0.033] (−0.020, +0.093) | |
  | text-to-image (M2) | 0.727 ± 0.015 (0.700–0.733) | 0.887 | 0 | +0.027 [0, +0.067] (−0.027, +0.087) | +0.000 [−0.033, +0.033] (−0.073, +0.073) |
  | img2img 0.7 (M3) | 0.740 ± 0.037 (0.700–0.767) | 0.885 | 3 | +0.040 [0, +0.067] (−0.027, +0.113) | +0.013 [−0.033, +0.033] (−0.040, +0.067) |
  | IP-Adapter 0.3 (M3) | 0.747 ± 0.030 (0.700–0.767) | 0.889 | 0 | +0.047 [0, +0.100] (−0.027, +0.127) | +0.020 [−0.033, +0.067] (−0.053, +0.087) |
  | inpainting (M4) | 0.747 ± 0.018 (0.733–0.767) | 0.889 | 7 | +0.047 [0, +0.067] (0.000, +0.100) | +0.020 [0, +0.033] (−0.013, +0.060) |
  | outpainting 1.25 (M4) | 0.667 ± 0.047 (0.600–0.700) | 0.875 | 2 | −0.033 [−0.100, 0] (−0.087, +0.007) | −0.060 [−0.100, −0.033] (−0.140, +0.007) |

  ![Test results of every method](evidence/final-test.png)
  ![Differences from the baselines](evidence/final-differences.png)

  No synthetic method beats augmentation on the test photos. The mean
  differences are +0.000 to +0.020, less than one photo, and every interval
  contains 0. Against oversampling the new-image methods are +0.027 to +0.047.
  That is the same advantage augmentation has, and it is not confirmed either:
  the intervals contain 0, inpainting only just. Outpainting is below both
  baselines. Macro-F1 never drops (0.875–0.889 with added images, 0.857
  without).
- **Did the validation ranking hold on the test photos?** Partly (rank
  correlation 0.67). The ends held: the imbalanced data is last, oversampling and
  outpainting stay near the bottom, and augmentation keeps its rank. The runs not
  selected from several candidates (the baselines) have practically the same
  value on both splits (0.49 → 0.51, 0.67 → 0.70, 0.73 → 0.73). The runs chosen as
  the best of several pools dropped: the Meeting 2 pool (best of 6) went from 0.79
  to 0.73, and img2img 0.7 (best of 4) from 0.80 to 0.74. This is the selection
  effect of picking the best of several runs on 20 validation photos (one photo =
  0.05): the winner was partly lucky on those photos, and the test set removes
  that luck. Inpainting, chosen from two nearly equal pools, rose slightly
  (0.72 → 0.75).

  ![From validation to test](evidence/final-val-vs-test.png)
- **Cost** (RTX 5080, from the manifests; every value in
  [`evidence/final-costs.csv`](evidence/final-costs.csv)):

  | Method | Generation, pool of 110 | Safety-blocked | Visibly failed (all 110 attempts) | Main failures |
  |---|---|---|---|---|
  | text-to-image (M2) | 116 s | 0 % | 48 (44 %) | striped coat 17, broken anatomy 15, Bengal-like coat 10 |
  | img2img 0.7 (M3) | 83 s | 0 % | 34 (31 %) | broken anatomy 20, blotches 6 |
  | IP-Adapter 0.3 (M3) | 117 s | 0 % | 32 (29 %) | blotches 15, Bengal-like coat 6, broken anatomy 6 |
  | inpainting (M4) | 115 s | 2.7 % | 34 (31 %) | extra body 17, pattern in the background 16 |
  | outpainting 1.25 (M4) | 126 s | 3.6 % | 45 (41 %) | picture frame 43 |

  "Visibly failed" is my count over every attempt of each chosen pool (blocked
  attempts not included), with one definition for all five pools: the image
  does not show one believable Egyptian Mau photo (striped coat, large leopard
  or dalmatian blotches, Bengal-like golden coat, broken anatomy or missing
  head, a second cat or extra body, the coat pattern in the background, a
  picture frame, text or a watermark, or no cat). Every failed image is listed
  in [`evidence/final-visible-failures.csv`](evidence/final-visible-failures.csv).
  These shares replace my earlier estimates from the first 24 images of each
  pool (12–38 %), which undercounted img2img and IP-Adapter in particular.

  Training five seeds takes about a minute for every method. Oversampling and
  augmentation need nothing else. Each synthetic method also needs a 3–6 GB
  model download and 3.2–4.4 GB of GPU memory. Finding a usable setting took 5–8
  pools per meeting: 19 pools and about 34 minutes of generation in total,
  plus inspecting every contact sheet.
- **Answers to the five questions:**
  1. *Does any synthetic method beat oversampling and augmentation on test?* No,
     not demonstrably. Against augmentation they are within one photo (intervals
     about ±0.07 around 0). Against oversampling they gain what augmentation
     gains, unconfirmed. Outpainting is worse. The one consistent difference is
     that generated cats confuse fewer Bengals with Egyptian Mau (0–3 vs 7 of
     150 on test, 4–5 vs 12 of 100 on validation).
  2. *Which Meeting 2 setting mattered most?* Guidance. It changed the images
     most (generic tabbies at 2, exaggerated features at 15), and it was the only
     setting that changed the classifier's behaviour: guidance 2 made it call
     many more Bengals Egyptian Mau, and guidance 15 gave the lowest recall.
     Steps and prompt variety did not change the results. Even guidance stayed
     within about one validation photo for Egyptian Mau recall itself.
  3. *How close to the photos?* Not very close. Near copies (img2img 0.3) score
     like augmentation and even copy the photographer's signature. Redrawn
     images (img2img 0.7–0.9) and weak IP-Adapter references scored best on
     validation, but on test they are only marginally above augmentation.
  4. *New cats or new backgrounds?* New framing does not help. Between new
     backgrounds and new cats the data cannot decide: validation favoured new
     cats (0.79–0.80 vs 0.72), and on test inpainting is level with the best
     new-cat run (0.747).
  5. *Cost?* About 1.5–2 minutes per pool and 0–4 % blocked attempts, but 29–44 %
     visibly failed images and a sweep of several pools to find a usable setting,
     against no cost for the classical methods.
- **Recommendation: reject synthetic data for this task as it stands, and use
  augmentation.** It reaches the same Egyptian Mau recall (0.727 vs 0.727–0.747)
  at no cost. The best synthetic runs gain +0.013 to +0.020 over it, with seed
  ranges from −0.033 to +0.067 and photo intervals of about −0.05 to +0.09: the
  test set cannot tell them apart. Synthetic data does no harm (macro-F1 did not
  drop), and its lower cost to Bengal is consistent on both splits. It would be
  worth revisiting only with an evaluation that can see a difference of one or
  two photos (many more Egyptian Mau test photos). **Limitations:** 20 / 30
  Egyptian Mau photos per split, five seeds on the same test photos, one
  classifier and one generator family, and visible failures judged by eye
  (by me, with one definition for all pools).
- **Reproducing:** `uv sync --locked`, `uv run synth-data`, then the command
  blocks of Meetings 1–4 above in order. The committed runs, manifests and
  contact sheets let the notebooks of Meetings 1–5 rebuild every table and plot
  without a GPU.
