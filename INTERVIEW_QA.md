# Interview answers — Spot the Difference

Exact numbers, model IDs, and formulas from this repo. Say the **Answer**. Do not round. Do not invent components that only exist in `spot_the_difference_procedure.md`.

Primary story: the **enhanced** pipeline (`spot_the_difference_workflow_enhanced.ipynb`). Other notebooks are experiments — mention them only if asked “what else did you try?”

---

## 60-second pitch (memorize this)

We detect **added, removed, and position-changed object categories** between two similar images. Labels are category sets, not boxes, so it is weakly supervised.

Pixel subtraction fails because of viewpoint shift, lighting, noise, and generative inpainting. We split the problem into three pieces:

1. **Where** — Siamese ViT patch-difference heatmap (`vit_base_patch16_224`).
2. **What** — open-vocabulary detection: OWL-ViT `google/owlvit-base-patch32`, optional Grounding DINO `IDEA-Research/grounding-dino-base`, fused with TTA (original + hflip) and Weighted Boxes Fusion (`iou_thr=0.55`, `skip_box_thr=0.05`).
3. **How it changed** — Hungarian matching on `0.5 * IoU + 0.5 * CLIP` (OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k`). Unmatched in image 2 = added, unmatched in image 1 = removed, matched but spatial IoU `< 0.5` = changed.

Detector scores overlapping the heatmap are boosted: `score' = score * (1 + λ * overlap)` with `λ = 0.8`. Thresholds are grid-searched on set-level F1.

---

## Cheat sheet (exact constants)

| Item | Exact value |
|------|-------------|
| Train / test rows | **4536** / **1482** |
| Image paths | `data/data/{img_id}_1.png`, `{img_id}_2.png` |
| Output columns | `img_id, added_objs, removed_objs, changed_objs` |
| Empty prediction | `'none'` |
| Train rows with no change | **129** (2.8%) |
| Vocab size after normalize | **42** labels |
| OWL-ViT prompts | **6** templates × 42 = **252** |
| OWL-ViT | `google/owlvit-base-patch32` |
| Grounding DINO | `IDEA-Research/grounding-dino-base` |
| OWL / DINO box threshold | **0.05** |
| DINO `text_threshold` | **0.25** |
| TTA | original + horizontal flip |
| WBF | `iou_thr=0.55`, `skip_box_thr=0.05` |
| Change backbone | `timm` `vit_base_patch16_224` |
| Heatmap size | 224×224 → 14×14 patches → upsample |
| Heatmap score | mean of top-`max(1, size//20)` pixels |
| Fusion | `score * (1 + λ * overlap)`, `λ=0.8`, `th=0.5` |
| CLIP | OpenCLIP `ViT-B-32`, `laion2b_s34b_b79k` |
| CLIP sim map | `(cosine + 1) / 2` → `[0, 1]` |
| Match score | `α * IoU + (1-α) * CLIP`, `α=0.5` |
| Matcher | `scipy.optimize.linear_sum_assignment` |
| Defaults | `det_thr=0.25`, `iou_thr=0.5` |
| Metric | set F1 per category, then mean of 3 |
| Grid | 3⁵ = **243** combos on 10 val samples |

---

## Main technologies

**Q. What are the main technologies used in this project?**

Answer: Python **3.12** and **PyTorch 2.5.1** (CUDA) as the runtime. The product is Jupyter notebooks, not a packaged service. Four model families, then classical matching:

1. **Open-vocabulary detection** — Hugging Face `transformers`: OWL-ViT `google/owlvit-base-patch32` and optional Grounding DINO `IDEA-Research/grounding-dino-base`.
2. **Change localization** — `timm` ViT-B/16 (`vit_base_patch16_224`) in a Siamese setup; advanced notebook adds `torch.nn.MultiheadAttention` (ChangeFormer).
3. **Appearance matching** — OpenCLIP `ViT-B-32` weights `laion2b_s34b_b79k`.
4. **Box ensemble** — `ensemble-boxes` Weighted Boxes Fusion.

Assignment is `scipy.optimize.linear_sum_assignment` (Hungarian). Images: OpenCV + Pillow + Albumentations. Tables/metrics: pandas, NumPy, a custom set-F1 (not sklearn’s `f1_score`). Env: conda `octwave-spotdiff`, CUDA 12.x in `environment.yml`.

YOLO (`ultralytics`, YOLOv9c / v8n fallback) and torchvision Faster R-CNN are **experiment** stacks (v2, advanced, yolov12, v3 script), not the enhanced default.

**Spoken 30 seconds:** “PyTorch on GPU, Hugging Face OWL-ViT plus Grounding DINO for open-vocab boxes, a timm ViT-B/16 Siamese heatmap for where things changed, OpenCLIP for crop similarity, WBF to fuse detectors, and Hungarian matching in scipy. Classic CV around that: OpenCV, Albumentations, pandas. YOLO only in the ablation notebooks.”

| Role | Technology | Exact artifact |
|------|------------|----------------|
| Language / notebooks | Python 3.12, Jupyter (`ipykernel`, `jupyter`) | `environment.yml`, `requirements/notebooks.txt` |
| DL framework | PyTorch 2.5.1 + torchvision, CUDA | executed notebook; `requirements/torch.txt` |
| Open-vocab detect | Hugging Face Transformers | `OwlViTForObjectDetection`, `AutoModelForZeroShotObjectDetection` |
| Detector weights | OWL-ViT-B/32, Grounding DINO-base | `google/owlvit-base-patch32`, `IDEA-Research/grounding-dino-base` |
| Backbones | `timm` | `vit_base_patch16_224`; v2 also `tf_efficientnet_b7` |
| CLIP | `open-clip-torch` | `ViT-B-32`, `laion2b_s34b_b79k` |
| Box fusion | `ensemble-boxes` | `weighted_boxes_fusion`, `iou_thr=0.55` |
| Matching | SciPy | `linear_sum_assignment` |
| Augmentation | Albumentations | Flip, Affine, ColorJitter, CoarseDropout |
| Images | OpenCV, Pillow | CLAHE/diff-map in v3; heatmap upsample |
| Data / viz | pandas, NumPy, matplotlib | `train.csv` / `test.csv` |
| Closed-vocab (experiments) | Ultralytics YOLO | `yolov9c.pt` (yolov12 load falls back here) |
| Closed-vocab (v3 script) | torchvision Faster R-CNN | `fasterrcnn_resnet50_fpn(pretrained=True)` |
| Alignment (v3 script) | OpenCV SIFT + FLANN + RANSAC | Lowe 0.7, RANSAC 5.0 |

**Q. Why this stack instead of Detectron2 / MMDetection / a VLM?**

Answer: Detectors are used as **frozen zero-shot** models with a training-set vocabulary. Transformers + timm + Ultralytics install in a notebook with `ensure()`. Detectron2 would be COCO-centric and heavier. An MLLM could name differences but would not give calibrated set-F1 at 1482 pairs inside the contest setup. We compose pretrained specialists and tune five scalars.

**Q. What is each library doing, one line?**

- **PyTorch / timm:** Siamese ViT forward, optional ChangeFormer, training loops in baseline/advanced/YOLO notebooks.
- **transformers:** OWL-ViT and Grounding DINO inference.
- **open_clip:** L2-normalized crop embeddings; cosine mapped `(sim+1)/2`.
- **ensemble-boxes:** merge TTA × detector lists; not NMS.
- **scipy:** optimal bipartite matching of boxes.
- **Albumentations:** pair augmentations for the (mostly unused in enhanced) Siamese trainer.
- **OpenCV:** resize heatmap, optional CLAHE/sharpen/diff-map, SIFT alignment on `origin/buwa`.
- **pandas:** CSV I/O and label normalization.
- **ultralytics:** COCO detector in v2/advanced/yolov12 only.

---

## Problem and data

**Q. What is the task?**

Answer: Given a pair `{id}_1.png` (before) and `{id}_2.png` (after), predict three **sets of category names**: added, removed, changed. Not bounding boxes, not masks. If a category is empty, output the string `none`.

**Q. Why is this hard?**

Answer: The after-image is not a pixel-aligned copy. There are viewpoint shifts, lighting changes, noise, and **generative inpainting** filling holes where objects were removed. Pixel differencing and naive SSIM light up camera motion, not objects. We need semantic identity (same person vs a new person) plus spatial identity (same person, moved).

**Q. What does the data look like?**

Answer: `train.csv` has **4536** pairs, `test.csv` has **1482**. Columns: `img_id, added_objs, removed_objs, changed_objs`. Labels are space-separated tokens or `none`. **129** train rows (2.8%) have no change. **2583** rows have at least one added label, **1927** removed, **1515** changed. Dominant raw tokens: `person` (3216), `car` (2146), `vehicle` (1104), then noisy synonyms like `man` (301), `guy` (51). Test CSV labels are all `none` — they are placeholders, not ground truth.

**Q. How do you normalize labels?**

Answer: Lowercase, split on spaces/commas, map synonyms, drop `none`, unique-sort. Exact map: `man/guy/worker/boy/woman/gentleman/pedestrian/people → person`; `auto/sedan → car`; `pickup/lorry → truck`; `bike → bicycle`; `cone/traffic cone → cone`; `sign/traffic sign/road sign → sign`; `pole/lamp post → pole`; `barrier/fence → barrier`. Vocabulary is the union of normalized train tokens: **42** classes, including leftovers we did **not** collapse (`vehicle`, `group`, `object`, `traffic`).

**Q. Why leave `vehicle` and `person` as separate vocab entries?**

Answer: The ground truth uses both. Collapsing `vehicle→car` would create false negatives against GT `vehicle`. The synonym map only merges **clear** aliases. Residual mess (`object`, `item`, `group`) is a known ceiling: open-vocab detectors will fire on real nouns, then set-F1 punishes us if GT said `object`.

---

## Architecture — “walk me through the system”

**Q. Draw the pipeline.**

Answer, in order:

1. Normalize train labels → 42-class vocab → 252 OWL-ViT text prompts.
2. Detect on each image: OWL-ViT (and Grounding DINO if loaded), original + hflip, map flip boxes back, **WBF**.
3. Build a change heatmap from Siamese ViT patch L2-diff; upsample to image size.
4. Boost each box score by heatmap overlap: `score' = score × (1 + 0.8 × overlap)`.
5. Drop boxes with fused score `< det_thr` (default **0.25**).
6. Hungarian match same-label boxes with cost `1 - (0.5·IoU + 0.5·CLIP)`.
7. Accept a match if combined score `≥ iou_thr` (default **0.5**).
8. Unmatched in image 2 → added; unmatched in image 1 → removed; matched but **raw IoU `< iou_thr`** → changed.
9. Deduplicate, sort, write `'none'` if empty.

**Q. Why three modules instead of one end-to-end net?**

Answer: Supervision is category-level, not pixel-level. A single segmentation/change network cannot be trained to name “what” was added. Detectors already know objects; the Siamese net only has a **weak binary** label (pair changed or not); CLIP gives appearance without extra labels. We compose pretrained specialists and tune 5 scalars on set-F1.

**Q. Where is the code for this?**

Answer: `spot_the_difference_workflow_enhanced.ipynb`. Key functions: `ensemble_detect`, `patch_change_heatmap`, `fuse_scores_with_change`, `match_objects`, `set_f1`, `evaluate_params`. Supporting docs: `spot_the_difference_procedure.md`, this file.

---

## Detection

**Q. Which detector, and why open-vocabulary?**

Answer: Primary is **OWL-ViT** `google/owlvit-base-patch32` (`OwlViTProcessor` + `OwlViTForObjectDetection`). Optional second detector: **Grounding DINO** `IDEA-Research/grounding-dino-base`. GT classes are messy and not COCO (`dolly`, `stroller`, `vest`, `group`). A COCO-only YOLO will never emit `umbrella` or `cone` reliably. Open-vocab lets us prompt the **training vocabulary**.

**Q. How are OWL-ViT prompts built?**

Answer: Six templates per vocab label: `{base}`, `a photo of a {base}`, `{base} object`, `small {base}`, `large {base}`, `{base} in the scene`. 42 × 6 = **252** flattened prompts. Detection label indices map back through `prompt_to_label`, not directly to vocab index. Grounding DINO gets one string: `'. '.join(vocab)`, then phrase→label by substring match, else `'object'`.

**Q. Exact detection thresholds?**

Answer: OWL-ViT `post_process` `threshold=0.05`. Grounding DINO `box_threshold=0.05`, `text_threshold=0.25` (hardcoded, not tuned). After fusion we filter again at `det_thr=0.25`. Two-stage on purpose: keep recall in WBF, then precision after heatmap boost.

**Q. What is TTA here?**

Answer: Two views only: original and `Image.FLIP_LEFT_RIGHT`. After the flipped pass, boxes are remapped with `_flip_boxes_horiz_xyxy`. No multi-scale TTA in the enhanced notebook (`_resize_to` is a no-op stub). If Grounding DINO loaded: **4** box lists per image (2 views × 2 detectors); else **2**.

**Q. What is Weighted Boxes Fusion and your settings?**

Answer: WBF is **not NMS**. NMS keeps the highest-score box and kills overlaps. WBF **averages** box coordinates of overlapping predictions, weighted by confidence, so two detectors that both see a person slightly offset produce one tighter box. Library: `ensemble_boxes.weighted_boxes_fusion`. Settings: `iou_thr=0.55`, `skip_box_thr=0.05`. Boxes are normalized to `[0,1]` before WBF, denormalized after. Unknown labels (`-1`) are dropped before fusion.

**Q. Why IoU 0.55 for WBF, 0.5 for matching?**

Answer: WBF 0.55 is slightly stricter than the usual 0.5 so two nearby people are less likely to be fused into one. Matching 0.5 is the standard “same instance” cutoff, applied to the **combined** IoU+CLIP score, not WBF.

---

## Change localization (Siamese)

**Q. What is the Siamese model, exactly?**

Answer: Class `SiameseViTChange`. Shared backbone `timm.create_model('vit_base_patch16_224', pretrained=True)`. Pair-level head: concat mean-pooled tokens → `Linear(embed_dim*2, 256) → ReLU → Linear(256, 1)` binary logit. For **localization** we do not use that head. We take `forward_feats`, drop CLS, L2-diff remaining patches, reshape to 14×14 (224/16), min-max normalize, cubic-upsample to image size.

**Q. Exact heatmap formula?**

Answer:

```
p1, p2 = feats[:, 1:, :]          # drop CLS
diff = ||p1 - p2||_2              # per patch
hm = (diff - min) / (max - min + 1e-6)
hm_up = cv2.resize(hm, (W, H), INTER_CUBIC)
k = max(1, hm_up.size // 20)
change_score = mean(top-k pixels)
```

`change_score` is logged only. It does **not** gate added/removed/changed.

**Q. How does heatmap boost detection?**

Answer: `fuse_scores_with_change(boxes, scores, heatmap, lambda_w=0.8, th=0.5)`:

```
high = (heatmap >= 0.5)
overlap = mean(high[y1:y2, x1:x2])    # fraction of box on “changed” pixels
score' = score * (1.0 + 0.8 * overlap)
```

Overlap is a **binary mask mean**, not the mean of continuous heat. A box fully on the change region is multiplied by `1.8`.

**Q. Did you train the Siamese net?**

Answer, be honest: The **class, `PairDataset`, and `focal_loss_with_logits(alpha=0.25, gamma=2.0)` are defined** in the enhanced notebook. Pair labels are weak: `y=1` if any of added/removed/changed is non-empty. Augmentations: Resize 224, HorizontalFlip 0.5, Affine scale 0.9–1.1 / translate 0–0.02 / rotate ±10, ColorJitter 0.5, CoarseDropout. **The enhanced notebook never instantiates `chg_model` and has no training loop.** `train_test_split` is imported; `val_ids` is never assigned. Inference still works if you construct `SiameseViTChange` with ImageNet-pretrained ViT and use patch L2-diff — that does not need the trained head.

If they ask what we **did** train: baseline / v3 notebook trains the same ViT Siamese **40 epochs**, `AdamW(lr=1e-4, weight_decay=0.01)`, `BCEWithLogitsLoss`, patience **5**, checkpoint `best_model.pth` / `siamese_vit_change_localization.pth`. Advanced notebook trains **ChangeFormer 15 epochs**, `lr=1e-4`, cosine annealing. YOLOv12 notebook: Siamese ViT 40 epochs, batch 8, `AdamW(lr=1e-4)`.

**Q. Procedure.md mentions cross-attention. Is that in enhanced?**

Answer: **No.** Cross-attention is in **ChangeFormer** (`spot_the_difference_workflow_advanced.ipynb`), not in the enhanced heatmap. Do not claim cross-attention unless discussing the advanced variant.

**Q. Then explain ChangeFormer.**

Answer: Shared `vit_base_patch16_224` encoder (`num_classes=0`). Bidirectional `MultiheadAttention`, `embed_dim=768`, **`num_heads=8`**, `batch_first=True`: image1 queries image2 and vice versa. Mean-pool four streams (feat1, feat2, attn_1to2, attn_2to1) → concat dim `768*4=3072` → `Linear(3072, 256) → LayerNorm → ReLU → Dropout(0.1) → Linear(256, 128) → ReLU → Dropout(0.1) → Linear(128, 1)`. ~**91.3M** params. Trained 15 epochs, BCE, cosine LR, `changeformer_best.pth`. Pair-level logit, not a dense change map.

---

## Matching and decision rules

**Q. How do you match objects across the two images?**

Answer: Same-label only. Cost matrix: if labels differ, cost `= 1.0`. Else `score = 0.5 * IoU + 0.5 * CLIP`, `cost = 1 - score`. Hungarian (`linear_sum_assignment`) finds the global min-cost assignment. Keep pairs with `score ≥ 0.5`. CLIP is OpenCLIP `ViT-B-32` pretrained `laion2b_s34b_b79k`, crops encoded, L2-normalized, cosine mapped with `(sim+1)/2`. If CLIP throws, `sim = IoU`.

**Q. Why Hungarian, not greedy nearest neighbor?**

Answer: Greedy can double-book one box in image 2 to two boxes in image 1 (two people, one match stolen). Hungarian is the optimal bipartite assignment in O(n³), n is detections per image after filtering — small. `scipy.optimize.linear_sum_assignment`.

**Q. Exact added / removed / changed rules?**

Answer:

- **Added:** label in image 2 whose box was not in the accepted match set.
- **Removed:** label in image 1 whose box was not in the accepted match set.
- **Changed:** accepted match (same label, **combined** score ≥ 0.5) whose **spatial IoU < 0.5**.

The two 0.5s are different. Combined score can pass because CLIP is high even when IoU is low — that is a moved object, and the second check puts it in **changed**. If CLIP is low and IoU is low, Hungarian may not accept the pair, and the same object is reported as removed **and** added. That is a real failure mode.

**Q. Why CLIP instead of only IoU?**

Answer: After viewpoint shift, the same car can have IoU 0.2. IoU-only matching would call it removed+added. CLIP crop similarity stays high if appearance matches. `α=0.5` (grid `{0.3, 0.5, 0.7}`) is the mix. We still require same predicted class; CLIP does not override a person↔car mismatch.

---

## Metrics and tuning

**Q. What metric does the competition use?**

Answer: Mean of three **set F1s** (added, removed, changed). Per image, per category:

```
tp = |pred ∩ gt|
fp = |pred - gt|
fn = |gt - pred|
P = tp / (tp+fp+1e-9)
R = tp / (tp+fn+1e-9)
F1 = 2PR / (P+R)   or 0 if P+R==0
```

Then average F1_added, F1_removed, F1_changed. It is **not** sklearn `f1_score` (imported, unused). Predictions are sets of strings, so duplicates do not help.

**Q. Empty-set trap?**

Answer: Our `set_f1` returns **0** when both pred and GT are empty (`tp=fp=fn=0`). The v3 eval script `compute_f1` returns **1.0** if both empty — that matches “predict nothing when nothing changed, F1=1”. If asked which is correct for the contest: **both empty → 1.0**. The enhanced tuner under-rewards true negatives. 129 train pairs are empty (2.8%).

**Q. How did you tune thresholds?**

Answer: Grid search `evaluate_params` on 10 train ids (`random_state=123`):

| Param | Grid |
|-------|------|
| `det_thr` | 0.15, 0.25, 0.35 |
| `iou_thr` | 0.4, 0.5, 0.6 |
| `alpha` | 0.3, 0.5, 0.7 |
| `heat_lambda` | 0.5, 0.8, 1.2 |
| `heat_th` | 0.4, 0.5, 0.6 |

**243** combinations. Objective: `(F1_add + F1_rem + F1_chg) / (3n)`. Fallback if tuning never runs: `{0.25, 0.5, 0.5, 0.8, 0.5}`.

**Q. Why only 10 validation images?**

Answer: Each eval calls open-vocab detection twice per pair with 252 prompts — expensive. 10 is a noisy proxy. Honest limitation: thresholds can overfit those 10 ids. Wider ranges and more val ids were the obvious next step (README already says this).

---

## “Why not X?”

**Q. Why not just subtract the two images?**

Answer: Inpainting fills removed objects with plausible background, so the hole is not a bright residual. Viewpoint/lighting make **every** pixel different. Residual maps have high false-positive rate. We still use pixel diff as a **fallback heatmap** if ViT tokens are missing (`GaussianBlur(sigmaX=3)`), and v3 tries difference-map-guided OWL (`abs diff > 30`, morph 5×5). It is a prior, not the system.

**Q. Why not only YOLO?**

Answer: YOLO (v9c in v2/advanced, v12→v9 fallback in the YOLO notebook) is class-fixed to COCO. GT has `person/man/guy` plus `vehicle/cart/dolly`. YOLO is strong on `person`/`car` and weak on the long tail. We used it in ensembles (advanced: YOLO weight **0.4**, OWL-ViT **0.6**, custom WBF IoU **0.5**) but the enhanced default is open-vocab.

**Q. Why not a change-detection segmentation model (ChangeFormer / BIT / FC-Siam)?**

Answer: Those output a change **mask**, not category names. We still need a detector to name the object. Advanced notebook’s “ChangeFormer” is a **pair classifier** with cross-attention, not the paper’s dense decoder. Weak labels cannot supervise a dense mask without pseudo-labels.

**Q. Why not an MLLM (“what changed in these two photos”)?**

Answer: Possible now, not what we shipped. Risks: hallucinated objects, no calibrated F1, slow/expensive at 1482 pairs, harder to enforce the three-list schema. A VLM re-ranker on detector crops is the realistic upgrade.

---

## Experiments (only if asked)

| Version | Detector | Change model | Matching | Trained? |
|---------|----------|--------------|----------|----------|
| Baseline | OWL-ViT thr **0.08** | Siamese ViT | Hungarian IoU>**0.5** | Siamese 40 ep, AdamW 1e-4 |
| v1 | Grounding DINO tiny, conf **0.35** / box **0.25** | ResNet50 Siamese, dim 512 | 0.3 spatial + 0.5 visual + 0.2 semantic, thr **0.6** | Contrastive 0.7 + BCE 0.3, ~20 ep |
| v2 | YOLOv9c conf **0.3**, NMS IoU **0.45** | EfficientNet-B7, 380px, ~89M | 0.6 IoU + 0.25 size + 0.15 dist; changed IoU<**0.7** | 20 ep, lr 1e-3, batch 3, pos_weight 2 |
| v3 notebook | OWL + CLAHE/sharpen + scales **0.75/1.0/1.5** + diff-map thr **30** | same Siamese ViT | IoU Hungarian 0.5 | same 40 ep |
| v3 script (`origin/buwa`) | Faster R-CNN R50-FPN conf **0.35** | ResNet50 ROI 2048-d | 0.4 IoU + 0.6 cosine, accept **>0.70**; changed IoU<**0.45** or shift>**0.15** | No. SIFT+RANSAC align, Lowe **0.7**, RANSAC **5.0**, min **10** matches |
| Enhanced | OWL + DINO + TTA + WBF 0.55 | ViT patch heatmap | 0.5 IoU + 0.5 CLIP | Head **not** trained in this notebook |
| Advanced | YOLO 0.4 + OWL 0.6 | ChangeFormer 8 heads | 0.4 IoU + 0.6 CLIP, match thr **0.3**, changed if sim **<0.7** | ChangeFormer 15 ep |
| YOLOv12 | `yolov12n`→`yolov9c`→`yolov8n`, conf **0.25** | Siamese ViT deeper MLP | COCO class id Hungarian; changed IoU<**0.7** | 40 ep, batch 8 |

v2 fusion gate: weights **[0.65, 0.35]** (change vs objects), keep if `fusion_score > 0.3`. v1 `ChangeClassifier`: position 0.1, size 0.2, appearance 0.3.

---

## Failure modes (say these before they ask)

1. **Detector disagreement.** OWL and DINO name the same box `person` vs `man` vs `vehicle`. After synonym map we still have `person` and `vehicle` as different classes, so Hungarian never matches them → false added+removed.
2. **CLIP rescues a match that should be two objects.** High appearance sim + low IoU → marked **changed** when it is actually a different instance of the same class.
3. **Inpainting.** Removed object is painted out; detector sees no box in image 1 either (if both frames were inpainted inconsistently) or sees a “new” texture as `object`.
4. **Group / crowd.** GT says `group` or `people`; detector emits many `person`. Set F1 fails even if spatially correct.
5. **Thresholds fit on 10 images.** High variance.
6. **Enhanced `set_f1` scores true-negative empties as 0.** That biases the grid toward over-predicting.
7. **`change_score` unused.** A pair with no high-heat region can still emit detections from the whole image.

---

## Improvements (ranked, concrete)

1. Fix empty-set F1 to 1.0; retune on a real 80/20 split (`val_ids` does not exist today).
2. Instantiate and train `SiameseViTChange` (or ChangeFormer) so the heatmap is task-adapted, not ImageNet patch-diff.
3. Multi-scale TTA (0.75/1.0/1.5 — already in v3) plus WBF.
4. Collapse only at evaluation with a synonym graph, or train a small label-normalization map (`man/person/guy` → one eval class) **without** throwing away detector granularity.
5. Class-aware matching cost: allow `person↔man` with a synonym bonus; forbid `person↔car`.
6. Use heatmap as a **gate** (drop boxes with overlap 0) not only a boost.
7. Fine-tune OWL-ViT on crops from high-heat regions with vocab prompts (pseudo-boxes).

---

## Likely questions with exact answers

**Q. What loss would you train the change model with?**

Answer: We wrote `focal_loss_with_logits`, `alpha=0.25`, `gamma=2.0`, because positives (any-change pairs) dominate: only 2.8% are true negatives, so vanilla BCE would ignore “no change”. Baseline actually used `BCEWithLogitsLoss` without focal. v2 used `BCEWithLogitsLoss(pos_weight=2.0)` — that **upweights positives further**, which is the wrong direction if the issue is rare negatives; I would invert it or sample negatives.

**Q. Why ViT-B/16 not a CNN Siamese?**

Answer: Patch tokens give a 14×14 correspondence for free — the heatmap is the L2 of aligned patches. A ResNet needs extra upsampling (FCN/UNet) to get a map. We did try CNNs: v1 ResNet50, v2 EfficientNet-B7. ViT is the localization backbone; CNN Siamese was for a **scalar** change score.

**Q. Complexity of matching?**

Answer: Hungarian O(n³) with n ≈ detections after `det_thr`. Smoke test had 265 raw detections on one image **before** WBF/filter; after WBF+0.25 that is tens of boxes, not hundreds. Fine.

**Q. How do you handle multiple cars?**

Answer: Hungarian assigns 1–1. Two cars in each image become two matches. Each unmatched leftover is added/removed. Labels are **sets**, so two added cars still output the single token `car`. We cannot count instances in the official metric.

**Q. Batch size, hardware?**

Answer: Enhanced inference: GPU, PyTorch **2.5.1**. Training configs that exist: baseline/v3/yolo Siamese batch implied small; yolo notebook **batch_size=8**; v2 **BATCH_SIZE=3** (EfficientNet-B7 at 380px). Env name: `octwave-spotdiff`. Python 3.12 in `environment.yml`.

**Q. What libraries?**

Answer: `torch`/`torchvision`, `timm`, `transformers` (OWL-ViT, Grounding DINO), `open_clip`, `ensemble-boxes`, `ultralytics` (YOLO variants), `albumentations`, `opencv`, `scipy` (Hungarian), `pandas`. Not Detectron2, not MMDetection.

**Q. What did you personally build?** (adapt)

Answer template — pick only what is true: “I worked on \[matching / prompts / WBF / eval / Siamese\]. Concretely, \[function names\]. I can walk through `match_objects` line by line.” Do not claim the whole stack.

**Q. Biggest lesson?**

Answer: Matching is the fragile part. Detectors being “good” is not enough if they disagree on class strings. Ensembles (WBF) and CLIP help boxes and appearance; they do not fix a `person` vs `vehicle` label split. Open-vocab and closed-vocab fail in different ways: OWL invents `object`; YOLO misses `dolly`.

---

## Do not say (overclaims)

| Claim | Reality |
|-------|---------|
| “We have cross-attention change maps” | Enhanced = patch L2. Cross-attn = advanced ChangeFormer, pair-level only |
| “We trained the enhanced Siamese” | Class defined; `chg_model` never constructed in that notebook |
| “We used YOLOv12” | Load order falls back; executed path used **YOLOv9** |
| “sklearn F1” | Custom set F1 |
| “Pixel-perfect masks” | Category sets only |
| Procedure.md classification heads | **Not implemented** |

---

## Spoken 2-minute version

The input is two frames of the same scene and the output is three word-sets: added, removed, changed. Train size 4536, test 1482.

We normalize labels — man and guy become person — and get a 42-word vocabulary. That vocabulary is turned into 252 OWL-ViT prompts.

Each image goes through OWL-ViT and, if it loads, Grounding DINO, on the original and a horizontal flip. Those box lists are fused with Weighted Boxes Fusion at IoU 0.55.

In parallel a shared ViT-B/16 embeds both images. We drop the CLS token, take per-patch L2, and upsample that 14-by-14 map. Any detection that sits on the hot region gets its score multiplied by one plus 0.8 times the overlap.

We throw away boxes below 0.25. Remaining boxes are matched with Hungarian assignment. The pair score is half IoU and half CLIP similarity from ViT-B/32. Same class only. If it doesn’t match: added or removed. If it matches but the box barely overlaps: changed.

We pick the five thresholds with a 243-point grid on set F1.

That is the system.
