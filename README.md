# DeepFashion In-Shop Clothes Retrieval (`CS231.R12 — UIT`)

**Vietnamese title:** *Hệ thống đề xuất quần áo dựa vào hình ảnh sản phẩm thời trang được cung cấp*

| Student ID | Name |
| --- | --- |
| `24521357` | Nguyễn Đoàn Tấn Phú |
| `24521627` | Nguyễn Hoàng Thanh |
| `24520988` | Trần Vũ Hữu Lộc |

---

## Overview

This project benchmarks image-based clothes retrieval on DeepFashion In-Shop, comparing handcrafted **HOG (`1,764-d`)** descriptors against deep **VGG-16 `fc7` (`4,096-d`)** embeddings. Each representation is extracted under **three preprocessing pipelines** — **Raw**, **BBox Crop**, and **Seg Crop** — and searched with exact cosine similarity in **FAISS** (`IndexFlatIP` over globally $L_2$-normalized vectors). A frozen VGG-16 trunk plus a lightweight `Linear(4096 → 3)` clothes-type classifier (`upper-body`, `lower-body`, `full-body`) optionally enables **Classifier-Routed Search**, which searches only the gallery subset matching the predicted type.

![System Architecture](architecture_overview_dataset.png)

---

## Repository Structure

```
.
├── dataset/                     # DeepFashion In-Shop annotations (not tracked)
│   ├── img.zip
│   ├── list_bbox_inshop.txt
│   ├── list_eval_partition.txt
│   └── DeepFashion_segmentation_{train,gallery,query}.json
├── outputs/
│   ├── raw_faiss.ipynb                    # Raw pipeline: embeddings + FAISS indexes
│   ├── bbox_crop.ipynb                    # BBox Crop pipeline
│   ├── segmentation_cropping_faiss.ipynb  # Seg Crop pipeline
│   ├── classifier_training.ipynb          # 3-class clothes-type classifier training
│   ├── raw/ | bbox_crop/ | seg_crop/      # *.npy embeddings, *.index FAISS, metadata_*.csv
│   └── classifier/                        # *.pt checkpoints + training summary
├── eval.ipynb                   # Local evaluation: Part A (classifier), Part B (retrieval), Part C (flat vs. routed)
├── eval_figures/                # Exported PNG plots from eval.ipynb
├── demo.py                      # Interactive Gradio retrieval demo
├── architecture_diagram.ipynb   # Generates the architecture diagrams
├── architecture_overview.png | architecture_overview_dataset.png
├── pyproject.toml
└── uv.lock
```

`demo.py` loads every saved database and exposes both feature extractors and both search modes (flat and classifier-routed) for the active pipelines; it opens on the **Raw** pipeline and optionally preprocesses the query with the dataset ground-truth crop to compare all three pipelines side by side. `architecture_diagram.ipynb` regenerates `architecture_overview.png` and `architecture_overview_dataset.png`. Python `>=3.12` dependencies are managed by `uv` through `pyproject.toml` and `uv.lock`.

---

## Dataset & Front-View Filtering

DeepFashion In-Shop (`52,712` images, `7,982` items) is filtered to front-view only (`pose_type == 1`), keeping **`12,861` images**.

| Split | Raw / BBox | Seg Crop |
| --- | --- | --- |
| `train` | 6,323 (item-disjoint 85/15 → 5,307 train / 1,016 val) | 3,670 (3,066 / 604) |
| `gallery` | 3,673 | 2,032 |
| `query` | 2,865 classification / 1,489 valid retrieval | 1,677 classification / 912 valid retrieval |

Item-disjoint splitting keeps no `item_id` shared between the training and validation subsets. BBox and segmentation masks come directly from the **DeepFashion ground-truth annotations** — no detector or segmenter is run. Segmentation categories `1–6` are treated as garment pixels; the Seg Crop counts are lower because only images with a usable mask can be cropped.

---

## Quickstart

```bash
# Install dependencies
uv sync

# Run the Gradio web demo
uv run python demo.py

# Headless self-test (5 random queries across all databases)
uv run python demo.py --self-test

# Run the evaluation notebook
uv run jupyter lab eval.ipynb

# Regenerate the architecture diagrams
uv run jupyter nbconvert --to notebook --execute --inplace architecture_diagram.ipynb
```

`demo.py` accepts `--outputs-dir` (default `outputs`), `--dataset-dir` (default `dataset`), `--port` (default `7860`), and `--share`. The `dataset/` folder must be populated with `img.zip` and the annotation files before running any notebook or the demo.

---

## Results

### Flat FAISS Retrieval — Common Subset (`912` queries → `2,032` gallery)

Every model is evaluated on the identical query and gallery set for a fair comparison.

| Model | R@1 | R@5 | R@20 | MRR | mAP@20 |
| --- | --- | --- | --- | --- | --- |
| Raw + HOG | 18.9% | 31.4% | 44.3% | 24.7% | 22.7% |
| Raw + VGG-16 | 29.8% | 47.2% | 63.6% | 38.3% | 35.1% |
| BBox + HOG | 28.3% | 40.8% | 52.6% | 34.1% | 31.4% |
| BBox + VGG-16 | 27.2% | 47.3% | 64.1% | 36.3% | 32.8% |
| Seg + HOG | 25.8% | 39.6% | 52.5% | 32.1% | 29.5% |
| Seg + VGG-16 | 18.3% | 37.4% | 57.6% | 27.0% | 24.7% |

### Clothes-Type Classifier (held-out `query` split)

| Pipeline | Accuracy (mask-valid / full split) |
| --- | --- |
| Raw | 89.0% / 80.6% |
| BBox Crop | 94.5% / 94.4% |
| Seg Crop | 93.0% |

### Flat vs. Classifier-Routed Search (full per-pipeline split)

| Model | R@20 Flat | R@20 Routed | Δ | FAISS Latency Flat / Routed (ms/q) | Gallery Searched |
| --- | --- | --- | --- | --- | --- |
| Raw + HOG | 39.2% | 34.6% | −4.6 | 0.084 / 0.048 | 49.9% |
| Raw + VGG-16 | 57.7% | 50.4% | −7.3 | 0.189 / 0.103 | 49.9% |
| BBox + HOG | 47.1% | 48.0% | +0.9 | 0.122 / 0.043 | 47.3% |
| BBox + VGG-16 | 59.6% | 58.5% | −1.1 | 0.195 / 0.103 | 47.3% |
| Seg + HOG | 52.5% | 51.2% | −1.3 | 0.078 / 0.040 | 73.2% |
| Seg + VGG-16 | 57.6% | 56.8% | −0.8 | 0.112 / 0.092 | 73.2% |

Routing roughly halves search latency by touching only the predicted type's gallery subset, and is close to lossless for BBox Crop, whose classifier is the most accurate of the three. Seg Crop searches a larger share of the gallery because its two dominant classes are unbalanced.

---

## References

1. Z. Liu, P. Luo, S. Qiu, X. Wang, X. Tang. *DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations.* CVPR 2016.
2. N. Dalal, B. Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
3. K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015.
4. J. Johnson, M. Douze, H. Jégou. *Billion-scale Similarity Search with GPUs.* IEEE Transactions on Big Data, 2019.
