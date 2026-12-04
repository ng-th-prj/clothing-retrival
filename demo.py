"""Gradio demo for DeepFashion In-shop clothes retrieval across every evaluated database.

For each preprocessing pipeline (Raw / BBox Crop / Seg Crop) the demo searches the
gallery with both feature extractors (VGG-16 fc7 4,096-d and HOG 1,764-d) in two
modes: flat over the whole gallery, and classifier-routed over the clothes type
predicted by that pipeline's own linear head. That is 3 pipelines x 2 features x
2 search modes = 6 databases and 12 result galleries in total, matching eval.ipynb.

Raw search mode (the default, `use_gt_crop=False`) runs the Raw pipeline only and hides
BBox Crop / Seg Crop; ticking *Use dataset GT crop* runs all three pipelines and shows
the 3-view preprocessed gallery.

Run: uv run python demo.py --outputs-dir outputs
"""

import argparse
import functools
import io
import json
import random
import threading
import zipfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import faiss
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from skimage.feature import hog
from torchvision import models, transforms

CLASS_NAMES = ["upper-body", "lower-body", "full-body"]
LABEL_TO_CLOTHES_TYPE = {0: 1, 1: 2, 2: 3}
TOP_K = 20

EMBEDDING_DIM = 4096
VGG_IMAGE_SIZE = (224, 224)
HOG_IMAGE_SIZE = (128, 128)
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
THUMBNAIL_SIZE = (256, 256)
THUMBNAIL_CACHE_SIZE = 2048

WHITE_BG = (255, 255, 255)
ALL_GARMENT_IDS = {1, 2, 3, 4, 5, 6}
GARMENT_BY_TYPE = {1: {1, 5}, 2: {2, 3, 6}, 3: {1, 2, 3, 4, 5, 6}}

# (key, label, outputs folder, artifact prefix, classifier variant)
PIPELINES = (
    {"key": "raw", "label": "Raw", "folder": "raw", "prefix": "raw"},
    {"key": "bbox", "label": "BBox Crop", "folder": "bbox_crop", "prefix": "bbox"},
    {"key": "seg", "label": "Seg Crop", "folder": "seg_crop", "prefix": "seg"},
)
FEATURES = (("vgg", "VGG-16"), ("hog", "HOG"))
SEARCH_MODES = (("flat", "Flat search"), ("routed", "Classifier-routed search"))
FEATURE_FILES = {"vgg": "vgg16", "hog": "hog"}
SELF_CHECK_PIPELINES = ("raw", "bbox")

CUSTOM_CSS = """
#main-layout {
    flex-wrap: nowrap !important;
    align-items: stretch !important;
}
#left-pane, #right-pane {
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    height: calc(100vh - 32px);
    max-height: calc(100vh - 32px);
    overflow-y: auto !important;
    overflow-x: hidden !important;
    min-width: 0 !important;
    padding-right: 8px;
    box-sizing: border-box;
}
#left-pane > *, #right-pane > * {
    flex-shrink: 0 !important;
    min-width: 0 !important;
    max-width: 100% !important;
}
#left-pane .prose, #left-pane .md {
    overflow-x: auto;
    max-width: 100%;
}
#left-pane table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
}
.mode-split-row {
    flex-wrap: nowrap !important;
}
.mode-split-row > * {
    min-width: 0 !important;
}
@media (max-width: 900px) {
    #main-layout {
        flex-wrap: wrap !important;
    }
    #left-pane, #right-pane {
        height: auto;
        max-height: none;
        overflow-y: visible !important;
    }
    .mode-split-row {
        flex-wrap: wrap !important;
    }
}
.result-gallery.method-hit {
    border: 2px solid #22c55e !important;
    box-shadow: 0 0 0 1px rgba(34, 197, 94, 0.35) !important;
    border-radius: 8px !important;
}
.result-gallery.method-miss {
    border: 2px solid #ef4444 !important;
    box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.35) !important;
    border-radius: 8px !important;
}
.result-gallery.method-miss .grid-wrap {
    position: relative !important;
}
.result-gallery.method-miss .grid-wrap::after {
    content: "";
    position: absolute;
    inset: 0;
    background: rgba(107, 114, 128, 0.32);
    pointer-events: none;
    z-index: 5;
    border-radius: inherit;
}
.result-gallery.method-miss .grid-wrap img {
    filter: grayscale(40%) brightness(0.85);
}
"""

APP: dict = {}


class VGG16Backbone(nn.Module):
    """Frozen VGG-16 trunk (fc7 activations) shared by the three pipeline heads."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.vgg16(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.fc_layers = nn.Sequential(*list(backbone.classifier.children())[:6])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = self.avgpool(self.features(images))
        return self.fc_layers(torch.flatten(pooled, 1))


def parse_args():
    parser = argparse.ArgumentParser(description="DeepFashion In-shop retrieval demo")
    parser.add_argument("--outputs-dir", default="outputs", help="Directory holding raw/, bbox_crop/, seg_crop/ and classifier/")
    parser.add_argument("--dataset-dir", default="dataset", help="Directory holding img.zip and the annotation lists")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--self-test", action="store_true", help="Run 5 random queries headless across all databases and exit")
    return parser.parse_args()


# --------------------------------------------------------------------------------------
# Image I/O
# --------------------------------------------------------------------------------------


def read_zip_image(image_name: str) -> Image.Image:
    with APP["zip_lock"]:
        payload = APP["zip"].read(image_name)
    with Image.open(io.BytesIO(payload)) as opened_image:
        return opened_image.convert("RGB")


@functools.lru_cache(maxsize=THUMBNAIL_CACHE_SIZE)
def read_zip_thumbnail(image_name: str) -> Image.Image:
    """Cached 256x256 RGB copy of a gallery member; the zip read itself is lock-guarded."""
    thumbnail = read_zip_image(image_name)
    thumbnail.thumbnail(THUMBNAIL_SIZE)
    return thumbnail


# --------------------------------------------------------------------------------------
# Query preprocessing (1-to-1 with eval.ipynb)
# --------------------------------------------------------------------------------------


def normalize_relative_key(relative_path: str) -> str:
    parts = Path(relative_path).parts
    if parts and parts[0].lower() in ("img", "img_highres"):
        return "/".join(parts[1:])
    return "/".join(parts)


def clamp_bounding_box(x_1: int, y_1: int, x_2: int, y_2: int, width: int, height: int) -> tuple[int, int, int, int]:
    left_x = max(0, min(int(x_1), width - 1))
    top_y = max(0, min(int(y_1), height - 1))
    right_x = max(left_x + 1, min(int(x_2), width))
    bottom_y = max(top_y + 1, min(int(y_2), height))
    return left_x, top_y, right_x, bottom_y


def crop_bbox(image: Image.Image, row: dict) -> Image.Image:
    box = clamp_bounding_box(row["x_1"], row["y_1"], row["x_2"], row["y_2"], image.width, image.height)
    return image.crop(box)


def crop_seg(image: Image.Image, seg_entry: tuple[int, int, list]) -> Image.Image:
    src_w, src_h, polygons = seg_entry
    scale = min(image.width / src_w, image.height / src_h)
    dx = (image.width - src_w * scale) * 0.5
    dy = (image.height - src_h * scale) * 0.5
    mask = Image.new("L", image.size, 0)
    drawer = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = [(polygon[i] * scale + dx, polygon[i + 1] * scale + dy) for i in range(0, len(polygon) - 1, 2)]
        if len(points) >= 3:
            drawer.polygon(points, fill=255)
    box = mask.getbbox()
    if box is None:
        return image
    return Image.composite(image, Image.new("RGB", image.size, WHITE_BG), mask).crop(box)


def load_query_seg_masks(seg_json: Path, clothes_type_by_key: dict[str, int]) -> dict[str, tuple[int, int, list]]:
    if not seg_json.exists():
        print(f"[WARNING] {seg_json} not found — Seg Crop falls back to the raw query image")
        return {}

    with open(seg_json, encoding="utf-8") as json_file:
        coco_query = json.load(json_file)

    id_to_meta = {}
    for entry in coco_query.get("images", []):
        key = normalize_relative_key(entry["file_name"])
        if key in clothes_type_by_key:
            id_to_meta[str(entry["id"])] = (key, int(entry["width"]), int(entry["height"]))

    preferred = defaultdict(list)
    fallback = defaultdict(list)
    for annotation in coco_query.get("annotations", []):
        category_id = int(annotation.get("category_id", -1))
        if category_id not in ALL_GARMENT_IDS:
            continue
        meta = id_to_meta.get(str(annotation.get("image_id")))
        if meta is None:
            continue
        key = meta[0]
        segments = annotation.get("segmentation", [])
        if not isinstance(segments, list):
            continue
        polygons = [p for p in segments if isinstance(p, list) and len(p) >= 6]
        if not polygons:
            continue
        fallback[key].extend(polygons)
        if category_id in GARMENT_BY_TYPE.get(clothes_type_by_key[key], ALL_GARMENT_IDS):
            preferred[key].extend(polygons)

    masks = {}
    for key, src_w, src_h in id_to_meta.values():
        chosen = preferred.get(key) or fallback.get(key)
        if chosen:
            masks[key] = (src_w, src_h, chosen)
    return masks


def load_query_frame(dataset: Path) -> pd.DataFrame:
    bbox_table = pd.read_csv(dataset / "list_bbox_inshop.txt", sep=r"\s+", skiprows=1)
    eval_table = pd.read_csv(dataset / "list_eval_partition.txt", sep=r"\s+", skiprows=1)
    query_frame = (
        bbox_table.loc[bbox_table["pose_type"] == 1]
        .merge(eval_table.loc[eval_table["evaluation_status"] == "query"], on="image_name", how="inner")
        .reset_index(drop=True)
    )
    query_frame["canonical_key"] = query_frame["image_name"].map(normalize_relative_key)
    return query_frame


def pipeline_query_image(
    pipeline_key: str,
    raw_image: Image.Image,
    query_record: dict | None,
    seg_mask: tuple[int, int, list] | None,
    use_gt_crop: bool = False,
) -> Image.Image:
    """Query preprocessing for one pipeline: raw query, or dataset GT bbox/seg crops (eval.ipynb)."""
    if not use_gt_crop or query_record is None or pipeline_key == "raw":
        return raw_image
    if pipeline_key == "bbox":
        return crop_bbox(raw_image, query_record)
    if seg_mask is not None:
        return crop_seg(raw_image, seg_mask)
    return raw_image


# --------------------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------------------


def embed_vgg(pipeline: dict, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """One backbone pass: 4096-d fc7 vector for FAISS, probabilities from this pipeline's head."""
    tensor = APP["transform"](image.convert("RGB")).unsqueeze(0).to(APP["device"])
    with torch.inference_mode():
        embeddings = APP["backbone"](tensor)
        probabilities = torch.softmax(pipeline["head"](embeddings.float()), dim=1)[0].cpu().numpy()
    vector = np.ascontiguousarray(embeddings.float().cpu().numpy(), dtype=np.float32)
    faiss.normalize_L2(vector)
    return vector, probabilities


def embed_hog(image: Image.Image) -> np.ndarray:
    gray = image.convert("L").resize(HOG_IMAGE_SIZE)
    descriptor = hog(
        np.asarray(gray, dtype=np.float32) / 255.0,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
    )
    vector = np.ascontiguousarray(descriptor.astype(np.float32).reshape(1, -1), dtype=np.float32)
    faiss.normalize_L2(vector)
    return vector


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_head(checkpoint: dict) -> nn.Linear:
    num_classes = int(checkpoint.get("num_classes", len(CLASS_NAMES)))
    head = nn.Linear(EMBEDDING_DIM, num_classes)
    if "head_state_dict" in checkpoint:
        head.load_state_dict(checkpoint["head_state_dict"])
    else:
        state = checkpoint["model_state_dict"]
        head.load_state_dict({"weight": state["head.weight"], "bias": state["head.bias"]})
    return head


def build_backbone(checkpoint: dict) -> VGG16Backbone:
    backbone = VGG16Backbone()
    backbone_state = {k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("head.")}
    backbone.load_state_dict(backbone_state, strict=True)
    return backbone


def load_pipeline(spec: dict, outputs: Path, device: torch.device) -> dict | None:
    folder = outputs / spec["folder"]
    paths = {
        "metadata": folder / f"metadata_{spec['prefix']}.csv",
        "classifier": outputs / "classifier" / f"vgg16_clothes_type_{spec['prefix']}.pt",
    }
    for feature_key, _ in FEATURES:
        paths[feature_key] = folder / f"embeddings_{spec['prefix']}_{FEATURE_FILES[feature_key]}.npy"

    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        print(f"[WARNING] Skipping '{spec['label']}' — missing {', '.join(missing)}")
        return None

    metadata = pd.read_csv(paths["metadata"])
    gallery_mask = (metadata["evaluation_status"] == "gallery").to_numpy()
    metadata = metadata.loc[gallery_mask].reset_index(drop=True)

    embeddings = {}
    for feature_key, _ in FEATURES:
        matrix = np.load(paths[feature_key])
        matrix = np.ascontiguousarray(matrix[gallery_mask], dtype=np.float32)
        assert len(matrix) == len(metadata), f"{spec['label']} metadata and {feature_key} embeddings are not aligned"
        embeddings[feature_key] = matrix

    checkpoint = torch.load(paths["classifier"], map_location="cpu", weights_only=False)
    head = load_head(checkpoint).to(device).eval()

    gallery_types = metadata["clothes_type"].to_numpy()
    flat, routed = {}, {}
    for feature_key, _ in FEATURES:
        matrix = embeddings[feature_key]
        flat_index = faiss.IndexFlatIP(matrix.shape[1])
        flat_index.add(matrix)
        flat[feature_key] = (flat_index, np.arange(len(metadata)))

        type_indexes = {}
        for clothes_type in (1, 2, 3):
            row_indices = np.flatnonzero(gallery_types == clothes_type)
            if row_indices.size == 0:
                continue
            type_index = faiss.IndexFlatIP(matrix.shape[1])
            type_index.add(np.ascontiguousarray(matrix[row_indices]))
            type_indexes[clothes_type] = (type_index, row_indices)
        routed[feature_key] = type_indexes

    return {
        "key": spec["key"],
        "label": spec["label"],
        "folder": spec["folder"],
        "prefix": spec["prefix"],
        "gallery_rows": metadata.to_dict("records"),
        "gallery_names": metadata["image_name"].tolist(),
        "gallery_item_ids": metadata["item_id"].tolist(),
        "gallery_size": len(metadata),
        "item_count": int(metadata["item_id"].nunique()),
        "embeddings": embeddings,
        "head": head,
        "checkpoint": checkpoint,
        "flat": flat,
        "routed": routed,
    }


def database_order():
    """UI order of the 6 databases: pipeline, then feature, then search mode."""
    for pipeline_key in APP["gallery_order"]:
        for feature_key, _ in FEATURES:
            for mode, _ in SEARCH_MODES:
                yield pipeline_key, feature_key, mode


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------


def search_database(pipeline: dict, feature_key: str, mode: str, vector: np.ndarray, predicted_type: int) -> dict:
    if mode == "flat":
        index, row_indices = pipeline["flat"][feature_key]
    else:
        routed_index = pipeline["routed"][feature_key].get(predicted_type)
        if routed_index is None:
            return {"hits": [], "size": 0}
        index, row_indices = routed_index
    k = min(TOP_K, index.ntotal)
    scores, positions = index.search(vector, k)
    hits = [(float(score), int(row_indices[position])) for score, position in zip(scores[0], positions[0])]
    return {"hits": hits, "size": int(index.ntotal)}


def active_pipeline_keys(use_gt_crop: bool) -> list[str]:
    """Pipelines that actually run: raw mode searches Raw only, GT-crop mode searches all three."""
    if not use_gt_crop and "raw" in APP["pipelines"]:
        return ["raw"]
    return list(APP["gallery_order"])


def retrieve_all(query_image: Image.Image, query_record: dict | None = None, use_gt_crop: bool = False) -> dict:
    """Search the active databases for one query image (uploaded image or dataset query record)."""
    raw_image = query_image.convert("RGB")
    seg_mask = APP["query_seg_masks"].get(query_record["canonical_key"]) if query_record is not None else None

    active_keys = active_pipeline_keys(use_gt_crop)
    retrieved = {"pipelines": {}, "databases": {}, "active_pipelines": active_keys}
    for pipeline_key in active_keys:
        pipeline = APP["pipelines"][pipeline_key]
        pipeline_image = pipeline_query_image(pipeline_key, raw_image, query_record, seg_mask, use_gt_crop)
        vgg_vector, probabilities = embed_vgg(pipeline, pipeline_image)
        hog_vector = embed_hog(pipeline_image)
        predicted_type = LABEL_TO_CLOTHES_TYPE[int(probabilities.argmax())]
        retrieved["pipelines"][pipeline_key] = {
            "image": pipeline_image,
            "probabilities": probabilities,
            "predicted_type": predicted_type,
        }
        for feature_key, _ in FEATURES:
            vector = vgg_vector if feature_key == "vgg" else hog_vector
            for mode, _ in SEARCH_MODES:
                retrieved["databases"][(pipeline_key, feature_key, mode)] = search_database(
                    pipeline, feature_key, mode, vector, predicted_type
                )
    return retrieved


def first_hit_rank(pipeline: dict, hits: list[tuple[float, int]], true_item_id: str) -> int | None:
    for rank, (_, row) in enumerate(hits, start=1):
        if pipeline["gallery_item_ids"][row] == true_item_id:
            return rank
    return None


def gallery_status_classes(pipeline: dict, results: dict, true_item_id: str | None) -> list[str]:
    if true_item_id is None:
        return ["result-gallery"]
    has_match = first_hit_rank(pipeline, results["hits"], true_item_id) is not None
    return ["result-gallery", "method-hit" if has_match else "method-miss"]


def render_gallery(pipeline: dict, results: dict, true_item_id: str | None) -> list[tuple[Image.Image, str]]:
    gallery = []
    for rank, (score, row) in enumerate(results["hits"], start=1):
        item_id = pipeline["gallery_item_ids"][row]
        caption = f"#{rank} · {item_id} · {score:.3f}"
        thumb = read_zip_thumbnail(pipeline["gallery_names"][row])
        if true_item_id is not None and item_id == true_item_id:
            caption = f"match · {caption}"
            thumb = thumb.copy()
            ImageDraw.Draw(thumb).rectangle([0, 0, thumb.width - 1, thumb.height - 1], outline=(34, 197, 94), width=10)
        gallery.append((thumb, caption))
    return gallery


def render_all(retrieved: dict, true_item_id: str | None = None) -> tuple[list, list[list]]:
    preprocessed, result_galleries = [], []
    for pipeline_key in APP["gallery_order"]:
        if pipeline_key not in retrieved["pipelines"]:
            result_galleries.extend([[] for _ in range(len(FEATURES) * len(SEARCH_MODES))])
            continue
        pipeline = APP["pipelines"][pipeline_key]
        query_input = retrieved["pipelines"][pipeline_key]["image"]
        preprocessed.append((query_input, f"{pipeline['label']} · {pipeline['gallery_size']:,} gallery images"))
        for feature_key, _ in FEATURES:
            for mode, _ in SEARCH_MODES:
                results = retrieved["databases"][(pipeline_key, feature_key, mode)]
                result_galleries.append(render_gallery(pipeline, results, true_item_id))
    return preprocessed, result_galleries


# --------------------------------------------------------------------------------------
# Info panel
# --------------------------------------------------------------------------------------


def query_pool_note() -> str:
    """One-line description of the exact test-query pool the random button samples from."""
    if "seg" in APP["pipelines"] and APP["query_seg_masks"]:
        return (
            f"Test query pool: **{len(APP['query_rows']):,}** / {APP['total_front_view_queries']:,} "
            f"front-view (`pose_type=1`) test queries ({APP['query_item_count']:,} items — common "
            "subset with seg mask & present in all 3 galleries)."
        )
    return (
        f"Test query pool: **{len(APP['query_rows']):,}** / {APP['total_front_view_queries']:,} "
        f"front-view (`pose_type=1`) test queries ({APP['query_item_count']:,} items present in all "
        "loaded galleries)."
    )


def format_info(retrieved: dict, query_record: dict | None, use_gt_crop: bool = False) -> str:
    true_item_id = query_record["item_id"] if query_record is not None else None
    true_type = int(query_record["clothes_type"]) if query_record is not None else None

    if query_record is None:
        if use_gt_crop:
            ground_truth = (
                "#### Query\nUploaded image. It has no dataset bbox / seg mask, so **BBox Crop** and "
                "**Seg Crop** use the uploaded image as-is."
            )
        else:
            ground_truth = "#### Query\nUploaded image · **Raw** search mode."
    else:
        if use_gt_crop:
            preprocessing = (
                "**Dataset GT crops (`eval.ipynb` mode)** — BBox Crop and Seg Crop search with the "
                "dataset ground-truth box / mask."
            )
        else:
            preprocessing = (
                "**Raw query only (realistic mode)** — only the **Raw** pipeline searches; "
                "tick *Use dataset GT crop* to run BBox Crop and Seg Crop like `eval.ipynb`."
            )
        ground_truth = (
            f"#### Ground truth\nitem **{true_item_id}** · clothes type **{CLASS_NAMES[true_type - 1]}**"
            f"\n\n{preprocessing}\n\n{query_pool_note()}"
        )

    prediction_rows = ["| Pipeline | Pred | Conf | Route |", "| --- | --- | --- | --- |"]
    summary_rows = [
        "| Database | Flat | Flat 1st | Routed | Routed 1st |",
        "| --- | --- | --- | --- | --- |",
    ]

    def hit_text(pipeline: dict, results: dict) -> str:
        if not results["hits"]:
            return "no candidates"
        if true_item_id is None:
            return f"cos {results['hits'][0][0]:.3f}"
        rank = first_hit_rank(pipeline, results["hits"], true_item_id)
        return f"rank {rank}" if rank is not None else f"not in top {TOP_K}"

    for pipeline_key in retrieved["active_pipelines"]:
        pipeline = APP["pipelines"][pipeline_key]
        pipeline_result = retrieved["pipelines"][pipeline_key]
        predicted_type = pipeline_result["predicted_type"]
        confidence = float(pipeline_result["probabilities"][predicted_type - 1])
        if true_type is None:
            routing = "-"
        else:
            routing = "correct" if predicted_type == true_type else "incorrect"
        prediction_rows.append(
            f"| {pipeline['label']} | {CLASS_NAMES[predicted_type - 1]} | {confidence:.3f} | {routing} |"
        )

        for feature_key, feature_label in FEATURES:
            flat = retrieved["databases"][(pipeline_key, feature_key, "flat")]
            routed = retrieved["databases"][(pipeline_key, feature_key, "routed")]
            summary_rows.append(
                f"| {pipeline['label']} + {feature_label} | {flat['size']:,} | {hit_text(pipeline, flat)} "
                f"| {routed['size']:,} | {hit_text(pipeline, routed)} |"
            )

    return "\n\n".join(
        [
            ground_truth,
            "#### Classifier predictions\n" + "\n".join(prediction_rows),
            "#### All databases summary\n" + "\n".join(summary_rows),
        ]
    )


# --------------------------------------------------------------------------------------
# Gradio callbacks
# --------------------------------------------------------------------------------------


def database_count() -> int:
    return len(APP["gallery_order"]) * len(FEATURES)


def gallery_count() -> int:
    return database_count() * len(SEARCH_MODES)


def default_crop_state() -> dict:
    """Idle 2-click crop state: no pending corner, no stashed original image."""
    return {"active": False, "first_point": None, "original": None}


def draw_crop_marker(image: Image.Image, point: tuple[int, int]) -> Image.Image:
    """RGB copy of `image` with a crosshair + circle marking the first crop corner."""
    marked = image.convert("RGB").copy()
    x, y = int(point[0]), int(point[1])
    arm = max(6, min(marked.width, marked.height) // 20)
    color = (255, 96, 0)
    drawer = ImageDraw.Draw(marked)
    drawer.line([(x - arm, y), (x + arm, y)], fill=color, width=3)
    drawer.line([(x, y - arm), (x, y + arm)], fill=color, width=3)
    drawer.ellipse([x - arm // 2, y - arm // 2, x + arm // 2, y + arm // 2], outline=color, width=3)
    return marked


def on_start_crop(query_image, crop_state):
    if query_image is None:
        return (
            gr.update(),
            default_crop_state(),
            gr.update(value="Upload or select a query image first.", visible=True),
        )
    base = (crop_state or {}).get("original") or query_image.copy()
    return (
        base,
        {"active": True, "first_point": None, "original": base},
        gr.update(value="Crop mode: click **corner 1** (e.g. top-left) on the image above.", visible=True),
    )


def on_image_select(query_image, crop_state, query_record, use_gt_crop, evt: gr.SelectData):
    """Two clicks on the image: mark corner 1, then crop to the rectangle and search."""
    noop_outputs = tuple(gr.update() for _ in range(2 + len(APP["gallery_order"]) + gallery_count()))
    if query_image is None or not (crop_state or {}).get("active") or evt is None or evt.index is None:
        return (gr.update(), crop_state, gr.update(), *noop_outputs)

    x, y = int(evt.index[0]), int(evt.index[1])
    base = crop_state.get("original") or query_image.copy()
    if crop_state.get("first_point") is None:
        marked = draw_crop_marker(base, (x, y))
        next_state = {"active": True, "first_point": (x, y), "original": base}
        return (
            marked,
            next_state,
            gr.update(
                value=f"Corner 1 set at ({x}, {y}) — click **corner 2** (opposite corner) to crop & search.",
                visible=True,
            ),
            *noop_outputs,
        )

    x_1, y_1 = crop_state["first_point"]
    box = clamp_bounding_box(min(x_1, x), min(y_1, y), max(x_1, x), max(y_1, y), base.width, base.height)
    cropped = base.crop(box)
    next_state = {"active": False, "first_point": None, "original": base}
    hint = gr.update(
        value=f"Cropped to {cropped.width}×{cropped.height}px. Click **Reset crop** to restore original.",
        visible=True,
    )
    return (cropped, next_state, hint, *on_search(cropped, query_record, use_gt_crop))


def on_reset_crop(query_image, crop_state, query_record, use_gt_crop):
    original = (crop_state or {}).get("original") or query_image
    return (
        original,
        default_crop_state(),
        gr.update(value="", visible=False),
        *on_search(original, query_record, use_gt_crop),
    )


def on_search(query_image, query_record, use_gt_crop):
    use_gt_crop = bool(use_gt_crop) and (query_record is not None)
    active = set(active_pipeline_keys(use_gt_crop))
    show_multi = len(active) > 1
    accordion_updates = [gr.update(visible=(key in active)) for key in APP["gallery_order"]]
    image = query_image
    if image is None:
        return (
            gr.update(value=[], visible=show_multi),
            *accordion_updates,
            *[gr.update(value=[], elem_classes=["result-gallery"]) for _ in range(gallery_count())],
            "Upload a query image or press **Random test query**.",
        )
    retrieved = retrieve_all(image, query_record, use_gt_crop)
    true_item_id = query_record["item_id"] if query_record is not None else None
    preprocessed, result_galleries = render_all(retrieved, true_item_id)
    gallery_updates = []
    for gallery_items, (pipeline_key, feature_key, mode) in zip(result_galleries, database_order()):
        if pipeline_key in retrieved["pipelines"]:
            classes = gallery_status_classes(
                APP["pipelines"][pipeline_key],
                retrieved["databases"][(pipeline_key, feature_key, mode)],
                true_item_id,
            )
        else:
            classes = ["result-gallery"]
        gallery_updates.append(gr.update(value=gallery_items, elem_classes=classes))
    return (
        gr.update(value=preprocessed, visible=show_multi),
        *accordion_updates,
        *gallery_updates,
        format_info(retrieved, query_record, use_gt_crop),
    )


def on_upload(query_image, use_gt_crop):
    can_crop = query_image is not None
    return (
        None,
        default_crop_state(),
        gr.update(value="", visible=False),
        gr.update(interactive=can_crop),
        gr.update(interactive=can_crop),
        gr.update(value=False, interactive=False),
        *on_search(query_image, None, False),
    )


def on_random(use_gt_crop):
    if not APP["query_rows"]:
        active = set(active_pipeline_keys(False))
        show_multi = len(active) > 1
        accordion_updates = [gr.update(visible=(key in active)) for key in APP["gallery_order"]]
        return (
            None,
            None,
            default_crop_state(),
            gr.update(value="", visible=False),
            gr.update(interactive=False),
            gr.update(interactive=False),
            gr.update(value=False, interactive=False),
            gr.update(value=[], visible=show_multi),
            *accordion_updates,
            *[gr.update(value=[], elem_classes=["result-gallery"]) for _ in range(gallery_count())],
            "No evaluable query rows were found.",
        )
    query_record = random.choice(APP["query_rows"])
    query_image = read_zip_image(query_record["image_name"])
    return (
        query_image,
        query_record,
        default_crop_state(),
        gr.update(value="", visible=False),
        gr.update(interactive=False),
        gr.update(interactive=False),
        gr.update(value=True, interactive=False),
        *on_search(query_image, query_record, True),
    )


def build_demo():
    with gr.Blocks(title="DeepFashion In-shop Retrieval Demo", fill_width=True) as demo:
        query_state = gr.State(None)
        crop_state = gr.State({"active": False, "first_point": None, "original": None})
        result_galleries = []
        pipeline_accordions = []
        with gr.Row(equal_height=False, elem_id="main-layout"):
            with gr.Column(scale=1, elem_id="left-pane"):
                query_image = gr.Image(type="pil", label="Query image", height=300)
                search_button = gr.Button("Search", variant="primary")
                with gr.Row():
                    crop_button = gr.Button("Crop garment", interactive=False)
                    reset_crop_button = gr.Button("Reset crop", interactive=False)
                crop_hint = gr.Markdown("", visible=False)
                random_button = gr.Button(
                    f"Random test query ({len(APP['query_rows']):,} / "
                    f"{APP['total_front_view_queries']:,} front-view)"
                )
                use_gt_crop = gr.Checkbox(
                    label="Use dataset GT crop for BBox/Seg (eval.ipynb mode)",
                    value=False,
                    interactive=False,
                )
                preprocessed_gallery = gr.Gallery(
                    label="Pipeline query inputs (Raw / BBox / Seg)",
                    columns=3,
                    rows=1,
                    height="auto",
                    object_fit="contain",
                    visible=False,
                )
                info = gr.Markdown(
                    "Upload a query image or press **Random test query**.\n\n" + query_pool_note()
                )
            with gr.Column(scale=3, elem_id="right-pane"):
                with gr.Row(equal_height=False, elem_classes=["mode-split-row"]):
                    with gr.Column(scale=1):
                        gr.Markdown("### Non-routed (Flat search)")
                    with gr.Column(scale=1):
                        gr.Markdown("### Classifier-Routed search")
                for pipeline_key in APP["gallery_order"]:
                    pipeline = APP["pipelines"][pipeline_key]
                    with gr.Accordion(
                        label=f"{pipeline['label']} ({pipeline['gallery_size']:,} gallery images)",
                        open=True,
                        visible=(pipeline_key == "raw"),
                    ) as accordion:
                        pipeline_accordions.append(accordion)
                        for feature_key, feature_label in FEATURES:
                            with gr.Row(equal_height=False, elem_classes=["mode-split-row"]):
                                for mode, _ in SEARCH_MODES:
                                    with gr.Column(scale=1):
                                        scope = "whole gallery" if mode == "flat" else "predicted type only"
                                        result_galleries.append(
                                            gr.Gallery(
                                                label=(
                                                    f"{pipeline['label']} + {feature_label} — "
                                                    f"{'Flat' if mode == 'flat' else 'Routed'}: "
                                                    f"top {TOP_K} ({scope})"
                                                ),
                                                columns=5,
                                                rows=4,
                                                height="auto",
                                                object_fit="contain",
                                                elem_classes=["result-gallery"],
                                            )
                                        )
        outputs = [preprocessed_gallery, *pipeline_accordions, *result_galleries, info]
        search_button.click(on_search, [query_image, query_state, use_gt_crop], outputs)
        crop_button.click(on_start_crop, [query_image, crop_state], [query_image, crop_state, crop_hint])
        reset_crop_button.click(
            on_reset_crop,
            [query_image, crop_state, query_state, use_gt_crop],
            [query_image, crop_state, crop_hint, *outputs],
        )
        query_image.select(
            on_image_select,
            [query_image, crop_state, query_state, use_gt_crop],
            [query_image, crop_state, crop_hint, *outputs],
        )
        query_image.upload(
            on_upload,
            [query_image, use_gt_crop],
            [query_state, crop_state, crop_hint, crop_button, reset_crop_button, use_gt_crop, *outputs],
        )
        query_image.clear(
            on_upload,
            [query_image, use_gt_crop],
            [query_state, crop_state, crop_hint, crop_button, reset_crop_button, use_gt_crop, *outputs],
        )
        random_button.click(
            on_random,
            [use_gt_crop],
            [
                query_image,
                query_state,
                crop_state,
                crop_hint,
                crop_button,
                reset_crop_button,
                use_gt_crop,
                *outputs,
            ],
        )
        use_gt_crop.input(on_search, [query_image, query_state, use_gt_crop], outputs)
    return demo


# --------------------------------------------------------------------------------------
# Startup: resources, stats, self-check
# --------------------------------------------------------------------------------------


def run_startup_self_check(pipeline_key: str) -> dict[str, list[float]]:
    pipeline = APP["pipelines"][pipeline_key]
    scores = {}
    for feature_key, feature_label in FEATURES:
        similarities = []
        for row_index in range(min(3, pipeline["gallery_size"])):
            row = pipeline["gallery_rows"][row_index]
            image = read_zip_image(row["image_name"])
            if pipeline_key == "bbox":
                image = crop_bbox(image, row)
            if feature_key == "vgg":
                vector, _ = embed_vgg(pipeline, image)
            else:
                vector = embed_hog(image)
            similarity = float(vector[0] @ pipeline["embeddings"][feature_key][row_index])
            assert similarity > 0.99, (
                f"Self-check failed for {pipeline['label']} + {feature_label} "
                f"on gallery row {row_index}: cosine {similarity:.6f}"
            )
            similarities.append(similarity)
        scores[feature_key] = similarities
    return scores


def load_resources(outputs_dir: str, dataset_dir: str) -> None:
    outputs, dataset = Path(outputs_dir), Path(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose(
        [
            transforms.Resize(VGG_IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    pipelines, backbone = {}, None
    for spec in PIPELINES:
        pipeline = load_pipeline(spec, outputs, device)
        if pipeline is None:
            continue
        if backbone is None:
            backbone = build_backbone(pipeline["checkpoint"]).to(device).eval()
        del pipeline["checkpoint"]
        pipelines[pipeline["key"]] = pipeline

    if not pipelines:
        raise RuntimeError(f"No pipeline could be loaded from {outputs.resolve()} (need metadata, embeddings and classifiers)")

    query_frame = load_query_frame(dataset)
    clothes_type_by_key = dict(zip(query_frame["canonical_key"], query_frame["clothes_type"].astype(int)))
    seg_masks = load_query_seg_masks(dataset / "DeepFashion_segmentation_query.json", clothes_type_by_key)

    gallery_item_sets = [set(pipeline["gallery_item_ids"]) for pipeline in pipelines.values()]
    common_items = set.intersection(*gallery_item_sets)
    query_rows = query_frame.loc[query_frame["item_id"].isin(common_items)]
    if "seg" in pipelines and seg_masks:
        query_rows = query_rows.loc[query_rows["canonical_key"].isin(seg_masks)]

    APP.update(
        device=device,
        transform=transform,
        backbone=backbone,
        zip=zipfile.ZipFile(dataset / "img.zip"),
        zip_lock=threading.Lock(),
        pipelines=pipelines,
        gallery_order=[spec["key"] for spec in PIPELINES if spec["key"] in pipelines],
        query_seg_masks=seg_masks,
        query_rows=query_rows.reset_index(drop=True).to_dict("records"),
        total_front_view_queries=len(query_frame),
        query_item_count=int(query_rows["item_id"].nunique()),
    )

    print(f"Loaded {len(APP['gallery_order'])} of {len(PIPELINES)} pipelines on {device.type}: "
          f"{', '.join(pipelines[key]['label'] for key in APP['gallery_order'])}")
    print(f"Evaluable queries (front-view query rows present in every loaded gallery): {len(APP['query_rows']):,}")

    for pipeline_key in APP["gallery_order"]:
        pipeline = APP["pipelines"][pipeline_key]
        print(f"\n[{pipeline['label']}] {pipeline['gallery_size']:,} gallery images · {pipeline['item_count']:,} items")
        for feature_key, feature_label in FEATURES:
            sizes = {CLASS_NAMES[clothes_type - 1]: index.ntotal
                     for clothes_type, (index, _) in pipeline["routed"][feature_key].items()}
            print(f"  Routed {feature_label} sub-indexes: " + " · ".join(f"{name}={size:,}" for name, size in sizes.items()))
        if pipeline_key in SELF_CHECK_PIPELINES:
            scores = run_startup_self_check(pipeline_key)
            print("  Self-check cosine vs stored gallery rows: " + " · ".join(
                f"{feature_label} [{', '.join(f'{score:.6f}' for score in scores[feature_key])}]"
                for feature_key, feature_label in FEATURES
            ))
    print(f"\nDatabases: {database_count()} · result galleries: {gallery_count()}")


# --------------------------------------------------------------------------------------
# Self test / main
# --------------------------------------------------------------------------------------


def run_self_test(count: int = 5) -> None:
    expected_galleries = gallery_count()
    accordion_count = len(APP["gallery_order"])
    expected_outputs = 1 + accordion_count + expected_galleries + 1

    # The query widget is a plain gr.Image (PIL value). Exercise the 2-click crop:
    # corner 1 marks the image, corner 2 crops to the rectangle, reset restores it.
    crop_probe = Image.new("RGB", (120, 160), WHITE_BG)
    started_image, started_state, _ = on_start_crop(crop_probe, default_crop_state())
    assert started_state["active"] and started_state["first_point"] is None, "crop mode must start armed"
    assert started_image.size == crop_probe.size, "starting a crop must keep the image size"

    marked_image, marked_state, _, *_ = on_image_select(
        started_image, started_state, None, False, SimpleNamespace(index=[10, 10])
    )
    assert marked_state["first_point"] == (10, 10), "first click must record corner 1"
    assert marked_image.size == crop_probe.size, "first click must not crop yet"

    cropped_image, cropped_state, _, *_ = on_image_select(
        marked_image, marked_state, None, False, SimpleNamespace(index=[60, 80])
    )
    assert cropped_image.size == (50, 70), f"2-click crop size {cropped_image.size} != (50, 70)"
    assert not cropped_state["active"], "crop mode must switch off after the second click"

    restored_image, restored_state, _, *_ = on_reset_crop(cropped_image, cropped_state, None, False)
    assert restored_image.size == crop_probe.size, "reset crop must restore the original image"
    assert restored_state == default_crop_state(), "reset crop must clear the crop state"
    assert on_start_crop(None, default_crop_state())[2]["visible"] is True, "empty crop must warn"

    # The GT-crop toggle only makes sense for a dataset query: uploads force it off and
    # gray it out, while Random test query checks and locks it on. The crop buttons follow the
    # loaded image: enabled for an upload, grayed out for a random query or no image.
    upload_outputs = on_upload(crop_probe, True)
    assert len(upload_outputs) == 6 + expected_outputs, "on_upload output count mismatch"
    assert upload_outputs[3]["interactive"] is True, "uploading must enable the crop buttons"
    assert upload_outputs[4]["interactive"] is True, "uploading must enable the reset-crop button"
    assert upload_outputs[5]["value"] is False, "uploading must uncheck the GT-crop toggle"
    assert upload_outputs[5]["interactive"] is False, "uploading must gray out the GT-crop toggle"
    cleared_outputs = on_upload(None, True)
    assert len(cleared_outputs) == 6 + expected_outputs, "on_upload (cleared) output count mismatch"
    assert cleared_outputs[3]["interactive"] is False, "clearing must gray out the crop button"
    assert cleared_outputs[4]["interactive"] is False, "clearing must gray out the reset-crop button"
    random_outputs = on_random(False)
    assert len(random_outputs) == 7 + expected_outputs, "on_random output count mismatch"
    assert random_outputs[4]["interactive"] is False, "a random test query must gray out the crop button"
    assert random_outputs[5]["interactive"] is False, "a random test query must gray out the reset-crop button"
    assert random_outputs[6]["value"] is True, "a random test query must check the GT-crop toggle"
    assert random_outputs[6]["interactive"] is False, "a random test query must lock the GT-crop toggle"

    for query_index in range(1, count + 1):
        query_record = random.choice(APP["query_rows"])
        true_item_id = query_record["item_id"]
        true_type = int(query_record["clothes_type"])
        raw_image = read_zip_image(query_record["image_name"])
        # Both query-preprocessing modes are exercised on the first query (and the
        # realistic raw mode on the rest) so the toggle is covered without doubling every run.
        modes = (False, True) if query_index == 1 else (False,)

        print(f"\nQuery {query_index}/{count} · item {true_item_id} · true {CLASS_NAMES[true_type - 1]}")
        for use_gt_crop in modes:
            active_keys = active_pipeline_keys(use_gt_crop)
            retrieved = retrieve_all(raw_image, query_record, use_gt_crop)
            preprocessed, result_galleries = render_all(retrieved, true_item_id)
            search_outputs = on_search(raw_image, query_record, use_gt_crop)

            assert retrieved["active_pipelines"] == active_keys, "active pipeline list mismatch"
            assert sorted(retrieved["pipelines"]) == sorted(active_keys), (
                f"searched pipelines {sorted(retrieved['pipelines'])} != active {sorted(active_keys)}"
            )
            if use_gt_crop:
                assert len(retrieved["pipelines"]) == len(APP["gallery_order"]), (
                    "GT-crop mode must search every loaded pipeline"
                )
            else:
                assert len(retrieved["pipelines"]) == 1 and active_keys == ["raw"], (
                    "raw mode must search the Raw pipeline only"
                )

            assert len(preprocessed) == len(active_keys), "preprocessed gallery size mismatch"
            assert len(result_galleries) == expected_galleries, "result gallery count mismatch"
            for gallery, database_key in zip(result_galleries, database_order()):
                if database_key[0] in retrieved["pipelines"]:
                    expected = min(TOP_K, retrieved["databases"][database_key]["size"])
                    assert len(gallery) == expected, (
                        f"gallery size mismatch for {database_key}: {len(gallery)} != {expected}"
                    )
                else:
                    assert gallery == [], f"inactive pipeline gallery {database_key} should be empty"

            assert len(search_outputs) == expected_outputs, "on_search output count mismatch"
            preprocessed_update = search_outputs[0]
            accordion_updates = search_outputs[1 : 1 + accordion_count]
            ui_galleries = search_outputs[1 + accordion_count : -1]
            show_multi = len(active_keys) > 1
            assert bool(preprocessed_update["visible"]) == show_multi, (
                f"preprocessed gallery visibility {preprocessed_update['visible']} != {show_multi}"
            )
            assert len(preprocessed_update["value"]) == len(preprocessed), "preprocessed gallery not rendered"
            for pipeline_key, update in zip(APP["gallery_order"], accordion_updates):
                assert bool(update["visible"]) == (pipeline_key in active_keys), (
                    f"{pipeline_key} accordion visibility {update['visible']} does not match active pipelines"
                )
            galleries_per_pipeline = len(FEATURES) * len(SEARCH_MODES)
            gallery_chunks = [
                ui_galleries[index : index + galleries_per_pipeline]
                for index in range(0, len(ui_galleries), galleries_per_pipeline)
            ]
            for pipeline_key, pipeline_galleries in zip(APP["gallery_order"], gallery_chunks):
                is_active = pipeline_key in retrieved["pipelines"]
                for gallery_update, database_key in zip(pipeline_galleries, (
                    (pipeline_key, feature_key, mode)
                    for feature_key, _ in FEATURES
                    for mode, _ in SEARCH_MODES
                )):
                    if is_active:
                        expected = min(TOP_K, retrieved["databases"][database_key]["size"])
                        assert len(gallery_update["value"]) == expected, (
                            f"UI gallery size mismatch for {database_key}: "
                            f"{len(gallery_update['value'])} != {expected}"
                        )
                        pipeline = APP["pipelines"][pipeline_key]
                        hit_rank = first_hit_rank(
                            pipeline, retrieved["databases"][database_key]["hits"], true_item_id
                        )
                        expected_classes = ["result-gallery", "method-hit" if hit_rank is not None else "method-miss"]
                        assert gallery_update["elem_classes"] == expected_classes, (
                            f"UI gallery hit/miss classes mismatch for {database_key}: "
                            f"{gallery_update['elem_classes']} != {expected_classes}"
                        )
                    else:
                        assert gallery_update["value"] == [], (
                            f"UI gallery for inactive {database_key} should be empty"
                        )
                        assert gallery_update["elem_classes"] == ["result-gallery"], (
                            f"UI gallery for inactive {database_key} should be neutral, "
                            f"got {gallery_update['elem_classes']}"
                        )

            # No ground truth (uploaded image): every result gallery must stay neutral.
            neutral_outputs = on_search(raw_image, None, use_gt_crop)
            for gallery_update in neutral_outputs[1 + accordion_count : -1]:
                assert gallery_update["elem_classes"] == ["result-gallery"], (
                    f"result galleries must be neutral without ground truth, got {gallery_update['elem_classes']}"
                )
            # Empty query: neutral galleries with empty values, same output shape.
            empty_outputs = on_search(None, None, use_gt_crop)
            assert len(empty_outputs) == expected_outputs, "empty on_search output count mismatch"
            for gallery_update in empty_outputs[1 + accordion_count : -1]:
                assert gallery_update["value"] == [], "empty on_search must clear every result gallery"
                assert gallery_update["elem_classes"] == ["result-gallery"], (
                    "empty on_search must reset result galleries to neutral"
                )

            print(f"  mode: {'dataset GT crops (eval.ipynb)' if use_gt_crop else 'raw query only (realistic)'}"
                  f" · pipelines: {', '.join(APP['pipelines'][key]['label'] for key in active_keys)}")
            for pipeline_key in active_keys:
                pipeline = APP["pipelines"][pipeline_key]
                pipeline_result = retrieved["pipelines"][pipeline_key]
                predicted_type = pipeline_result["predicted_type"]
                query_size = pipeline_result["image"].size
                if not use_gt_crop:
                    assert query_size == raw_image.size, f"{pipeline['label']} query image changed in raw mode"
                print(
                    f"    {pipeline['label']:<10} pred {CLASS_NAMES[predicted_type - 1]:<10} "
                    f"conf {float(pipeline_result['probabilities'][predicted_type - 1]):.3f} "
                    f"query {query_size[0]}x{query_size[1]}"
                    f"{'' if predicted_type == true_type else '  (misrouted)'}"
                )
                for feature_key, feature_label in FEATURES:
                    flat = retrieved["databases"][(pipeline_key, feature_key, "flat")]
                    routed = retrieved["databases"][(pipeline_key, feature_key, "routed")]
                    flat_rank = first_hit_rank(pipeline, flat["hits"], true_item_id)
                    routed_rank = first_hit_rank(pipeline, routed["hits"], true_item_id)
                    print(
                        f"      + {feature_label:<7} flat {flat['size']:>6,} img rank {str(flat_rank):>4} · "
                        f"routed {routed['size']:>6,} img rank {str(routed_rank):>4}"
                    )

            if use_gt_crop and "bbox" in APP["pipelines"]:
                box = clamp_bounding_box(
                    query_record["x_1"], query_record["y_1"], query_record["x_2"], query_record["y_2"],
                    raw_image.width, raw_image.height,
                )
                if box != (0, 0, raw_image.width, raw_image.height):
                    bbox_size = retrieved["pipelines"]["bbox"]["image"].size
                    assert bbox_size != raw_image.size, (
                        f"GT bbox crop did not change the query image size on item {true_item_id}: {bbox_size}"
                    )

    build_demo()
    print(f"\nSelf-test passed: {count} queries x {expected_galleries} galleries rendered; Gradio UI built cleanly.")


def main():
    args = parse_args()
    load_resources(args.outputs_dir, args.dataset_dir)
    if args.self_test:
        run_self_test()
        return
    build_demo().launch(server_port=args.port, share=args.share, css=CUSTOM_CSS)


if __name__ == "__main__":
    main()
