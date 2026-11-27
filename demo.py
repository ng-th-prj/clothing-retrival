"""Gradio demo for DeepFashion In-shop clothes retrieval (Raw + VGG-16 fc7 + FAISS).

Run: uv run python demo.py --outputs-dir ../backup
"""

import argparse
import io
import random
import threading
import zipfile
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASS_NAMES = ["upper-body", "lower-body", "full-body"]
LABEL_TO_CLOTHES_TYPE = {0: 1, 1: 2, 2: 3}
TOP_K = 20

APP: dict = {}


class VGG16ClothesClassifier(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        backbone = models.vgg16(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.fc_layers = nn.Sequential(*list(backbone.classifier.children())[:6])
        self.head = nn.Linear(4096, num_classes)

    def forward(self, images):
        pooled = self.avgpool(self.features(images))
        embeddings = self.fc_layers(torch.flatten(pooled, 1))
        return embeddings, self.head(embeddings)


def parse_args():
    parser = argparse.ArgumentParser(description="DeepFashion In-shop retrieval demo")
    parser.add_argument("--outputs-dir", default="outputs", help="Directory holding raw/ and classifier/ artifacts")
    parser.add_argument("--dataset-dir", default="dataset", help="Directory holding img.zip and the annotation lists")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--self-test", action="store_true", help="Run 5 random queries headless and exit")
    return parser.parse_args()


def read_zip_image(image_name: str) -> Image.Image:
    with APP["zip_lock"]:
        payload = APP["zip"].read(image_name)
    with Image.open(io.BytesIO(payload)) as opened_image:
        return opened_image.convert("RGB")


def embed_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    tensor = APP["transform"](image.convert("RGB")).unsqueeze(0).to(APP["device"])
    with torch.inference_mode():
        embeddings, logits = APP["model"](tensor)
    vector = np.ascontiguousarray(embeddings.float().cpu().numpy(), dtype=np.float32)
    faiss.normalize_L2(vector)
    probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    return vector, probabilities


def load_resources(outputs_dir: str, dataset_dir: str) -> None:
    outputs, dataset = Path(outputs_dir), Path(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = pd.read_csv(outputs / "raw" / "metadata_raw.csv")
    gallery_mask = (metadata["evaluation_status"] == "gallery").to_numpy()
    metadata = metadata.loc[gallery_mask].reset_index(drop=True)
    embeddings = np.load(outputs / "raw" / "embeddings_raw_vgg16.npy")[gallery_mask]
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    assert len(metadata) == len(embeddings), "metadata and embeddings are not aligned"

    checkpoint = torch.load(outputs / "classifier" / "vgg16_clothes_type_raw.pt", map_location="cpu", weights_only=False)
    model = VGG16ClothesClassifier(num_classes=int(checkpoint["num_classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.eval().to(device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    gallery_types = metadata["clothes_type"].to_numpy()
    flat_index = faiss.IndexFlatIP(embeddings.shape[1])
    flat_index.add(embeddings)
    type_indexes = {}
    for clothes_type in (1, 2, 3):
        row_indices = np.flatnonzero(gallery_types == clothes_type)
        type_index = faiss.IndexFlatIP(embeddings.shape[1])
        type_index.add(np.ascontiguousarray(embeddings[row_indices]))
        type_indexes[clothes_type] = (type_index, row_indices)

    bbox_table = pd.read_csv(dataset / "list_bbox_inshop.txt", sep=r"\s+", skiprows=1)
    eval_table = pd.read_csv(dataset / "list_eval_partition.txt", sep=r"\s+", skiprows=1)
    query_rows = bbox_table.loc[bbox_table["pose_type"] == 1].merge(
        eval_table.loc[eval_table["evaluation_status"] == "query"], on="image_name", how="inner"
    )
    query_rows = query_rows[query_rows["item_id"].isin(set(metadata["item_id"]))].reset_index(drop=True)

    APP.update(
        device=device,
        model=model,
        transform=transform,
        zip=zipfile.ZipFile(dataset / "img.zip"),
        zip_lock=threading.Lock(),
        gallery_names=metadata["image_name"].tolist(),
        gallery_item_ids=metadata["item_id"].tolist(),
        flat_index=flat_index,
        type_indexes=type_indexes,
        query_rows=query_rows.to_dict("records"),
    )

    print(f"Gallery front-view images: {len(APP['gallery_names']):,} ({metadata['item_id'].nunique():,} items)")
    print("Routed sub-index sizes:", {CLASS_NAMES[t - 1]: i.ntotal for t, (i, _) in type_indexes.items()})
    print(f"Evaluable query rows: {len(APP['query_rows']):,}")

    similarities = []
    for row_index in range(3):
        vector, _ = embed_image(read_zip_image(APP["gallery_names"][row_index]))
        similarity = float(vector[0] @ embeddings[row_index])
        assert similarity > 0.99, f"Self-check failed on gallery row {row_index}: cosine {similarity:.6f}"
        similarities.append(similarity)
    print("Startup self-check cosine similarity vs stored gallery rows:", [f"{s:.6f}" for s in similarities])


def rank_gallery(index, vector: np.ndarray, row_indices: np.ndarray) -> list[tuple[float, int]]:
    k = min(TOP_K, index.ntotal)
    scores, positions = index.search(vector, k)
    return [(float(score), int(row_indices[position])) for score, position in zip(scores[0], positions[0])]


def retrieve(image: Image.Image) -> dict:
    vector, probabilities = embed_image(image)
    predicted_type = LABEL_TO_CLOTHES_TYPE[int(probabilities.argmax())]
    type_index, type_rows = APP["type_indexes"][predicted_type]
    return {
        "probabilities": probabilities,
        "predicted_type": predicted_type,
        "flat_hits": rank_gallery(APP["flat_index"], vector, np.arange(len(APP["gallery_names"]))),
        "routed_hits": rank_gallery(type_index, vector, type_rows),
        "flat_size": APP["flat_index"].ntotal,
        "routed_size": type_index.ntotal,
    }


def first_hit_rank(hits: list[tuple[float, int]], true_item_id: str) -> int | None:
    for rank, (_, row) in enumerate(hits, start=1):
        if APP["gallery_item_ids"][row] == true_item_id:
            return rank
    return None


def render_gallery(hits: list[tuple[float, int]], true_item_id: str | None) -> list[tuple[Image.Image, str]]:
    gallery = []
    for rank, (score, row) in enumerate(hits, start=1):
        item_id = APP["gallery_item_ids"][row]
        display_image = read_zip_image(APP["gallery_names"][row])
        display_image.thumbnail((256, 256))
        caption = f"#{rank} · {item_id} · {score:.3f}"
        gallery.append((display_image, ("✅ " + caption) if item_id == true_item_id else caption))
    return gallery


def format_info(retrieved: dict, true_item_id: str | None, true_type: int | None) -> str:
    probabilities, predicted_type = retrieved["probabilities"], retrieved["predicted_type"]
    sections = [
        "#### Clothes-type prediction\n"
        + " · ".join(f"{name} {float(probabilities[label]):.3f}" for label, name in enumerate(CLASS_NAMES))
        + f"\n\nRouted to **{CLASS_NAMES[predicted_type - 1]}**"
    ]
    if true_item_id is not None:
        routing = "correct ✅" if int(true_type) == predicted_type else "incorrect ❌"
        sections.append(
            f"#### Ground truth\nitem **{true_item_id}** · type **{CLASS_NAMES[int(true_type) - 1]}** · routing {routing}"
        )
    for title, hits, size in (
        ("Flat search", retrieved["flat_hits"], retrieved["flat_size"]),
        ("Classifier-routed search", retrieved["routed_hits"], retrieved["routed_size"]),
    ):
        body = f"#### {title} · {size:,} images searched"
        if true_item_id is not None:
            rank = first_hit_rank(hits, true_item_id)
            body += f"\n\nFirst correct match: **rank {rank}**" if rank else f"\n\nFirst correct match: not in top {TOP_K}"
        sections.append(body)
    return "\n\n".join(sections)


def search(query_image, truth=None):
    true_item_id, true_type = truth or (None, None)
    if query_image is None:
        return [], [], "Upload a query image or press **Random test query**."
    retrieved = retrieve(query_image)
    return (
        render_gallery(retrieved["flat_hits"], true_item_id),
        render_gallery(retrieved["routed_hits"], true_item_id),
        format_info(retrieved, true_item_id, true_type),
    )


def on_upload(query_image):
    return (None, *search(query_image))


def on_random():
    row = random.choice(APP["query_rows"])
    true_item_id, true_type = row["item_id"], int(row["clothes_type"])
    query_image = read_zip_image(row["image_name"])
    truth = (true_item_id, true_type)
    return query_image, truth, *search(query_image, truth)


def build_demo():
    with gr.Blocks(title="DeepFashion In-shop Retrieval Demo") as demo:
        true_item = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                query_image = gr.Image(type="pil", label="Query image")
                search_button = gr.Button("Search", variant="primary")
                random_button = gr.Button("Random test query")
                info = gr.Markdown("Upload a query image or press **Random test query**.")
            with gr.Column(scale=3):
                flat_gallery = gr.Gallery(label="Flat search: top 20 (whole gallery)", columns=10, rows=2,
                                          height="auto", object_fit="contain")
                routed_gallery = gr.Gallery(label="Classifier-routed search: top 20 (predicted type only)",
                                            columns=10, rows=2, height="auto", object_fit="contain")
        search_button.click(search, [query_image, true_item], [flat_gallery, routed_gallery, info])
        query_image.upload(on_upload, [query_image], [true_item, flat_gallery, routed_gallery, info])
        random_button.click(on_random, None, [query_image, true_item, flat_gallery, routed_gallery, info])
    return demo


def run_self_test(count: int = 5) -> None:
    for _ in range(count):
        row = random.choice(APP["query_rows"])
        true_item_id, true_type = row["item_id"], int(row["clothes_type"])
        retrieved = retrieve(read_zip_image(row["image_name"]))
        predicted_type = retrieved["predicted_type"]
        flat_gallery = render_gallery(retrieved["flat_hits"], true_item_id)
        routed_gallery = render_gallery(retrieved["routed_hits"], true_item_id)
        assert len(flat_gallery) == min(TOP_K, retrieved["flat_size"]), "flat gallery size mismatch"
        assert len(routed_gallery) == min(TOP_K, retrieved["routed_size"]), "routed gallery size mismatch"
        print(
            f"true_item={true_item_id} true_type={CLASS_NAMES[true_type - 1]} "
            f"pred={CLASS_NAMES[predicted_type - 1]} ({float(retrieved['probabilities'][predicted_type - 1]):.3f}) "
            f"flat_rank={first_hit_rank(retrieved['flat_hits'], true_item_id)} "
            f"routed_rank={first_hit_rank(retrieved['routed_hits'], true_item_id)} "
            f"galleries={len(flat_gallery)}/{len(routed_gallery)}"
        )


def main():
    args = parse_args()
    load_resources(args.outputs_dir, args.dataset_dir)
    if args.self_test:
        run_self_test()
        return
    build_demo().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
