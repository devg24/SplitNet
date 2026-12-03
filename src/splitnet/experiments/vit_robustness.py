"""49-token ViT reconstruction attacker, trained locally with the 120-epoch recipe.

Also re-scores the saved 120-epoch 196/147/98 decoders on tokens recomputed on this machine
(a hardware reproduction check) and saves TEST reconstructions for the re-identification check.

Inputs come from misc/artifacts/vit_privacy_epochs_120.zip, extracted to
results/vit/reconstruction/tokens_49/src/, plus checkpoints/deit_tiny_fb_in1k.pt.

    python -m splitnet.experiments.vit_robustness --epochs 120
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from splitnet.experiments.robustness import save_csv, save_json
from splitnet.attacks.reconstruction import image_metrics
from splitnet.models.vit import SplitViT, backbone_sha256, load_head, merge_to_budget

SEED = 707
SOURCE = Path("results/vit/reconstruction/tokens_49/src/vit_privacy_results")
OUT = Path("results/vit/reconstruction/tokens_49")
ORIGINAL_BACKBONE = "312971a8ba07a912582d3dbc800897fdc102baaa67c16ebfd71877b1a5b84fe8"
ORIGINAL_120 = {"196": 0.8665, "147": 0.8165, "98": 0.7782}


class TokenDecoder(nn.Module):
    """Identical to src/notebooks/vit_reconstruction.py (155,571 parameters)."""

    def __init__(self, dim=192, width=64):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.positions = nn.Parameter(torch.randn(1, 197, width) * .02)
        self.queries = nn.Parameter(torch.randn(1, 64, width) * .02)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.refine = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.rgb = nn.Sequential(
            nn.Conv2d(width, 128, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),
            nn.Conv2d(16, 3, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, tokens):
        tokens = self.input(tokens) + self.positions[:, :tokens.shape[1]]
        query = self.queries.expand(len(tokens), -1, -1)
        result = query + self.attention(query, tokens, tokens, need_weights=False)[0]
        result = result + self.refine(self.norm(result))
        return self.rgb(result.transpose(1, 2).reshape(len(tokens), -1, 8, 8))


@torch.no_grad()
def cache_tokens(model, dataset, indices, budgets, device, batch_size=64):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    caches = {keep: [] for keep in budgets}
    labels = []
    for images, y in loader:
        tokens = model.edge(images.to(device))
        for keep in budgets:
            caches[keep].append(merge_to_budget(tokens, keep).half().cpu())
        labels.append(y)
    return {keep: torch.cat(v) for keep, v in caches.items()}, torch.cat(labels)


def targets(dataset, indices):
    return torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).float().div_(255)


@torch.no_grad()
def score(decoder, cache, images, device, batch_size=128):
    decoder.eval()
    values, outputs = [], []
    for tokens, original in zip(cache.split(batch_size), images.split(batch_size)):
        prediction = decoder(tokens.to(device).float())
        values.append(image_metrics(prediction, original.to(device)).cpu())
        outputs.append(prediction.cpu())
    return torch.cat(values), torch.cat(outputs)


def fit(cache, images, tune_cache, tune_images, epochs, device, batch_size=64):
    torch.manual_seed(SEED)
    decoder = TokenDecoder().to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=.001, weight_decay=.001)
    rng = torch.Generator().manual_seed(SEED + 1)
    history, best, best_epoch, snapshots = [], float("inf"), 0, {}
    for epoch in range(1, epochs + 1):
        decoder.train()
        for batch in torch.randperm(len(cache), generator=rng).split(batch_size):
            loss = nn.functional.mse_loss(decoder(cache[batch].to(device).float()), images[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        tuning_mse = score(decoder, tune_cache, tune_images, device)[0][:, 0].mean().item()
        history.append({"epoch": epoch, "tuning_mse": tuning_mse})
        if tuning_mse < best:
            best, best_epoch = tuning_mse, epoch
            weights = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
        if epoch in (20, 60, 120, epochs):
            snapshots[epoch] = (best_epoch, dict(weights))
        if epoch % 10 == 0:
            print(f"epoch {epoch}: tuning MSE {tuning_mse:.5f} (best {best_epoch})", flush=True)
    return snapshots, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    started = time.perf_counter()
    device = torch.device(args.device)
    from timm.data import create_transform, resolve_model_data_config
    from torchvision.datasets import CIFAR10

    model = SplitViT(pretrained=True, backbone_weights="checkpoints/deit_tiny_fb_in1k.pt")
    if backbone_sha256(model) != ORIGINAL_BACKBONE:
        raise SystemExit("Backbone differs from the original ViT run")
    load_head(model, SOURCE / "original_vit/cifar10_head.pt")
    model = model.to(device).eval()
    transform = create_transform(**resolve_model_data_config(model.backbone), is_training=False)
    train = CIFAR10("data", train=True, download=False, transform=transform)
    test = CIFAR10("data", train=False, download=False, transform=transform)
    parts = json.loads((SOURCE / "partitions.json").read_text())
    budgets = (196, 147, 98, 49)

    print("Caching tokens", flush=True)
    caches = {}
    for name, dataset in (("decoder_train", train), ("decoder_tuning", train), ("test", test)):
        caches[name], labels = cache_tokens(model, dataset, parts[name], budgets, device)
        if name == "test":
            test_labels = labels
    images = {name: targets(train if name != "test" else test, parts[name])
              for name in ("decoder_train", "decoder_tuning", "test")}

    rows, recon = [], {}
    # Classification on the same 512 TEST images, every budget.
    with torch.no_grad():
        for keep in budgets:
            logits = torch.cat([model.cloud(t.to(device).float()).cpu() for t in caches["test"][keep].split(128)])
            rows.append({"check": "accuracy_512", "keep": keep, "value": float((logits.argmax(1) == test_labels).float().mean())})

    # Hardware reproduction: saved T4-trained decoders on Mac-computed tokens.
    for keep in (196, 147, 98):
        decoder = TokenDecoder()
        decoder.load_state_dict(torch.load(SOURCE / f"decoder_{keep}.pt", map_location="cpu", weights_only=True))
        values, outputs = score(decoder.to(device), caches["test"][keep], images["test"], device)
        recon[keep] = outputs.half()
        rows.append({"check": "saved_120ep_decoder_ssim", "keep": keep, "value": values[:, 2].mean().item(),
                     "original": ORIGINAL_120[str(keep)]})
        rows.append({"check": "saved_120ep_decoder_psnr", "keep": keep, "value": values[:, 1].mean().item()})
        print(rows[-2], flush=True)

    # New 49-token attacker.
    snapshots, history = fit(caches["decoder_train"][49], images["decoder_train"],
                             caches["decoder_tuning"][49], images["decoder_tuning"], args.epochs, device)
    for budget, (best_epoch, state) in sorted(snapshots.items()):
        decoder = TokenDecoder()
        decoder.load_state_dict(state)
        values, outputs = score(decoder.to(device), caches["test"][49], images["test"], device)
        rows.append({"check": f"new_49_decoder_ssim_max{budget}", "keep": 49, "value": values[:, 2].mean().item(),
                     "selected_epoch": best_epoch})
        rows.append({"check": f"new_49_decoder_psnr_max{budget}", "keep": 49, "value": values[:, 1].mean().item()})
        print(rows[-2], flush=True)
        if budget == args.epochs:
            recon[49] = outputs.half()
            torch.save(state, OUT / "decoder_49.pt")
    save_csv(OUT / "results.csv", [{"check": r["check"], "keep": r["keep"], "value": r["value"],
                                    "original": r.get("original", ""), "selected_epoch": r.get("selected_epoch", "")}
                                   for r in rows])
    torch.save({"reconstructions": recon, "originals": images["test"].half(), "indices": parts["test"]},
               OUT / "test_reconstructions.pt")
    save_json(OUT / "run.json", {"epochs": args.epochs, "device": str(device), "torch": torch.__version__,
                                 "history_49": history, "elapsed_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
