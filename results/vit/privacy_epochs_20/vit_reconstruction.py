"""Train token-budget-aware reconstruction attackers for the frozen ViT experiment."""
import argparse
import hashlib
import io
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import timm
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from timm.data import create_transform, resolve_model_data_config
from PIL import Image, ImageDraw

from splitnet_vit_extension import SplitViT, merge_tokens, BUDGETS, save_json, save_csv
from vit_privacy_metrics import image_metrics

SEED = 707


class TokenDecoder(nn.Module):
    """Learn spatial queries over the actual transmitted token sequence."""

    def __init__(self, dim=192, width=64):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        # Wire order is observable; let the attacker exploit it, including the
        # known patch order in the unmerged baseline. No hidden merge map is used.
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
def cache_tokens(model, dataset, indices, keep, device, batch_size):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    return torch.cat([
        merge_tokens(model.edge(images.to(device)), keep).half().cpu()
        for images, _ in loader
    ])


def targets(dataset, indices):
    return torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).float().div_(255)


@torch.no_grad()
def classification(model, cache, labels, device, batch_size):
    predictions = torch.cat([
        model.head(model.suffix(tokens.to(device).float())).argmax(1).cpu()
        for tokens in cache.split(batch_size)
    ])
    return int(predictions.eq(labels).sum())


@torch.no_grad()
def score(decoder, cache, images, device, batch_size, mean_image=None):
    values, previews = [], []
    decoder.eval()
    for tokens, original in zip(cache.split(batch_size), images.split(batch_size)):
        original = original.to(device)
        prediction = (decoder(tokens.to(device).float()) if mean_image is None
                      else mean_image.to(device).expand_as(original))
        values.append(image_metrics(prediction, original).cpu())
        if len(previews) == 0:
            previews.append(prediction[:4].cpu())
    return torch.cat(values), previews[0]


def fit(cache, images, tuning_cache, tuning_images, args, device):
    # Same initialization and example shuffle at every budget.
    torch.manual_seed(SEED)
    decoder = TokenDecoder().to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=.001, weight_decay=.001)
    rng = torch.Generator().manual_seed(SEED + 1)
    history, best, best_epoch = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        decoder.train()
        total = 0.0
        for batch in torch.randperm(len(cache), generator=rng).split(args.batch_size):
            prediction = decoder(cache[batch].to(device).float())
            loss = nn.functional.mse_loss(prediction, images[batch].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        values, _ = score(decoder, tuning_cache, tuning_images, device, args.batch_size)
        tuning_mse = values[:, 0].mean().item()
        history.append(dict(epoch=epoch, training_mse=total/len(cache), tuning_mse=tuning_mse))
        if tuning_mse < best:
            best, best_epoch = tuning_mse, epoch
            weights = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}: training MSE {total/len(cache):.5f}, tuning MSE {tuning_mse:.5f}", flush=True)
    decoder.load_state_dict(weights)
    return decoder.eval(), history, best_epoch


def preview(path, originals, predictions):
    labels = ["Original CIFAR-10", "Fixed TRAIN mean", "196 tokens", "147 tokens", "98 tokens"]
    canvas = Image.new("RGB", (5 * 150, 450), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, images) in enumerate(zip(labels, [originals[:4], *predictions])):
        draw.text((col * 150 + 75, 10), label, fill="black", anchor="mt")
        for row, image in enumerate(images):
            pixels = image.mul(255).round().clamp(0,255).byte().permute(1,2,0).numpy()
            canvas.paste(Image.fromarray(pixels).resize((96,96),Image.Resampling.NEAREST), (col*150+27,30+row*104))
    canvas.save(path)


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.input_zip) as archive:
        original_run = json.loads(archive.read("vit_results/run.json"))
        original_parts = json.loads(archive.read("vit_results/partitions.json"))
        head_bytes = archive.read("vit_results/cifar10_head.pt")
    if original_run["model"] != "deit_tiny_patch16_224.fb_in1k":
        raise ValueError("Unexpected input backbone")
    model = SplitViT(pretrained=True, split=original_run["split_after_block"]).to(device).eval()
    digest = hashlib.sha256()
    for name, value in model.backbone.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    if digest.hexdigest() != original_run["backbone_state_sha256"]:
        raise ValueError("Pretrained backbone differs from your original ViT run")
    model.head.load_state_dict(torch.load(io.BytesIO(head_bytes), map_location=device, weights_only=True))
    transform = create_transform(**resolve_model_data_config(model.backbone), is_training=False)
    CIFAR10.url = "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz"
    train_data = CIFAR10("data", train=True, download=True, transform=transform)
    test_data = CIFAR10("data", train=False, download=True, transform=transform)
    train_indices = original_parts["train"]["train"]
    tune_indices = original_parts["train"]["head_tuning"]
    occupied = {index for group in original_parts["train"].values() for index in group}
    order = torch.randperm(50000, generator=torch.Generator().manual_seed(SEED)).tolist()
    holdout_indices = [i for i in order if i not in occupied][:args.holdout_count]
    test_indices = original_parts["test_accuracy"][:args.test_count]
    if len(test_indices) != args.test_count or len(holdout_indices) != args.holdout_count:
        raise ValueError("Insufficient held-out images")
    partitions = dict(decoder_train=train_indices, decoder_tuning=tune_indices,
                      train_holdout=holdout_indices, test=test_indices)
    for name, indices in partitions.items():
        limit = len(test_data) if name == "test" else len(train_data)
        if not indices or len(set(indices)) != len(indices) or not all(0 <= i < limit for i in indices):
            raise ValueError(f"Invalid or duplicate indices in {name}")
    train_groups = [set(partitions[name]) for name in ("decoder_train", "decoder_tuning", "train_holdout")]
    if any(train_groups[i] & train_groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Decoder training, tuning, and held-out TRAIN images overlap")
    save_json(out / "partitions.json", partitions)
    train_targets, tune_targets = targets(train_data,train_indices), targets(train_data,tune_indices)
    holdout_targets, test_targets = targets(train_data,holdout_indices), targets(test_data,test_indices)
    mean_image = train_targets.mean(0, keepdim=True)
    previews = {"train_holdout": [], "test": []}
    rows, per_image, training, utility = [], [], {}, []
    for keep in BUDGETS:
        print(f"Budget {keep}: caching FP16 received activations", flush=True)
        caches = [
            cache_tokens(model, ds, ids, keep, device, args.batch_size)
            for ds, ids in ((train_data, train_indices), (train_data, tune_indices),
                            (train_data, holdout_indices), (test_data,test_indices))
        ]
        correct = classification(model, caches[3], torch.tensor(test_data.targets)[test_indices], device, args.batch_size)
        utility.append(dict(keep=keep, samples=len(test_indices), correct=correct,
                            accuracy_pct=100*correct/len(test_indices),
                            activation_bytes=(keep+1)*192*2))
        save_csv(out / "utility.csv", utility)
        decoder, history, best_epoch = fit(caches[0],train_targets,caches[1],tune_targets,args,device)
        training[str(keep)] = dict(best_epoch=best_epoch, history=history,
                                  parameters=sum(p.numel() for p in decoder.parameters()))
        torch.save(decoder.cpu().state_dict(), out / f"decoder_{keep}.pt")
        decoder.to(device)
        for split, cached, images, indices in (
            ("train_holdout",caches[2],holdout_targets,holdout_indices),
            ("test",caches[3],test_targets,test_indices),
        ):
            for name, control in (("decoder",None),("mean",mean_image)):
                values, examples = score(decoder,cached,images,device,args.batch_size,control)
                if not torch.isfinite(values).all():
                    raise RuntimeError("Non-finite image metrics")
                row = dict(split=split,keep=keep,attacker=name,samples=len(images),
                           **dict(zip(("mse","psnr_db","ssim"),values.mean(0).tolist())))
                rows.append(row)
                for index, metrics in zip(indices,values.tolist()):
                    per_image.append(dict(split=split,keep=keep,attacker=name,index=index,
                                          **dict(zip(("mse","psnr_db","ssim"),metrics))))
                if name == "decoder":
                    previews[split].append(examples)
                elif keep == BUDGETS[0]:
                    previews[split].insert(0, examples)
        save_csv(out / "metrics.csv",rows)
        save_csv(out / "per_image.csv",per_image)
        save_json(out / "training.json",training)
        del caches, decoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    preview(out / "train_holdout_examples.png",holdout_targets,previews["train_holdout"])
    preview(out / "test_examples.png",test_targets,previews["test"])
    metadata = dict(
        seed=SEED,epochs=args.epochs,batch_size=args.batch_size,
        device=str(device),device_name=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
        torch=torch.__version__,timm=timm.__version__,backbone_sha256=digest.hexdigest(),
        source_zip_sha256=hashlib.sha256(Path(args.input_zip).read_bytes()).hexdigest(),
        split_after_block=model.split,
        head_sha256=hashlib.sha256(head_bytes).hexdigest(),
        scope="Frozen original ViT; FP16 activations including CLS; one separate decoder per token budget. Observed wire order is available, but no hidden merge maps or original patch positions beyond information in received embeddings and wire order.",
        targets="Original CIFAR-10 32x32 RGB in [0,1]; classifier input uses original experiment's 224x224 preprocessing.",
        decoder="Learned wire-order embeddings (197 slots at every budget), 64 learned spatial queries, width 64, cross-attention (4 heads), MLP, convolution/pixel-shuffle RGB output",
        optimizer="AdamW, learning rate .001, weight decay .001, MSE, best tuning epoch",
        mean_control="Fixed pixelwise mean of decoder fitting images only; same image for every example and budget",
        attacker_knowledge="Paired auxiliary TRAIN images and boundary activations, model/preprocessing, token budget, and received wire order; no held-out reconstruction targets used for fitting or selection",
        utility_scope="Reevaluated original frozen classifier on the exact TEST subset used for reconstruction; classification baseline is the 196-token ViT",
        metrics="Per-image RGB MSE, PSNR peak 1 capped at 120dB, SSIM 11x11 Gaussian sigma1.5 valid windows",
        elapsed_seconds=time.perf_counter()-started,
    )
    save_json(out / "run.json",metadata)
    print("Completed; saved",out,flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input-zip",default="splitnet_vit_results.zip")
    parser.add_argument("--output",default="vit_privacy_results")
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--test-count",type=int,default=512)
    parser.add_argument("--holdout-count",type=int,default=512)
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.test_count,args.holdout_count)<1:
        parser.error("Positive counts required")
    run(args)
