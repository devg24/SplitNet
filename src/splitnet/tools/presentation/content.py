"""Write slides/source/content.json, the shared source for the Beamer PDF and the PowerPoint deck.

Story: what should the edge send? Each contribution tests a shortcut and asks what it buys.
Numbers come from results/ (see each slide's source line).
Run: python -m splitnet.tools.presentation.content
"""
import json
from pathlib import Path

from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT


def slide(title, body=(), table=None, image=None, source="", notes="", appendix=False):
    return dict(title=title, body=list(body), table=table, image=image, source=source, notes=notes,
                appendix=appendix)


SLIDES = [
    slide("SplitNet",
          ["What should the edge send?",
           "Three tempting shortcuts in split inference, measured on CIFAR-10",
           "Soaiba Nuzhat · Anoushka Khajanchi · Dev Goyal\nCOMS 6998 · Fall 2026"],
          notes="Open with the question, not the method. Split inference promises that the cloud sees features "
                "instead of your photo. We test three cheap ways to make that promise true and measure what each "
                "one actually buys."),
    slide("What should the edge send?",
          ["1  Add noise or split deeper (VGG)",
           "2  Send fewer tokens (ViT)",
           "3  Adapt to the network (packet-shaped links)",
           "Each looks like it should help. We measure what it actually buys."],
          source="Report: Introduction",
          notes="Each shortcut improves one of reconstruction, bytes or deadlines. The talk asks what each costs on "
                "the other axes. Keep the baselines separate: VGG and ViT have different accuracy references."),
    slide("The cloud can inspect the transmitted representation",
          ["Edge computes features → network carries representation → cloud predicts",
           "An honest-but-curious cloud can also try to reconstruct the image.",
           "We measure accuracy, reconstruction, identifiability, bytes and latency."],
          source="Report: System and Threat Model",
          notes="The cloud knows the model, split, precision and noise level, and can train on CIFAR-10 TRAIN images. "
                "It already sees the predicted class, so the target is the image itself. Identifiability means: can "
                "the reconstruction be matched back to its original among 512 test images? No formal differential "
                "privacy is claimed."),
    slide("Shortcut 1  Forty VGG settings",
          ["5 split points × 2 precisions × 4 noise levels",
           "10,000 TEST images for accuracy; 512 for reconstruction",
           "All 40 meet the 2-point budget; FP16 also meets it across three noise seeds"],
          source="results/vgg/main; results/vgg/noise_sweep",
          notes="Noise levels 0, 0.05, 0.20 and 0.50 were selected on TRAIN before TEST. Seeds 405 and 406 move any FP16 "
                "setting by at most 0.28 points; the worst case is 90.89% at Pool 1, alpha 0.50. Attackers: one clean "
                "and one noise-aware decoder per pool, first trained for 8 epochs, then retrained for 120."),
    slide("Depth hides the image; a weak attacker understates shallow leakage",
          ["120-epoch attacker: SSIM 0.964 at Pool 1, 0.145 at Pool 5. The 8-epoch one was off by up to 0.09."],
          image="attacker_identity.png", source="results/vgg/attacker_duration; results/comparison/reidentification",
          notes="Left: the original 8-epoch attacker was still improving at Pools 1 to 4. Retraining with the same "
                "recipe for 120 epochs raises SSIM by 0.05 to 0.09 there; the ordering is unchanged. Pool 5 does not "
                "move. Right: identification collapses between Pool 3 and Pool 4, and every ViT budget sits with "
                "VGG Pools 1 and 2. The 8-epoch checkpoints reproduce full TEST evaluation within 0.003 SSIM."),
    slide("Pool 5 reveals about what the label reveals",
          ["Identification collapses between Pool 3 and Pool 4, not gradually with SSIM."],
          table=[["120-epoch attacker", "SSIM", "Re-identified"],
                 ["Pool 1", "0.964", "100%"], ["Pool 3", "0.457", "88.3%"], ["Pool 4", "0.217", "5.5%"],
                 ["Pool 5", "0.145", "0.6%"], ["Class-mean image (no attack)", "0.144", "—"],
                 ["Random guess", "—", "0.2%"]],
          source="results/vgg/controls; results/comparison/reidentification",
          notes="The class-mean control gives each test image the average training image of its predicted class, "
                "which the cloud already knows. Pool 5 reconstructions are within 0.002 SSIM of it, and 3 of 512 are "
                "re-identified against 1 expected by chance. This is one decoder family and a 512-image gallery, not "
                "a guarantee."),
    slide("Noise can't do the job within the accuracy budget",
          ["The largest noise each split tolerates lowers SSIM by at most 0.06.",
           "Pool 1's α = 0.5 was already its ceiling: α = 0.6 gives 89.96%."],
          table=[["Split", "Max α", "Worst accuracy", "Clean SSIM", "Noisy SSIM"],
                 ["Pool 1", "0.5", "90.89%", "0.964", "0.909"], ["Pool 2", "0.7", "90.84%", "0.785", "0.728"],
                 ["Pool 3", "0.8", "90.96%", "0.457", "0.423"], ["Pool 4", "2.0", "90.65%", "0.217", "0.162"]],
          source="results/vgg/noise_sweep",
          notes="Max alpha is the largest level within two points on all three noise seeds. It was read off TEST, so "
                "this is a descriptive frontier, not a validated setting. Each noisy SSIM uses a 120-epoch "
                "noise-aware decoder. Only Pool 4 at alpha 2.0 approaches the class-mean level, for 1.4 to 1.7 points "
                "of accuracy. Noise helps only where the representation is already thin. Pool 5 stays within budget "
                "even at alpha 4.0."),
    slide("Splitting VGG never wins on latency",
          ["Raw upload beats local once the edge is 2.1× slower than our testbed.",
           "On a 5× slower edge, Pool 5 costs about 22 ms more than raw: a privacy purchase."],
          table=[["Setting", "Tensor bytes", "Accuracy", "SSIM"],
                 ["Raw RGB", "3,072", "92.39%", "Full image"],
                 ["Pool 5 FP16; α=0.50", "1,024", "92.38%", "0.146"]],
          source="results/networking/edge_crossover; results/networking/static/cpu",
          notes="We scale the measured edge time in saved netem requests and keep network and cloud time fixed. "
                "Bandwidth-limited link, T4 cloud: raw beats local above 2.1x; Pool 5 beats raw only on an edge faster "
                "than our testbed. Across all six profiles a split is fastest only on an edge at least 1.7x faster than "
                "the testbed. Pool 5 still runs 89% of counted MACs at the edge."),
    slide("Shortcut 2  ViT token budgets",
          ["Frozen DeiT-Tiny; block 6 of 12 is the only split tested.",
           "49 tokens misses the two-point target. All payloads exceed raw CIFAR RGB."],
          table=[["Tokens", "Payload B", "Accuracy", "Drop pp"], ["196", "75,648", "87.75%", "0 pp"],
                 ["147", "56,832", "87.59%", "0.16 pp"], ["98", "38,016", "86.26%", "1.49 pp"],
                 ["49", "19,200", "81.93%", "5.82 pp"]],
          source="results/vit/accuracy_full/accuracy.csv",
          notes="ImageNet-pretrained backbone with a CIFAR-10 linear head; its own baseline is 87.75%, separate from "
                "VGG's 92.39%. 49 tokens merges twice, 196 to 98 to 49. The byte ratio is an upsampling artifact: at "
                "native 224x224, raw RGB is 150,528 bytes, so 196 tokens would be half of raw. Block 6 was a midpoint "
                "starting point, not the result of a split search."),
    slide("Fewer tokens lower fidelity, not identifiability",
          ["Same 512 TEST images. Mean image: SSIM 0.1345. Chance re-identification: 0.2%."],
          table=[["Patch tokens", "SSIM 20 epochs", "SSIM 120 epochs", "Re-identified"],
                 ["196", "0.6838", "0.8665", "100%"], ["147", "0.6498", "0.8165", "99.8%"],
                 ["98", "0.6309", "0.7782", "99.8%"], ["49", "0.5711", "0.6763", "99.4%"]],
          source="results/vit/reconstruction/epochs_{20,120}; results/vit/reconstruction/tokens_49; results/comparison/reidentification",
          notes="One decoder per budget, 155,571 parameters, same recipe and seeds. The 49-token decoder was trained "
                "later on an M2 Pro; the saved T4 decoders reproduce to four decimals there. Even 49 tokens leaves "
                "99.4% of images identifiable. Token merging changes bytes and cloud work, not what the cloud can "
                "learn about which image it got."),
    slide("Merged tokens still support recognizable reconstruction",
          ["Original | TRAIN mean | 196 tokens | 147 tokens | 98 tokens"],
          image="vit_reconstruction_examples.png", source="120-epoch run; fixed TEST indices 0–3",
          notes="Selected epochs 120, 104 and 90. Test SSIM 0.866, 0.816 and 0.778. These four examples illustrate "
                "the table; the re-identification numbers are the quantitative claim."),
    slide("A weak attacker produces false privacy",
          ["At 98 tokens: SSIM 0.631 after 20 epochs, 0.778 after 120.",
           "The same holds for VGG. Judge privacy with a well-trained attacker."],
          image="vit_training.png", source="results/vit/reconstruction/epochs_120/training.json",
          notes="If we had stopped at 20 epochs we would have reported much weaker reconstruction. This is the "
                "lesson we applied back to VGG. The 196-token decoder still selects its final epoch, so convergence "
                "is not proven. VGG and ViT use different decoders, so do not rank the architectures by SSIM."),
    slide("Shortcut 3  Adapt to the link and model confidence",
          ["Bandwidth policy: choose the largest token budget predicted to finish within 100 ms.",
           "Escalation: if the model is unsure, send the same image again at 196 tokens.",
           "Both request bodies and both latencies count."],
          source="Artic (Wu et al., 2026); src/splitnet/networking/policy.py",
          notes="Artic is AI-oriented video communication, not Snowflake's Arctic Inference. We adapt its feedback "
                "and confidence ideas to independent images. The estimator uses EWMA 0.3, a rolling minimum of 20, "
                "starts at 98 and falls back to 49. The 0.835 threshold was chosen on TRAIN to match fixed-147's mean "
                "bytes."),
    slide("Separate measured execution from hardware replay",
          ["Two containers on one laptop; no live remote-GPU deployment."],
          table=[["Configuration", "What is measured or substituted"],
                 ["CPU cloud", "Live CPU inference and packet-shaped network"],
                 ["T4 compute profile", "GPU compute measured separately on 300 images"],
                 ["Static T4 estimate", "CPU compute replaced by T4 median in saved requests"],
                 ["Dynamic T4 replay", "Real packet transfer; stored logits and T4 compute delay"]],
          source="results/compute; results/networking; src/splitnet/analysis/static_t4.py",
          notes="tc netem shapes real packets. The replay server waits the measured T4 compute time. Two CPU cores "
                "per container, one request in flight, no cross traffic. T4 jitter, concurrency and batching are not "
                "modeled."),
    slide("Cloud hardware changes static placement comparisons",
          ["Raw upload can be preferable when cloud computation is faster."],
          table=[["5 Mbps / 20 ms RTT", "CPU cloud p50 ms", "T4 estimate p50 ms"], ["VGG raw", "41.78", "29.93"],
                 ["VGG pool5-fp16", "37.87", "30.13"], ["VGG local", "14.47", "14.47"],
                 ["ViT raw", "76.9", "32.92"], ["ViT 49", "105.84", "85.42"]],
          source="results/networking/static/t4_estimate/summary.csv",
          notes="For VGG, local is fastest on this profile; the networked winner moves from Pool 5 to raw with a T4. "
                "For ViT, raw is the fastest networked option on both. T4 columns substitute measured compute; they "
                "are not observed GPU latency."),
    slide("Adaptive policies trade accuracy against deadline misses",
          ["Two test traces; three repeats; a common 100 ms deadline."],
          image="policy_tradeoff.png", source="results/networking/adaptive/t4_replay/summary.csv; misc/methodology/network_preregistration.md",
          notes="Step trace 80 s, LTE 70 s from Mahimahi's Verizon uplink. Policies process different image counts. "
                "Image streams start at 5000, 7000 and 9000 with shuffled order. H1 and H2 hold as preregistered "
                "point estimates, not significance tests."),
    slide("LTE example  Accuracy recovery costs time and bytes",
          ["Accuracy concerns each policy’s processed images, not an identical paired set.",
           "Every rung is ≥99.4% identifiable: adaptation is a systems choice, not a privacy one."],
          table=[["Policy", "Images", "Accuracy", "Miss >100 ms", "Mean kB"],
                 ["Fixed 49", "2375", "82.36%", "9.52%", "19.2"], ["Fixed 98", "1943", "85.85%", "52.55%", "38.02"],
                 ["Fixed 147", "1564", "86.76%", "78.71%", "56.83"], ["Fixed 196", "1278", "86.85%", "98.12%", "75.65"],
                 ["Bandwidth", "2319", "84.39%", "11.73%", "25.09"], ["Escalation", "1515", "86.27%", "37.89%", "46.87"]],
          source="T4 replay; pooled across three repeats; results/comparison/reidentification",
          notes="Bandwidth selection: 11.73% misses vs 98.12% for fixed-196, at 84.39% vs 86.85% accuracy. Against "
                "fixed-49 it is +2.0 points of accuracy for +2.2 points of misses; on STEP it beats fixed-49 on both. "
                "It sends 49 tokens for 69% of LTE images, and those remain identifiable. Escalated images send 196 "
                "tokens, so count them at least at the 196-token exposure."),
    slide("Offline escalation did not establish a matched-byte gain",
          ["Paired gain: 0.02 percentage points; 95% interval −0.307 to 0.347.",
           "McNemar p = 0.952; confidence steers spending, not accuracy."],
          table=[["Policy", "TEST accuracy", "Mean bytes"], ["Fixed 147", "87.59%", "56,832"],
                 ["98 then escalate if unsure", "87.61%", "56,126"]],
          source="results/vit/offline_policy/matched_bytes.csv",
          notes="All 10,000 TEST images, paired. The threshold was chosen on TRAIN only. Base-49 escalation also shows "
                "no gain: -0.11 points, interval -0.45 to 0.23. We expected H3 to hold; it did not, and we report it."),
    slide("What we could not establish",
          ["No formal guarantee: one attacker family per model, one training seed each.",
           "Re-identification uses 512 candidates and pixel matching.",
           "Resends are bounded at the 196-token exposure, not attacked.",
           "No live remote GPU; only ViT block 6 tested."],
          source="Report: Discussion and Limitations",
          notes="Direction of bias: a larger gallery would lower re-identification rates, a learned matcher could "
                "raise them. More attacker seeds would narrow the uncertainty but are unlikely to change the depth "
                "ordering. Since every block-6 budget is identifiable, later ViT splits are the next experiment."),
    slide("What should the edge send?",
          ["Trusted cloud: upload the image. Splitting never wins on latency.",
           "Untrusted cloud: split deep or run locally. Only depth reduced identification.",
           "Noise and token merging change bytes and pixels, not who is in the image.",
           "Adapt to the link for deadlines; judge privacy with a strong attacker."],
          source="Report: Conclusion",
          notes="Close on the decision rule. Mention the honest negatives: noise, token merging and the escalation "
                "null result. Future work: later ViT splits, a joint-exposure attacker, more attacker seeds and a "
                "live remote cloud."),
    slide("Appendix  Distinct baselines and evaluation populations",
          ["Keep denominators and attacker budgets explicit."],
          table=[["Experiment", "Baseline accuracy", "TEST images"],
                 ["VGG core", "92.39%", "10,000 (512 reconstruction)"],
                 ["ViT full TEST", "87.75%", "10,000 accuracy"], ["ViT original pilot", "88.57%", "1,024 accuracy"],
                 ["ViT privacy subset", "88.28%", "512 (both)"]],
          source="results/vgg/main; results/vit", appendix=True,
          notes="On the 512-image privacy subset, 98 tokens scores 85.74% (a 2.54-point drop); on full TEST it is "
                "86.26% (1.49 points). Different subsets explain the difference."),
    slide("Appendix  Step trace and secondary time-weighted misses", [],
          table=[["Policy", "Accuracy", "Request miss", "Time miss"], ["Fixed 49", "82.17%", "19.4%", "28.98%"],
                 ["Fixed 98", "86.16%", "35.27%", "50.26%"], ["Fixed 147", "87.14%", "32.66%", "51.96%"],
                 ["Fixed 196", "87.07%", "58.81%", "75.3%"], ["Bandwidth", "83.94%", "18.06%", "26.93%"],
                 ["Escalation", "86.84%", "28.6%", "53.81%"]],
          source="results/networking/adaptive/t4_replay/summary.csv", appendix=True,
          notes="The time-weighted miss metric was added later and was not preregistered. On STEP, bandwidth "
                "selection beats fixed-49 on both accuracy and misses, though the intervals overlap."),
    slide("Appendix  References and reproducible evidence",
          ["Kang et al. Neurosurgeon. ASPLOS 2017.  Mireshghallah et al. Shredder. ASPLOS 2020.",
           "Touvron et al. DeiT. ICML 2021.  Bolya et al. ToMe. ICLR 2023.",
           "Wu et al. Artic. arXiv:2602.12641, 2026.  Netravali et al. Mahimahi. USENIX ATC 2015."],
          source="Full bibliography and result paths in the report", appendix=True,
          notes="Also He, Zhang and Lee (ACSAC 2019) on model inversion and Wang et al. (IEEE TIP 2004) on SSIM. "
                "Evidence: results/vgg/main, results/vit, results/networking, results/compute, results/vgg, results/comparison."),
]

if __name__ == "__main__":
    (ROOT / "slides/source/content.json").write_text(json.dumps(SLIDES, indent=1, ensure_ascii=False) + "\n")
    print("Slides:", len(SLIDES), "main:", sum(not s["appendix"] for s in SLIDES))
