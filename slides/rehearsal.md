# Rehearsal guide: what should the edge send?

This is a proposed speaking plan, not evidence that the team has rehearsed. The deck has 20 main slides plus three appendix slides; fit the selection and pace to the actual course time limit.

## Narrative and handoffs

The talk asks one question, "what should the edge send?", and tests three shortcuts. Introduce each contribution as a shortcut being tested, and state each negative result as a finding.

1. Slides 1–3: the question, the three shortcuts, and the threat model (an honest-but-curious cloud that already sees the predicted class).
2. Slides 4–8, shortcut 1 (VGG): all 40 settings stay within budget at seed 404, with FP16 settings also checked across three noise seeds. Depth hides the image, and the 8-epoch attacker understated shallow leakage. Pool 5 reveals about what the label reveals. Noise can't do the job within the budget, and splitting never wins on latency.
3. Slides 9–12, shortcut 2 (ViT): token budgets and the ViT's own baseline. Fewer tokens lower fidelity, not identifiability (49 tokens: 99.4% re-identified). Show the examples, then the lesson that a weak attacker produces false privacy, which we applied back to VGG.
4. Slides 13–18, shortcut 3 (networking): the Artic-inspired policies, measured execution vs T4 replay, static placement, the dynamic tradeoff, the LTE example (every rung is identifiable, so adaptation is a systems choice), and the escalation null result.
5. Slides 19–20: what we could not establish, then the decision rule as the conclusion.
6. Slides 21–23 are backup: evaluation populations, step/time-weighted results, and references.

Agree speaker ownership within the team. If time is short, keep slides 5, 6, 10, 12, 17 and 20 and move the rest to backup. Do not remove the T4-replay disclosure or the negative results to save time.

## Questions to be ready for

- **Why does the ViT baseline differ from VGG?** They use different architectures, preprocessing and training. Full TEST ViT is 87.75%; the older pilot and privacy subsets have different denominators.
- **Is token merging private?** No. It lowers SSIM (0.866 at 196 tokens down to 0.676 at 49), but at least 99.4% of reconstructions are still matched to the right original among 512.
- **Why 120 epochs?** The 8- and 20-epoch attackers were still improving. At 120 epochs, Pool 5 and Pool 4 plateau (best epochs 54 and 32), while shallow pools and ViT budgets still edge up, so their leakage may be slightly higher still.
- **Did you just run more experiments until the story worked?** The robustness runs reproduce the original numbers first (8-epoch VGG within 0.003 SSIM, saved ViT decoders to four decimals). They mostly made our privacy claims weaker for shallow splits, and we report that.
- **Is Pool 5 private?** Under this attacker, its reconstructions match a class-average image (0.145 vs 0.144 SSIM), and re-identification is 0.6% against 0.2% chance. That is an empirical result for one decoder family, not a guarantee.
- **Why not just add more noise?** The budget doesn't allow it. Pool 1 at α = 0.6 already falls to 89.96%. The largest noise each split tolerates lowers SSIM by at most 0.06.
- **Is the re-identification test strong?** It matches raw pixels against a 512-image gallery. A larger gallery would lower the rates; a learned matcher could raise them.
- **Did every setting satisfy the accuracy requirement?** All 40 VGG settings did at seed 404; FP16 also stayed within budget across three noise seeds. Full-TEST 49-token ViT loses 5.82 points; the controller is not constrained to a two-point loss.
- **Which Artic?** Wu et al., arXiv:2602.12641, on AI video communication. It is different from Snowflake's Arctic Inference. We adapt ideas, not the complete implementation.
- **Is the GPU cloud live?** No. CPU runs are live; GPU compute was measured separately. Static substitution and dynamic replay are distinct approximations. The robustness runs used a MacBook GPU, which changes only float rounding because they measure no latency.
- **Why not just upload raw RGB?** For latency, you should: no VGG split is ever the fastest option on an edge as fast as or slower than our testbed. Splitting is a privacy purchase, about 22 ms for Pool 5 on a 5× slower edge on the bandwidth-limited link.
- **What about escalation's two transmissions?** An escalated image sends the full 196 tokens, so it exposes at least as much as fixed-196. We bound it; we did not attack the pair.

## Team checks before presenting

- Verify all speakers use the same saved paper and slide versions.
- Open the PPTX in PowerPoint or Keynote once: it is now built with python-pptx (`src/splitnet/tools/presentation/build_powerpoint.py`), and no office app was used to check it.
- Time a complete rehearsal and decide which backup slides to use.
- Keep the reported sample sizes, scope and negative findings when speaking.
