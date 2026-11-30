# Rehearsal guide for the three contributions

This is a proposed speaking plan, not evidence that the team has rehearsed. The deck has 18 main slides plus three appendix slides; fit the selection and pace to the actual course time limit.

## Narrative and handoffs

1. Slides 1–3: establish that the cloud sees intermediate representations and explain the three studies.
2. Slides 4–6: present the VGG experiment, its 40 accuracy conditions, empirical reconstruction scores and edge-compute cost.
3. Slides 7–10: introduce the ViT's own baseline, the 20/60/120-epoch reconstruction comparison, and recognizable examples. Make the attacker-training limitation explicit.
4. Slides 11–16: explain the Artic-inspired policies, hardware configurations, static placement comparison, dynamic tradeoff, and the unsuccessful matched-byte result.
5. Slides 17–18: distinguish findings from unmeasured claims and conclude across all three contributions.
6. Slides 19–21 are backup: evaluation populations, step/time-weighted results, and references.

Agree speaker ownership within the team. A short talk can keep one primary result per contribution and use the remaining result tables as backup. Do not remove the T4-replay disclosure or the negative offline finding to save time.

## Questions to be ready for

- Why does the ViT baseline differ from VGG? They use different architectures, preprocessing and training. Full TEST ViT is 87.75%; the older pilot/privacy subsets have different denominators.
- Is token merging private? It reduces reconstruction quality under the tested decoder but does not prevent recovery. The 49-token and retry-joint-exposure attacks were not evaluated.
- Why use 120 epochs? Earlier tuning curves were improving. Selected epochs are 120, 104 and 90; convergence of every attacker is not proved.
- Did every setting satisfy the accuracy requirement? All 40 VGG settings did. Full TEST 49-token ViT loses 5.82 points; the controller is not constrained to a two-point loss.
- Which Artic? Wu et al., arXiv:2602.12641, on AI video communication; this is different from Snowflake Arctic Inference. We adapt ideas, not its complete implementation.
- Is the GPU cloud live? No. CPU runs are live; GPU compute was measured separately. Static substitution and dynamic replay are distinct approximations.
- Are policy accuracy differences paired? Live duration-limited policies process different subsets. Offline matched-image escalation did not establish a gain; its confidence interval includes zero.
- Why not just upload raw RGB? The new static comparison includes that baseline. Raw upload is smaller than ViT tokens and can be faster, particularly with a faster cloud.

## Team checks before presenting

- Verify all speakers use the same saved paper and slide versions.
- Check legibility on the actual presentation display and test the PPTX in the team's PowerPoint installation.
- Time a complete rehearsal and decide which backup slides to use.
- Preserve the reported sample sizes, scope and negative findings when speaking.
