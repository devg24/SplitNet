# Primary reference verification

Primary papers/source repository were opened and checked on November 23, 2026. The bibliography in `report/references.bib` is authoritative for the manuscript.

| Reference | Primary source checked | Use in SplitNet |
| --- | --- | --- |
| Kang et al., Neurosurgeon, ASPLOS 2017 | [Paper](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2021_2022/papers/kang_asplos_2017.pdf) · DOI 10.1145/3037697.3037698 | Computation partitioning across cloud/mobile edge; SplitNet does not reproduce its scheduler |
| Mireshghallah et al., Shredder, ASPLOS 2020 | [Author-hosted paper](https://mktrm.github.io/files/shredder_asplos20.pdf) · DOI 10.1145/3373376.3378522 | Learns additive noise distributions offline; this project uses fixed-scale isotropic Gaussian samples instead |
| He, Zhang, and Lee, ACSAC 2019 | [Author-hosted paper](https://tianweiz07.github.io/Papers/19-acsac.pdf) · DOI 10.1145/3359789.3359824 | Collaborative-inference model inversion motivates empirical reconstruction evaluation; the venue is ACSAC, not CVPR |
| Wang, Bovik, Sheikh, and Simoncelli, IEEE TIP 2004 | [Author-hosted SSIM paper](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) · DOI 10.1109/TIP.2003.819861 | Structural similarity metric; reconstruction SSIM is not a privacy guarantee |
| Huy Phan, PyTorch_CIFAR10 | [Original repository](https://github.com/huyvnphan/PyTorch_CIFAR10) | CIFAR-10 VGG11-BN architecture and linked pretrained checkpoint; the project records its measured baseline and SHA256 |

No external paper's performance numbers are used as if measured by SplitNet. Exact local results come from the saved CSV/JSON files, not these related-work sources.
