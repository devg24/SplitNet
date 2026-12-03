# Methodology records

The [paper](../../report/report.pdf) is the current combined account of the experiments. These documents retain detailed protocols and historical decisions:

- [Clean HTTP reference](http_baseline.md): application-level link delays, distinct from packet shaping.
- [VGG reconstruction pilot](vgg_reconstruction.md): calibration, partitions, and decoder fitting.
- [Network preregistration](network_preregistration.md): original pre-run settings and success criteria. Its bytes, original paths, and date statements are deliberately unchanged.
- [Robustness experiments](robustness.md): attacker duration, controls, noise frontier, re-identification, and modeled crossover.
- [Reference checks](references_verified.md): bibliography verification record.

Use the [current reproduction commands](../guides/reproduction.md) for runnable paths. The pre-run registration retains its original text: its `netem/` references correspond to `src/splitnet/networking/testbed/`, `splitnet.vit` to `splitnet.models.vit`, and `results/netem/policy{,_t4}/` to `results/networking/adaptive/{cpu,t4_replay}/`. This path translation does not change the registered protocol.
