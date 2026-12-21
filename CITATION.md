# Citing LOCOMgcm

## Software

Cite the version of LOCOMgcm you used and include its Git commit.
For version 0.1.1, use the following citation.

> Tang, H., Xu, H., Hong, B., and Zhou, W. (2026). LOCOMgcm: a differentiable
> ocean general circulation model in PyTorch (version 0.1.1) [Software].
> https://github.com/wojiaonioo/LOCOMgcm

```bibtex
@software{locomgcm,
  author  = {Tang, Haoyang and Xu, Hongzhou and Hong, Bo and Zhou, Wei},
  title   = {{LOCOMgcm}: a differentiable ocean general circulation model in {PyTorch}},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/wojiaonioo/LOCOMgcm},
  note    = {Git commit <hash of the commit you used>}
}
```

`git rev-parse HEAD` in your checkout prints the commit identifier. The same
metadata is in [CITATION.cff](CITATION.cff), which GitHub shows under "Cite
this repository".

## Code used in the paper

**LOCOMgcm v0.1.0: a differentiable, GPU-accelerated ocean general circulation model coupled with neural networks for ocean prediction**

Haoyang Tang, Hongzhou Xu, Bo Hong, Wei Zhou, and Pengfei Lin

The manuscript uses [LOCOMgcm v0.1.0 at commit `15322b9`](https://github.com/wojiaonioo/LOCOMgcm/tree/15322b9).
The [Zenodo archive, version 1.3](https://doi.org/10.5281/zenodo.25336180)
contains that source code, the experiment configurations and the data used to
produce the figures. See the [reproduction instructions](README.md#reproduce-the-paper).

For MITgcm comparisons, also cite the upstream MITgcm revision used by the
case. Copyright and license notices for MITgcm-derived code are retained in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
