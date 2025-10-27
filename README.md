<div align="center">

# [Generalised Flow Maps for Few-Step Generative Modelling on Riemannian Manifolds](https://arxiv.org/abs/2510.21608)
_[Oscar Davis](https://olsdavis.github.io), [Michael S. Albergo](http://malbergo.me/), [Nicholas M. Boffi](https://nmboffi.github.io/), [Michael M. Bronstein](https://www.cs.ox.ac.uk/people/michael.bronstein/), [Avishek Joey Bose](https://joeybose.github.io/)._

Official implementation.

[![arXiv](https://img.shields.io/badge/arXiv-2510.21608-red.svg)](https://arxiv.org/abs/2510.21608) ![Lightning](https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white)

<img src="res/generalised_flow_maps_intro_fig-1.png" alt="Depiction of Generalised Flow Maps on a toy 2-sphere" width="60%" />

</div>

## About

This repository includes all of the code necessary to run Generalised Flow Maps on the datasets provided in the paper, with Eulerian, Lagrangian and Progressive self-distillations, Generalised Mean-Flows and Riemannian Flow Matching all implemented, here. Having used Lightning for all our modules, it is easy to add more datasets and to reuse this code in another repository. :dizzy:

- **All of the Generalised Flow Map-specific code is located in** [`gfm/models/flowmap_module.py`](gfm/models/flowmap_module.py) :brain:.

## Running the code

1. Install the dependencies:
```sh
mamba env create -f environment.yaml
```

2. Activate the environment:
```sh
mamba activate gfm
```

3. For the experimental data, please follow the instructions given in the [Riemannian Flow Matching repository](https://github.com/facebookresearch/riemannian-fm). The structure should be:
```sh
gfm/
├── configs
├── data
├── gfm
├── res
```

4. Run the experiment you want! :boom: For example,
```sh
python -m gfm.train experiment=euler/euler_amino_general trainer=gpu
```
For wandb logging, add `logger=wandb` as an argument.


## Citation

For citing the paper or the code, please use the following BibTeX citation:
```
@misc{davis2025generalisedflowmapsfewstep,
    title={Generalised Flow Maps for Few-Step Generative Modelling on Riemannian Manifolds}, 
    author={Oscar Davis and Michael S. Albergo and Nicholas M. Boffi and Michael M. Bronstein and Avishek Joey Bose},
    year={2025},
    eprint={2510.21608},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2510.21608}, 
}
```
