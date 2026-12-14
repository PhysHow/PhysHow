<h1 align="center">PhysHow: Grounding Procedural Knowledge into Physical Experience</h1>

<div align="center">
    <p><a href="https://beckschen.github.io/">Jieneng Chen</a><sup>1*</sup>&nbsp;&nbsp; <a href="https://ruihong04.github.io/">Ruihong Shen</a><sup>2*</sup>&nbsp;&nbsp; Chengxin Qian<sup>2*</sup>&nbsp;&nbsp; Evans Han<sup>1</sup>&nbsp;&nbsp; <a href="https://hwzhou2020.github.io/">Haowen Zhou</a><sup>1</sup>&nbsp;&nbsp; <a href="https://seannwu.github.io/">Sean Wu</a><sup>1</sup><br><a href="https://cocosci.mit.edu/josh-tenenbaum/">Joshua B. Tenenbaum</a><sup>3</sup>&nbsp;&nbsp; <a href="https://zhanpenghe.github.io/">Zhanpeng He</a><sup>1</sup>&nbsp;&nbsp; <a href="https://profiles.stanford.edu/james-zou">James Zou</a><sup>1</sup>&nbsp;&nbsp; <a href="https://jiajunwu.com/">Jiajun Wu</a><sup>1</sup></p>
    <p><sup>1</sup>Stanford University &nbsp;&nbsp;&nbsp; <sup>2</sup>Johns Hopkins University &nbsp;&nbsp;&nbsp; <sup>3</sup>Massachusetts Institute of Technology</p>
    <p><sup>*</sup> Equal contribution</p>
</div>

<p align="center">
    <a href="https://physhow.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue?style=plastic&amp;logo=google-chrome&amp;logoColor=white" alt="Project Page"></a>
    <a href="https://arxiv.org/abs/2612.17324"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=plastic&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
    <a href="https://huggingface.co/datasets/PhysHow/PhysHow-Studio"><img src="https://img.shields.io/badge/Dataset-Hugging_Face-yellow?style=plastic&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face Dataset"></a>
</p>

<img src="assets/teaser.gif" width="100%" alt="Robots working in a garden, a laboratory, and a workshop on a circular stage">

**PhysHow** turns written how-to guides into robot manipulation tasks in MuJoCo. A coding agent builds the scene, defines success conditions, and tests a reference solution across randomized starting configurations. **PhysHow-Studio** brings together these environments across eight everyday domains.

## News

- **2026-12-14** — We released the [code](https://github.com/PhysHow/PhysHow) and the first 200 environments in [PhysHow-Studio](https://huggingface.co/datasets/PhysHow/PhysHow-Studio).
- **2026-12-10** — The [PhysHow paper](https://arxiv.org/abs/2612.17324) is available on arXiv.

## Setup

#### Running tasks & Python policies

Use Linux with an NVIDIA GPU, EGL support, [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html), and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/PhysHow/PhysHow.git
cd PhysHow
conda create -n physhow python=3.12 -y
conda activate physhow
uv pip install -r pyproject.toml
uvx --from huggingface-hub hf download PhysHow/PhysHow-Studio --repo-type dataset --local-dir PhysHow-Studio
```

For headless rendering, run `export MUJOCO_GL=egl` before starting Python.

#### LLM evaluation & environment generation

Running LLM policies or generating new environments uses [Docker](https://docs.docker.com/engine/install/) containers (clusters with Apptainer/Singularity can convert either image to `.sif` and set `backend = "sif"` in its `runtime.toml`):

| Workflow | Host extra | Container image | Config |
|---|---|---|---|
| **LLM policy evaluation** | `uv pip install -r pyproject.toml --extra llm` | `docker build -t physhow-eval physhow/eval/llm` | [physhow/eval/llm/runtime.example.toml](physhow/eval/llm/runtime.example.toml) |
| **Environment generation** | — | `docker build -t physhow-gen -f generation/Dockerfile .` | [generation/runtime.example.toml](generation/runtime.example.toml) |

See [physhow/eval/README.md](physhow/eval/README.md) and [generation/README.md](generation/README.md) for authentication and run commands.

## Run a task

<img src="assets/gallery.gif" width="100%" alt="38 PhysHow-Studio tasks, including juicing a lemon, playing a keyboard, and parking a bike">

In task **037**, the robot closes a pet crate door and slides both bolts into place. Run the reference solution and watch the recording in `results/0/video.mp4` under the task directory.

```bash
python -m physhow.run PhysHow-Studio/envs/037 --seed 0
```

## Evaluate a policy

Try the built-in policy on task 037. It holds the robot still for 30 steps.

```bash
python -m examples.policy --tasks 037
```

For your own model, implement `predict(obs, *, instruction)` as in the [example](examples/policy.py). The policy receives head and wrist images plus robot state and returns joint targets and gripper width at 30 Hz.

```bash
python -m examples.policy --policy my_policy:Policy \
    --tasks all --seeds 0 1 2 3 4 --steps 18000
```

The runner reports success across all selected task–seed pairs. The goal must hold for one second within the budget, with no constraint violations.

[Python API](docs/policy.md) · [LLM evaluation](physhow/eval/README.md)

## Generate an environment

A coding agent turns a written request into assets, a randomized scene, success conditions and a reference solution. Follow the [generation guide](generation/README.md) or explore the [example requests](examples/generation/).

## Citation

```bibtex
@article{chen2026physhow,
  title={{PhysHow}: Grounding Procedural Knowledge into Physical Experience},
  author={Chen, Jieneng and Shen, Ruihong and Qian, Chengxin and Han, Evans and Zhou, Haowen and Wu, Sean and Tenenbaum, Joshua B. and He, Zhanpeng and Zou, James and Wu, Jiajun},
  journal={arXiv preprint arXiv:2612.17324},
  year={2026}
}
```
