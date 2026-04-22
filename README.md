# STAIL: Semantic Text-Anchored Incremental Learning for Medical Imaging via Large Language Models

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 1.10+](https://img.shields.io/badge/pytorch-1.10+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)


## 📝 Introduction

This repository provides the official implementation of **STAIL**, a novel framework designed for Medical Image Class-Incremental Learning (CIL). 

Unlike traditional prompt-learning paradigms that freeze the visual backbone, our `+STAIL` framework allows the visual encoder to evolve while anchoring it to the stable, robust semantic space of Large Language Models (LLMs). This effectively mitigates the stability-plasticity dilemma in medical scenarios where fine-grained feature adaptation is crucial.

### ✨ Core Components:
* **$\mathcal{L}_{DSA}$ (Developmental Semantic Anchoring):** Aligns evolving visual features with global semantic priors to prevent macroscopic drift.
* **$\mathcal{L}_{EPA}$ (Evolutionary Plasticity Adaptation):** Refines feature discriminability for the current task to ensure plasticity.
* **$\mathcal{L}_{CSE}$ (Consolidated Stability Enforcement):** Leverages historical text exemplars to replay geometric constraints, maintaining the structural integrity of old classes.

Our method acts as a plug-and-play module that can be seamlessly integrated with state-of-the-art CIL baselines (e.g., Replay, iCaRL, WA, TagFex), achieving significant improvements across multiple medical datasets.

---
Create a virtual environment and install dependencies:
conda create -n stail python=3.8
conda activate stail
pip install -r requirements.txt


(Please refer to utils/data.py or utils/data_manager.py for exact path configurations and text-label definitions).

All configurations (including dataset choice, memory size, and increments) are stored in the .json files inside the exps/ folder.

### Code Structure
models/: Contains the core implementation of all CIL methods.

base.py: The unified base learner.

replay_stail.py, icarl_stail.py, wa_stail.py, tagfex_stail.py: Our proposed +STAIL variants.

replay.py, icarl.py, wa.py, tagfex.py, etc.: Original baseline methods.

exps/: JSON configuration files for running experiments.

utils/: Utility scripts including data management (data_manager.py), incremental network definitions (inc_net.py), and model factory (factory.py).

🙏 Acknowledgments
This code is highly built upon the incredible PyCIL framework. We thank the authors for their open-source contribution to the class-incremental learning community. We also thank the creators of huggingface transformers for facilitating LLM integrations.
