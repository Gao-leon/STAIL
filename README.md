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

# Supplementary Materials

## 📑 Supplementary Materials

以下为论文的完整补充材料（伪代码、实现细节、理论证明及额外实验结果），全部以 Markdown 格式呈现，便于在线阅读。

### A. Pseudo-code

**Algorithm 1** Training Algorithm for STAIL Framework

```pseudocode
Require: Sequential task datasets T = {D₁, D₂, …, Dₖ},
         Asymmetric memory budgets N_img, N_text
Ensure: Trained model parameters Θ = {θ_gI, θ_Wproj, θ_CBase, {θ_gt_proj}ₖ_{t=1}}

1: Initialize Buffer: Image buffer M_img ← ∅, Text buffer M_text ← ∅
2: Initialize Network State: Freeze LLM text encoder θ_gllm
3: for each incremental task t = 1, 2, …, K do
4:     // 1. Network Status Configuration
5:     if t > 1 then
6:         Freeze historical task-specific projection heads {θ_gk_proj}ₜ₋₁_{k=1}
7:     end if
8:     Initialize current task-specific projection head θ_gt_proj and set it to be trainable
9:     Set visual encoder θ_gI, cross-modal bridge θ_Wproj, and classifier θ_CBase trainable
10:    // 2. Data Preparation
11:    Construct combined training batch (Iᵢ, Sᵢ) ∼ D_t ∪ (M_img, M_text)
12:    // 3. Training Loop
13:    for each training step do
14:        Extract stable semantic features f_Si = g_llm(S_i)
15:        Extract and project visual features f_Ii = W_proj g_I(I_i)
16:        Compute baseline CIL loss L_t^Base
17:        Compute L_t^DSA
18:        Compute L_t^EPA
19:        if t > 1 then
20:            Compute L_t^CSE using frozen past projectors {θ_gk_proj}ₜ₋₁_{k=1}
21:        else
22:            L_t^CSE ← 0
23:        end if
24:        Compute total loss L_t by Eq. (2)
25:        Update trainable parameters by minimizing L_t
26:    end for
27:    // 4. SCB Update & Exemplar Construction
28:    for each new class c ∈ C_t do
29:        Visual Core Selection: Select a sparse set of image exemplars E_c^img (size ≤ N_img) via Herding strategy
30:        Paired Text Retention: Retain the synchronously paired text reports E_c^pair
31:        Semantic Expansion: Sample a massive set of extra text reports E_c^extra (size ≤ N_text−N_img)
32:        Update Buffers:
33:            M_img ← M_img ∪ E_c^img
34:            M_text ← M_text ∪ (E_c^pair ∪ E_c^extra)
35:    end for
36: end for
37: return Final model parameters Θ



## 1. Pseudo-code

**Algorithm 1: Training Algorithm for STAIL Framework**

**Input:** Sequential task datasets $\mathcal{T} = \{\mathcal{D}_1, \mathcal{D}_2, \dots, \mathcal{D}_K\}$, Asymmetric memory budgets $N_{img}, N_{text}$  
**Output:** Trained model parameters $\Theta = \{\theta_{g_I}, \theta_{W_{proj}}, \theta_{C_{Base}}, \{\theta_{g_{proj}^t}\}_{t=1}^K\}$  

1. **Initialize Buffer:** Image buffer $\mathcal{M}_{img} \leftarrow \emptyset$, Text buffer $\mathcal{M}_{text} \leftarrow \emptyset$  
2. **Initialize Network State:** **Freeze** LLM text encoder $\theta_{g_{llm}}$  
3. **For** each incremental task $t = 1, 2, \dots, K$ **do**:  
4. &nbsp;&nbsp;&nbsp;&nbsp;*// 1. Network Status Configuration* 5. &nbsp;&nbsp;&nbsp;&nbsp;**If** $t > 1$ **then** 6. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Freeze historical task-specific projection heads $\{\theta_{g_{proj}^k}\}_{k=1}^{t-1}$  
7. &nbsp;&nbsp;&nbsp;&nbsp;**End If** 8. &nbsp;&nbsp;&nbsp;&nbsp;**Initialize** current task-specific projection head $\theta_{g_{proj}^t}$ and set it to be trainable  
9. &nbsp;&nbsp;&nbsp;&nbsp;Set visual encoder $\theta_{g_I}$, cross-modal bridge $\theta_{W_{proj}}$, and classifier $\theta_{C_{Base}}$ trainable  
10. &nbsp;&nbsp;&nbsp;&nbsp;*// 2. Data Preparation* 11. &nbsp;&nbsp;&nbsp;&nbsp;Construct combined training batch $(I_i, S_i) \sim \mathcal{D}_t \cup (\mathcal{M}_{img}, \mathcal{M}_{text})$  
12. &nbsp;&nbsp;&nbsp;&nbsp;*// 3. Training Loop* 13. &nbsp;&nbsp;&nbsp;&nbsp;**For** each training step **do**:  
14. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Extract stable semantic features $f_{S_i} = g_{llm}(S_i)$  
15. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Extract and project visual features $f_{I_i} = W_{proj}g_I(I_i)$  
16. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute baseline CIL loss $\mathcal{L}_{Base}^t$  
17. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute $\mathcal{L}_{DSA}^t$  
18. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute $\mathcal{L}_{EPA}^t$  
19. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**If** $t > 1$ **then** 20. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute $\mathcal{L}_{CSE}^t$ using frozen past projectors $\{\theta_{g_{proj}^k}\}_{k=1}^{t-1}$  
21. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Else** 22. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$\mathcal{L}_{CSE}^t \leftarrow 0$  
23. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**End If** 24. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Compute total loss $\mathcal{L}^t$  
25. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Update trainable parameters by minimizing $\mathcal{L}^t$  
26. &nbsp;&nbsp;&nbsp;&nbsp;**End For** 27. &nbsp;&nbsp;&nbsp;&nbsp;*// 4. SCB Update & Exemplar Construction* 28. &nbsp;&nbsp;&nbsp;&nbsp;**For** each new class $c \in \mathcal{C}_t$ **do**:  
29. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Visual Core Selection:** Select a sparse set of image exemplars $\mathcal{E}_{img}^c$ (size $\le N_{img}$) via *Herding* strategy  
30. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Paired Text Retention:** Retain the synchronously paired text reports $\mathcal{E}_{pair}^c$ for selected images  
31. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Semantic Expansion:** Sample a massive set of extra text reports $\mathcal{E}_{extra}^c$ (size $\le N_{text} - N_{img}$) via *Random Sampling* from the difference set $\mathcal{U}_c^t = \mathcal{D}_c^t \setminus \mathcal{E}_{img}^c$  
32. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Update Buffers:  
33. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$\mathcal{M}_{img} \leftarrow \mathcal{M}_{img} \cup \mathcal{E}_{img}^c$  
34. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$\mathcal{M}_{text} \leftarrow \mathcal{M}_{text} \cup (\mathcal{E}_{pair}^c \cup \mathcal{E}_{extra}^c)$  
35. &nbsp;&nbsp;&nbsp;&nbsp;**End For** 36. **End For** 37. **Return** Final model parameters $\Theta$

---

## 2. Supplementary Implementation Details

**Hardware and LLM Quantization.** All experiments were conducted on a server equipped with two NVIDIA A100 (80GB) GPUs. To balance computational performance and memory efficiency, BioMistral-7B was loaded using 4-bit NF4 quantization with double quantization enabled, employing bfloat16 precision for computation.

**Hyperparameters.** The model's trainable parameters were optimized using the Adam optimizer with $\beta_1=0.9$, $\beta_2=0.999$, and $\epsilon=1\text{e-}8$. The training process consists of an initial learning stage and subsequent incremental learning stages, utilizing distinct hyperparameter schedules. For the initial stage, the model is trained for $160$ epochs. The initial learning rate is set to $0.0001$ and decays by a factor of $0.1$ at the 100th and 140th epochs using a multi-step scheduler; the weight decay is set to $0.0005$. For the incremental stages, each task is trained for $120$ epochs. The learning rate remains $0.0001$ but decays by a factor of $0.1$ at the 70th and 100th epochs, with the weight decay adjusted to $0.0002$. Additionally, for the baseline methods that employ knowledge distillation (iCaRL, WA, and TagFex), the distillation temperature scalar $T$ is set to $2$, and the temperature parameter $\tau$ in the InfoNCE loss is set to $0.07$.

**Memory Buffer and Exemplar Allocation.** To ensure fair comparison, all competing methods are evaluated under identical memory budgets. Following our proposed SCB strategy, we employ the Herding selection strategy to select representative image exemplars. Specifically, for the ODIR-5K and MS-CXR datasets, we store a fixed number of $20$ image exemplars and $100$ text exemplars per class in the memory buffer $\mathcal{M}$. For the US-DATA dataset, we store $5$ image exemplars and $25$ text exemplars per class.

---

## 3. Theoretical Proof of STAIL

To rigorously justify the efficacy of the STAIL framework, we theoretically analyze how our two core innovations, LDM and SCB, cooperatively establish and preserve robust decision boundaries during CIL.

**LLM Anchoring Establishes Superior Initial Boundaries.** Traditional CIL models are initialized from scratch, mapping visual inputs into a highly plastic, unconstrained feature space. This often results in narrow margins between class boundaries, making them highly susceptible to being overwritten (catastrophic forgetting) when new data arrives. In our framework, the developmental semantic anchoring ($\mathcal{L}_{DSA}$) explicitly constrains the visual feature space $\mathcal{Z}_{vis}$ to align with the frozen semantic space of the pre-trained LLM, $\mathcal{Z}_{text}$. Because the LLM has been pre-trained on massive corpora, its semantic space inherently possesses high inter-class separability and a robust geometric structure.

*Proposition 1 (Margin Enhancement via Semantic Anchoring).* Let $\gamma_{vis}$ be the margin of the decision boundary in the unconstrained visual space, and $\gamma_{text}$ be the margin in the frozen LLM semantic space. By minimizing $\mathcal{L}_{DSA}$, we project visual features such that $\mathcal{Z}_{vis} \rightarrow \mathcal{Z}_{text}$. Consequently, the visual margin is bounded by the superior semantic margin:
$$\gamma_{vis} \ge \gamma_{text} - \epsilon_{align},$$
where $\epsilon_{align}$ is the residual alignment error. According to statistical learning theory, the generalization error bound $\mathcal{E}$ for a classification task is inversely proportional to the margin:
$$\mathcal{E} \le \mathcal{O}\left(\frac{1}{\sqrt{n}\gamma}\right).$$
By utilizing the LLM as a developmental anchor via $\mathcal{L}_{DSA}$ and refining it via $\mathcal{L}_{EPA}$, the initial decision boundaries for new clinical tasks are expected to achieve a larger margin ($\gamma_{vis} \approx \gamma_{text}$).

**Asymmetric SCB Densely Simulates Old Task Distributions.** When learning a new task, traditional rehearsal methods attempt to preserve old boundaries by replaying a sparse buffer of $k$ images. However, medical image manifolds are highly complex. A small $k$ fails to capture the true intra-class variance, resulting in gaps in the support of the distribution that lead to boundary collapse. Our SCB utilizes an asymmetric design, storing $k$ image visual cores alongside $N$ paired/extra text exemplars ($N \gg k$). We define the true underlying data distribution for an old class as $P_{true}$, the approximate distribution of traditional methods as $Q_{trad}$, and the approximate distribution of our SCB as $Q_{SCB}$.

*Proposition 2 (Distributional Coverage via Asymmetric Text Expansion).* Using the 1-Wasserstein distance ($W_1$) to measure the discrepancy between the approximated buffer distribution and the true distribution, according to the Kantorovich-Rubinstein duality and the convergence of empirical measures, the error for traditional sparse-image rehearsal is lower-bounded by the geometric sampling rate:
$$W_1(P_{true}, Q_{trad}) \ge \mathcal{O}(k^{-1/d}),$$
where $d$ is the intrinsic dimension of the data manifold. Because $k$ is strictly limited by storage constraints, such as $k=20$, this error remains critically high. Conversely, our framework maps both images and massive text descriptions into the shared semantic space. Assuming a small intrinsic cross-modal prior error $\epsilon_{prior}$, the distributional distance for our SCB is bounded by the massive volume of available text exemplars:
$$W_1(P_{true}, Q_{SCB}) \le \epsilon_{prior} + \mathcal{O}\left((N+k)^{-1/d}\right).$$
Because the storage cost of text is orders of magnitude lower than that of images, we can easily satisfy $N \gg k$ under the same memory budget. Consequently, the fast-converging error term $\mathcal{O}(N^{-1/d})$ heavily suppresses the slow-converging term $\mathcal{O}(k^{-1/d})$. This yields $\epsilon_{prior} + \mathcal{O}\left((N+k)^{-1/d}\right) \ll \mathcal{O}(k^{-1/d})$ and ultimately leads to the complete proof chain:
$$W_1(P_{true}, Q_{SCB}) \ll W_1(P_{true}, Q_{trad}).$$

---

## 4. Additional Experiments

### Dynamic Performance Across Incremental Steps

To intuitively illustrate the dynamic performance of the models during the incremental learning process, the figure below presents the trajectories of the evaluation metrics across incremental steps (Steps 0 to 5) on the US-DATA dataset. As depicted, the performance of traditional baseline methods inevitably deteriorates with the continuous influx of new tasks. Notably, non-rehearsal method EWC experiences a drastic performance collapse. However, methods equipped with the STAIL framework consistently maintain top-tier performance throughout the entire incremental learning trajectory. 

Particularly on the AAA-AUC curves, which reflect the global stability of the learning stream, the STAIL variants not only sustain the highest performance levels but also exhibit the smoothest degradation trends. Regarding BWT-AUC, baseline methods exhibit severe volatility and catastrophic forgetting when confronted with continuous distribution shifts, such as the original Replay dropping sharply below -15%. In contrast, the integration of STAIL substantially mitigates this decline, effectively bounding the BWT-AUC within a minimal negative margin. This dynamic and intuitive visualization compellingly demonstrates the robust anti-forgetting capability of our semantic buffer throughout long-sequence learning.

![Avg-AUC, AAA-AUC, and BWT-AUC at each incremental step on US-DATA](figures/US_DATA_Incremental_Steps.pdf)
*(Avg-AUC, AAA-AUC, and BWT-AUC at each incremental step on US-DATA, averaged across three runs.)*

### Different Category Sequential Experiment

**Table: Comparison of Different Category Sequences on the MS-CXR Dataset**

| Method | Tail in Task 2 (Avg) | Tail in Task 2 (AAA) | Tail in Task 2 (BWT) | Tail in Task 1 (Avg) | Tail in Task 1 (AAA) | Tail in Task 1 (BWT) | Tail in Task 0 (Avg) | Tail in Task 0 (AAA) | Tail in Task 0 (BWT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EWC | 61.43 | 55.54 | **8.27** | 54.06 | 58.95 | 0.72 | 57.76 | 58.45 | -8.42 |
| DER | 55.73 | 57.41 | -1.57 | 56.21 | 62.68 | -4.13 | 60.38 | 63.14 | -2.80 |
| MEMO | 57.33 | 60.75 | -4.21 | 59.17 | 60.37 | -0.81 | 59.72 | **64.50** | -15.44 |
| Replay | 57.50 | 57.87 | -2.08 | 50.94 | 58.45 | -10.34 | 58.84 | 60.99 | -4.67 |
| **+STAIL(Ours)** | 59.40 (↑1.90) | 58.03 (↑0.16) | 6.02 (↑8.10) | 56.68 (↑5.74) | 59.51 (↑1.06) | -2.82 (↑7.52) | 59.54 (↑0.70) | 61.95 (↑0.96) | -5.52 (↓0.85) |
| iCaRL | 55.99 | 56.18 | 2.49 | 53.39 | 58.69 | -0.29 | 55.91 | 59.05 | -8.01 |
| **+STAIL(Ours)** | 62.06 (↑6.07) | 58.92 (↑2.74) | 3.79 (↑1.30) | 53.84 (↑0.45) | 59.48 (↑0.79) | 0.02 (↑0.31) | 59.10 (↑3.19) | 62.02 (↑2.97) | -5.96 (↑2.05) |
| WA | 58.74 | 58.72 | -1.02 | 58.28 | 61.01 | **1.25** | 56.62 | 60.29 | -10.30 |
| **+STAIL(Ours)** | 60.92 (↑2.18) | 59.11 (↑0.39) | 1.95 (↑2.97) | **60.46** (↑2.18) | 62.28 (↑1.27) | 0.98 (↓0.27) | **64.19** (↑7.57) | **64.48** (↑4.19) | **-1.12** (↑9.18) |
| TagFex | 51.53 | 56.38 | -2.15 | 52.82 | 58.03 | -1.76 | 58.87 | 60.55 | -6.01 |
| **+STAIL(Ours)** | **63.50** (↑11.97) | **61.57** (↑5.19) | -1.96 (↑0.19) | 59.48 (↑6.66) | **63.17** (↑5.14) | -1.19 (↑0.57) | 60.77 (↑1.90) | 61.03 (↑0.48) | -8.66 (↓2.65) |

To evaluate the robustness of the STAIL framework against the long-tail distribution of the MS-CXR dataset, we conducted experiments across three category ordering scenarios: tail classes appearing at the beginning (Task 0), middle (Task 1), or end (Task 2) of the learning sequence. The most challenging configuration is the scenario in which tail classes are present in Task 0, where fragile feature spaces constructed from scarce data are highly susceptible to being overwritten by subsequent head-class updates. In this setting, the WA method’s catastrophic forgetting (BWT-AUC -10.30%) was mitigated by STAIL, which recovered BWT-AUC to -1.12%, demonstrating that SCB provided textual semantics act as vital anchors for fragile representations.

Similar performance gains were observed when tail classes arrived in later stages. In the situation where tail classes are present in Task 1, TagFex+STAIL achieved a 6.66% increase in Avg-AUC, facilitating smoother adaptation between tasks of varying data densities. In the scenario where tail classes are present in Task 2, STAIL boosted TagFex performance by nearly 12% by enhancing the retention of historical knowledge. Ultimately, regardless of the curriculum difficulty or data stream order, these results confirm that STAIL consistently enhances model adaptability and resistance to forgetting through its asymmetric semantic buffering mechanism.

### Hyperparameter Sensitivity Analysis

To investigate the sensitivity of the loss function weights in the STAIL framework, we conducted a hyperparameter analysis on the ODIR-5K dataset based on the best-performing TagFex+STAIL baseline. The framework involves three core hyperparameters: $\lambda_{DSA}$, $\lambda_{EPA}$, and $\lambda_{CSE}$. To efficiently navigate the extensive search space, we adopted a step-by-step fixing strategy. Specifically, we sequentially varied one parameter within the search space $\{0.01, 0.1, 1, 1.5, 10\}$ while keeping the other two fixed at their optimal values (i.e., $\lambda_{DSA}=1$, $\lambda_{EPA}=1.5$, and $\lambda_{CSE}=1$).

![Sensitivity analysis on hyperparameters](figures/hyperparams_results.pdf)
*(Sensitivity analysis on hyperparameters: $\lambda_{DSA}$, $\lambda_{EPA}$, and $\lambda_{CSE}$.)*

As illustrated in the figure above, the comprehensive performance of the STAIL framework exhibits a classic inverted-U shape with respect to the variations in each hyperparameter, profoundly reflecting the trade-off between stability and plasticity in incremental learning.

It is worth noting that on the ODIR-5K dataset, the aforementioned optimal weight combination ($\lambda_{DSA}=1$, $\lambda_{EPA}=1.5$, $\lambda_{CSE}=1$) is identically applicable to all other baseline methods (Replay, iCaRL, WA) when integrated with STAIL. However, this consistency in weight combination is not observed in other datasets. Given that the US-DATA dataset features significant cross-organ domain shifts and numerous fine-grained categories, while the MS-CXR dataset exhibits an extreme long-tail class distribution, the optimal hyperparameter combinations required by different baseline methods naturally vary when addressing these complex data characteristics. Therefore, in practical clinical deployments, we recommend treating this set of weights from ODIR-5K as a strong initialization for the STAIL framework, which can be fine-tuned according to the specific characteristics of the target medical imaging modality.