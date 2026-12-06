# Reading Note: `wei2025onlinelora`

- **Title:** Online-LoRA: Task-free Online Continual Learning via Low Rank Adaptation
- **Authors:** Xiwen Wei, Guihong Li, Radu Marculescu
- **Year:** 2025
- **Venue / Comment:** WACV 2025
- **DOI:** N/A
- **arXiv ID:** 2411.05663
- **Verified URL:** https://arxiv.org/abs/2411.05663
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.4

## Grounded Abstract / Scope
Catastrophic forgetting is a significant challenge in online continual learning (OCL), especially for non-stationary data streams that do not have well-defined task boundaries. This challenge is exacerbated by the memory constraints and privacy concerns inherent in rehearsal buffers. To tackle catastrophic forgetting, in this paper, we introduce Online-LoRA, a novel framework for task-free OCL. Online-LoRA allows to finetune pre-trained Vision Transformer (ViT) models in real-time to address the limitations of rehearsal buffers and leverage pre-trained models' performance benefits. As the main contribution, our approach features a novel online weight regularization strategy to identify and consolidate important model parameters. Moreover, Online-LoRA leverages the training dynamics of loss values to enable the automatic recognition of the data distribution shifts. Extensive experiments across many task-free OCL scenarios and benchmark datasets (including CIFAR-100, ImageNet-R, ImageNet-S, CUB-200 and CORe50) demonstrate that Online-LoRA can be robustly adapted to various ViT architectures, while achieving better performance compared to SOTA methods. Our code will be publicly available at: https://github.com/Christina200/Online-LoRA-official.git.

## Distinction From Our Study
Addresses task-free online continual learning with LoRA on supervised vision streams; we study label-free prequential QLoRA adaptation on structured API-to-KG streams gated by symbolic and metamorphic signals.
