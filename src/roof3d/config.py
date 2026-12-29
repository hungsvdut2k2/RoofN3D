"""All settings of a training run. The defaults reproduce the best published plane model."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    data_dir: str = "data/ROOF3D"
    run_dir: str = "runs/baseline"

    model: str = "unet"  # or "mask2former", see models/mask_former.py; it uses only zoom and queries from this group
    queries: int = 300  # mask2former only: the most roofs it can find in one crop, planes and sections together

    # Model (PLANES4LOD2, Schuegraf et al. 2024)
    encoder: str = "efficientnet-b3"
    pretrained: bool = False  # True = the encoder starts from ImageNet weights; not in the papers
    use_dsm: bool = True  # False = RGB only, the comparison model
    height_detail: bool = False  # True = the full-size height map also helps to draw the lines; not in the papers
    zoom: int = 1  # 2 = the network sees everything twice as large; not in the papers
    idea: str = "none"  # "cldice", "distance" or "embedding", see training/ideas.py; not in the papers
    topo_loss: bool = True  # the paper's "-Topo" variant, best on roof planes

    # Optimisation. The 2024 paper gives AdamW and the weight decay. The learning rate, its decay and
    # the number of epochs come from the same group's 2023 paper. Batch size is our choice.
    lr: float = 1e-3
    lr_decay: float = 0.99
    lr_drop_after: int = 0  # after this many epochs use a 10 times smaller learning rate; 0 = never; not in the papers
    weight_decay: float = 1e-4
    epochs: int = 150
    batch_size: int = 8
    quarter: bool = False  # True = train on a fixed quarter of the patches, for quick comparisons
    score_from: int = 1  # the first epoch that is scored on dev; earlier epochs save that time
    grad_accum_steps: int = 1

    # Safeguards of our own; the papers do not mention them.
    grad_clip: float = 10.0  # shrink larger gradients to this norm; 5.3 was the largest in scripts/overfit.py
    patience: int = 20  # stop after this many epochs without a better dev F1

    seed: int = 42
    num_workers: int = 4
