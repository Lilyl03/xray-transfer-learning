# Transfer learning vs training from scratch: NIH Chest X-ray (Effusion vs No Finding)

**Question.** At how many labelled examples per class does an ImageNet-pretrained ResNet-18 stop
being necessary, and when does fine-tuning overtake a frozen backbone?

## Run
    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m data.download            # needs a Kaggle API token
    python check.py                    # 3 / 3 after writing the TODOs
    python main.py --mode frozen --budget 10
    python main.py --compare

## Outputs
`results.csv` (one row per run), `summary.csv` (mean and std over 3 seeds), `accuracy_vs_labels.png`.
Settings are in `config/config.json`.

## Design
- Official NIH test list for test; validation and train pools from train_val, split by patient.
- One image per patient; balanced classes; smaller budgets are subsets of larger ones.
- Effusion = any image labelled Effusion (other findings may co-occur).
- All methods get 200 Adam updates. Learning rates are chosen on validation only.

## Sources
torchvision ResNet-18 (IMAGENET1K_V1). Structure informed by the course transfer-learning lab.
Code drafted with help from Claude (AI); freezing, BatchNorm mode and optimizer groups written by the student.
