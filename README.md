# Transfer learning vs training from scratch on chest X-rays
 
Deep Learning, Independent Work, Topic 2.
 
**Question.** At how many labelled examples per class does an ImageNet-pretrained ResNet-18 stop
being necessary for telling Effusion from No Finding, and when does fine-tuning overtake a frozen backbone?
 
## Data
NIH ChestX-ray14, image archives 001 to 003.
 
- Copy used for this project: https://drive.google.com/drive/folders/12aSBOl8L4HTpTrAbKuE-fCcTzquLlbUT?usp=drive_link
- Official source: https://nihcc.app.box.com/v/ChestXray-NIHCC
 
Files needed: `images_001.tar.gz`, `images_002.tar.gz`, `images_003.tar.gz`,
`Data_Entry_2017_v2020.csv`, `train_val_list.txt`, `test_list.txt`.
 
## Setup (Windows PowerShell, from the project folder)
    python -m venv .venv
    Set-ExecutionPolicy -Scope Process RemoteSigned
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
 
    mkdir data\nih\part2, data\nih\part3 -Force
    tar -xzf "$HOME\Downloads\images_001.tar.gz" -C data\nih
    tar -xzf "$HOME\Downloads\images_002.tar.gz" -C data\nih\part2
    tar -xzf "$HOME\Downloads\images_003.tar.gz" -C data\nih\part3
 
Copy the CSV and the two `.txt` files into `data\nih`.
 
On Linux or macOS use `source .venv/bin/activate`, `mkdir -p` and forward slashes.
 
## Reproduce the results
    python check.py
    python main.py --compare
 
This does 40 runs and writes `results.csv` (one row per run), `summary.csv` (mean and standard
deviation) and `accuracy_vs_labels.png`. It replaces an existing `results.csv`.
 
A single run: `python main.py --mode finetune --budget 50 --seed 0`
 
## Settings
Budgets, seeds, number of updates and learning-rate choices are in `config/config.json`.
 
## Sources
- X. Wang et al., ChestX-ray8, CVPR 2017. Data provided by the NIH Clinical Center.
- torchvision ResNet-18, IMAGENET1K_V1 weights.
- Based on the course transfer-learning lab. Adapted with assistance from Claude (AI).
 