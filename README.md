# SAPNet
Self-Anchored Progressive Framework with Noise Mitigation for Unsupervised Camouflaged Object Detection
<p align="center">
  <img src="overview.png" alt="Overview" width="800">
</p>

# Usage
This code was implemented with Python 3.9, PyTorch 2.4.1 and CUDA 12.4 on an NVIDIA GeForce RTX 3090.
# 1. Dataset Preparation
To train and evaluate the model, you need to download publicly available [datasets](https://drive.google.com/file/d/18b3YG-HTW3da1_NLxyE2dL5LUS1nmc6Y/view?usp=sharing).

After downloading, please organize the dataset as follows:
```bash
COD10K/
├── images/
├── segmentations/
└── tokens/ # This folder will be created in Step 2
```
# 2. Extract DINO Tokens

Run this step once for each training and evaluation dataset. From the **SAPNet repository root**, clone [TokenCut](https://github.com/YangtaoWANG95/TokenCut) and copy [extract_dino_tokens.py](./extract_dino_tokens.py) into its root directory.

```bash
git clone https://github.com/YangtaoWANG95/TokenCut.git
cp extract_dino_tokens.py TokenCut/
```

For example, replace `/data/COD10K` with the path to your dataset and run the following commands from the same SAPNet directory.

```bash
DATASET=/data/COD10K
python TokenCut/extract_dino_tokens.py \
    --input_dir "$DATASET/images" \
    --output_dir "$DATASET/tokens"
```

- `--input_dir` accepts either the image directory or the dataset root containing `images/`.
- `--output_dir` should point to the dataset's `tokens/` directory. The script creates it if needed.
- `--device` defaults to CUDA when available and CPU otherwise. Use `--device cpu` to force CPU inference.

The script downloads the pretrained DINO ViT-S/8 weights on the first run if they are not already cached. It resizes each image to 320 × 320 and extracts L2-normalized patch keys from the last three transformer blocks, excluding the CLS token.

For example, `images/001.jpg` produces `tokens/001.npy`, a `float32` array of shape `(3, 1600, 384)` (layers, patches, channels). Stage 1 uses the last layer, and Stage 2 uses all three layers.

# 3. Training the Model
After dataset preparation and token extraction, start training with:

In the first stage, the model generates pseudo labels.
```bash
python train-label.py
python test-label.py
```
You can directly use the [pseudo labels](https://drive.google.com/file/d/1HuBFxozfQKFplM8MhskwGcXUKXu3mcPR/view?usp=sharing) we provide.

In the second stage.
```bash
python train.py
```
# 4. Evaluating the Model
To generate prediction maps:
```bash
python test.py
```
To compute evaluation metrics:
```bash
python eval.py
```
# Results
<p align="center">
  <img src="results.png" alt="Results" width="800">
</p>

You can view the [results](https://drive.google.com/file/d/1xe4CqAR_7c0RB-HS5LtE82AdTxRNdhV3/view?usp=sharing) of our model on four benchmark datasets.

# Our Bib:
Thanks for citing our work:
```bash
@article{liu2026self,
  title={Self-Anchored Progressive Framework With Noise Mitigation for Unsupervised Camouflaged Object Detection},
  author={Liu, Shijie and Xu, Binwei and Shen, Tuo and Yue, Guanghui and Jiang, Qiuping},
  journal={IEEE Transactions on Image Processing},
  volume={35},
  pages={3581--3593},
  year={2026},
  publisher={IEEE}
}
```

# Contact
Please drop me an email for further problems or discussion: liu081824@gmail.com
