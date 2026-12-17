GLSDockScore
==================================================

GLSDockScore is a molecular docking scoring framework built on Uni-Mol, 
designed for **GLS1 protein–ligand binding score prediction** and **large-scale virtual screening**.


Installation
-------------------------------------------------------------------

### Clone Repositories

Clone the Uni-Mol repository:

```bash
cd GLSDockScore
git clone https://github.com/deepmodeling/Uni-Mol.git
```

In the file `Uni-Mol/unimol_docking_v2/unimol/models/unimol.py`, uncomment line 383 (`x[x == float('-inf')] = 0`) 
to prevent the occurrence of NaN values in backpropagation.

### Create Environment

Create and activate a dedicated Conda environment:

```bash
conda create -n glsdockscore python=3.10
conda activate glsdockscore
```

Install Uni-Core:
```bash
# Install Uni-Core
pip install https://github.com/dptech-corp/Uni-Core/releases/download/0.0.3/unicore-0.0.1+cu117torch2.0.0-cp310-cp310-linux_x86_64.whl
```

Install additional dependencies:
```bash
# Install dependencies
pip install matplotlib biopandas tqdm scikit-learn pandas
pip install rdkit-pypi==2022.9.3 -i https://pypi.tuna.tsinghua.edu.cn/simple/ --trusted-host pypi.tuna.tsinghua.edu.cn
```

Download weights and data
-------------------------------------------------------------------

### GLSDockScore model weight
If you only intend to run inference, download the pretrained GLSDockScore model weight and place it in the `checkpoints/` directory.


### Uni-Mol Docking v2 model weight
If you plan to fine-tune a new docking scoring model, download the pretrained weight from **Uni-Mol Docking v2**, 
place the downloaded weight in the `weights/` directory.
- https://github.com/deepmodeling/Uni-Mol/tree/main/unimol_docking_v2


### Screen data
Download the screening dataset (CSV format) from **PubChemLite**, place the file in the `dataset/` directory.
- https://pubchemlite.lcsb.uni.lu/


Usage
-------------------------------------------------------------------

### Training

Train the model using the provided training script:

```bash
conda activate glsdockscore
bash ./scripts/train.sh
```

### Inference

Run docking score inference and large-scale virtual screening:

```bash
conda activate glsdockscore
bash ./scripts/screen.sh
```

Notes
-------------------------------------------------------------------
The current implementation is optimized for GLS1-targeted ligand scoring, but the framework can be adapted to other protein targets with appropriate data and model retraining.
