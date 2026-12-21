# GLSDockScore

GLSDockScore extends Uni-Mol Docking V2 (Alcaide et al., 2024) with a regression head that predicts docking scores for ligands in the GLS1 binding pocket.

The training target is the **negative** of the Glide `r_i_docking_score` field. Higher predictions correspond to more favorable predicted docking scores. These predictions do not measure experimental binding affinity.

## 1. Clone the repository

```bash
git clone https://github.com/kenken28/GLSDockScore.git
cd GLSDockScore
```

The repository includes the modified Uni-Mol source and both dictionaries.

## 2. Install dependencies and verify the setup

Choose one environment below. The regression tests run on CPU using small, temporary inputs. The last line should read `OK`. You can run these tests immediately after installation, before adding any external data or training a model.

### Windows with Python 3.10 and Git Bash

Open **Git Bash** in the clone with 64-bit Python 3.10 on your PATH. Use the CPU-only source build of Uni-Core on Windows. The Linux wheel cannot be installed in a Windows environment.

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
python -m pip install 'torch==2.0.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu 'setuptools==75.8.0' 'wheel==0.45.1'
git -c core.autocrlf=false clone --depth 1 --branch 0.0.3 https://github.com/dptech-corp/Uni-Core.git .venv/Uni-Core
(cd .venv/Uni-Core && python setup.py --disable-cuda-ext bdist_wheel)
python -m pip install -r requirements.txt .venv/Uni-Core/dist/unicore-0.0.1-py3-none-any.whl
python -m pip check
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
python -m unittest discover -s tests -v
```

In a new Git Bash session, run `source .venv/Scripts/activate` again. Uni-Core is a dependency separate from the bundled Uni-Mol code.

### Docker on Windows or Linux (experimental)

The Dockerfile build has not yet been verified end to end. Use the native Windows or Linux steps for a tested installation.

Use Docker Desktop with Linux containers or Docker Engine on x86-64. From the repository root, run the following in PowerShell or Bash.

```bash
docker build -t glsdockscore:cpu .
docker run --rm -v "${PWD}:/work" glsdockscore:cpu python -m unittest discover -s tests -v
```

The image contains dependencies only. The mount makes the clone available and keeps outputs on the host. For the remaining Bash commands, open a shell in the same image.

```bash
docker run --rm -it -v "${PWD}:/work" glsdockscore:cpu bash
```

### Linux with Python 3.10

Use **Linux x86-64 and CPython 3.10**. The Uni-Core wheel is specific to this platform. On a minimal Debian or Ubuntu installation, install `libxrender1 libxext6 libsm6 libgomp1` using your system package manager. Start from a fresh environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.0.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
python -m unittest discover -s tests -v
```

For Conda, replace the first two commands with `conda create -n glsdockscore python=3.10 pip -y` and `conda activate glsdockscore`. Install PyTorch **before** Uni-Core. NumPy is pinned below 2 for this RDKit build. On CPU, Uni-Core may print warnings about unavailable fused CUDA extensions and use its PyTorch implementations.

All three setups use CPU. The original GPU setup pairs PyTorch 2.0.0 with CUDA 11.7 and the corresponding Uni-Core wheel. Use that combination only on compatible hardware. Newer GPUs may require a different PyTorch and Uni-Core build. GPU execution has not been verified here.

## 3. Download the model and data

Run the commands below from the repository root in Bash or Git Bash. Choose the model for your workflow. The setup tests in section 2 require neither file.

### Screening with the trained GLSDockScore model

1. Create the destination directory with `mkdir -p checkpoints/docking_score_regression`.
2. Open [checkpoint_final.pt on Google Drive](https://drive.google.com/file/d/18Z2GVKczkKRYf3sIFmrUYsMrywz_y63a/view) and select **Download**. Sign in with an account that has access or request access from the owner.
3. Save the file as `checkpoints/docking_score_regression/checkpoint_final.pt` (555,480,667 bytes). Run the following commands to verify the download and score the included example on CPU.

```bash
echo '6db348db3255798b1d67d3ede809762db96230629b08c4210cf772722a1fa321  checkpoints/docking_score_regression/checkpoint_final.pt' | sha256sum -c - &&
bash scripts/smoke.sh
```

Expect `OK` and `Smoke test passed`. This example uses the bundled data. For GLS1 screening, add the dataset below and continue to [section 4](#4-screen-gls1-inputs).

### Fine-tuning from Uni-Mol Docking V2

For training, use the following command to download the pretrained weights for Uni-Mol Docking V2 (Alcaide et al., 2024) from the [official model page](https://github.com/deepmodeling/Uni-Mol/tree/main/unimol_docking_v2#model-weights).

```bash
bash scripts/download_weights.sh
```

The script uses `curl` and `sha256sum` to download and verify `weights/unimol_docking_v2_240517.pt` (486,981,553 bytes). It checks an existing file without overwriting it. For a manual download, follow the download link under **Model weights** on the official page, save the file at the same path and run the script to verify it.

### Project data

The [dataset on Google Drive](https://drive.google.com/drive/folders/1oFHXCt-ehW6TqihMwcAHw5NSSQct2UPb) requires separate Drive access. Merge its contents into the existing `dataset/` directory so the paths match the table below.

| Workflow | Files relative to the repository root |
| --- | --- |
| Both | `dataset/dict_mol.txt` and `dataset/dict_pkt.txt` are already tracked |
| GLS1 screening | `dataset/6LOX/6LOX.pdb`, `dataset/6LOX/6LOX_lig.sdf` and `dataset/PubChemLite_CCSbase_20250905.csv` |
| Fine-tuning | `dataset/training_ligands/` with one PDB, one JSON grid, `docked_results.csv` and all referenced SDF files |

The [PubChemLite CSV](https://pubchemlite.lcsb.uni.lu/) is also available upstream. Its contents may change between releases. Only load models, LMDBs and prepared pickle files from trusted sources.

## 4. Screen GLS1 inputs

The commands below use the GLSDockScore model from section 3. To use your own model after [fine-tuning](#5-check-training-and-fine-tune), append `--finetuned` to each `bash scripts/screen.sh` command.

Run the two-row check first. The second command prepares the default sample of 100 CSV rows with five conformers per row. Input selection uses seed 42. The missing `6LOX_lig.json` grid is generated from the reference SDF on first use. If the reference changes, regenerate the grid.

```bash
MAX_LIGANDS=2 CONF_SIZE=1 BATCH_SIZE=1 DEVICE=cpu OUTPUT=screening_results/quick bash scripts/screen.sh
bash scripts/screen.sh
```

The script prepares a fresh sample each time and replaces the previous sample pickle and failure report. The default output is `screening_results/screening_results.csv`, sorted by decreasing `score_mean`. Each successful identifier has one row with its SMILES, maximum score and mean score across conformers. Check `dataset/screening_ligands/PubChemLite_processed.failed.csv` for skipped identifiers. Invalid structures, conformer failures or worker timeouts can reduce the row count.

In a Windows CPU run with the September 2025 CSV, 95 of the 100 sampled rows produced scores. Three failed during structure or conformer processing and two timed out. The count can vary by machine. For a completed run, the number of result rows plus the number of skipped rows should equal the number of sampled rows.

- Use `LIGANDS=/path/to/file.csv` to supply a CSV with unique, non-empty `Identifier` values and a `SMILES` column. Alternatively, use `sdf_path` instead of `SMILES`.
- Use `DEVICE=cpu` or `DEVICE=cuda` to override automatic detection. Lower `BATCH_SIZE` or `NUM_WORKERS` for limited memory. The defaults are 2 and 4.
- To reuse prepared data, set `PREPARED_DATA` to one pickle or to a directory of related pickles. This bypasses sampling and preparation.

For a full CSV run, use a **fresh directory for each input set**. This is substantially more expensive than the sample. The following commands process the CSV in chunks, then write `screening_results/full/screening_results_combined.csv`.

```bash
python inference_data_prep.py --chunk-size 10000 --prepared-data dataset/full/PubChemLite.pkl
PREPARED_DATA=dataset/full OUTPUT=screening_results/full bash scripts/screen.sh
```

## 5. Check training and fine-tune

The training CSV must have one row per pose, a unique `sdf_filename` basename and a finite `r_i_docking_score`. Labels are matched by filename. Identical canonical SMILES stay in one split. With seed 42, approximately 10% of distinct molecules are held out for validation.

```bash
bash scripts/train.sh --smoke
```

This test uses the first 12 filenames in sorted order, runs one optimizer update and validates. It writes separate LMDB files under `dataset/smoke/` and saves validation scores in `scores_epoch1.csv`. Use the full training run for screening.

For a full run, rebuild any LMDBs created by older code or after changing training inputs. The launcher otherwise reuses both `dataset/train.lmdb` and `dataset/valid.lmdb` when they exist.

```bash
python prepare_training_data.py
bash scripts/train.sh
```

The launcher defaults to 50 epochs, batch size 32, early stopping after 10 validations without improvement and W&B disabled. Full training can require substantial RAM, disk and compute. Pass `--batch-size 1` to reduce memory use.

After training, run screening with the model that achieved the lowest validation loss.

```bash
OUTPUT=screening_results/finetuned bash scripts/screen.sh --finetuned
```

## Reference

Alcaide, E., Gao, Z., Ke, G., Li, Y., Zhang, L., Zheng, H., & Zhou, G. (2024). *Uni-Mol Docking V2: Towards Realistic and Accurate Binding Pose Prediction*. arXiv:2405.11769. https://arxiv.org/abs/2405.11769
