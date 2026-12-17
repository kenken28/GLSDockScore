# GLSDockScore

GLSDockScore predicts a docking score for a ligand in the GLS1 binding pocket using a modified Uni-Mol Docking V2 model. The training target is the **negative** of the Glide `r_i_docking_score` field. Higher predictions correspond to more favorable predicted docking scores. These predictions do not measure experimental binding affinity.

## 1. Clone with Git LFS

Install [Git LFS](https://git-lfs.com/) and authenticate to GitHub with a repository account. Run these commands in a directory with several GB free.

```bash
git lfs install
git clone https://github.com/kenken28/GLSDockScore.git
cd GLSDockScore
git lfs pull
git lfs fsck
```

**Reviewing the setup changes before they land on `main`?** After cloning, run `git switch fix/reproducible-setup` from inside `GLSDockScore/` before continuing to step 2. Skip this step once the changes are merged.

The clone includes the modified `Uni-Mol/` source, both dictionaries and the 555,480,667-byte inference checkpoint at `checkpoints/docking_score_regression/checkpoint_final.pt`. Keep that Uni-Mol copy. It includes the scoring model, task, loss and numerical fix. No additional clone or manual source edit is needed.

## 2. Run a self-contained check

Choose one environment below. The smoke test prepares the example included in `Uni-Mol/unimol_docking_v2/example_data/`, loads the real checkpoint on CPU and writes one row to `screening_results/smoke/screening_results.csv`. Expect **Smoke test passed**. This checks the software and file formats. It does not validate predictive accuracy on GLS1.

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
bash scripts/smoke.sh
```

In a new Git Bash session, run `source .venv/Scripts/activate` again. Uni-Core is a dependency separate from the bundled Uni-Mol code.

### Docker on Windows or Linux (experimental)

The Dockerfile build has not yet been verified end to end. Use the native Windows or Linux steps for a tested installation.

Use Docker Desktop with Linux containers or Docker Engine on x86-64. From the repository root, run the following in PowerShell or Bash.

```bash
docker build -t glsdockscore:cpu .
docker run --rm -v "${PWD}:/work" glsdockscore:cpu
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
bash scripts/smoke.sh
```

For Conda, replace the first two commands with `conda create -n glsdockscore python=3.10 pip -y` and `conda activate glsdockscore`. Install PyTorch **before** Uni-Core. NumPy is pinned below 2 for this RDKit build. On CPU, Uni-Core may print warnings about unavailable fused CUDA extensions and use its PyTorch implementations.

All three setups use CPU. The original GPU setup pairs PyTorch 2.0.0 with CUDA 11.7 and the corresponding Uni-Core wheel. Use that combination only on compatible hardware. Newer GPUs may require a different PyTorch and Uni-Core build. GPU execution has not been verified here.

Run regression tests from the project root in your chosen environment.

```bash
python -m unittest discover -s tests -v
```

## 3. Add the external inputs

The project [dataset](https://drive.google.com/drive/folders/1oFHXCt-ehW6TqihMwcAHw5NSSQct2UPb) and [weights](https://drive.google.com/drive/folders/17HeFV7avrjWfj-N4msPh4EmkiLv3uG8j) folders require separate Drive access. Extract them directly into the clone, merging the existing `dataset/` directory. Avoid an extra nested `dataset/dataset/` level. The smoke test above needs neither download.

| Workflow | Files relative to the repository root |
| --- | --- |
| Both | `dataset/dict_mol.txt` and `dataset/dict_pkt.txt` are already tracked |
| GLS1 screening | `dataset/6LOX/6LOX.pdb`, `dataset/6LOX/6LOX_lig.sdf` and `dataset/PubChemLite_CCSbase_20250905.csv` |
| Fine-tuning | `dataset/training_ligands/` with one PDB, one JSON grid, `docked_results.csv` and all referenced SDF files |
| Fine-tuning | `weights/unimol_docking_v2_240517.pt` (486,981,553 bytes) |

The [PubChemLite](https://pubchemlite.lcsb.uni.lu/) CSV and [Uni-Mol Docking V2](https://github.com/deepmodeling/Uni-Mol/tree/main/unimol_docking_v2#model-weights) starting weights are also available upstream. Their releases may change. The project-specific pocket and labeled training data are separate inputs. Only load checkpoints, LMDBs and prepared pickle files from trusted sources.

## 4. Screen GLS1 inputs

Run the two-row check first. The second command prepares the default sample of 100 CSV rows with five conformers per row. Input selection uses seed 42. The missing `6LOX_lig.json` grid is generated from the reference SDF on first use. If the reference changes, regenerate the grid.

```bash
MAX_LIGANDS=2 CONF_SIZE=1 BATCH_SIZE=1 DEVICE=cpu OUTPUT=screening_results/quick bash scripts/screen.sh
bash scripts/screen.sh
```

The script prepares a fresh sample each time and replaces the previous sample pickle and failure report. The default output is `screening_results/screening_results.csv`, sorted by decreasing `score_mean`. Each successful identifier has one row with its SMILES, maximum score and mean score across conformers. Check `dataset/screening_ligands/PubChemLite_processed.failed.csv` for skipped identifiers. Invalid structures, conformer failures or worker timeouts can reduce the row count.

In a Windows CPU run with the September 2025 CSV, 95 of the 100 sampled rows produced scores. Three failed during structure or conformer processing and two timed out. The count can vary by machine. For a completed run, the number of result rows plus the number of skipped rows should equal the number of sampled rows.

- Use `LIGANDS=/path/to/file.csv` to supply a CSV with unique, non-empty `Identifier` values and a `SMILES` column. Alternatively, use `sdf_path` instead of `SMILES`.
- Use `DEVICE=cpu` or `DEVICE=cuda` to override automatic detection. Lower `BATCH_SIZE` or `NUM_WORKERS` for limited memory. The defaults are 2 and 4.
- To reuse prepared data, set `PREPARED_DATA` to one pickle or to a directory of related pickles. This bypasses sampling and preparation. Set `CHECKPOINT` to select a different trained model.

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

This uses the first 12 filenames in sorted order, runs one optimizer update and validates. It writes separate LMDB files under `dataset/smoke/` and checkpoints plus `scores_epoch1.csv` under `checkpoints/smoke/`. A smoke checkpoint is only for testing.

For a full run, rebuild any LMDBs created by older code or after changing training inputs. The launcher otherwise reuses both `dataset/train.lmdb` and `dataset/valid.lmdb` when they exist.

```bash
python prepare_training_data.py
bash scripts/train.sh
```

The launcher defaults to 50 epochs, batch size 32, early stopping after 10 validations without improvement and W&B disabled. Full training can require substantial RAM, disk and compute. Pass `--batch-size 1` to reduce memory use. The best validation checkpoint and final checkpoint are under `checkpoints/docking_score_regression_new/`. The bundled inference checkpoint remains separate.

```bash
CHECKPOINT=checkpoints/docking_score_regression_new/checkpoint_best.pt OUTPUT=screening_results/finetuned bash scripts/screen.sh
```
