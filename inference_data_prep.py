import os
import json
import pickle
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from biopandas.pdb import PandasPdb
from multiprocessing import Pool, cpu_count, TimeoutError
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolAlign import AlignMolConformers
from typing import List, Tuple
from tqdm import tqdm


def calculated_docking_grid_sdf(ligand_path, add_size=10, output_grid=None):
    """Calculate docking grid given the docked ligand path"""
    output_grid = output_grid or f'{os.path.splitext(ligand_path)[0]}.json'
    mol = Chem.MolFromMolFile(str(ligand_path), sanitize=False)
    if mol is None or not mol.GetNumConformers():
        raise ValueError(f'No readable coordinates in {ligand_path}')
    coords = mol.GetConformer(0).GetPositions().astype(np.float32)
    min_xyz = [min(coord[i] for coord in coords) for i in range(3)]
    max_xyz = [max(coord[i] for coord in coords) for i in range(3)]
    center = np.mean(coords, axis=0)
    size = [abs(max_xyz[i] - min_xyz[i]) for i in range(3)]
    center_x, center_y, center_z = center
    size_x, size_y, size_z = size
    size_x = size_x + add_size
    size_y = size_y + add_size
    size_z = size_z + add_size
    grid_info = {
        "center_x": float(center_x),
        "center_y": float(center_y),
        "center_z": float(center_z),
        "size_x": float(size_x),
        "size_y": float(size_y),
        "size_z": float(size_z)
    }
    with open(output_grid, 'w') as f:
        json.dump(grid_info, f, indent=4)
    print('Center: ({:.6f}, {:.6f}, {:.6f})'.format(center_x, center_y, center_z))
    print('Size: ({:.6f}, {:.6f}, {:.6f})'.format(size_x, size_y, size_z))
    return output_grid


class ProteinProcessor:
    """Extract and process protein pocket from PDB file."""

    def __init__(self,
                 main_atoms: List[str] = ["N", "CA", "C", "O", "H"],
                 allow_pocket_atoms: List[str] = ['C', 'H', 'N', 'O', 'S']):
        self.main_atoms = main_atoms
        self.allow_pocket_atoms = allow_pocket_atoms

    def find_residues_in_pocket(self, pocket: dict, pdf) -> Tuple:
        """Find residues within the pocket grid."""
        def _get_vertex(pocket: dict, axis: str) -> tuple:
            return (
                pocket[f"center_{axis}"] - pocket[f"size_{axis}"] / 2,
                pocket[f"center_{axis}"] + pocket[f"size_{axis}"] / 2
            )
        min_x, max_x = _get_vertex(pocket, "x")
        min_y, max_y = _get_vertex(pocket, "y")
        min_z, max_z = _get_vertex(pocket, "z")
        min_array = np.array([min_x, min_y, min_z]).reshape(1,3)
        max_array = np.array([max_x, max_y, max_z]).reshape(1,3)
        patoms, pcoords, residues = [], np.empty((0,3)), []
        for i in range(len(pdf)):
            atom_info = pdf.iloc[i]
            _rescoor = np.array(atom_info[['x_coord','y_coord','z_coord']].values).reshape(-1,3)
            mapping = (_rescoor > min_array) & (_rescoor < max_array)
            if (mapping.sum(-1) == 3).sum() > 0:
                patoms += [atom_info['atom_name']]
                pcoords = np.concatenate((pcoords, _rescoor), axis=0)
                residues += [str(atom_info['chain_id'])+str(atom_info['residue_number'])]
        return patoms, pcoords, residues

    def extract_pocket(self, input_protein: str, input_docking_grid: str, label_ligand_path: str):
        """Extract pocket atoms and coordinates from protein."""
        pmol = PandasPdb().read_pdb(input_protein)
        if not os.path.exists(input_docking_grid):
            calculated_docking_grid_sdf(label_ligand_path, output_grid=input_docking_grid)
        with open(input_docking_grid, "r") as file:
            box_dict = json.load(file)

        pdf = pmol.df['ATOM']
        patoms, pcoords, residues = self.find_residues_in_pocket(box_dict, pdf)
        def _filter_pocketatoms(atom):
            if atom[:2] in ['Cd', 'Cs', 'Cn', 'Ce', 'Cm', 'Cf', 'Cl', 'Ca', 'Cr', 'Co', 'Cu', 'Nh', 'Nd', 'Np', 'No', 'Ne', 'Na', 'Ni', 'Nb',
                            'Os', 'Og', 'Hf', 'Hg', 'Hs', 'Ho', 'He', 'Sr', 'Sn', 'Sb', 'Sg', 'Sm', 'Si', 'Sc', 'Se']:
                return None
            if atom[0] >= '0' and atom[0] <= '9':
                return _filter_pocketatoms(atom[1:])
            if atom[0] in ['Z', 'M', 'P', 'D', 'F', 'K', 'I', 'B']:
                return None
            if atom[0] in self.allow_pocket_atoms:
                return atom
            return atom

        atoms, index, residues_tmp = [], [], []
        for i, a in enumerate(patoms):
            output = _filter_pocketatoms(a)
            if output is not None:
                index.append(True)
                atoms.append(output)
                residues_tmp.append(residues[i])
            else:
                index.append(False)

        coordinates = pcoords[index].astype(np.float32)
        residues = residues_tmp
        patoms = atoms
        pcoords = coordinates
        side = [0 if a in self.main_atoms else 1 for a in patoms]

        return patoms, pcoords, residues, side, box_dict


class LigandProcessor:
    """Generate and process ligand conformations."""

    def __init__(self, conf_size: int = 10, seed: int = 42):
        self.conf_size = conf_size
        self.seed = seed

    def smiles_to_mol(self, smiles: str):
        """Convert SMILES to RDKit molecule."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        return mol

    def sdf_to_mol(self, sdf: str):
        """Convert SDF to RDKit molecule."""
        supp = Chem.SDMolSupplier(sdf)
        mol = [mol for mol in supp if mol][0]
        mol = Chem.AddHs(mol)
        return mol

    def generate_conformations(self, mol, num_confs: int = None, use_mmff: bool = True):
        """Generate multiple conformations for a molecule."""
        if num_confs is None:
            num_confs = self.conf_size

        mol = Chem.AddHs(mol) if mol.GetNumAtoms() == mol.GetNumHeavyAtoms() else mol

        try:
            AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, randomSeed=self.seed, clearConfs=True)

            if use_mmff:
                for i in range(len(mol.GetConformers())):
                    try:
                        AllChem.MMFFOptimizeMolecule(mol, confId=i)
                    except:
                        continue
        except:
            return None

        # Align conformations
        noHsIds = [mol.GetAtoms()[i].GetIdx()
                   for i in range(len(mol.GetAtoms()))
                   if mol.GetAtoms()[i].GetAtomicNum() != 1]

        if len(noHsIds) > 0 and len(mol.GetConformers()) > 0:
            try:
                AlignMolConformers(mol, atomIds=noHsIds)
            except:
                pass

        return mol

    def extract_conformations(self, mol) -> List[np.ndarray]:
        """Extract coordinate arrays from molecule conformations."""
        coords_list = []
        for i in range(min(len(mol.GetConformers()), self.conf_size)):
            coords = mol.GetConformers()[i].GetPositions().astype(np.float32)
            coords_list.append(coords)

        # Pad if we have fewer conformations than requested
        while len(coords_list) < self.conf_size:
            if coords_list:
                coords_list.append(coords_list[0].copy())
            else:
                return None

        return coords_list[:self.conf_size]


def process_single_ligand(args_tuple):
    """
    Process a single ligand (for multiprocessing).
    Returns:
        Dict with ligand data or None if failed
    """
    idx, row, conf_size, seed = args_tuple
    processor = LigandProcessor(conf_size=conf_size, seed=seed)

    try:
        if 'SMILES' in row:
            smiles = row['SMILES']
            mol = processor.smiles_to_mol(smiles)
        elif 'sdf_path' in row:
            mol = processor.sdf_to_mol(row['sdf_path'])
            smiles = Chem.MolToSmiles(mol)
        else:
            raise KeyError("'SMILES' or 'sdf_path' not found in DataFrame.")
        identifier = row['Identifier']
        if mol is None:
            return None

        mol = processor.generate_conformations(mol, num_confs=conf_size * 10)
        if mol is None or len(mol.GetConformers()) == 0:
            return None

        coords_list = processor.extract_conformations(mol)
        if coords_list is None:
            return None

        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]

        return {
            'identifier': identifier,
            'smiles': smiles,
            'atoms': atoms,
            'coordinates': coords_list,
            'mol': Chem.RemoveHs(mol),
        }
    except (ValueError, OSError, RuntimeError, IndexError):
        return None


def prepare_data_from_df(df_ligands, data_dict, output_path, conf_size, seed=42, num_workers=16):
    if num_workers is None:
        num_workers = cpu_count()

    # Step 3: Generate conformations using multiprocessing
    print(f"\nGenerating ligand conformations (using {num_workers} workers)...")

    # Prepare arguments for multiprocessing
    args_list = [(idx, row, conf_size, seed) for idx, row in df_ligands.iterrows()]

    ligand_data = []
    failures = []
    with Pool(processes=num_workers) as pool:
        jobs = [pool.apply_async(process_single_ligand, (args,)) for args in args_list]
        for (_, row, _, _), job in zip(args_list, tqdm(jobs, desc="Processing ligands")):
            try:
                result = job.get(timeout=30)
            except TimeoutError:
                failures.append((row["Identifier"], "worker timeout"))
                continue
            if result is None:
                failures.append((row["Identifier"], "could not read ligand or generate conformers"))
            else:
                ligand_data.append(result)

    print(f"  Successfully processed: {len(ligand_data)} ligands")
    print(f"  Failed: {len(failures)} ligands")
    report = Path(output_path).with_suffix(".failed.csv")
    pd.DataFrame(failures, columns=["Identifier", "reason"]).to_csv(report, index=False)
    if failures:
        print(f"  Skipped identifiers and reasons: {report}")

    if len(ligand_data) == 0:
        raise ValueError("ERROR: No valid ligands to process!")

    data_dict['ligand_data'] = ligand_data

    # Save to file
    print(f"\nSaving prepared data to: {output_path}")
    tmp = Path(str(output_path) + '.tmp')
    with tmp.open('wb') as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(output_path)

    # Print file size
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")

    return output_path


def prepare_data(
    protein_path: str,
    label_ligand_path: str,
    grid_path: str,
    df_ligands: pd.DataFrame,
    output_path: str,
    conf_size: int = 10,
    num_workers: int = None,
    max_ligands: int = None,
    seed: int = 42,
):
    """
    Prepare ligand data for inference (can be run separately).
    Returns:
        Dictionary with prepared data
    """
    print("=" * 80)
    print("Data Preparation for Uni-Mol Docking v2 Screening")
    print("=" * 80)

    # Step 1: Process protein pocket
    print("\nProcessing protein pocket...")
    protein_processor = ProteinProcessor()
    pocket_atoms, pocket_coords, residues, side, box_dict = protein_processor.extract_pocket(
        protein_path, grid_path, label_ligand_path
    )
    if not pocket_atoms:
        raise ValueError('No protein atoms in the pocket. Check the PDB and grid.')
    print(f"  Extracted {len(pocket_atoms)} pocket atoms")

    if max_ligands is not None:
        df_ligands = df_ligands.sample(n=min(len(df_ligands), max_ligands), random_state=seed)
        print(f"  Limited to {max_ligands} ligands for testing")

    # Prepare output data structure
    data_dict = {
        'pocket_atoms': pocket_atoms,
        'pocket_coords': pocket_coords,
        'residues': residues,
        'side': side,
        'box_dict': box_dict,
        'conf_size': conf_size,
        'protein_path': protein_path,
        'label_ligand_path': label_ligand_path,
        'grid_path': grid_path,
    }

    prepare_data_from_df(df_ligands, data_dict, output_path, conf_size, seed=seed, num_workers=num_workers)

    print("\n" + "=" * 80)
    print("Data preparation completed successfully!")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(
        description='Uni-Mol Docking v2 Inference Data preparation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--protein', type=str, default="./dataset/6LOX/6LOX.pdb",
                       help='Path to protein PDB file')
    parser.add_argument('--label-ligand', type=str, default="./dataset/6LOX/6LOX_lig.sdf",
                       help='Path to label ligand file')
    parser.add_argument('--grid', type=str, default="./dataset/6LOX/6LOX_lig.json",
                       help='Path to docking grid JSON file')
    parser.add_argument('--ligands', type=str, default="./dataset/PubChemLite_CCSbase_20250905.csv",
                       help='Path to PubChemLite CSV file')
    parser.add_argument('--prepared-data', type=str, default="./dataset/screening_ligands/PubChemLite_processed.pkl",
                       help='Path to prepared data file (.pkl)')
    parser.add_argument('--conf-size', type=int, default=5,
                       help='Number of conformations per ligand')
    parser.add_argument('--chunk-size', type=int, default=None,
                       help='Number of samples per data file')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of parallel workers for data preparation (default: 4)')
    parser.add_argument('--max-ligands', type=int, default=None,
                       help='Maximum number of ligands to process (for testing)')

    args = parser.parse_args()

    for key in ('max_ligands', 'conf_size', 'num_workers', 'chunk_size'):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")

    # Keep identifiers intact and avoid loading unrelated columns from large CSVs.
    print("Loading ligands...")
    df = pd.read_csv(args.ligands, usecols=lambda col: col in {"Identifier", "SMILES", "sdf_path"},
                     dtype={"Identifier": str}, keep_default_na=False)
    if df.empty or "Identifier" not in df or not ({"SMILES", "sdf_path"} & set(df)):
        parser.error("Expected a non-empty CSV with Identifier and SMILES or sdf_path")
    if df["Identifier"].str.strip().eq("").any() or df["Identifier"].duplicated().any():
        parser.error("Identifier must be non-empty and unique")
    print(f"  Total ligands in CSV: {len(df)}")
    if args.max_ligands is not None:
        df = df.sample(n=min(args.max_ligands, len(df)), random_state=42)
        print(f"  Selected {len(df)} ligands for testing")

    output = Path(args.prepared_data)
    output.parent.mkdir(parents=True, exist_ok=True)
    step = args.chunk_size or len(df)
    for start in range(0, len(df), step):
        path = output
        if step < len(df):
            path = output.with_name(f"{output.stem}_{start:06d}{output.suffix}")
        prepare_data(
            protein_path=args.protein,
            label_ligand_path=args.label_ligand,
            grid_path=args.grid,
            df_ligands=df.iloc[start:start + step],
            output_path=str(path),
            conf_size=args.conf_size,
            num_workers=args.num_workers,
        )


if __name__ == '__main__':
    main()
