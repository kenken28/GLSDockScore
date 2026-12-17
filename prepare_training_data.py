import os
import sys
import pickle
import lmdb
import pandas as pd
import random
from tqdm import tqdm
from rdkit import Chem
from typing import Callable

sys.path.append('./Uni-Mol/unimol_docking_v2')
from interface.predictor import Processor


class LMDBDatasetManager:
    """
    A class for managing LMDB datasets with CRUD operations.
    Opens the dataset with all keys preloaded for efficient access.
    """
    def __init__(self, lmdb_path, readonly=False, map_size=int(100e9)):
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.map_size = map_size
        self.env = None
        self.keys = []
        self._open_database()
        self._load_keys()
        # Initialize processor for data generation
        self.processor = Processor(mode='single', nthreads=1, conf_size=10)

    def _open_database(self):
        """Open the LMDB database."""
        self.env = lmdb.open(
            self.lmdb_path,
            subdir=False,
            readonly=self.readonly,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
            map_size=self.map_size,
        )

    def _load_keys(self):
        """Preload all keys from the database."""
        with self.env.begin() as txn:
            self.keys = [key.decode('ascii') for key in txn.cursor().iternext(values=False)]

    def get_dataframe(self):
        rows = []
        for key in self.keys:
            rows.append(self.get_row(key))
        return pd.DataFrame(rows)

    def get_row(self, key_or_index):
        """
        Get a row from the dataset by key or index.
        Args:
            key_or_index: Either a string key or an integer index
        Returns:
            Dictionary containing the data for the row
        """
        key = str(key_or_index)
        if key not in self.keys:
            raise KeyError(f"Key '{key}' not found in database")

        with self.env.begin() as txn:
            data_pickled = txn.get(key.encode('ascii'))
            if data_pickled is None:
                raise KeyError(f"Key '{key}' not found in database")
            return pickle.loads(data_pickled)

    def add_column(self, column_name, source_column, transform):
        """
        Add a new column to all rows in the dataset.
        The values are computed based on an existing column using a transform function.

        Args:
            column_name: Name of the new column to add
            source_column: Name of the existing column to base values on
            transform_func: Function that takes the source column value and returns the new value

        Returns:
            Number of rows updated
        """
        if self.readonly:
            raise RuntimeError("Cannot add column in readonly mode")

        count = 0
        with self.env.begin(write=True) as txn:
            for key in tqdm(self.keys, desc=f"Adding column '{column_name}'"):
                # Get current data
                data_pickled = txn.get(key.encode('ascii'))
                if data_pickled is None:
                    continue

                data = pickle.loads(data_pickled)

                # Check if source column exists
                if source_column not in data:
                    raise KeyError(f"Source column '{source_column}' not found in row with key '{key}'")

                # Compute new value
                source_value = data[source_column]
                if isinstance(transform, Callable):
                    new_value = transform(source_value)
                else:
                    new_value = transform[source_value]

                # Add new column
                data[column_name] = new_value

                # Write back
                txn.put(key.encode('ascii'), pickle.dumps(data, protocol=-1))
                count += 1

        return count

    def __len__(self):
        """Return the number of entries in the database."""
        return len(self.keys)

    def __getitem__(self, key_or_index):
        """Allow dictionary-like access."""
        return self.get_row(key_or_index)

    def __repr__(self):
        return f"LMDBDatasetManager(path='{self.lmdb_path}', entries={len(self.keys)}, readonly={self.readonly})"

    def close(self):
        """Close the database connection."""
        if self.env is not None:
            self.env.close()
            self.env = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def write_dicts_to_lmdb(dicts, lmdb_save_path):
    env_new = lmdb.open(
        lmdb_save_path,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e9),
    )
    txn_write = env_new.begin(write=True)
    for i, row in tqdm(enumerate(dicts), total=len(dicts)):
        pickled_row = pickle.dumps(row, protocol=-1)
        txn_write.put(f"{i}".encode("ascii"), pickled_row)
    txn_write.commit()
    env_new.close()


def main():
    data_dir = './dataset/training_ligands/'
    input_protein, input_ligand, input_docking_grid = None, [], None
    output_ligand_name, output_lmdb_dir = '', f'{data_dir}/..'

    # Process protein pdb and ligand sdf files into a lmdb dataset file using Uni-Mol data processor
    for i, filename in enumerate(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)
        if os.path.isfile(filepath):
            if filename.endswith(".sdf"):
                input_ligand.append(filepath)
            elif filename.endswith(".pdb"):
                input_protein = filepath
            elif filename.endswith(".json"):
                input_docking_grid = filepath
    input_docking_grid = [input_docking_grid] * len(input_ligand)
    preprocessor = Processor.build_processors('batch_one2many', nthreads=8, conf_size=10, cluster=True)
    lmdb_name = preprocessor.preprocess(input_protein, input_ligand, input_docking_grid, output_ligand_name, output_lmdb_dir)
    lmdb_path = os.path.join(output_lmdb_dir, lmdb_name+'.lmdb')
    print('Done:', lmdb_path)

    # Add Schrödinger Glide scores into the lmdb dataset file
    dataset_manager = LMDBDatasetManager(lmdb_path=lmdb_path, readonly=False)
    df_score = pd.read_csv(os.path.join(data_dir, "docked_results.csv"))
    score_dict = dict()
    for row in df_score.itertuples():
        ligand_path = os.path.join(data_dir, row.sdf_filename)
        supp = Chem.SDMolSupplier(ligand_path)
        mol = [mol for mol in supp if mol][0]
        mol = Chem.AddHs(mol)
        smiles = Chem.MolToSmiles(mol)
        score_dict[smiles] = -row.r_i_docking_score
    dataset_manager.add_column('score', 'smi', score_dict)

    # Randomly split dataset into training dataset and validation dataset
    df_dataset = dataset_manager.get_dataframe()
    indices = list(range(len(df_dataset)))
    random.shuffle(indices)
    validation_sample_size = int(len(indices) * 0.1)
    train_row_dicts, valid_row_dicts = [], []
    for i, row in enumerate(df_dataset.itertuples()):
        my_dict = row._asdict()
        del my_dict['Index']
        if i in indices[:validation_sample_size]:
            valid_row_dicts.append(my_dict)
        else:
            train_row_dicts.append(my_dict)
    write_dicts_to_lmdb(train_row_dicts, os.path.join(output_lmdb_dir, "train.lmdb"))
    write_dicts_to_lmdb(valid_row_dicts, os.path.join(output_lmdb_dir, "valid.lmdb"))
    print('Done writing train & valid datasets.')


if __name__ == '__main__':
    main()