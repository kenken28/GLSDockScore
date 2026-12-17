# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import contextlib
from typing import Optional
from collections.abc import Iterable

import numpy as np

from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawArrayDataset,
    FromNumpyDataset,
    EpochShuffleDataset,
)
from unimol.data import (
    KeyDataset,
    LMDBDataset,
    ConformerSampleDockingPoseDataset,
    RightPadDatasetCoord,
    DistanceDataset,
    EdgeTypeDataset,
    CrossDistanceDataset,
    NormalizeDataset,
    NormalizeDockingPoseDataset,
    TTADockingPoseDataset,
    RightPadDatasetCross2D,
    CroppingPocketDataset,
    PrependAndAppend2DDataset,
    RemoveHydrogenPocketDataset,
    ReAlignLigandDataset,
)
from unicore import checkpoint_utils
from unicore.tasks import UnicoreTask, register_task
from .docking_pose_v2 import DockingPoseV2


logger = logging.getLogger(__name__)


class ConformerSampleDockingPoseWithScoreDataset(ConformerSampleDockingPoseDataset):
    """
    Extended dataset class that includes 'score' column from the datasource.
    Inherits from ConformerSampleDockingPoseDataset and adds score data.
    """
    def __init__(
        self,
        dataset,
        seed,
        atoms,
        coordinates,
        pocket_atoms,
        pocket_coordinates,
        holo_coordinates,
        holo_pocket_coordinates,
        is_train=True,
        score_key='score',
    ):
        super().__init__(
            dataset,
            seed,
            atoms,
            coordinates,
            pocket_atoms,
            pocket_coordinates,
            holo_coordinates,
            holo_pocket_coordinates,
            is_train,
        )
        self.score_key = score_key

    def __cached_item__(self, index: int, epoch: int):
        # Get the base data from parent class
        data = super().__cached_item__(index, epoch)

        # Add score data
        score = self.dataset[index].get(self.score_key, 0.0)
        data['score'] = score

        return data


class TTADockingPoseWithScoreDataset(TTADockingPoseDataset):
    """
    Extended dataset class that includes 'score' column from the datasource.
    Inherits from TTADockingPoseDataset and adds score data.
    """
    def __init__(
        self,
        dataset,
        atoms,
        coordinates,
        pocket_atoms,
        pocket_coordinates,
        holo_coordinates,
        holo_pocket_coordinates,
        is_train=True,
        conf_size=10,
        score_key='score',
    ):
        super().__init__(
            dataset,
            atoms,
            coordinates,
            pocket_atoms,
            pocket_coordinates,
            holo_coordinates,
            holo_pocket_coordinates,
            is_train,
            conf_size,
        )
        self.score_key = score_key

    def __cached_item__(self, index: int, epoch: int):
        # Get the base data from parent class
        data = super().__cached_item__(index, epoch)

        # Add score data
        score_idx = index // self.conf_size
        score = self.dataset[score_idx].get(self.score_key, 0.0)
        data['score'] = score

        return data

@register_task("docking_pose_v2_with_score")
class DockingPoseV2WithScore(DockingPoseV2):
    """Task for training docking pose model with score prediction."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        # Add parent class arguments
        DockingPoseV2.add_args(parser)

    def __init__(self, args, dictionary, pocket_dictionary):
        super().__init__(args, dictionary, pocket_dictionary)

    @classmethod
    def setup_task(cls, args, **kwargs):
        mol_dictionary = Dictionary.load(os.path.join(args.data, "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(os.path.join(args.data, "dict_pkt.txt"))
        logger.info("ligand dictionary: {} types".format(len(mol_dictionary)))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, mol_dictionary, pocket_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        Expected data keys in LMDB:
        'smi','pocket','atoms','coordinates','pocket_atoms','pocket_coordinates',
        'holo_coordinates','holo_pocket_coordinates','scaffold','score'

        Args:
            split (str): name of the data source (e.g., train, valid, test)
        """
        data_path = os.path.join(self.args.data, split + '.lmdb')
        dataset = LMDBDataset(data_path)

        if split.startswith('train'):
            tgt_dataset = KeyDataset(dataset, 'target')
            smi_dataset = KeyDataset(dataset, 'smi')
            poc_dataset = KeyDataset(dataset, 'pocket')
            dataset = ConformerSampleDockingPoseWithScoreDataset(
                dataset, self.args.seed, 'atoms', 'coordinates',
                'pocket_atoms', 'pocket_coordinates',
                'holo_coordinates', 'holo_pocket_coordinates', True, 'score'
            )
        else:
            dataset = TTADockingPoseWithScoreDataset(
                dataset, 'atoms', 'coordinates',
                'pocket_atoms', 'pocket_coordinates',
                'holo_coordinates', 'holo_pocket_coordinates',
                True, self.args.conf_size, 'score'
            )
            tgt_dataset = KeyDataset(dataset, 'target')
            smi_dataset = KeyDataset(dataset, 'smi')
            poc_dataset = KeyDataset(dataset, 'pocket')

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenPocketDataset(
            dataset, 'pocket_atoms', 'pocket_coordinates',
            'holo_pocket_coordinates', True, True
        )
        dataset = CroppingPocketDataset(
            dataset, self.seed, 'pocket_atoms', 'pocket_coordinates',
            'holo_pocket_coordinates', self.args.max_pocket_atoms
        )
        dataset = RemoveHydrogenPocketDataset(
            dataset, 'atoms', 'coordinates', 'holo_coordinates', True, True
        )

        apo_dataset = NormalizeDataset(dataset, 'coordinates')
        apo_dataset = NormalizeDataset(apo_dataset, 'pocket_coordinates')
        apo_dataset = ReAlignLigandDataset(dataset, 'coordinates', 'pocket_coordinates')

        src_dataset = KeyDataset(apo_dataset, 'atoms')
        src_dataset = TokenizeDataset(src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len)
        coord_dataset = KeyDataset(apo_dataset, 'coordinates')
        src_dataset = PrependAndAppend(src_dataset, self.dictionary.bos(), self.dictionary.eos())
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)

        src_pocket_dataset = KeyDataset(apo_dataset, 'pocket_atoms')
        src_pocket_dataset = TokenizeDataset(
            src_pocket_dataset, self.pocket_dictionary, max_seq_len=self.args.max_seq_len
        )
        coord_pocket_dataset = KeyDataset(apo_dataset, 'pocket_coordinates')
        src_pocket_dataset = PrependAndAppend(
            src_pocket_dataset, self.pocket_dictionary.bos(), self.pocket_dictionary.eos()
        )
        pocket_edge_type = EdgeTypeDataset(src_pocket_dataset, len(self.pocket_dictionary))
        coord_pocket_dataset = FromNumpyDataset(coord_pocket_dataset)
        distance_pocket_dataset = DistanceDataset(coord_pocket_dataset)
        coord_pocket_dataset = PrependAndAppend(coord_pocket_dataset, 0.0, 0.0)
        distance_pocket_dataset = PrependAndAppend2DDataset(distance_pocket_dataset, 0.0)

        holo_dataset = NormalizeDockingPoseDataset(
            dataset, 'holo_coordinates', 'holo_pocket_coordinates', 'holo_center_coordinates'
        )
        holo_coord_dataset = KeyDataset(holo_dataset, 'holo_coordinates')
        holo_coord_dataset = FromNumpyDataset(holo_coord_dataset)
        holo_coord_pocket_dataset = KeyDataset(holo_dataset, 'holo_pocket_coordinates')
        holo_coord_pocket_dataset = FromNumpyDataset(holo_coord_pocket_dataset)

        holo_cross_distance_dataset = CrossDistanceDataset(holo_coord_dataset, holo_coord_pocket_dataset)

        holo_distance_dataset = DistanceDataset(holo_coord_dataset)
        holo_coord_dataset = PrependAndAppend(holo_coord_dataset, 0.0, 0.0)
        holo_distance_dataset = PrependAndAppend2DDataset(holo_distance_dataset, 0.0)
        holo_coord_pocket_dataset = PrependAndAppend(holo_coord_pocket_dataset, 0.0, 0.0)
        holo_cross_distance_dataset = PrependAndAppend2DDataset(holo_cross_distance_dataset, 0.0)

        holo_center_coordinates = KeyDataset(holo_dataset, 'holo_center_coordinates')
        holo_center_coordinates = FromNumpyDataset(holo_center_coordinates)

        # Load score data
        score_dataset = KeyDataset(dataset, 'score')
        score_dataset = RawArrayDataset(score_dataset)

        # Atom type labels are the same as tokenized atoms (for auxiliary task)
        atom_type_dataset = src_dataset  # Reuse tokenized atoms as labels

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "mol_src_tokens": RightPadDataset(
                        src_dataset,
                        pad_idx=self.dictionary.pad(),
                    ),
                    "mol_src_coord": RightPadDatasetCoord(
                        coord_dataset,
                        pad_idx=0,
                    ),
                    "mol_src_distance": RightPadDataset2D(
                        distance_dataset,
                        pad_idx=0,
                    ),
                    "mol_src_edge_type": RightPadDataset2D(
                        edge_type,
                        pad_idx=0,
                    ),
                    "pocket_src_tokens": RightPadDataset(
                        src_pocket_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket_src_coord": RightPadDatasetCoord(
                        coord_pocket_dataset,
                        pad_idx=0,
                    ),
                    "pocket_src_distance": RightPadDataset2D(
                        distance_pocket_dataset,
                        pad_idx=0,
                    ),
                    "pocket_src_edge_type": RightPadDataset2D(
                        pocket_edge_type,
                        pad_idx=0,
                    ),
                },
                "target": {
                    "distance_target": RightPadDatasetCross2D(holo_cross_distance_dataset, pad_idx=0),
                    "holo_coord": RightPadDatasetCoord(holo_coord_dataset, pad_idx=0),
                    "holo_distance_target": RightPadDataset2D(holo_distance_dataset, pad_idx=0),
                    "score": score_dataset,  # Add score to target
                    "atom_types": RightPadDataset(atom_type_dataset, pad_idx=self.dictionary.pad()),  # Atom type labels
                },
                "smi_name": RawArrayDataset(smi_dataset),
                "pocket_name": RawArrayDataset(poc_dataset),
                "holo_coord": RightPadDatasetCoord(
                    holo_coord_dataset,
                    pad_idx=0,
                ),
                "holo_coord_pocket": RightPadDatasetCoord(
                    holo_coord_pocket_dataset,
                    pad_idx=0,
                ),
                "holo_center_coordinates": RightPadDataset(
                    holo_center_coordinates,
                    pad_idx=0,
                ),
            },
        )

        if split.startswith('train'):
            nest_dataset = EpochShuffleDataset(nest_dataset, len(nest_dataset), self.args.seed)

        self.datasets[split] = nest_dataset

    def build_model(self, args):
        from unicore import models
        model = models.build_model(args, self)
        if args.finetune_mol_model is not None:
            print("load pretrain model weight from...", args.finetune_mol_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_mol_model,
            )
            model.mol_model.load_state_dict(state["model"], strict=False)
        if args.finetune_pocket_model is not None:
            print("load pretrain model weight from...", args.finetune_pocket_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_pocket_model,
            )
            model.pocket_model.load_state_dict(state["model"], strict=False)
        if args.finetune_docking_model is not None:
            print("load pretrain model weight from...", args.finetune_docking_model)
            # state = checkpoint_utils.load_checkpoint_to_cpu(
            #     args.finetune_docking_model,
            # )
            # model.load_state_dict(state["model"], strict=False)
            import torch
            state = torch.load(args.finetune_docking_model, map_location=torch.device("cpu"), weights_only=False)
            model.load_state_dict(state['model'], strict=False)

        return model
