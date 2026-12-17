# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
from unicore.models import register_model, register_model_architecture
from .docking_pose_v2 import DockingPoseV2Model, unimol_docking_architecture
from .unimol import NonLinearHead

logger = logging.getLogger(__name__)


@register_model("docking_pose_v2_with_score")
class DockingPoseV2WithScoreModel(DockingPoseV2Model):
    """
    DockingPoseV2Model extended with a scoring module.
    The scoring module predicts a regression score based on coord_decoder_rep.
    """

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        # Add parent class arguments
        DockingPoseV2Model.add_args(parser)

        # Add new arguments for scoring module
        parser.add_argument(
            "--score-head-hidden-dim",
            type=int,
            default=64,
            help="hidden dimension for the score prediction head",
        )
        parser.add_argument(
            "--freeze-pretrained-layers",
            action="store_true",
            default=True,
            help="Freeze mol/pocket encoders and concat_decoder, train only last 2 coord_decoder layers and projection heads",
        )

    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__(args, mol_dictionary, pocket_dictionary)

        # Initialize regression scoring head
        score_hidden_dim = getattr(args, 'score_head_hidden_dim', 64)
        self.score_project = NonLinearHead(
            args.mol.encoder_embed_dim,
            score_hidden_dim,
            args.mol.activation_fn
        )
        self.score_output = torch.nn.Linear(score_hidden_dim, 1)
        logger.info(f"Initialized regression scoring module with hidden dim: {score_hidden_dim}")


    def freeze_layers_for_finetuning(self):
        """
        Freeze layers for fine-tuning:
        - Freeze: mol_model encoder, pocket_model encoder, concat_decoder
        - Train: last 2 layers of coord_decoder + all projection heads
        """
        # 1. Freeze entire mol_model encoder
        for param in self.mol_model.encoder.parameters():
            param.requires_grad = False

        # 2. Freeze entire pocket_model encoder
        for param in self.pocket_model.encoder.parameters():
            param.requires_grad = False

        # 3. Freeze mol_model embedding layer
        for param in self.mol_model.embed_tokens.parameters():
            param.requires_grad = False

        # 4. Freeze pocket_model embedding layer
        for param in self.pocket_model.embed_tokens.parameters():
            param.requires_grad = False

        # 5. Freeze mol_model GBF layers
        for param in self.mol_model.gbf.parameters():
            param.requires_grad = False
        for param in self.mol_model.gbf_proj.parameters():
            param.requires_grad = False

        # 6. Freeze pocket_model GBF layers
        for param in self.pocket_model.gbf.parameters():
            param.requires_grad = False
        for param in self.pocket_model.gbf_proj.parameters():
            param.requires_grad = False

        # 7. Freeze entire concat_decoder (all 4 layers)
        for param in self.concat_decoder.parameters():
            param.requires_grad = False

        # 8. Freeze concat GBF layers
        for param in self.concat_gbf.parameters():
            param.requires_grad = False
        for param in self.concat_gbf_proj.parameters():
            param.requires_grad = False

        # 9. Freeze first 2 layers of coord_decoder (layers 0 and 1)
        # Keep last 2 layers trainable (layers 2 and 3)
        for i in range(2):  # Freeze layers 0 and 1
            for param in self.coord_decoder.layers[i].parameters():
                param.requires_grad = False

        # 10. Freeze coord_decoder embedding layer norm
        for param in self.coord_decoder.emb_layer_norm.parameters():
            param.requires_grad = False

        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        logger.info("="*60)
        logger.info("Layer Freezing Applied")
        logger.info("="*60)
        logger.info("Frozen: mol_model encoder (all 15 layers)")
        logger.info("Frozen: pocket_model encoder (all 15 layers)")
        logger.info("Frozen: concat_decoder (all 4 layers)")
        logger.info("Frozen: coord_decoder layers 0-1 (first 2 layers)")
        logger.info("Trainable: coord_decoder layers 2-3 (last 2 layers)")
        logger.info("Trainable: All projection heads")
        logger.info(f"Total parameters:      {total_params:,}")
        logger.info(f"Trainable parameters:  {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
        logger.info(f"Frozen parameters:     {frozen_params:,} ({100*frozen_params/total_params:.2f}%)")
        logger.info("="*60)

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        model = cls(args, task.dictionary, task.pocket_dictionary)

        # Apply layer freezing if specified in args
        if getattr(args, 'freeze_pretrained_layers', False):
            model.freeze_layers_for_finetuning()

        return model

    def forward(
        self,
        mol_src_tokens,
        mol_src_distance,
        mol_src_coord,
        mol_src_edge_type,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_coord,
        pocket_src_edge_type,
        masked_tokens=None,
        features_only=True,
        **kwargs
    ):
        # Call parent forward method to get all original outputs
        cross_distance_predict, holo_distance_predict, mol_src_coord_update, prmsd_predict = super().forward(
            mol_src_tokens=mol_src_tokens,
            mol_src_distance=mol_src_distance,
            mol_src_coord=mol_src_coord,
            mol_src_edge_type=mol_src_edge_type,
            pocket_src_tokens=pocket_src_tokens,
            pocket_src_distance=pocket_src_distance,
            pocket_src_coord=pocket_src_coord,
            pocket_src_edge_type=pocket_src_edge_type,
            masked_tokens=masked_tokens,
            features_only=features_only,
            **kwargs
        )

        # Get mol and pocket encodings
        def get_dist_features(dist, et, flag):
            if flag == 'mol':
                n_node = dist.size(-1)
                gbf_feature = self.mol_model.gbf(dist, et)
                gbf_result = self.mol_model.gbf_proj(gbf_feature)
                graph_attn_bias = gbf_result
                graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
                graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
                return graph_attn_bias
            elif flag == 'pocket':
                n_node = dist.size(-1)
                gbf_feature = self.pocket_model.gbf(dist, et)
                gbf_result = self.pocket_model.gbf_proj(gbf_feature)
                graph_attn_bias = gbf_result
                graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
                graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
                return graph_attn_bias
            elif flag == 'concat':
                n_node = dist.size(-1)
                gbf_feature = self.concat_gbf(dist, et)
                gbf_result = self.concat_gbf_proj(gbf_feature)
                graph_attn_bias = gbf_result
                graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
                graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
                return graph_attn_bias
            else:
                return None

        mol_padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        mol_atom_mask = mol_src_tokens > 2
        pocket_atom_mask = pocket_src_tokens > 2
        mol_x = self.mol_model.embed_tokens(mol_src_tokens)
        mol_graph_attn_bias = get_dist_features(mol_src_distance, mol_src_edge_type, 'mol')
        mol_outputs = self.mol_model.encoder(mol_x, padding_mask=mol_padding_mask, attn_mask=mol_graph_attn_bias)
        mol_encoder_rep = mol_outputs[0]
        mol_encoder_pair_rep = mol_outputs[1]

        pocket_padding_mask = pocket_src_tokens.eq(self.pocket_model.padding_idx)
        pocket_x = self.pocket_model.embed_tokens(pocket_src_tokens)
        pocket_graph_attn_bias = get_dist_features(pocket_src_distance, pocket_src_edge_type, 'pocket')
        pocket_outputs = self.pocket_model.encoder(pocket_x, padding_mask=pocket_padding_mask, attn_mask=pocket_graph_attn_bias)
        pocket_encoder_rep = pocket_outputs[0]
        pocket_encoder_pair_rep = pocket_outputs[1]

        mol_sz = mol_encoder_rep.size(1)
        pocket_sz = pocket_encoder_rep.size(1)

        concat_rep = torch.cat([mol_encoder_rep, pocket_encoder_rep], dim=-2)
        concat_mask = torch.cat([mol_padding_mask, pocket_padding_mask], dim=-1)
        attn_bs = mol_graph_attn_bias.size(0)

        concat_attn_bias = torch.zeros(attn_bs, mol_sz+pocket_sz, mol_sz+pocket_sz).type_as(concat_rep)
        concat_attn_bias[:,:mol_sz,:mol_sz] = mol_encoder_pair_rep.permute(0, 3, 1, 2).reshape(-1, mol_sz, mol_sz).contiguous()
        concat_attn_bias[:,-pocket_sz:,-pocket_sz:] = pocket_encoder_pair_rep.permute(0, 3, 1, 2).reshape(-1, pocket_sz, pocket_sz).contiguous()

        decoder_rep = concat_rep
        decoder_pair_rep = concat_attn_bias
        for i in range(self.args.recycling):
            decoder_outputs = self.concat_decoder(decoder_rep, padding_mask=concat_mask, attn_mask=decoder_pair_rep)
            decoder_rep = decoder_outputs[0]
            decoder_pair_rep = decoder_outputs[1]
            if i!=(self.args.recycling - 1):
                decoder_pair_rep = decoder_pair_rep.permute(0, 3, 1, 2).reshape(-1, mol_sz+pocket_sz, mol_sz+pocket_sz)

        # Now compute coord_decoder_rep using the updated mol_src_coord_update
        num_types = len(self.mol_dictionary) + len(self.pocket_dictionary)
        node_input = torch.concat([mol_src_tokens, pocket_src_tokens + len(self.mol_dictionary)], dim=1)
        concat_edge_type = node_input.unsqueeze(-1) * num_types + node_input.unsqueeze(-2)

        concat_coord = torch.cat([mol_src_coord_update, pocket_src_coord], dim=1)
        concat_distance = (concat_coord.unsqueeze(1) - concat_coord.unsqueeze(2)).norm(dim=-1)
        concat_attn_bias = get_dist_features(concat_distance, concat_edge_type, 'concat')
        concat_outputs = self.coord_decoder(decoder_rep, padding_mask=concat_mask, attn_mask=concat_attn_bias)
        coord_decoder_rep = concat_outputs[0]
        coord_decoder_rep = coord_decoder_rep[:,:mol_sz,:]  # Extract only molecule part

        # Now compute score from coord_decoder_rep
        # Apply masking to only use non-padding tokens
        token_mask = ~mol_padding_mask  # [batch, mol_sz]

        # Mean pooling over valid tokens
        # Expand mask to match hidden dimension
        token_mask_expanded = token_mask.unsqueeze(-1).expand_as(coord_decoder_rep)  # [batch, mol_sz, hidden_dim]

        # Masked mean pooling
        sum_decoder_rep = (coord_decoder_rep * token_mask_expanded).sum(dim=1)  # [batch, hidden_dim]
        count_tokens = token_mask.sum(dim=1, keepdim=True).clamp(min=1)  # [batch, 1]
        pooled_decoder_rep = sum_decoder_rep / count_tokens  # [batch, hidden_dim]

        # Use regression scoring head
        # Pass through score prediction head
        score_hidden = self.score_project(pooled_decoder_rep)  # [batch, score_hidden_dim]
        score_predict = self.score_output(score_hidden).squeeze(-1)  # [batch]

        # Return all original outputs plus the score prediction
        return cross_distance_predict, holo_distance_predict, mol_src_coord_update, prmsd_predict, score_predict


@register_model_architecture("docking_pose_v2_with_score", "docking_pose_v2_with_score")
def unimol_docking_with_score_architecture(args):
    # Use parent architecture
    unimol_docking_architecture(args)

    # Add score-specific defaults
    args.score_head_hidden_dim = getattr(args, "score_head_hidden_dim", 64)
