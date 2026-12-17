#!/usr/bin/env python3
"""
Training script for docking_pose_v2_with_score model.
"""

import argparse
import logging
import os
import sys
import time
import pandas as pd
import numpy as np
import torch
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from collections import defaultdict
from tqdm import tqdm

# Add the new path to the end of the list
sys.path.append('./Uni-Mol/unimol_docking_v2')
from unimol.models.docking_pose_v2_with_score import DockingPoseV2WithScoreModel
from unimol.tasks.docking_pose_v2_with_score import DockingPoseV2WithScore

# Setup logging
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("train_docking_with_score")


class StandaloneTrainer:
    """
    Standalone trainer for docking_pose_v2_with_score model.
    Does NOT inherit from unicore.Trainer.
    """

    def __init__(
        self,
        args,
        task,
        model,
        loss_fn,
        optimizer,
        lr_scheduler,
        device,
        use_wandb=False,
    ):
        self.args = args
        self.task = task
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.use_wandb = use_wandb

        # Training state
        self.epoch = 0
        self.num_updates = 0
        self.best_valid_loss = float('inf')
        self.patience_counter = 0

        # Distributed training
        self.is_distributed = args.distributed_world_size > 1
        self.rank = args.distributed_rank if self.is_distributed else 0
        self.world_size = args.distributed_world_size if self.is_distributed else 1
        self.is_master = self.rank == 0

        # Move model to device and wrap with DDP if distributed
        self.model.to(self.device)
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[args.device_id],
                find_unused_parameters=True
            )

        # Initialize wandb on master process only
        if self.use_wandb and self.is_master:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args),
                dir=args.save_dir,
            )
            wandb.watch(self.model, log='all', log_freq=args.log_interval)

        logger.info(f"Trainer initialized on rank {self.rank}/{self.world_size}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        self.validate_scores = [[], [], []]

    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        self.loss_fn.train()
        epoch_stats = defaultdict(float)
        epoch_samples = 0

        start_time = time.time()

        for batch_idx, sample in enumerate(tqdm(train_loader)):
            if self.args.max_update and self.num_updates >= self.args.max_update:
                break
            model = self.model.module if self.is_distributed else self.model
            model.set_num_updates(self.num_updates)
            sample = self._move_to_device(sample)

            # Forward pass
            self.optimizer.zero_grad()

            try:
                # # Get model outputs
                # net_output = self.model(**sample["net_input"])

                # Compute loss
                loss, sample_size, logging_output = self.loss_fn(
                    self.model,
                    sample,
                    reduce=True
                )

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at batch {batch_idx}")
                loss.backward()

                # Gradient clipping
                if self.args.clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.args.clip_norm, error_if_nonfinite=True
                    )

                # Optimizer step
                self.optimizer.step()
                self.num_updates += 1

                # Update stats
                epoch_stats['loss'] += logging_output['loss'].item() * sample_size
                epoch_stats['cross_distance_loss'] += logging_output['cross_distance_loss'].item() * sample_size
                epoch_stats['distance_loss'] += logging_output['distance_loss'].item() * sample_size
                epoch_stats['coord_loss'] += logging_output['coord_loss'].item() * sample_size
                epoch_stats['prmsd_loss'] += logging_output['prmsd_loss'].item() * sample_size
                epoch_stats['score_loss'] += logging_output['score_loss'].item() * sample_size
                epoch_samples += sample_size

                # Log to wandb
                if self.use_wandb and self.is_master and self.num_updates % self.args.log_interval == 0:
                    lr = self.optimizer.param_groups[0]['lr']
                    wandb.log({
                        'train/loss': logging_output['loss'].item(),
                        'train/cross_distance_loss': logging_output['cross_distance_loss'].item(),
                        'train/distance_loss': logging_output['distance_loss'].item(),
                        'train/coord_loss': logging_output['coord_loss'].item(),
                        'train/prmsd_loss': logging_output['prmsd_loss'].item(),
                        'train/score_loss': logging_output['score_loss'].item(),
                        'train/learning_rate': lr,
                        'train/num_updates': self.num_updates,
                        'train/epoch': self.epoch,
                    }, step=self.num_updates)

                # Console logging
                if self.is_master and batch_idx % self.args.log_interval == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"Epoch {self.epoch} | Batch {batch_idx}/{len(train_loader)} | "
                        f"Loss: {logging_output['loss'].item():.4f} | "
                        f"Score Loss: {logging_output['score_loss'].item():.4f} | "
                        f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                        f"Updates: {self.num_updates} | "
                        f"Time: {elapsed:.1f}s"
                    )

            except RuntimeError as e:
                if "out of memory" in str(e):
                    logger.warning(f"OOM error at batch {batch_idx}, skipping...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                else:
                    raise e

        # Average stats over epoch
        if not epoch_samples:
            raise RuntimeError("No training samples processed. Check the dataset and batch size.")
        for key in epoch_stats:
            epoch_stats[key] /= epoch_samples

        return dict(epoch_stats)

    def validate(self, valid_loader, save_scores_dir=None):
        """Validate on validation set."""
        self.model.eval()
        self.loss_fn.eval()
        valid_stats = defaultdict(float)
        valid_samples = 0

        all_logging_outputs = []

        with torch.no_grad():
            for batch_idx, sample in enumerate(tqdm(valid_loader)):
                # Move sample to device
                sample = self._move_to_device(sample)

                try:
                    # Forward pass
                    loss, sample_size, logging_output = self.loss_fn(
                        self.model,
                        sample,
                        reduce=True
                    )

                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite validation loss at batch {batch_idx}")
                    # Collect logging outputs for metrics reduction
                    all_logging_outputs.append(logging_output)

                    # Update stats
                    valid_stats['loss'] += logging_output['loss'].item() * sample_size
                    valid_stats['cross_distance_loss'] += logging_output['cross_distance_loss'].item() * sample_size
                    valid_stats['distance_loss'] += logging_output['distance_loss'].item() * sample_size
                    valid_stats['coord_loss'] += logging_output['coord_loss'].item() * sample_size
                    valid_stats['prmsd_loss'] += logging_output['prmsd_loss'].item() * sample_size
                    valid_stats['score_loss'] += logging_output['score_loss'].item() * sample_size
                    valid_samples += sample_size

                    if save_scores_dir is not None:
                        self.validate_scores[0] += logging_output["smi_name"]
                        self.validate_scores[1] +=  logging_output["score_target"].detach().cpu().numpy().tolist()
                        self.validate_scores[2] += logging_output["score_predict"].detach().cpu().numpy().tolist()

                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logger.warning(f"OOM error at validation batch {batch_idx}, skipping...")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
        if save_scores_dir is not None:
            os.makedirs(save_scores_dir, exist_ok=True)
            save_scores_path = os.path.join(save_scores_dir, f'scores_epoch{self.epoch}.csv')
            pd.DataFrame(zip(*self.validate_scores), columns=['smi', 'gt', 'pred']).to_csv(save_scores_path)
            print('Score validation file saved')

        # Average stats
        if not valid_samples:
            raise RuntimeError("No validation samples processed. Check the dataset and batch size.")
        for key in valid_stats:
            valid_stats[key] /= valid_samples

        # Reduce metrics using loss function's reduce_metrics
        from unimol.losses.docking_pose_v2_with_score import DockingPoseV2WithScoreLoss
        DockingPoseV2WithScoreLoss.reduce_metrics(all_logging_outputs, split='valid')

        return dict(valid_stats)

    def _move_to_device(self, sample):
        """Recursively move sample tensors to device."""
        if isinstance(sample, torch.Tensor):
            return sample.to(self.device, non_blocking=True)
        elif isinstance(sample, dict):
            return {k: self._move_to_device(v) for k, v in sample.items()}
        elif isinstance(sample, list):
            return [self._move_to_device(v) for v in sample]
        else:
            return sample

    def save_checkpoint(self, filepath, is_best=False):
        """Save checkpoint."""
        if not self.is_master:
            return

        # Get model state dict
        model_state = self.model.module.state_dict() if self.is_distributed else self.model.state_dict()

        checkpoint = {
            'epoch': self.epoch,
            'num_updates': self.num_updates,
            'model': model_state,
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            'best_valid_loss': self.best_valid_loss,
            'args': vars(self.args),
        }

        # Save checkpoint
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")

        # Save best model
        if is_best:
            best_path = os.path.join(os.path.dirname(filepath), 'checkpoint_best.pt')
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best checkpoint to {best_path}")

        # Log to wandb
        if self.use_wandb:
            wandb.save(filepath)
            if is_best:
                wandb.save(best_path)

    def load_checkpoint(self, filepath):
        """Load checkpoint."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint {filepath} does not exist")

        logger.info(f"Loading checkpoint from {filepath}")
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # Load model state
        if self.is_distributed:
            self.model.module.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint['model'])

        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        # Load scheduler state
        if self.lr_scheduler and checkpoint['lr_scheduler']:
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

        # Load training state
        self.epoch = checkpoint['epoch']
        self.num_updates = checkpoint['num_updates']
        self.best_valid_loss = checkpoint.get('best_valid_loss', float('inf'))

        logger.info(f"Loaded checkpoint from epoch {self.epoch}")
        return True


def setup_distributed():
    """Setup distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if world_size > 1:
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            rank=rank,
            world_size=world_size
        )
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def get_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train docking_pose_v2_with_score model")

    # Data arguments
    parser.add_argument('--data', type=str, required=True,
                        help='path to data directory')
    parser.add_argument('--train-subset', type=str, default='train',
                        help='training data subset')
    parser.add_argument('--valid-subset', type=str, default='valid',
                        help='validation data subset')

    # Model arguments
    parser.add_argument('--finetune-mol-model', type=str, default=None,
                        help='path to pretrained mol model')
    parser.add_argument('--finetune-pocket-model', type=str, default=None,
                        help='path to pretrained pocket model')
    parser.add_argument('--finetune-docking-model', type=str, default="./checkpoints/docking_score_regression/checkpoint_final.pt",
                        help='path to pretrained docking v2 model')

    # Task arguments
    parser.add_argument('--arch', type=str, default='docking_pose_v2_with_score',
                        help='model architecture')
    parser.add_argument('--task', type=str, default='docking_pose_v2_with_score',
                        help='task name')
    parser.add_argument('--loss', type=str, default='docking_pose_v2_with_score',
                        help='loss function name')
    parser.add_argument('--conf-size', type=int, default=10,
                        help='number of conformers')
    parser.add_argument('--dist-threshold', type=float, default=8.0,
                        help='distance threshold')
    parser.add_argument('--max-pocket-atoms', type=int, default=256,
                        help='max pocket atoms')
    parser.add_argument('--max-seq-len', type=int, default=512,
                        help='max sequence length')

    # Score loss arguments
    parser.add_argument('--score-loss-weight', type=float, default=1.0,
                        help='weight for score loss')
    parser.add_argument('--score-loss-type', type=str, default='mse',
                        choices=['mse', 'mae', 'huber'],
                        help='type of score loss')
    parser.add_argument('--score-head-hidden-dim', type=int, default=64,
                        help='hidden dimension for score head')

    # Training arguments
    parser.add_argument('--batch-size', type=int, default=32,
                        help='batch size per GPU')
    parser.add_argument('--max-epoch', type=int, default=100,
                        help='maximum number of epochs')
    parser.add_argument('--max-update', type=int, default=None,
                        help='maximum number of updates')
    parser.add_argument('--update-freq', type=int, nargs='+', default=[1],
                        help='update frequency')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed')

    # Optimizer arguments
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'adamw', 'sgd'],
                        help='optimizer')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.0,
                        help='weight decay')
    parser.add_argument('--clip-norm', type=float, default=1.0,
                        help='gradient clipping norm')

    # Learning rate scheduler
    parser.add_argument('--lr-scheduler', type=str, default='polynomial_decay',
                        choices=['polynomial_decay', 'cosine', 'constant'],
                        help='learning rate scheduler')
    parser.add_argument('--warmup-updates', type=int, default=1000,
                        help='warmup updates')
    parser.add_argument('--total-num-update', type=int, default=100000,
                        help='total number of updates for scheduler')
    parser.add_argument('--end-learning-rate', type=float, default=0.0,
                        help='end learning rate')
    parser.add_argument('--power', type=float, default=1.0,
                        help='power for polynomial decay')

    # Checkpointing arguments
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                        help='directory to save checkpoints')
    parser.add_argument('--save-interval', type=int, default=1,
                        help='save checkpoint every N epochs')
    parser.add_argument('--validate-interval', type=int, default=1,
                        help='validate every N epochs')
    parser.add_argument('--keep-last-epochs', type=int, default=5,
                        help='keep last N epoch checkpoints')
    parser.add_argument('--save-validate-score', action='store_true',
                        help='save validate score file into checkpoint dir')
    parser.add_argument('--resume', type=str, default=None,
                        help='path to checkpoint to resume from')

    # Early stopping
    parser.add_argument('--patience', type=int, default=10,
                        help='early stopping patience')

    # Logging arguments
    parser.add_argument('--log-interval', type=int, default=100,
                        help='log every N batches')
    parser.add_argument('--wandb-project', type=str, default='docking_with_score',
                        help='wandb project name')
    parser.add_argument('--wandb-run-name', type=str, default=None,
                        help='wandb run name')
    parser.add_argument('--no-wandb', action='store_true',
                        help='disable wandb logging')

    # Distributed training
    parser.add_argument('--distributed-world-size', type=int, default=1,
                        help='number of distributed processes')
    parser.add_argument('--distributed-rank', type=int, default=0,
                        help='rank of current process')
    parser.add_argument('--device-id', type=int, default=0,
                        help='GPU device id')

    # Model specific (will be set by architecture)
    parser.add_argument('--recycling', type=int, default=3,
                        help='number of recycling iterations')
    parser.add_argument('--freeze-pretrained-layers', action='store_true',
                        help='freeze pretrained layers')

    # MDN-specific arguments
    parser.add_argument('--use-mdn-score', action='store_true', default=False,
                        help='use MDN scoring instead of regression head')
    parser.add_argument('--mdn-n-gaussians', type=int, default=10,
                        help='number of Gaussian components in MDN')
    parser.add_argument('--mdn-dropout', type=float, default=0.1,
                        help='dropout rate for MDN module')
    parser.add_argument('--mdn-dist-threshold', type=float, default=8.0,
                        help='distance threshold for MDN scoring (Angstroms)')
    parser.add_argument('--mdn-loss-weight', type=float, default=1.0,
                        help='weight for MDN loss')
    parser.add_argument('--mdn-aux-loss-weight', type=float, default=0.001,
                        help='weight for MDN auxiliary task loss')

    args = parser.parse_args()

    if min(args.batch_size, args.max_epoch, args.validate_interval, args.save_interval, args.log_interval) < 1:
        parser.error("Batch size, epoch count and intervals must be positive")
    if args.max_update is not None and args.max_update < 1:
        parser.error("--max-update must be positive")

    # Set default wandb run name
    if args.wandb_run_name is None:
        args.wandb_run_name = f"{args.task}_lr{args.lr}_bs{args.batch_size}"

    return args


def main():
    """Main training function."""
    # Parse arguments
    args = get_args()

    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    args.distributed_rank = rank
    args.distributed_world_size = world_size
    args.device_id = local_rank
    args.save_dir = os.path.join(args.checkpoint_dir, args.wandb_run_name)

    is_master = rank == 0

    # Set random seeds
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)

    # Set device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cpu')

    if is_master:
        logger.info(f"Arguments: {args}")
        logger.info(f"Device: {device}")
        logger.info(f"Distributed: {world_size} processes")

    # Setup task
    task = DockingPoseV2WithScore.setup_task(args)

    # Load datasets
    task.load_dataset(args.train_subset)
    task.load_dataset(args.valid_subset)

    if is_master:
        logger.info(f"Train dataset size: {len(task.datasets[args.train_subset])}")
        logger.info(f"Valid dataset size: {len(task.datasets[args.valid_subset])}")

    # Build model
    model = task.build_model(args)

    if is_master:
        logger.info(f"Model: {model.__class__.__name__}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Build loss function
    from unimol.losses.docking_pose_v2_with_score import DockingPoseV2WithScoreLoss
    loss_fn = DockingPoseV2WithScoreLoss(task)

    # Setup optimizer
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Setup learning rate scheduler
    if args.lr_scheduler == 'polynomial_decay':
        def lr_lambda(step):
            if step < args.warmup_updates:
                return step / max(1, args.warmup_updates)
            else:
                progress = (step - args.warmup_updates) / max(1, args.total_num_update - args.warmup_updates)
                return max(0.0, (1 - progress) ** args.power)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif args.lr_scheduler == 'cosine':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.total_num_update,
            eta_min=args.end_learning_rate
        )
    else:
        lr_scheduler = None

    # Create trainer
    trainer = StandaloneTrainer(
        args=args,
        task=task,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        use_wandb=not args.no_wandb,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Training loop
    if is_master:
        logger.info("Starting training...")

    start_epoch = trainer.epoch
    for epoch in range(start_epoch, args.max_epoch):
        if args.max_update and trainer.num_updates >= args.max_update:
            break
        trainer.epoch = epoch + 1

        # Get fresh iterator for this epoch
        train_loader = task.get_batch_iterator(
            dataset=task.datasets[args.train_subset],
            batch_size=args.batch_size,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=args.seed,
            num_shards=world_size,
            shard_id=rank,
            num_workers=0,
            epoch=epoch + 1,
        ).next_epoch_itr(shuffle=False)

        # Get fresh validation iterator
        valid_loader = task.get_batch_iterator(
            dataset=task.datasets[args.valid_subset],
            batch_size=args.batch_size,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=args.seed,
            num_shards=world_size,
            shard_id=rank,
            num_workers=0,
            epoch=epoch + 1,
        ).next_epoch_itr(shuffle=True)

        # Train for one epoch
        if is_master:
            logger.info("")
            logger.info(f"{'='*80}")
            logger.info(f"Epoch {epoch + 1}/{args.max_epoch}")
            logger.info(f"{'='*80}")

        # Convert iterator to list for iteration (needed for the train_epoch method)
        train_stats = trainer.train_epoch(train_loader)

        if is_master:
            logger.info(f"Train stats: {train_stats}")

        # Validate
        if (epoch + 1) % args.validate_interval == 0:
            if is_master:
                logger.info("Validating...")
            # setup validation score save dir
            if args.save_validate_score:
                save_scores_dir = args.save_dir
                trainer.validate_scores = [[], [], []]
            else:
                save_scores_dir = None
            valid_stats = trainer.validate(valid_loader, save_scores_dir=save_scores_dir)

            if is_master:
                logger.info(f"Valid stats: {valid_stats}")

                # Log to wandb
                if not args.no_wandb:
                    wandb.log({
                        'valid/loss': valid_stats['loss'],
                        'valid/cross_distance_loss': valid_stats['cross_distance_loss'],
                        'valid/distance_loss': valid_stats['distance_loss'],
                        'valid/coord_loss': valid_stats['coord_loss'],
                        'valid/prmsd_loss': valid_stats['prmsd_loss'],
                        'valid/score_loss': valid_stats['score_loss'],
                        'epoch': epoch + 1,
                    }, step=trainer.num_updates)

                # Check if best model
                is_best = valid_stats['loss'] < trainer.best_valid_loss
                if is_best:
                    trainer.best_valid_loss = valid_stats['loss']
                    trainer.patience_counter = 0
                    logger.info(f"New best validation loss: {trainer.best_valid_loss:.4f}")
                else:
                    trainer.patience_counter += 1

                # Save checkpoint
                if (epoch + 1) % args.save_interval == 0:
                    checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch{epoch + 1}.pt')
                    trainer.save_checkpoint(checkpoint_path, is_best=is_best)
                elif is_best:
                    trainer.save_checkpoint(os.path.join(args.save_dir, "checkpoint_best.pt"))

                # Early stopping
                if args.patience > 0 and trainer.patience_counter >= args.patience:
                    logger.info(f"Early stopping triggered after {args.patience} epochs without improvement")
                    break

        # Update learning rate
        if lr_scheduler:
            lr_scheduler.step()

        # Check max updates
        if args.max_update and trainer.num_updates >= args.max_update:
            if is_master:
                logger.info(f"Reached max updates: {args.max_update}")
            break

    # Final checkpoint
    if is_master:
        final_path = os.path.join(args.save_dir, 'checkpoint_final.pt')
        trainer.save_checkpoint(final_path)
        logger.info("Training completed!")

        if not args.no_wandb:
            wandb.finish()

    # Cleanup distributed
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()