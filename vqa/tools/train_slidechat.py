"""
Training script for WSI-VQA with SlideChat data.

Adapted specifically for SlideChat dataset format.

cd /workspace/zhuo/ETC
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 vqa/tools/train_slidechat.py \
    --stage 1 \
    --moe_checkpoint /workspace/zhuo/ETC/outputs/moe_tcga_priority_slots64/best_model.pth \
    --llm_path /workspace/jhsheng/huggingface/models/Qwen/Qwen2.5-7B-Instruct/ \
    --data_path vqa/data/SlideChat/SlideInstruct_train_stage1_caption_filtered.json \
    --features_dir vqa/data/GTEx-TCGA-Embeddings \
    --output_dir vqa/outputs/slidechat_stage1_slots64_fixed \
    --batch_size 12 \
    --gradient_accumulation_steps 12 \
    --num_epochs 5 \
    --lr 1e-3 \
    --moe_lr 1e-4 \
    --finetune_moe \
    --visual_dim 512 \
    --moe_num_slots 64 \
    --feature_suffix 1024 \
    --aux_loss_weight 0.2
"""

import argparse
import os
import sys
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm
from datetime import datetime
import swanlab

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from vqa.src.vqa_model import MoE_Qwen_VQA
from vqa.src.slidechat_dataset import SlideChatDataset


def setup_ddp():
    """Initialize DDP environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def cleanup_ddp():
    """Clean up DDP."""
    if dist.is_initialized():
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description='Train WSI-VQA with SlideChat Data')

    # Model arguments
    parser.add_argument('--moe_checkpoint', type=str, required=True,
                       help='Path to pretrained MoE_Compressor checkpoint')
    parser.add_argument('--llm_path', type=str, default='Qwen/Qwen3-4B-Instruct-2507',
                       help='Path to Qwen LLM')
    parser.add_argument('--load_projector', type=str, default=None,
                       help='Path to pretrained projector (for Stage 2)')
    parser.add_argument('--num_visual_tokens', type=int, default=16,
                       help='Number of visual tokens from MoE')

    # Data arguments
    parser.add_argument('--stage', type=int, required=True, choices=[1, 2],
                       help='Training stage: 1 (caption) or 2 (VQA)')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to SlideInstruct JSON file')
    parser.add_argument('--features_dir', type=str, required=True,
                       help='Directory containing extracted features')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for checkpoints')
    
    # Architecture arguments
    parser.add_argument('--visual_dim', type=int, default=512,
                       help='Dimension of input visual features (512 for ConCH)')
    parser.add_argument('--feature_suffix', type=int, default=1024,
                       help='Suffix in feature filename (1024 for more patches via _0_1024.npy)')
    parser.add_argument('--moe_num_slots', type=int, default=32,
                       help='Number of MoE slots/visual tokens')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size per GPU')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                       help='Gradient accumulation steps')
    parser.add_argument('--num_epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate for Projector')
    parser.add_argument('--moe_lr', type=float, default=1e-5,
                        help='Learning rate for MoE (smaller than projector lr)')
    parser.add_argument('--finetune_moe', action='store_true',
                        help='Whether to fine-tune MoE in Stage 1 (recommended for better VQA performance)')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup ratio')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--aux_loss_weight', type=float, default=0.1,
                        help='Auxiliary loss weight for MoE load balancing')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Max gradient norm')
    parser.add_argument('--save_steps', type=int, default=1000,
                        help='Save every N steps')
    parser.add_argument('--log_steps', type=int, default=1,
                        help='Log every N steps')

    # Dataset arguments
    parser.add_argument('--max_length', type=int, default=512,
                       help='Maximum sequence length')

    # Wandb
    parser.add_argument('--wandb_project', type=str, default='wsi-vqa-slidechat',
                       help='Wandb project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                       help='Wandb run name')
    parser.add_argument('--no_wandb', action='store_true',
                       help='Disable wandb')

    return parser.parse_args()


def train_epoch(model, dataloader, optimizer, scheduler, epoch, args, rank, world_size):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    num_batches = 0
    
    # For routing stats monitoring
    routing_stats_log_interval = 10  # Log every 10 steps
    global_slot_counts = None

    if rank == 0:
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    else:
        pbar = dataloader

    optimizer.zero_grad()

    for step, batch in enumerate(pbar):
        # Move to GPU
        input_ids = batch['input_ids'].cuda()
        attention_mask = batch['attention_mask'].cuda()
        labels = batch['labels'].cuda()
        patch_features = batch['patch_features'].cuda()

        # Forward
        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            patch_features=patch_features,
            aux_loss_weight=args.aux_loss_weight
        )

        # Scale loss
        loss = loss / args.gradient_accumulation_steps
        loss.backward()

        total_loss += loss.item() * args.gradient_accumulation_steps
        num_batches += 1
        
        # Monitor routing stats every N steps (only on rank 0)
        if rank == 0 and (step + 1) % routing_stats_log_interval == 0:
            base_model = model.module if world_size > 1 else model
            with torch.no_grad():
                try:
                    _, routing_stats = base_model.encode_images(patch_features, return_routing_stats=True)
                    slot_counts = routing_stats['slot_counts']
                    num_patches = routing_stats['num_patches']
                    aux_loss = routing_stats['aux_loss']
                    
                    # Accumulate global stats
                    if global_slot_counts is None:
                        global_slot_counts = torch.zeros_like(slot_counts)
                    global_slot_counts += slot_counts
                    
                    # Calculate balance metrics
                    min_count = slot_counts.min().item()
                    max_count = slot_counts.max().item()
                    std_count = slot_counts.std().item()
                    mean_count = slot_counts.mean().item()
                    
                    # Detailed stats
                    num_zero_slots = (slot_counts == 0).sum().item()
                    top5_sum = slot_counts.topk(min(5, len(slot_counts))).values.sum().item()
                    top5_ratio = top5_sum / (slot_counts.sum().item() + 1e-9)
                    
                    # Print routing statistics
                    print(f"\n[Step {step+1}] Routing Stats: patches={num_patches}, "
                          f"mean={mean_count:.1f}, std={std_count:.2f}, "
                          f"min={min_count:.1f}, max={max_count:.1f}, "
                          f"idle_slots={num_zero_slots}/{len(slot_counts)}, "
                          f"top5_load={top5_ratio:.1%}, "
                          f"aux_loss={aux_loss:.4f}")
                except Exception as e:
                    pass  # Silently skip if routing stats not available

        # Update weights
        if (step + 1) % args.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # Logging
            if rank == 0 and (step + 1) % args.log_steps == 0:
                avg_loss = total_loss / num_batches
                lr = scheduler.get_last_lr()[0]

                if rank == 0:
                    pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'lr': f'{lr:.2e}'})

                if not args.no_wandb:
                    swanlab.log({
                        'train/loss': avg_loss,
                        'train/lr': lr,
                        'epoch': epoch,
                        'step': step
                    })

        # Save checkpoint
        if rank == 0 and (step + 1) % args.save_steps == 0:
            save_path = os.path.join(args.output_dir, f'epoch{epoch}_step{step+1}')
            print(f"\nSaving checkpoint to {save_path}")
            print(f"\nSaving checkpoint to {save_path}")
            model.module.save_pretrained(save_path) if world_size > 1 else model.save_pretrained(save_path)

    # Print Global Routing Stats for the Epoch (only on rank 0)
    if rank == 0 and global_slot_counts is not None:
        global_idle = (global_slot_counts == 0).sum().item()
        global_min = global_slot_counts.min().item()
        global_max = global_slot_counts.max().item()
        global_mean = global_slot_counts.mean().item()
        global_std = global_slot_counts.std().item()
        print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] === Epoch {epoch} Global Routing Stats (Sampled) ===")
        print(f"   Idle Experts (Globally): {global_idle}/{len(global_slot_counts)}")
        print(f"   Load Distribution: mean={global_mean:.1f}, std={global_std:.1f}, min={global_min:.0f}, max={global_max:.0f}")
        print(f"   Note: This is based on sampled batches ({routing_stats_log_interval} steps)")
        print("=================================================")

    return total_loss / max(num_batches, 1)


def main():
    args = parse_args()

    # Setup DDP
    rank, world_size, local_rank = setup_ddp()

    # Create output directory
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    # Initialize swanlab
    if rank == 0 and not args.no_wandb:
        # Authenticate via the SWANLAB_API_KEY environment variable when configured.
        swanlab.login()
        swanlab.init(
            project="Slidechat",
            workspace="Ozzy",
            name=args.wandb_run_name or f'stage{args.stage}_slidechat',
            config=vars(args)
        )

    # Print configuration
    if rank == 0:
        print("=" * 80)
        print(f"SlideChat Training - Stage {args.stage}")
        print("=" * 80)
        print(f"MoE Checkpoint: {args.moe_checkpoint}")
        print(f"LLM: {args.llm_path}")
        print(f"Data: {args.data_path}")
        print(f"Features: {args.features_dir}")
        print(f"Output: {args.output_dir}")
        print(f"Effective Batch Size: {args.batch_size * world_size * args.gradient_accumulation_steps}")
        print("=" * 80)

    # Initialize model
    if rank == 0:
        print("\nInitializing model...")

    model = MoE_Qwen_VQA(
        moe_checkpoint=args.moe_checkpoint,
        llm_path=args.llm_path,
        num_visual_tokens=args.moe_num_slots,  # Use moe_num_slots as num_visual_tokens
        moe_num_slots=args.moe_num_slots,
        visual_dim=args.visual_dim,
        device=f'cuda:{local_rank}'
    )

    # Load pretrained projector
    if args.load_projector is not None:
        if rank == 0:
            print(f"Loading projector from {args.load_projector}")
        model.projector.load_state_dict(torch.load(args.load_projector))

    # Set training mode
    if args.stage == 1:
        model.freeze_llm()
        if args.finetune_moe:
            # Unfreeze MoE for joint training with Projector
            model.visual_encoder.requires_grad_(True)
            if rank == 0:
                print("Stage 1: Training Projector + MoE (joint fine-tuning)")
                print(f"  - Projector LR: {args.lr}")
                print(f"  - MoE LR: {args.moe_lr}")
        else:
            if rank == 0:
                print("Stage 1: Training Projector only (MoE frozen)")
    else:
        model.unfreeze_llm()
        if rank == 0:
            print("Stage 2: Full finetuning")

    model = model.to(f'cuda:{local_rank}')

    # Wrap with DDP
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # Create dataset
    dataset = SlideChatDataset(
        data_path=args.data_path,
        features_dir=args.features_dir,
        tokenizer=model.module.tokenizer if world_size > 1 else model.tokenizer,
        mode='caption' if args.stage == 1 else 'vqa',
        max_length=args.max_length,
        num_visual_tokens=args.moe_num_slots,
        visual_dim=args.visual_dim,
        feature_suffix=args.feature_suffix
    )

    # Create dataloader
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to debug bus error/shm issues
        pin_memory=True,
        collate_fn=dataset.collate_fn
    )

    # Setup optimizer with parameter groups (different LRs for MoE and Projector)
    base_model = model.module if world_size > 1 else model
    
    if args.stage == 1 and args.finetune_moe:
        # Use parameter groups: MoE with smaller LR, Projector with larger LR
        param_groups = [
            {'params': base_model.visual_encoder.parameters(), 'lr': args.moe_lr, 'name': 'moe'},
            {'params': base_model.projector.parameters(), 'lr': args.lr, 'name': 'projector'}
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        total_trainable = sum(p.numel() for p in base_model.visual_encoder.parameters()) + \
                          sum(p.numel() for p in base_model.projector.parameters())
        if rank == 0:
            moe_params = sum(p.numel() for p in base_model.visual_encoder.parameters())
            proj_params = sum(p.numel() for p in base_model.projector.parameters())
            print(f"\nParameter groups:")
            print(f"  - MoE: {moe_params:,} params, lr={args.moe_lr}")
            print(f"  - Projector: {proj_params:,} params, lr={args.lr}")
    else:
        # Standard single LR for all trainable params
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
        total_trainable = sum(p.numel() for p in trainable_params)

    # Setup scheduler
    num_training_steps = len(dataloader) // args.gradient_accumulation_steps * args.num_epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    if rank == 0:
        print(f"\nTraining steps: {num_training_steps}")
        print(f"Warmup steps: {num_warmup_steps}")
        print(f"Trainable parameters: {total_trainable:,}")
        print("\nStarting training...\n")

    # Training loop
    for epoch in range(args.num_epochs):
        if world_size > 1:
            sampler.set_epoch(epoch)

        avg_loss = train_epoch(model, dataloader, optimizer, scheduler, epoch, args, rank, world_size)

        if rank == 0:
            print(f"\nEpoch {epoch} - Average Loss: {avg_loss:.4f}")
            if not args.no_wandb:
                swanlab.log({'epoch/loss': avg_loss, 'epoch': epoch})

    # Save final checkpoint
    if rank == 0:
        final_path = os.path.join(args.output_dir, 'final')
        print(f"\nSaving final checkpoint to {final_path}")
        if world_size > 1:
            model.module.save_pretrained(final_path)
        else:
            model.save_pretrained(final_path)

    if not args.no_wandb and rank == 0:
        swanlab.finish()

    cleanup_ddp()

    if rank == 0:
        print("\nTraining completed!")


if __name__ == '__main__':
    main()
