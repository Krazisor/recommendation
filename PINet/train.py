# coding: utf-8
"""
PyTorch 2.7 training script for PINet.

Fixed evaluation metrics:
  - MRR
  - NDCG@5 / NDCG@10
  - HR@1 / HR@5 / HR@10
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
from torch.amp.grad_scaler import GradScaler
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import PiNet as PiNet_module
from loader import (
    batch_to_input,
    count_lines,
    process_eval_session,
    process_train_session,
    read_sessions,
)


def parse_args():
    parser = argparse.ArgumentParser(description="PINet training script for modern PyTorch/CUDA environments")
    parser.add_argument(
        "--dataset",
        type=str,
        default="Food-Kitchen",
        choices=["Food-Kitchen", "Movie-Book", "Entertainment-Education"],
        help="Dataset to use",
    )
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device id")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--embedding_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--num_members", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--keep_prob", type=float, default=None, help="Legacy arg: dropout will be set to 1 - keep_prob.")
    parser.add_argument("--clip_grad", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval_every", type=int, default=4)
    parser.add_argument(
        "--eval_negatives",
        type=int,
        default=999,
        help="Number of sampled negatives per validation/test example; set to 0 to use full ranking.",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Enable AMP mixed precision on CUDA.")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="Enable torch.compile for PyTorch 2.x.")
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Compatibility arg; metrics are fixed to MRR, NDCG@5/10, HR@1/5/10.",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoint")
    parser.add_argument("--dataset_dir", type=str, default="dataset")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_device(gpu_id: int) -> torch.device:
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def move_batch_to_device(batch, device: torch.device):
    seq_A, seq_B, pos_A, pos_B, len_A, len_B = batch
    return (
        torch.as_tensor(seq_A, dtype=torch.long, device=device),
        torch.as_tensor(seq_B, dtype=torch.long, device=device),
        torch.as_tensor(pos_A[..., 1], dtype=torch.long, device=device),
        torch.as_tensor(pos_B[..., 1], dtype=torch.long, device=device),
        torch.as_tensor(len_A, dtype=torch.long, device=device),
        torch.as_tensor(len_B, dtype=torch.long, device=device),
    )


def cal_test_score(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.size == 0:
        return None

    mrr = np.mean(1.0 / ranks)
    ndcg_5 = np.mean(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0))
    ndcg_10 = np.mean(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0))
    hr_1 = np.mean(ranks <= 1)
    hr_5 = np.mean(ranks <= 5)
    hr_10 = np.mean(ranks <= 10)

    return {
        "MRR": float(mrr),
        "NDCG@5": float(ndcg_5),
        "NDCG@10": float(ndcg_10),
        "HR@1": float(hr_1),
        "HR@5": float(hr_5),
        "HR@10": float(hr_10),
    }


def print_scores(domain_results, prefix: str = ""):
    for domain, scores in domain_results.items():
        print(
            f"{prefix}[Domain {domain}] "
            f"MRR={scores['MRR']:.4f} | "
            f"NDCG@5={scores['NDCG@5']:.4f} | "
            f"NDCG@10={scores['NDCG@10']:.4f} | "
            f"HR@1={scores['HR@1']:.4f} | "
            f"HR@5={scores['HR@5']:.4f} | "
            f"HR@10={scores['HR@10']:.4f}"
        )


def get_domain_mrr(domain_results, domain: str) -> float:
    scores = domain_results.get(domain)
    if scores is None:
        return -1.0
    return float(scores["MRR"])


@torch.inference_mode()
def run_eval(model, eval_data, batch_size: int, device: torch.device):
    model.eval()
    ranks_A = []
    ranks_B = []

    for start in range(0, len(eval_data), batch_size):
        batch = eval_data[start : start + batch_size]
        if not batch:
            continue

        batch_inputs = batch_to_input([sample[:6] for sample in batch])
        seq_A, seq_B, pos_A, pos_B, len_A, len_B = move_batch_to_device(batch_inputs, device)

        pred_A, pred_B, _, _ = model(seq_A, seq_B, pos_A, pos_B, len_A, len_B)
        pred_A = pred_A.float()
        pred_B = pred_B.float()
        pred_A[:, 0] = -1e9
        pred_B[:, 0] = -1e9

        for idx, sample in enumerate(batch):
            is_A = sample[6]
            true_local_id = sample[7]
            negative_local_ids = sample[8] if len(sample) > 8 else []

            if is_A:
                scores = pred_A[idx]
            else:
                scores = pred_B[idx]

            true_score = scores[true_local_id].item()
            if negative_local_ids:
                negative_index = torch.as_tensor(negative_local_ids, dtype=torch.long, device=scores.device)
                compared_scores = scores[negative_index]
                rank = int((compared_scores > (true_score + 1e-12)).sum().item()) + 1
            else:
                rank = int((scores > (true_score + 1e-12)).sum().item()) + 1

            if is_A:
                ranks_A.append(rank)
            else:
                ranks_B.append(rank)

    results = {}
    if ranks_A:
        results["A"] = cal_test_score(ranks_A)
    if ranks_B:
        results["B"] = cal_test_score(ranks_B)
    return results


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.keep_prob is not None:
        args.dropout = max(0.0, min(1.0, 1.0 - args.keep_prob))

    device = setup_device(args.gpu)
    use_amp = bool(args.amp and device.type == "cuda")

    print(f"PyTorch : {torch.__version__}")
    print(f"Device  : {device}")

    base = os.path.join(ROOT, args.dataset_dir, args.dataset)
    real_num_A = count_lines(os.path.join(base, "Alist.txt"))
    real_num_B = count_lines(os.path.join(base, "Blist.txt"))
    print(f"Dataset : {args.dataset}")
    print(f"num_A   : {real_num_A} (source domain)")
    print(f"num_B   : {real_num_B} (target domain)")

    print("\nLoading training data ...")
    train_raw = read_sessions(os.path.join(base, "traindata_new.txt"))
    train_data = []
    skipped = 0
    for sess in train_raw:
        sample = process_train_session(sess, real_num_A)
        if sample is None:
            skipped += 1
        else:
            train_data.append(sample)
    print(f"  {len(train_data)} train samples ({skipped} skipped)")

    print("Loading validation data ...")
    valid_raw = read_sessions(os.path.join(base, "validdata_new.txt"))
    valid_data = [
        sample
        for sample in (process_eval_session(sess, real_num_A, real_num_B, args.eval_negatives) for sess in valid_raw)
        if sample is not None
    ]
    print(f"  {len(valid_data)} valid samples")

    print("Loading test data ...")
    test_raw = read_sessions(os.path.join(base, "testdata_new.txt"))
    test_data = [
        sample
        for sample in (process_eval_session(sess, real_num_A, real_num_B, args.eval_negatives) for sess in test_raw)
        if sample is not None
    ]
    print(f"  {len(test_data)} test samples")
    if args.eval_negatives > 0:
        print(f"Evaluation: positive item + {args.eval_negatives} sampled negatives per example")
    else:
        print("Evaluation: full ranking over the whole domain item set")

    print("\nBuilding model ...")
    base_model = PiNet_module.PiNet(
        num_items_A=real_num_A + 1,
        num_items_B=real_num_B + 1,
        num_members=args.num_members,
        embedding_size=args.embedding_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    model = base_model
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(base_model, mode="reduce-overhead")

    optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=use_amp)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_paths = {
        domain: os.path.join(args.checkpoint_dir, f"pinet_{args.dataset.replace('-', '_')}_{domain.lower()}_best.pt")
        for domain in ("A", "B")
    }

    best_valid_mrr: dict[str, float] = {"A": -1.0, "B": -1.0}
    best_valid_epoch: dict[str, int] = {"A": 0, "B": 0}
    best_test_mrr: dict[str, float] = {"A": -1.0, "B": -1.0}
    best_test_epoch: dict[str, int] = {"A": 0, "B": 0}
    best_test_results: dict[str, dict[str, float] | None] = {"A": None, "B": None}

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_data)
        total_loss = 0.0
        steps = 0
        start_time = time.time()

        for offset in range(0, len(train_data), args.batch_size):
            batch = train_data[offset : offset + args.batch_size]
            if not batch:
                continue

            batch_inputs = batch_to_input(batch)
            seq_A, seq_B, pos_A, pos_B, len_A, len_B = move_batch_to_device(batch_inputs, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, _, step_pred_A, step_pred_B = model(seq_A, seq_B, pos_A, pos_B, len_A, len_B)
                loss = base_model.compute_loss(step_pred_A, step_pred_B, seq_A, seq_B)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1

        elapsed = time.time() - start_time
        print(f"\nEpoch {epoch:3d}/{args.epochs} | Loss={total_loss / max(steps, 1):.4f} | Time={elapsed:.1f}s")

        if epoch % args.eval_every != 0:
            continue

        valid_results = run_eval(model, valid_data, args.batch_size, device)
        print_scores(valid_results, prefix="  [Valid] ")

        improved_domains = []
        for domain in ("A", "B"):
            current_valid_mrr = get_domain_mrr(valid_results, domain)
            if current_valid_mrr < 0:
                continue

            if current_valid_mrr > best_valid_mrr[domain]:
                best_valid_mrr[domain] = current_valid_mrr
                best_valid_epoch[domain] = epoch
                improved_domains.append(domain)
                torch.save(
                    {
                        "epoch": epoch,
                        "domain": domain,
                        "model": base_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "args": vars(args),
                    },
                    ckpt_paths[domain],
                )
                print(
                    f"  ** Validation Domain {domain} MRR improved: "
                    f"epoch={best_valid_epoch[domain]}, score={best_valid_mrr[domain]:.4f}"
                )

        if improved_domains:
            test_results = run_eval(model, test_data, args.batch_size, device)
            print("\n" + "=" * 80)
            print(f"Triggered test evaluation at epoch {epoch} because valid MRR improved on: {', '.join(improved_domains)}")
            print("=" * 80)
            print_scores(test_results, prefix="  [Test ] ")

            for domain in ("A", "B"):
                current_test_mrr = get_domain_mrr(test_results, domain)
                if current_test_mrr < 0:
                    continue

                if current_test_mrr > best_test_mrr[domain]:
                    best_test_mrr[domain] = current_test_mrr
                    best_test_epoch[domain] = epoch
                    best_test_results[domain] = dict(test_results[domain])
                    print(
                        f"  ** Test Domain {domain} new best: "
                        f"epoch={best_test_epoch[domain]}, score={best_test_mrr[domain]:.4f}"
                    )
                else:
                    print(
                        f"  [Test ] Domain {domain} MRR={current_test_mrr:.4f} "
                        f"(best={best_test_mrr[domain]:.4f}, no improvement)"
                    )
            print("=" * 80)

    if not any(epoch > 0 for epoch in best_valid_epoch.values()):
        raise RuntimeError("No checkpoint was saved during training; please check the data preprocessing.")

    print("\n" + "=" * 80)
    print("Training finished.")
    for domain in ("A", "B"):
        if best_valid_epoch[domain] > 0:
            print(
                f"Best valid Domain {domain}: "
                f"epoch={best_valid_epoch[domain]}, MRR={best_valid_mrr[domain]:.4f}"
            )
        else:
            print(f"Best valid Domain {domain}: no validation result")

    for domain in ("A", "B"):
        if best_test_results[domain] is None:
            print(f"Best test Domain {domain}: no test result recorded")
            continue
        print(
            f"Best test Domain {domain}: "
            f"epoch={best_test_epoch[domain]}, MRR={best_test_mrr[domain]:.4f}"
        )
        print_scores({domain: best_test_results[domain]}, prefix="  [Best Test] ")
    print("=" * 80)


if __name__ == "__main__":
    main()

