# coding: utf-8
"""
Data loader for the PyTorch PINet path.

Important convention:
    - `0` is reserved as the padding id.
    - Real item ids are shifted by `+1` inside each domain.

This avoids the old TensorFlow-style bug where `0` was used both as a real
item id and as padding.
"""

import random

import numpy as np


def build_parallel_sequences(session, num_A):
    """Split a mixed-domain session into local domain sequences plus cross-domain alignment positions."""
    seq_A, seq_B = [], []
    pos_A, pos_B = [], []
    len_A = len_B = 0

    for item in session:
        if item < num_A:
            seq_A.append(item + 1)
            pos_A.append(len_B)
            len_A += 1
        else:
            seq_B.append(item - num_A + 1)
            pos_B.append(len_A)
            len_B += 1

    return seq_A, seq_B, pos_A, pos_B, len_A, len_B


def count_lines(filepath):
    """Count lines in an item-list file (= number of real items in that domain)."""
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def read_sessions(filepath):
    """
    Read sessions from *data_new.txt.
    Each line corresponds to one sliding window, ordered by timestamp.
    Returns a list of global item-id sequences.
    """
    sessions = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            items_ts = []
            for token in parts[2:]:
                item_id, ts, *_ = token.split("|")
                items_ts.append((int(item_id), int(ts)))
            items_ts.sort(key=lambda x: x[1])
            sessions.append([item for item, _ in items_ts])
    return sessions


def process_train_session(session, num_A):
    """
    Build one training sample from the full mixed-domain session window.

    The training objective is computed over all within-domain next-item transitions:
      A_i -> A_{i+1} and B_j -> B_{j+1}.
    The model therefore needs the full per-domain sequences instead of only the
    final target from each domain.
    """
    if len(session) < 2:
        return None

    seq_A, seq_B, pos_A, pos_B, len_A, len_B = build_parallel_sequences(session, num_A)
    if len_A < 2 and len_B < 2:
        return None

    return (seq_A, seq_B, pos_A, pos_B, len_A, len_B)


def sample_negative_ids(num_items: int, true_local_id: int, num_negatives: int):
    if num_negatives <= 0:
        return []

    negative_ids = []
    for _ in range(num_negatives):
        while True:
            sample_id = random.randint(1, num_items)
            if sample_id != true_local_id:
                negative_ids.append(sample_id)
                break
    return negative_ids


def process_eval_session(session, num_A, num_B, num_negatives: int = 999):
    """
    Build an evaluation sample from a session window.

    Output format:
      (seq_A, seq_B, pos_A, pos_B, len_A, len_B,
       is_A, true_local_id, negative_local_ids)
    """
    if len(session) < 2:
        return None

    target_item = session[-1]
    context = session[:-1]
    if not context:
        return None

    is_A = target_item < num_A

    if is_A:
        true_local_id = target_item + 1
        negative_local_ids = sample_negative_ids(num_A, true_local_id, num_negatives)
    else:
        true_local_id = target_item - num_A + 1
        negative_local_ids = sample_negative_ids(num_B, true_local_id, num_negatives)

    seq_A, seq_B, pos_A, pos_B, len_A, len_B = build_parallel_sequences(context, num_A)
    return (seq_A, seq_B, pos_A, pos_B, len_A, len_B, is_A, true_local_id, negative_local_ids)


def batch_to_input(batch, pad_int=0):
    """Pad a batch of tuples into numpy arrays for the PyTorch model."""
    batch_size = len(batch)
    len_A = [sample[4] for sample in batch]
    len_B = [sample[5] for sample in batch]
    max_A = max(max(len_A), 1)
    max_B = max(max(len_B), 1)

    seq_A_list, seq_B_list = [], []
    pos_A_list, pos_B_list = [], []

    for idx, sample in enumerate(batch):
        pad_a = max_A - len(sample[0])
        pad_b = max_B - len(sample[1])
        seq_A_list.append(sample[0] + [pad_int] * pad_a)
        seq_B_list.append(sample[1] + [pad_int] * pad_b)
        pos_A_list.append(sample[2] + [0] * pad_a)
        pos_B_list.append(sample[3] + [0] * pad_b)

    seq_A = np.array(seq_A_list, dtype=np.int32)
    seq_B = np.array(seq_B_list, dtype=np.int32)

    batch_idx = np.arange(batch_size, dtype=np.int32)[:, None]
    pos_A = np.stack(
        [np.repeat(batch_idx, max_A, axis=1), np.array(pos_A_list, dtype=np.int32)],
        axis=-1,
    )
    pos_B = np.stack(
        [np.repeat(batch_idx, max_B, axis=1), np.array(pos_B_list, dtype=np.int32)],
        axis=-1,
    )

    return (
        seq_A,
        seq_B,
        pos_A,
        pos_B,
        np.array(len_A, dtype=np.int32),
        np.array(len_B, dtype=np.int32),
    )
