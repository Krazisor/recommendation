# coding: utf-8
"""
PyTorch 2.7 implementation of PINet.

This file replaces the old TensorFlow 1.x graph code so the project can run on
modern environments such as Python 3.13 + CUDA 12.8 + RTX 4090.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ParallelInfoFilter(nn.Module):
    """PINet filtering unit: combine same-domain state and cross-domain signal."""

    def __init__(self, hidden_size: int, embedding_size: int, num_members: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_members = num_members

        self.member_embedding = nn.Parameter(torch.empty(num_members, embedding_size))
        self.gate_linear = nn.Linear(hidden_size * 3, hidden_size)
        self.gate_member = nn.Linear(embedding_size, hidden_size, bias=False)

        self.candidate_linear = nn.Linear(hidden_size * 2, hidden_size)
        self.candidate_member = nn.Linear(embedding_size, hidden_size, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.member_embedding)
        for module in (self.gate_linear, self.gate_member, self.candidate_linear, self.candidate_member):
            if hasattr(module, "weight"):
                nn.init.xavier_uniform_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, primary_seq: torch.Tensor, transferred_seq: torch.Tensor, lengths: torch.Tensor):
        batch_size, max_len, hidden_size = primary_seq.size()
        state = primary_seq.new_zeros(batch_size, hidden_size)
        outputs = []

        member_gate = self.gate_member(self.member_embedding).unsqueeze(0)
        member_candidate = self.candidate_member(self.member_embedding).unsqueeze(0)
        time_mask = torch.arange(max_len, device=primary_seq.device).unsqueeze(0) < lengths.unsqueeze(1)

        for step in range(max_len):
            primary_t = primary_seq[:, step, :]
            cross_t = transferred_seq[:, step, :]

            gate = self.gate_linear(torch.cat([primary_t, cross_t, state], dim=-1)).unsqueeze(1)
            gate = torch.sigmoid(gate + member_gate)

            candidate = self.candidate_linear(torch.cat([primary_t, state], dim=-1)).unsqueeze(1)
            candidate = torch.tanh(candidate + member_candidate)

            new_state = gate * candidate + (1.0 - gate) * state.unsqueeze(1)
            new_state = new_state.mean(dim=1)

            valid = time_mask[:, step].unsqueeze(-1)
            state = torch.where(valid, new_state, state)
            outputs.append(state)

        output = torch.stack(outputs, dim=1)
        return self.dropout(output), state


class HybridItemDecoder(nn.Module):
    """Project the hybrid state back to item-embedding space for scoring."""

    def __init__(self, hidden_size: int, embedding_size: int, num_items: int, dropout: float = 0.0):
        super().__init__()
        self.output_proj = nn.Linear(hidden_size * 2, embedding_size, bias=False)
        self.output_bias = nn.Parameter(torch.zeros(num_items))
        self.dropout = nn.Dropout(dropout)

    def forward(self, primary_state: torch.Tensor, transferred_state: torch.Tensor, embedding: nn.Embedding):
        hybrid_state = torch.cat([primary_state, transferred_state], dim=-1)
        projected = self.output_proj(self.dropout(hybrid_state))
        return torch.matmul(projected, embedding.weight.transpose(0, 1)) + self.output_bias


class PiNet(nn.Module):
    def __init__(
        self,
        num_items_A: int,
        num_items_B: int,
        num_members: int = 4,
        embedding_size: int = 100,
        hidden_size: int = 100,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_items_A = num_items_A
        self.num_items_B = num_items_B

        gru_dropout = dropout if num_layers > 1 else 0.0

        self.embedding_A = nn.Embedding(num_items_A, embedding_size, padding_idx=0)
        self.embedding_B = nn.Embedding(num_items_B, embedding_size, padding_idx=0)

        self.encoder_A = nn.GRU(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.encoder_B = nn.GRU(
            input_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        self.filter_B = ParallelInfoFilter(hidden_size, embedding_size, num_members, dropout=dropout)
        self.transfer_B = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.prediction_A = HybridItemDecoder(hidden_size, embedding_size, num_items_A, dropout=dropout)

        self.filter_A = ParallelInfoFilter(hidden_size, embedding_size, num_members, dropout=dropout)
        self.transfer_A = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.prediction_B = HybridItemDecoder(hidden_size, embedding_size, num_items_B, dropout=dropout)

        self.dropout = nn.Dropout(dropout)
        self.loss_fn = nn.CrossEntropyLoss()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for emb in (self.embedding_A, self.embedding_B):
            nn.init.xavier_uniform_(emb.weight)
            with torch.no_grad():
                emb.weight[0].zero_()

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def _run_gru(self, sequence: torch.Tensor, lengths: torch.Tensor, gru: nn.GRU):
        batch_size, max_len, _ = sequence.size()
        valid_rows = lengths > 0
        if not torch.any(valid_rows):
            output = sequence.new_zeros(batch_size, max_len, gru.hidden_size)
            state = sequence.new_zeros(batch_size, gru.hidden_size)
            return output, state

        valid_sequence = sequence[valid_rows]
        valid_lengths = lengths[valid_rows]
        packed = pack_padded_sequence(valid_sequence, valid_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, hidden = gru(packed)
        valid_output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=max_len)

        output = valid_output.new_zeros(batch_size, max_len, gru.hidden_size)
        state = hidden[-1].new_zeros(batch_size, gru.hidden_size)

        output[valid_rows] = valid_output
        state[valid_rows] = hidden[-1]
        return output, state

    def _encode(self, seq: torch.Tensor, lengths: torch.Tensor, embedding: nn.Embedding, encoder: nn.GRU):
        embedded = self.dropout(embedding(seq))
        output, state = self._run_gru(embedded, lengths, encoder)
        return output, state

    def _transfer(self, seq: torch.Tensor, lengths: torch.Tensor, transfer: nn.GRU):
        output, state = self._run_gru(self.dropout(seq), lengths, transfer)
        return output, state

    @staticmethod
    def _select_other_domain_outputs(other_output: torch.Tensor, positions: torch.Tensor):
        zero_state = other_output.new_zeros(other_output.size(0), 1, other_output.size(-1))
        padded = torch.cat([zero_state, other_output], dim=1)
        gather_index = positions.long().clamp(min=0, max=padded.size(1) - 1).unsqueeze(-1).expand(-1, -1, other_output.size(-1))
        return padded.gather(dim=1, index=gather_index)

    def _decode_steps(
        self,
        primary_output: torch.Tensor,
        transferred_output: torch.Tensor,
        positions: torch.Tensor,
        decoder: HybridItemDecoder,
        embedding: nn.Embedding,
    ):
        if primary_output.size(1) <= 1:
            return primary_output.new_zeros(primary_output.size(0), 0, embedding.num_embeddings)

        primary_state = primary_output[:, :-1, :]
        transferred_state = self._select_other_domain_outputs(transferred_output, positions[:, :-1])
        return decoder(primary_state, transferred_state, embedding)

    def _decode_next(
        self,
        primary_state: torch.Tensor,
        transferred_output: torch.Tensor,
        next_positions: torch.Tensor,
        decoder: HybridItemDecoder,
        embedding: nn.Embedding,
    ):
        transferred_state = self._select_other_domain_outputs(transferred_output, next_positions.unsqueeze(1)).squeeze(1)
        return decoder(primary_state, transferred_state, embedding)

    def forward(
        self,
        seq_A: torch.Tensor,
        seq_B: torch.Tensor,
        pos_A: torch.Tensor,
        pos_B: torch.Tensor,
        len_A: torch.Tensor,
        len_B: torch.Tensor,
    ):
        enc_out_A, enc_state_A = self._encode(seq_A, len_A, self.embedding_A, self.encoder_A)
        enc_out_B, enc_state_B = self._encode(seq_B, len_B, self.embedding_B, self.encoder_B)

        aligned_A = self._select_other_domain_outputs(enc_out_A, pos_B)
        filter_out_B, _ = self.filter_B(enc_out_B, aligned_A, len_B)
        transfer_out_B, _ = self._transfer(filter_out_B, len_B, self.transfer_B)
        pred_A = self._decode_next(enc_state_A, transfer_out_B, len_B, self.prediction_A, self.embedding_A)
        step_pred_A = self._decode_steps(enc_out_A, transfer_out_B, pos_A, self.prediction_A, self.embedding_A)

        aligned_B = self._select_other_domain_outputs(enc_out_B, pos_A)
        filter_out_A, _ = self.filter_A(enc_out_A, aligned_B, len_A)
        transfer_out_A, _ = self._transfer(filter_out_A, len_A, self.transfer_A)
        pred_B = self._decode_next(enc_state_B, transfer_out_A, len_A, self.prediction_B, self.embedding_B)
        step_pred_B = self._decode_steps(enc_out_B, transfer_out_A, pos_B, self.prediction_B, self.embedding_B)

        return pred_A, pred_B, step_pred_A, step_pred_B

    @staticmethod
    def _sequence_loss(logits: torch.Tensor, targets: torch.Tensor):
        if logits.size(1) == 0:
            return logits.sum() * 0.0

        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.long().reshape(-1)
        valid_targets = flat_targets.ne(0)
        if not torch.any(valid_targets):
            return flat_logits.sum() * 0.0

        return F.cross_entropy(flat_logits[valid_targets], flat_targets[valid_targets], reduction="mean")

    def compute_loss(self, step_pred_A: torch.Tensor, step_pred_B: torch.Tensor, seq_A: torch.Tensor, seq_B: torch.Tensor):
        loss_A = self._sequence_loss(step_pred_A, seq_A[:, 1:])
        loss_B = self._sequence_loss(step_pred_B, seq_B[:, 1:])
        return loss_A + loss_B
