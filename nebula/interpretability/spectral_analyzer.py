"""
Spectral SVD weight analyzer and OV/QK attention circuit factorization.
Deconstructs attention head weight matrices (W_q, W_k, W_v, W_o) into singular
value spectra, effective rank, and direct token-to-token vocabulary mappings.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class CircuitSpectrum:
    """Singular value spectrum and properties for an attention circuit (QK or OV)."""
    circuit_type: str  # 'QK' or 'OV'
    layer_idx: int
    head_idx: int
    top_singular_values: List[float]
    effective_rank: float
    spectral_entropy: float
    condition_number: float
    copy_score: float = 0.0
    top_source_tokens: List[Dict[str, Any]] = field(default_factory=list)
    top_target_tokens: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "circuit_type": self.circuit_type,
            "layer_idx": self.layer_idx,
            "head_idx": self.head_idx,
            "top_singular_values": [round(float(v), 4) for v in self.top_singular_values],
            "effective_rank": round(float(self.effective_rank), 3),
            "spectral_entropy": round(float(self.spectral_entropy), 4),
            "condition_number": round(float(self.condition_number), 2),
            "copy_score": round(float(self.copy_score), 4),
            "top_source_tokens": self.top_source_tokens,
            "top_target_tokens": self.top_target_tokens,
        }


@dataclass
class HeadSpectralSummary:
    """Spectral factorization of both QK and OV circuits for an individual head."""
    layer_idx: int
    head_idx: int
    qk_spectrum: CircuitSpectrum
    ov_spectrum: CircuitSpectrum
    head_archetype: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "head_idx": self.head_idx,
            "head_archetype": self.head_archetype,
            "qk": self.qk_spectrum.to_dict(),
            "ov": self.ov_spectrum.to_dict(),
        }


class WeightSpectralAnalyzer:
    """
    Performs Singular Value Decomposition (SVD) on attention head weight matrices,
    calculating matrix rank, circuit entropy, and vocabulary projection.
    """

    def __init__(self, model, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer

    def _extract_head_matrices(
        self, layer_idx: int, head_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts submatrices W_q, W_k, W_v, W_o for a specific head (d_model x d_head).
        """
        block = self.model.blocks[layer_idx]
        attn = block.attn
        d_model = attn.d_model
        d_head = attn.d_head
        h_start = head_idx * d_head
        h_end = h_start + d_head

        # W_q, W_k, W_v are (d_model, d_model)
        w_q_head = attn.w_q[:, h_start:h_end]  # (d_model, d_head)
        w_k_head = attn.w_k[:, h_start:h_end]  # (d_model, d_head)
        w_v_head = attn.w_v[:, h_start:h_end]  # (d_model, d_head)

        # W_o maps (d_model, d_model) -> head rows are [h_start:h_end, :]
        w_o_head = attn.w_o[h_start:h_end, :]  # (d_head, d_model)

        return w_q_head, w_k_head, w_v_head, w_o_head

    def analyze_head(self, layer_idx: int, head_idx: int, top_k_tokens: int = 4) -> HeadSpectralSummary:
        """
        Computes QK and OV circuit factorization for specified layer and head.
        """
        w_q, w_k, w_v, w_o = self._extract_head_matrices(layer_idx, head_idx)

        # 1. QK Circuit: W_QK = W_q @ W_k^T  (d_model, d_model)
        w_qk = np.matmul(w_q, w_k.T)
        u_qk, s_qk, vt_qk = np.linalg.svd(w_qk, full_matrices=False)

        # 2. OV Circuit: W_OV = W_v @ W_o    (d_model, d_model)
        w_ov = np.matmul(w_v, w_o)
        u_ov, s_ov, vt_ov = np.linalg.svd(w_ov, full_matrices=False)

        # Metric helper: Effective Rank (Participation Ratio) & Spectral Entropy
        def compute_metrics(s: np.ndarray) -> Tuple[float, float, float]:
            s_sum = float(np.sum(s))
            if s_sum <= 1e-12:
                return 0.0, 0.0, 1.0
            p = s / s_sum
            # Shannon entropy of singular value distribution
            entropy = -float(np.sum(p * np.log(p + 1e-12)))
            # Participation ratio: (sum s)^2 / sum(s^2)
            eff_rank = float((s_sum ** 2) / (np.sum(s ** 2) + 1e-12))
            cond_num = float(s[0] / (s[-1] + 1e-12))
            return eff_rank, entropy, cond_num

        qk_rank, qk_entropy, qk_cond = compute_metrics(s_qk)
        ov_rank, ov_entropy, ov_cond = compute_metrics(s_ov)

        # Copy score: trace of W_OV projected onto unembedding/embedding
        # Trace of positive eigenvalues indicates copying behavior
        eigvals = np.linalg.eigvals(w_ov)
        copy_score = float(np.mean(np.real(eigvals)))

        # Vocabulary projections if tokenizer and embeddings are present
        top_src_tokens = []
        top_tgt_tokens = []
        if self.tokenizer is not None and hasattr(self.model, "w_token_emb") and hasattr(self.model, "w_unembed"):
            # Project right singular vector of W_OV onto token embeddings (Source input)
            v_right = vt_ov[0, :]  # (d_model,)
            src_scores = np.matmul(self.model.w_token_emb, v_right)
            top_src_indices = np.argsort(-np.abs(src_scores))[:top_k_tokens]
            for idx in top_src_indices:
                top_src_tokens.append({
                    "token_id": int(idx),
                    "token_str": self.tokenizer.decode([int(idx)]),
                    "projection": round(float(src_scores[idx]), 4),
                })

            # Project left singular vector of W_OV onto unembedding matrix (Target prediction)
            u_left = u_ov[:, 0]  # (d_model,)
            tgt_scores = np.matmul(u_left, self.model.w_unembed)
            top_tgt_indices = np.argsort(-tgt_scores)[:top_k_tokens]
            for idx in top_tgt_indices:
                top_tgt_tokens.append({
                    "token_id": int(idx),
                    "token_str": self.tokenizer.decode([int(idx)]),
                    "logit_boost": round(float(tgt_scores[idx]), 4),
                })

        d_head = self.model.blocks[layer_idx].attn.d_head
        # Classify head archetype
        if copy_score > 0.05:
            archetype = "Copying Head"
        elif ov_rank < (d_head * 0.4):
            archetype = "Specialized Low-Rank Head"
        elif qk_entropy > 2.5:
            archetype = "Broad Context Aggregator"
        else:
            archetype = "Feature Translation Head"

        qk_spec = CircuitSpectrum(
            circuit_type="QK",
            layer_idx=layer_idx,
            head_idx=head_idx,
            top_singular_values=s_qk[:6].tolist(),
            effective_rank=qk_rank,
            spectral_entropy=qk_entropy,
            condition_number=qk_cond,
        )

        ov_spec = CircuitSpectrum(
            circuit_type="OV",
            layer_idx=layer_idx,
            head_idx=head_idx,
            top_singular_values=s_ov[:6].tolist(),
            effective_rank=ov_rank,
            spectral_entropy=ov_entropy,
            condition_number=ov_cond,
            copy_score=copy_score,
            top_source_tokens=top_src_tokens,
            top_target_tokens=top_tgt_tokens,
        )

        return HeadSpectralSummary(
            layer_idx=layer_idx,
            head_idx=head_idx,
            qk_spectrum=qk_spec,
            ov_spectrum=ov_spec,
            head_archetype=archetype,
        )

    def analyze_all_heads(self) -> List[HeadSpectralSummary]:
        """Analyzes all attention heads across all layers."""
        summaries = []
        n_layers = len(self.model.blocks)
        n_heads = self.model.blocks[0].attn.n_heads
        for l in range(n_layers):
            for h in range(n_heads):
                summaries.append(self.analyze_head(l, h))
        return summaries
