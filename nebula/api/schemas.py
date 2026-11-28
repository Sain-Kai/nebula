"""
Pydantic data schemas for Nebula API and WebSocket telemetry.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class TokenizeRequest(BaseModel):
    text: str
    add_bos: bool = True


class TokenMetadataSchema(BaseModel):
    index: int
    token_id: int
    text: str
    byte_values: List[int]
    hex: str
    is_special: bool
    start_char: int
    end_char: int


class TokenizeResponse(BaseModel):
    tokens: List[TokenMetadataSchema]
    total_tokens: int
    encoded_ids: List[int]


class PatchSpecSchema(BaseModel):
    layer_idx: int
    target: str = Field(..., description="'residual_stream', 'post_attn', 'post_ffn', 'neuron'")
    action: str = Field(..., description="'zero_ablate', 'scale', 'inject'")
    neuron_idx: Optional[int] = None
    scalar_multiplier: float = 1.0


class InferenceRequest(BaseModel):
    prompt: str = "Why is the sky blue?"
    max_new_tokens: int = 16
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    patches: Optional[List[PatchSpecSchema]] = None
    seed: Optional[int] = 42


class PromptComparisonRequest(BaseModel):
    prompt_a: str = "Explain quantum computing simply."
    prompt_b: str = "Think step by step and explain quantum computing simply."
    label_a: str = "Direct Prompt"
    label_b: str = "Chain of Thought Prompt"


class BackwardRequest(BaseModel):
    prompt: str = "Why is the sky blue?"
    target_token_id: Optional[int] = None


class DLARequest(BaseModel):
    prompt: str = "Why is the sky blue?"
    target_token_id: Optional[int] = None


class ConceptSteerRequest(BaseModel):
    prompt: str = "Why is the sky blue?"
    concept_name: str = "Reasoning"
    intensity: float = 1.5


class StepFrame(BaseModel):
    step: int
    token_id: int
    token_str: str
    is_prefill: bool
    kv_cache: Dict[str, Any]
    moe_routing: List[Dict[str, Any]]
    logit_lens: List[Dict[str, Any]]
    neuron_highlights: List[Dict[str, Any]]
    attention_summary: List[Dict[str, Any]]
    sampling_telemetry: Dict[str, Any]


class InferenceResponse(BaseModel):
    prompt: str
    generated_text: str
    token_ids: List[int]
    total_steps: int
    frames: List[Dict[str, Any]]


class ModelInfoResponse(BaseModel):
    model_name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    is_moe: bool
    num_experts: int
    top_k_experts: int
    moe_layers: List[int]
    activation_fn: str


class DeliberationRequest(BaseModel):
    prompt: str
    max_tokens: int = 16
    temperature: float = 0.7


class DeliberationResponseSchema(BaseModel):
    total_tokens: int
    mean_entropy: float
    hesitation_count: int
    deliberation_ratio: float
    cognitive_certainty: str
    steps: List[Dict[str, Any]]


class SAEDecomposeRequest(BaseModel):
    prompt: str
    layer_idx: int = 1
    expansion_factor: int = 4
    k_sparsity: int = 16
    top_features: int = 8


class SAEDecomposeResponse(BaseModel):
    layer_idx: int
    l0_sparsity: int
    reconstruction_loss: float
    explained_variance: float
    active_features: List[Dict[str, Any]]


class SpeculativeVerifyRequest(BaseModel):
    prefix: str
    draft_gamma: int = 4


class SpeculativeVerifyResponse(BaseModel):
    round_idx: int
    proposed_tokens: int
    accepted_tokens: int
    speedup_ratio: float
    decisions: List[Dict[str, Any]]


class InductionCircuitRequest(BaseModel):
    seq_len: int = 16


class InductionCircuitResponse(BaseModel):
    total_heads: int
    induction_heads: int
    top_induction_heads: List[Dict[str, Any]]
    circuit_adjacency: List[Dict[str, Any]]


class PathPatchRequest(BaseModel):
    clean_prompt: str
    corrupted_prompt: str
    target_token_id: Optional[int] = None
    significance_threshold: float = 0.15


class PathPatchResponseSchema(BaseModel):
    clean_prompt: str
    corrupted_prompt: str
    target_token: str
    target_token_id: int
    baseline_logit: float
    corrupted_logit: float
    total_effect: float
    edges: List[Dict[str, Any]]
    critical_edges: List[Dict[str, Any]]


class SpectralAnalysisRequest(BaseModel):
    layer_idx: int = 0
    head_idx: int = 0
    top_k_tokens: int = 4


class SpectralAnalysisResponseSchema(BaseModel):
    layer_idx: int
    head_idx: int
    head_archetype: str
    qk: Dict[str, Any]
    ov: Dict[str, Any]




