from nebula.config import NebulaConfig
from nebula.core.model import NebulaTransformer
from nebula.core.tokenizer import NebulaTokenizer
from nebula.steering.path_patching import CausalMediationEngine, CausalEdge, PathPatchResult


def test_causal_mediation_engine():
    cfg = NebulaConfig()
    cfg.model.n_layers = 3
    cfg.model.d_model = 64
    cfg.model.n_heads = 2
    cfg.model.d_ff = 128
    model = NebulaTransformer(cfg.model, seed=42)
    tok = NebulaTokenizer()

    engine = CausalMediationEngine(model, tok)
    result = engine.compute_path_mediation(
        clean_prompt="Paris is the capital of France",
        corrupted_prompt="Rome is the capital of Italy",
        significance_threshold=0.05,
    )

    assert isinstance(result, PathPatchResult)
    assert result.clean_prompt == "Paris is the capital of France"
    assert result.corrupted_prompt == "Rome is the capital of Italy"
    assert result.target_token_id >= 0
    assert len(result.edges) > 0
    assert isinstance(result.edges[0], CausalEdge)

    # Check to_dict formatting
    d = result.to_dict()
    assert "clean_prompt" in d
    assert "edges" in d
    assert "critical_edges" in d
    assert len(d["edges"]) > 0
    edge_dict = d["edges"][0]
    assert "source" in edge_dict
    assert "target" in edge_dict
    assert "indirect_effect" in edge_dict
    assert "mediation_ratio" in edge_dict
