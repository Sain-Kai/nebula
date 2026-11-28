from nebula.config import NebulaConfig
from nebula.core.model import NebulaTransformer
from nebula.core.tokenizer import NebulaTokenizer
from nebula.interpretability.spectral_analyzer import WeightSpectralAnalyzer, HeadSpectralSummary, CircuitSpectrum


def test_weight_spectral_analyzer():
    cfg = NebulaConfig()
    cfg.model.n_layers = 2
    cfg.model.d_model = 64
    cfg.model.n_heads = 2
    cfg.model.d_ff = 128
    model = NebulaTransformer(cfg.model, seed=42)
    tok = NebulaTokenizer()

    analyzer = WeightSpectralAnalyzer(model, tok)
    head_summary = analyzer.analyze_head(layer_idx=0, head_idx=0)

    assert isinstance(head_summary, HeadSpectralSummary)
    assert head_summary.layer_idx == 0
    assert head_summary.head_idx == 0
    assert isinstance(head_summary.qk_spectrum, CircuitSpectrum)
    assert isinstance(head_summary.ov_spectrum, CircuitSpectrum)

    assert head_summary.qk_spectrum.effective_rank > 0
    assert head_summary.ov_spectrum.effective_rank > 0
    assert len(head_summary.qk_spectrum.top_singular_values) > 0
    assert len(head_summary.ov_spectrum.top_singular_values) > 0
    assert head_summary.head_archetype in (
        "Copying Head",
        "Specialized Low-Rank Head",
        "Broad Context Aggregator",
        "Feature Translation Head",
    )

    # Test dictionary export
    d = head_summary.to_dict()
    assert "qk" in d
    assert "ov" in d
    assert "head_archetype" in d
    assert "effective_rank" in d["qk"]
    assert "effective_rank" in d["ov"]


def test_analyze_all_heads():
    cfg = NebulaConfig()
    cfg.model.n_layers = 2
    cfg.model.d_model = 64
    cfg.model.n_heads = 2
    cfg.model.d_ff = 128
    model = NebulaTransformer(cfg.model, seed=42)
    tok = NebulaTokenizer()

    analyzer = WeightSpectralAnalyzer(model, tok)
    all_heads = analyzer.analyze_all_heads()
    assert len(all_heads) == 4  # 2 layers * 2 heads
