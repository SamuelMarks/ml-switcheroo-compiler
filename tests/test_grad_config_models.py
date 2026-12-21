"""Tests for autodiff configuration and manifest Pydantic models."""

from __future__ import annotations

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo_compiler._manifests import get_manifest_nested_dict, to_bounded_json_dict
from ml_switcheroo_compiler.grad.config_models import (
    AutodiffRuleModel,
    AutodiffRulesManifestModel,
    FiniteDifferenceConfig,
    FiniteDifferenceDtypeConfig,
    HigherOrderAutodiffModel,
)


def test_finite_difference_config() -> None:
    """Test finite difference dtype configuration models."""
    f32_cfg = FiniteDifferenceDtypeConfig(epsilon=1e-5)
    f64_cfg = FiniteDifferenceDtypeConfig(epsilon=1e-9)
    cfg = FiniteDifferenceConfig(float32=f32_cfg, float64=f64_cfg)
    assert cfg.float32.epsilon == 1e-5
    assert cfg.float64.epsilon == 1e-9


def test_autodiff_rule_model() -> None:
    """Test AutodiffRuleModel instantiation and field defaults."""
    rule = AutodiffRuleModel(
        opcode="Add",
        vjp=["$cotangent", "$cotangent"],
        jvp="Add($tangent[0], $tangent[1])",
        description="Elementwise addition gradient rule.",
    )
    assert rule.opcode == "Add"
    assert rule.cotangent_inputs == ["$cotangent"]
    assert rule.primal_outputs == ["$output"]
    assert rule.vjp == ["$cotangent", "$cotangent"]
    assert rule.jvp == "Add($tangent[0], $tangent[1])"
    assert rule.description == "Elementwise addition gradient rule."


def test_higher_order_autodiff_model() -> None:
    """Test HigherOrderAutodiffModel configuration and fields."""
    hvp_rule = HigherOrderAutodiffModel(
        opcode="Exp",
        hvp="Mul($tangent[0], Mul($cotangent, Exp($input[0])))",
        jvp_order=2,
        vjp_order=2,
        rewrite_rules=[{"pattern": "Grad(Exp($x))", "replacement": "Exp($x)"}],
    )
    assert hvp_rule.opcode == "Exp"
    assert hvp_rule.hvp is not None
    assert hvp_rule.jvp_order == 2
    assert len(hvp_rule.rewrite_rules) == 1


def test_autodiff_rules_manifest_validation() -> None:
    """Validate consolidated `autodiff_rules` sections against AutodiffRulesManifestModel."""
    raw_manifest: dict[str, dict[str, AttributeValue]] = {}
    for section in ("jvp_rules", "vjp_rules", "higher_order_rules"):
        sec_data = get_manifest_nested_dict("autodiff_rules", "domain_files", section)
        assert len(sec_data) > 0
        raw_manifest[section] = dict(to_bounded_json_dict(sec_data))

    manifest = AutodiffRulesManifestModel.model_validate(raw_manifest)
    assert len(manifest.jvp_rules) > 0
    assert len(manifest.vjp_rules) > 0
    assert len(manifest.higher_order_rules) > 0
    assert "Add" in manifest.jvp_rules
    assert "Add" in manifest.vjp_rules
    assert "Add" in manifest.higher_order_rules
