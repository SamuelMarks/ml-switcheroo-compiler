"""Pydantic models for transpilation rules."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from ml_switcheroo_ir import AttributeValue
from ml_switcheroo_types.types import JsonValue
from pydantic import BaseModel, Field

from ml_switcheroo_compiler._manifests import get_manifest_dict, get_manifest_entry_dict, read_structured_file


class FrameworkConfig(BaseModel):
    """Configuration for a specific framework."""

    target_module: str
    module_path: list[str]
    kwarg_map: dict[str, str] = Field(default_factory=dict)
    class_bases: dict[str, list[str]] = Field(default_factory=dict)
    method_map: dict[str, str] = Field(default_factory=dict)
    broadcast_method: str = "broadcast_to"


class TranspilationFrameworkConfig(FrameworkConfig):
    """Declarative Pydantic schema for target framework code emission and transpilation rules."""

    framework_name: str | None = None


class ASTPatternRule(BaseModel):
    """Declarative AST match-and-replace pattern rule."""

    pattern: str
    replacement: str
    description: str | None = None
    source_framework: str | None = None
    target_framework: str | None = None


class StateLiftingPattern(BaseModel):
    """Declarative pattern for lifting OOP state into functional parameters."""

    module_class: str
    param_names: list[str]
    functional_op: str
    init_mapping: dict[str, str] = Field(default_factory=dict)


class SyntacticPatternsConfig(BaseModel):
    """Configuration schema for declarative syntactic AST transformation patterns."""

    state_lifting_patterns: list[StateLiftingPattern] = Field(default_factory=list)
    tensor_creation_rewrites: list[ASTPatternRule] = Field(default_factory=list)
    slicing_rewrites: list[ASTPatternRule] = Field(default_factory=list)
    method_to_function_rewrites: list[ASTPatternRule] = Field(default_factory=list)


class TranspilerConfig(BaseModel):
    """Root configuration for transpiler."""

    frameworks: dict[str, FrameworkConfig]
    ast_to_ir_ops: dict[str, str] = Field(default_factory=dict)
    ir_to_ast_ops: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    syntactic_patterns: SyntacticPatternsConfig = Field(default_factory=SyntacticPatternsConfig)
    import_remappings: dict[str, dict[str, str]] = Field(default_factory=dict)


def _is_callable_op_symbol(symbol: str) -> bool:
    """Check if an AST symbol represents a callable operation rather than an exception or internal symbol.

    Args:
        symbol (str): Dot-separated symbol identifier.

    Returns:
        bool: True if callable operation, False if exception or private helper.
    """
    sym_lower = symbol.lower()
    last_part = symbol.split(".")[-1]
    if (
        "error" in sym_lower
        or "exception" in sym_lower
        or "warning" in sym_lower
        or last_part.startswith("_")
        or last_part.lower() == "charactertype"
    ):
        return False
    return True


def _merge_domain_rule_payload(
    rdata: JsonValue,
    ast_to_ir_ops: dict[str, str],
    ir_to_ast_ops: dict[str, dict[str, list[str]]],
) -> None:
    """Merge a parsed domain rule dictionary into `ast_to_ir_ops` and `ir_to_ast_ops`.

    Args:
        rdata (JsonValue): Parsed domain rule dictionary.
        ast_to_ir_ops (dict[str, str]): Output map from source AST symbols to IR ops.
        ir_to_ast_ops (dict[str, dict[str, list[str]]]): Output map from IR ops to framework AST nodes.
    """
    if not isinstance(rdata, Mapping):
        return
    raw_a2i = rdata.get("ast_to_ir_ops")
    if isinstance(raw_a2i, Mapping):
        for sym, op in raw_a2i.items():
            ast_to_ir_ops[str(sym)] = str(op)
    raw_i2a = rdata.get("ir_to_ast_ops")
    if isinstance(raw_i2a, Mapping):
        for op_k, fw_map in raw_i2a.items():
            if isinstance(fw_map, Mapping):
                ir_to_ast_ops[str(op_k)] = {
                    str(fw): [str(x) for x in chain] for fw, chain in fw_map.items() if isinstance(chain, list)
                }


def _load_domain_manifests(
    ast_to_ir_ops: dict[str, str],
    ir_to_ast_ops: dict[str, dict[str, list[str]]],
) -> None:
    """Load AST to IR and IR to AST operations from domain rule manifests.

    Args:
        ast_to_ir_ops (dict[str, str]): Output map from source AST symbols to IR ops.
        ir_to_ast_ops (dict[str, dict[str, list[str]]]): Output map from IR ops to framework AST nodes.
    """
    rules_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transpiler", "rules")
    loaded_from_disk = False
    if os.path.isdir(rules_dir):
        for fname in sorted(os.listdir(rules_dir)):
            if not fname.endswith((".yaml", ".json")):
                continue
            loaded_from_disk = True
            fpath: str = os.path.join(rules_dir, fname)
            try:
                _merge_domain_rule_payload(read_structured_file(fpath), ast_to_ir_ops, ir_to_ast_ops)
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    if loaded_from_disk:
        return
    manifest = get_manifest_dict("transpiler_rules")
    for key in sorted(manifest):
        if key.startswith("transpiler/rules/"):
            _merge_domain_rule_payload(manifest[key], ast_to_ir_ops, ir_to_ast_ops)


def _apply_framework_config_payload(fw_name: str, fw_data: JsonValue, frameworks: dict[str, FrameworkConfig]) -> None:
    """Validate and store a modular framework target configuration if not already populated.

    Args:
        fw_name (str): Target framework identifier.
        fw_data (JsonValue): Raw framework configuration payload.
        frameworks (dict[str, FrameworkConfig]): Framework mapping to populate.
    """
    if isinstance(fw_data, Mapping) and fw_name not in frameworks:
        fw_cfg = TranspilationFrameworkConfig.model_validate(dict(fw_data))
        fw_cfg.framework_name = fw_name
        frameworks[fw_name] = fw_cfg


def _load_framework_configs(frameworks: dict[str, FrameworkConfig]) -> None:
    """Load modular framework target configurations from compiler manifests or disk overrides.

    Args:
        frameworks (dict[str, FrameworkConfig]): Framework mapping to populate.
    """
    frameworks_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules", "frameworks")
    loaded_from_disk = False
    if os.path.isdir(frameworks_dir):
        for fname in sorted(os.listdir(frameworks_dir)):
            if not fname.endswith((".yaml", ".json")):
                continue
            loaded_from_disk = True
            fw_name = fname.rsplit(".", 1)[0]
            fpath = os.path.join(frameworks_dir, fname)
            try:
                _apply_framework_config_payload(fw_name, read_structured_file(fpath), frameworks)
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)
    if loaded_from_disk:
        return
    manifest = get_manifest_dict("transpiler_rules")
    prefix = "rules/frameworks/"
    for key in sorted(manifest):
        if key.startswith(prefix):
            try:
                _apply_framework_config_payload(key[len(prefix) :], manifest[key], frameworks)
            except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
                logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _load_method_rewrites(syntactic_patterns: SyntacticPatternsConfig) -> None:
    """Load declarative method-to-function AST rewrite rules.

    Args:
        syntactic_patterns (SyntacticPatternsConfig): Pattern configuration to populate.
    """
    method_rewrites_path: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rules", "method_rewrites.yaml"
    )
    try:
        if os.path.isfile(method_rewrites_path):
            mdata = read_structured_file(method_rewrites_path)
        else:
            mdata = get_manifest_entry_dict("transpiler_rules", "rules/method_rewrites")
        if isinstance(mdata, Mapping):
            rewrites = mdata.get("method_to_function_rewrites")
            if isinstance(rewrites, list):
                for item in rewrites:
                    syntactic_patterns.method_to_function_rewrites.append(ASTPatternRule.model_validate(item))
    except (ImportError, AttributeError, TypeError, ValueError, KeyError, RuntimeError, OSError):
        logging.getLogger(__name__).debug("Ignored exception in %s", __name__)


def _is_default_backends_file(path: str, expected_name: str) -> bool:
    """Check whether `path` points to the bundled `backends/<expected_name>` path when not on disk.

    Args:
        path (str): Explicit file path supplied by caller.
        expected_name (str): Default filename stem with `.yaml` extension.

    Returns:
        bool: True when the bundled manifest entry should be used.
    """
    if os.path.exists(path):
        return False
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(path) == os.path.join(base_dir, expected_name)


def load_transpiler_config(yaml_path: str | None = None) -> TranspilerConfig:
    """Load transpiler configuration from compiler manifests or an explicit structured file.

    Args:
        yaml_path (str | None): Optional override path to a transpilation rules file.

    Returns:
        TranspilerConfig: The loaded configuration.
    """
    if yaml_path is None or _is_default_backends_file(yaml_path, "transpilation_rules.yaml"):
        data: JsonValue = get_manifest_entry_dict("transpiler_rules", "transpilation_rules")
    else:
        data = read_structured_file(yaml_path)

    if not isinstance(data, Mapping) or not data:
        return TranspilerConfig(
            frameworks={},
            ast_to_ir_ops={},
            ir_to_ast_ops={},
            syntactic_patterns=SyntacticPatternsConfig(),
        )

    raw_fw = data.get("frameworks", {})
    frameworks: dict[str, FrameworkConfig] = (
        {str(k): FrameworkConfig.model_validate(v) for k, v in raw_fw.items()} if isinstance(raw_fw, Mapping) else {}
    )
    raw_a2i = data.get("ast_to_ir_ops", {})
    ast_to_ir_ops: dict[str, str] = {str(k): str(v) for k, v in raw_a2i.items()} if isinstance(raw_a2i, Mapping) else {}
    raw_i2a = data.get("ir_to_ast_ops", {})
    ir_to_ast_ops: dict[str, dict[str, list[str]]] = (
        {
            str(k): {str(sk): [str(x) for x in sv] for sk, sv in v.items() if isinstance(sv, list)}
            for k, v in raw_i2a.items()
            if isinstance(v, Mapping)
        }
        if isinstance(raw_i2a, Mapping)
        else {}
    )
    raw_imp = data.get("import_remappings")
    import_remappings: dict[str, dict[str, str]] = (
        {str(k): {str(sk): str(sv) for sk, sv in v.items()} for k, v in raw_imp.items() if isinstance(v, Mapping)}
        if isinstance(raw_imp, Mapping)
        else {}
    )
    raw_patterns = data.get("syntactic_patterns", {})
    syntactic_patterns: SyntacticPatternsConfig = (
        SyntacticPatternsConfig.model_validate(dict(raw_patterns))
        if isinstance(raw_patterns, Mapping)
        else SyntacticPatternsConfig()
    )

    _load_domain_manifests(ast_to_ir_ops, ir_to_ast_ops)
    _load_framework_configs(frameworks)
    _load_method_rewrites(syntactic_patterns)

    clean_ast_to_ir: dict[str, str] = {k: v for k, v in ast_to_ir_ops.items() if _is_callable_op_symbol(k)}

    return TranspilerConfig(
        frameworks=frameworks,
        ast_to_ir_ops=clean_ast_to_ir,
        ir_to_ast_ops=ir_to_ast_ops,
        syntactic_patterns=syntactic_patterns,
        import_remappings=import_remappings,
    )


class ASTPatternMatchSpec(BaseModel):
    """Specification for matching an AST pattern.

    Attributes:
        pattern (str): Name or expression pattern to match.
        source_framework (str | None): Source framework constraint ('pytorch', 'jax', etc.).
    """

    pattern: str
    source_framework: str | None = None


class ASTRewriteReplacementSpec(BaseModel):
    """Specification for replacing a matched AST node.

    Attributes:
        target_name (str): Replacement method or function name.
        target_framework (str | None): Target framework constraint.
    """

    target_name: str
    target_framework: str | None = None


class ArgumentPermutationSpec(BaseModel):
    """Specification for argument permutations in call sites.

    Attributes:
        source_arg (str): Original argument name.
        target_arg (str): Renamed or mapped argument name.
    """

    source_arg: str
    target_arg: str


class BroadcastingRuleEntry(BaseModel):
    """Declarative broadcasting rewrite rule entry.

    Attributes:
        source_method (str): Source method name (e.g. 'expand').
        target_method (str): Target method name (e.g. 'broadcast_to').
        source_framework (str | None): Source framework constraint.
        target_framework (str | None): Target framework constraint.
    """

    source_method: str
    target_method: str
    source_framework: str | None = None
    target_framework: str | None = None


class CSTRewriteRuleEntry(BaseModel):
    """Declarative CST rewrite rule entry.

    Attributes:
        match (ASTPatternMatchSpec): Pattern match specification.
        replacement (ASTRewriteReplacementSpec | None): Replacement specification.
        permutation (ArgumentPermutationSpec | None): Argument permutation specification.
        description (str | None): Rule explanation.
    """

    match: ASTPatternMatchSpec
    replacement: ASTRewriteReplacementSpec | None = None
    permutation: ArgumentPermutationSpec | None = None
    description: str | None = None


class CSTRewriteRulesConfig(BaseModel):
    """Container for declarative CST rewriting rules.

    Attributes:
        method_substitutions (list[CSTRewriteRuleEntry]): Method call rename rules.
        chain_removals (list[CSTRewriteRuleEntry]): Chained call strip rules.
        argument_permutations (list[CSTRewriteRuleEntry]): Argument keyword rename rules.
        in_place_mutations (list[CSTRewriteRuleEntry]): In-place mutation functionalization rules.
        tensor_creation_rewrites (list[CSTRewriteRuleEntry]): Factory creation rewrite rules.
        slice_normalizations (list[CSTRewriteRuleEntry]): Slicing and indexing normalization rules.
        broadcasting_rules (list[BroadcastingRuleEntry]): Explicit broadcasting conversion rules.
        call_rules (list[CSTRewriteRuleEntry]): Explicit call expression rewrite rules.
        attribute_rules (list[CSTRewriteRuleEntry]): Attribute property access rewrite rules.
        import_rules (list[CSTRewriteRuleEntry]): Import statement rewrite rules.
        function_def_rules (list[CSTRewriteRuleEntry]): Function definition signature rewrite rules.
    """

    method_substitutions: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    chain_removals: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    argument_permutations: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    in_place_mutations: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    tensor_creation_rewrites: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    slice_normalizations: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    broadcasting_rules: list[BroadcastingRuleEntry] = Field(default_factory=list)
    call_rules: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    attribute_rules: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    import_rules: list[CSTRewriteRuleEntry] = Field(default_factory=list)
    function_def_rules: list[CSTRewriteRuleEntry] = Field(default_factory=list)


class CSTRewriteRulesRootConfig(BaseModel):
    """Root model for cst_rewrite_rules.yaml.

    Attributes:
        cst_rewrite_rules (CSTRewriteRulesConfig): The rules configuration.
    """

    cst_rewrite_rules: CSTRewriteRulesConfig


def load_cst_rewrite_rules(path: str | None = None) -> CSTRewriteRulesConfig:
    """Load and validate declarative CST rewriting rules from compiler manifests or an override path.

    Args:
        path (str | None): Optional path to a structured CST rewrite rules file.

    Returns:
        CSTRewriteRulesConfig: Validated CST rewrite configuration.
    """
    if path is None or _is_default_backends_file(path, "cst_rewrite_rules.yaml"):
        data: JsonValue = get_manifest_entry_dict("transpiler_rules", "cst_rewrite_rules")
    else:
        data = read_structured_file(path)
    root = CSTRewriteRulesRootConfig.model_validate(data)
    return root.cst_rewrite_rules


class KeywordTransformationSpec(BaseModel):
    """Specification for keyword renaming transformation across frameworks.

    Attributes:
        pattern (str): Name identifier for transformation.
        source_kwarg (str): Source argument keyword name.
        target_kwarg (str): Target argument keyword name.
        source_framework (str | None): Source framework.
        target_framework (str | None): Target framework.
    """

    pattern: str
    source_kwarg: str
    target_kwarg: str
    source_framework: str | None = None
    target_framework: str | None = None


class ArgumentReorderingSpec(BaseModel):
    """Specification for argument positional permutations.

    Attributes:
        op_name (str): Operation identifier.
        source_framework (str | None): Source framework.
        target_framework (str | None): Target framework.
        permutation (list[int]): Index permutation array.
    """

    op_name: str
    source_framework: str | None = None
    target_framework: str | None = None
    permutation: list[int] = Field(default_factory=list)


class DefaultInsertionSpec(BaseModel):
    """Specification for inserting default keyword arguments.

    Attributes:
        op_name (str): Operation identifier.
        target_framework (str | None): Target framework.
        default_kwargs (dict[str, AttributeValue]): Keyword arguments to insert if missing.
    """

    op_name: str
    target_framework: str | None = None
    default_kwargs: dict[str, AttributeValue] = Field(default_factory=dict)


DefaultInsertionSpec.model_rebuild(_types_namespace={"OpValue": str, "IRAttrValue": str})


class KeywordToPositionalSpec(BaseModel):
    """Specification for converting keyword arguments to positional slots.

    Attributes:
        op_name (str): Operation identifier.
        target_framework (str | None): Target framework.
        keyword_names (list[str]): Names of keyword arguments to convert.
        target_positions (list[int]): Corresponding positional argument indices.
    """

    op_name: str
    target_framework: str | None = None
    keyword_names: list[str] = Field(default_factory=list)
    target_positions: list[int] = Field(default_factory=list)


class ArgumentRewritesConfig(BaseModel):
    """Configuration schema for declarative argument and keyword rewrites.

    Attributes:
        keyword_transformations (list[KeywordTransformationSpec]): Keyword renames.
        argument_reorderings (list[ArgumentReorderingSpec]): Argument index permutations.
        default_insertions (list[DefaultInsertionSpec]): Default keyword injections.
        keyword_to_positional (list[KeywordToPositionalSpec]): Keyword to positional mappings.
    """

    keyword_transformations: list[KeywordTransformationSpec] = Field(default_factory=list)
    argument_reorderings: list[ArgumentReorderingSpec] = Field(default_factory=list)
    default_insertions: list[DefaultInsertionSpec] = Field(default_factory=list)
    keyword_to_positional: list[KeywordToPositionalSpec] = Field(default_factory=list)


class ArgumentRewritesRootConfig(BaseModel):
    """Root model for argument_rewrites.yaml.

    Attributes:
        argument_rewrites (ArgumentRewritesConfig): The rewrites configuration.
    """

    argument_rewrites: ArgumentRewritesConfig


def load_argument_rewrites(path: str | None = None) -> ArgumentRewritesConfig:
    """Load and validate declarative argument rewrite schemas from compiler manifests or an override path.

    Args:
        path (str | None): Optional path to a structured argument rewrites file.

    Returns:
        ArgumentRewritesConfig: Validated argument rewrites configuration.
    """
    if path is None or _is_default_backends_file(path, "argument_rewrites.yaml"):
        data: JsonValue = get_manifest_entry_dict("transpiler_rules", "argument_rewrites")
    else:
        data = read_structured_file(path)
    root = ArgumentRewritesRootConfig.model_validate(data)
    return root.argument_rewrites
