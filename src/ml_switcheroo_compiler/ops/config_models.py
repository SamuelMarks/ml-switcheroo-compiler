"""Pydantic models for ops registry configurations unified onto Tier-0 `ml_switcheroo_types.odl_schema`."""

from __future__ import annotations

from collections.abc import ItemsView

from ml_switcheroo_types.odl_schema import (
    AutodiffConfig,
    BackendMappingRuleModel,
    DtypeRulesModel,
    InvariantsModel,
    MathematicalSemanticsModel,
    OpArgConfig,
    OpSignatureModel,
    ShapeSignatureModel,
    VariantConfig,
)
from ml_switcheroo_types.odl_schema import (
    OperationDefinitionModel as _Tier0OperationDefinitionModel,
)
from pydantic import BaseModel, ConfigDict, Field, RootModel


class OperationDefinitionModel(_Tier0OperationDefinitionModel):
    """Unified schema-validated declarative definition model extending Tier-0 `OperationDefinitionModel`."""

    @property
    def documentation(self) -> str:
        """Return the documentation string (`docstring` or `description`).

        Returns:
            str: The docstring or description.
        """
        return self.docstring or self.description or ""


class OpRegistryConfig(BaseModel):
    """Configuration for a specific op in the registry."""

    description: str | None = None
    operation: str | None = None
    std_args: (
        list[
            str
            | int
            | float
            | bool
            | OpArgConfig
            | dict[str, str | int | float | bool | list[int] | list[float] | list[str] | None]
        ]
        | None
    ) = None
    autodiff: AutodiffConfig | None = None
    variants: dict[str, VariantConfig] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


class OpsRegistry(RootModel[dict[str, OpRegistryConfig]]):
    """Configuration for all ops in the registry."""

    root: dict[str, OpRegistryConfig]

    def items(self) -> ItemsView[str, OpRegistryConfig]:
        """Return items from the underlying dictionary.

        Returns:
            ItemsView[str, OpRegistryConfig]: Key-value pairs of the registry.
        """
        return self.root.items()

    def get(self, key: str, default: OpRegistryConfig | None = None) -> OpRegistryConfig | None:
        """Get op config by key.

        Args:
            key (str): Operation identifier.
            default (Optional[OpRegistryConfig]): Default fallback if not found.

        Returns:
            Optional[OpRegistryConfig]: Retrieved config or default.
        """
        return self.root.get(key, default)


class DomainOperationsModel(RootModel[dict[str, OperationDefinitionModel]]):
    """Collection of operation definitions indexed by op name for domain-specific registries."""

    root: dict[str, OperationDefinitionModel]

    def items(self) -> ItemsView[str, OperationDefinitionModel]:
        """Return items from the underlying dictionary.

        Returns:
            ItemsView[str, OperationDefinitionModel]: Key-value pairs of the registry.
        """
        return self.root.items()

    def get(self, key: str, default: OperationDefinitionModel | None = None) -> OperationDefinitionModel | None:
        """Get op definition by key.

        Args:
            key (str): Operation identifier.
            default (Optional[OperationDefinitionModel]): Default fallback if not found.

        Returns:
            Optional[OperationDefinitionModel]: Retrieved model or default.
        """
        return self.root.get(key, default)


__all__ = [
    "AutodiffConfig",
    "BackendMappingRuleModel",
    "DomainOperationsModel",
    "DtypeRulesModel",
    "InvariantsModel",
    "MathematicalSemanticsModel",
    "OpArgConfig",
    "OpRegistryConfig",
    "OpSignatureModel",
    "OperationDefinitionModel",
    "OpsRegistry",
    "ShapeSignatureModel",
    "VariantConfig",
]
