"""Distributed training strategies for ML Switcheroo Compiler."""

from __future__ import annotations

import ast
import logging
import os
import types
import typing
from collections.abc import Mapping
from types import ModuleType, TracebackType

from ml_switcheroo_ir import AttributeValue, IRGraph, IRNode, NodeDict, PartitionSpec

import ml_switcheroo_compiler.backends.registry as registry
from ml_switcheroo_compiler._manifests import get_manifest_entry_dict, read_structured_file, to_bounded_json_dict
from ml_switcheroo_compiler.core.errors import describe_type_name
from ml_switcheroo_compiler.core.shape import OpValue, TypedVariadicCallable
from ml_switcheroo_compiler.distributed import Distribution
from ml_switcheroo_compiler.distributed.config_models import TopologyConfig

AttrType = AttributeValue


@typing.runtime_checkable
class _MockChildrenProtocol(typing.Protocol):
    """Protocol for unittest.mock objects exposing ``_mock_children``."""

    _mock_children: dict[str, OpValue]


@typing.runtime_checkable
class _PSPullBackendProtocol(typing.Protocol):
    """Protocol for backends implementing ``ps_pull_weights(graph, resolver)``."""

    def ps_pull_weights(self, graph: IRGraph, resolver: OpValue) -> OpValue:
        """Pull weights onto parameter server consumers.

        Args:
            graph (IRGraph): Target IR graph.
            resolver (OpValue): Cluster resolver.

        Returns:
            OpValue: Truthy indicator if mutated.
        """
        ...


@typing.runtime_checkable
class _PSPushBackendProtocol(typing.Protocol):
    """Protocol for backends implementing ``ps_push_gradients(graph, resolver)``."""

    def ps_push_gradients(self, graph: IRGraph, resolver: OpValue) -> OpValue:
        """Push gradients onto parameter server.

        Args:
            graph (IRGraph): Target IR graph.
            resolver (OpValue): Cluster resolver.

        Returns:
            OpValue: Truthy indicator if mutated.
        """
        ...


@typing.runtime_checkable
class _SyncGradientsBackendProtocol(typing.Protocol):
    """Protocol for backends implementing ``sync_gradients_hook(graph, resolver)``."""

    def sync_gradients_hook(self, graph: IRGraph, resolver: OpValue) -> OpValue:
        """Synchronize gradients across workers.

        Args:
            graph (IRGraph): Target IR graph.
            resolver (OpValue): Cluster resolver.

        Returns:
            OpValue: Truthy indicator if mutated.
        """
        ...


@typing.runtime_checkable
class _CustomServerBackendProtocol(typing.Protocol):
    """Protocol for backends implementing custom ``start_server(server)``."""

    def start_server(self, server: Server) -> None:
        """Start custom distributed server.

        Args:
            server (Server): Server instance.
        """
        ...


@typing.runtime_checkable
class _CustomJoinServerBackendProtocol(typing.Protocol):
    """Protocol for backends implementing custom ``join_server(server)``."""

    def join_server(self, server: Server) -> None:
        """Join custom distributed server.

        Args:
            server (Server): Server instance.
        """
        ...


def _is_custom_server_backend(val: OpValue) -> typing.TypeGuard[_CustomServerBackendProtocol]:
    """Check whether `val` exposes `start_server`.

    Args:
        val (OpValue): Active backend.

    Returns:
        typing.TypeGuard[_CustomServerBackendProtocol]: `True` if `val` has `start_server`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _CustomServerBackendProtocol)
    return found or is_mock_with_attrs(val, "start_server")


def _is_custom_join_server_backend(val: OpValue) -> typing.TypeGuard[_CustomJoinServerBackendProtocol]:
    """Check whether `val` exposes `join_server`.

    Args:
        val (OpValue): Active backend.

    Returns:
        typing.TypeGuard[_CustomJoinServerBackendProtocol]: `True` if `val` has `join_server`.
    """
    from ml_switcheroo_compiler.core._mock_protocol import is_mock_with_attrs

    found: bool = isinstance(val, _CustomJoinServerBackendProtocol)
    return found or is_mock_with_attrs(val, "join_server")


def _wrap_graph_resolver_hook(
    fn: typing.Callable[[IRGraph, OpValue], OpValue],
) -> TypedVariadicCallable[OpValue]:
    """Adapt a two-argument ``(graph, resolver)`` hook into a variadic callable.

    Args:
        fn (typing.Callable[[IRGraph, OpValue], OpValue]): Strategy hook method.

    Returns:
        TypedVariadicCallable[OpValue]: Variadic wrapper forwarding ``(graph, resolver)``.
    """

    def _invoke(*args: OpValue, **kwargs: OpValue) -> OpValue:
        """Invoke strategy hook with normalized ``(graph, resolver)`` arguments.

        Args:
            *args (OpValue): Positional ``(graph, resolver)`` arguments.
            **kwargs (OpValue): Unused keyword arguments.

        Returns:
            OpValue: Hook return value.
        """
        del kwargs
        g_arg = args[0] if args and isinstance(args[0], IRGraph) else IRGraph()
        r_arg = args[1] if len(args) > 1 else None
        return fn(g_arg, r_arg)

    return _invoke


def _wrap_callable_mock(raw_mock: TypedVariadicCallable[OpValue]) -> TypedVariadicCallable[OpValue]:
    """Wrap a callable mock hook child into a variadic callable.

    Args:
        raw_mock (TypedVariadicCallable[OpValue]): Callable mock child attribute.

    Returns:
        TypedVariadicCallable[OpValue]: Variadic wrapper invoking ``raw_mock``.
    """

    def _invoke_mock(*args: OpValue, **kwargs: OpValue) -> OpValue:
        """Invoke mock hook child with ``*args`` and ``**kwargs``.

        Args:
            *args (OpValue): Positional arguments.
            **kwargs (OpValue): Keyword arguments.

        Returns:
            OpValue: Mock hook return value.
        """
        return raw_mock(*args, **kwargs)

    return _invoke_mock


def _resolve_backend_hook(backend: OpValue, hook_name: AttrType) -> TypedVariadicCallable[OpValue] | None:
    """Resolve a strategy hook callable on ``backend`` via explicit protocols.

    Args:
        backend (OpValue): Active backend class or module.
        hook_name (AttrType): Hook method name from YAML configuration.

    Returns:
        TypedVariadicCallable[OpValue] | None: Bound or static hook callable if present, else ``None``.
    """
    mock_cand: OpValue | _MockChildrenProtocol = backend
    if isinstance(hook_name, str) and isinstance(mock_cand, _MockChildrenProtocol):
        raw_mock = mock_cand._mock_children.get(hook_name)
        if callable(raw_mock):
            return _wrap_callable_mock(raw_mock)

    cand: OpValue | _PSPullBackendProtocol | _PSPushBackendProtocol | _SyncGradientsBackendProtocol = backend
    if hook_name == "ps_pull_weights" and isinstance(cand, _PSPullBackendProtocol) and callable(cand.ps_pull_weights):
        return _wrap_graph_resolver_hook(cand.ps_pull_weights)
    if (
        hook_name == "ps_push_gradients"
        and isinstance(cand, _PSPushBackendProtocol)
        and callable(cand.ps_push_gradients)
    ):
        return _wrap_graph_resolver_hook(cand.ps_push_gradients)
    if (
        hook_name == "sync_gradients_hook"
        and isinstance(cand, _SyncGradientsBackendProtocol)
        and callable(cand.sync_gradients_hook)
    ):
        return _wrap_graph_resolver_hook(cand.sync_gradients_hook)
    return None


@typing.runtime_checkable
class _SocketConnectionProtocol(typing.Protocol):
    """Protocol for socket connections used by ``Server``."""

    def __enter__(self) -> _SocketConnectionProtocol:
        """Enter socket context manager.

        Returns:
            _SocketConnectionProtocol: Active socket connection.
        """
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit socket context manager.

        Args:
            exc_type (type[BaseException] | None): Exception type if raised.
            exc_val (BaseException | None): Exception value if raised.
            exc_tb (TracebackType | None): Traceback if raised.

        Returns:
            bool | None: Optional suppression flag.
        """
        ...

    def setblocking(self, flag: bool) -> None:
        """Set blocking or non-blocking mode on socket.

        Args:
            flag (bool): Blocking flag.
        """
        ...

    def recv(self, bufsize: int) -> bytes:
        """Receive up to ``bufsize`` bytes from socket.

        Args:
            bufsize (int): Maximum byte count.

        Returns:
            bytes: Received bytes.
        """
        ...

    def sendall(self, data: bytes) -> None:
        """Send all bytes to socket.

        Args:
            data (bytes): Bytes to send.
        """
        ...


def _load_strategy_config() -> dict[str, AttrType]:
    """Load the strategy configuration from compiler manifests or disk override.

    Returns:
        dict[str, AttrType]: Parsed strategy configurations.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "strategy_config.yaml")
    raw = (
        read_structured_file(yaml_path)
        if os.path.exists(yaml_path)
        else get_manifest_entry_dict("distributed_topologies", "strategy_config")
    )
    strategies = raw.get("strategies", {}) if isinstance(raw, Mapping) else {}
    return dict(to_bounded_json_dict(strategies)) if isinstance(strategies, Mapping) else {}


def _load_device_mesh_config() -> dict[str, AttrType]:
    """Load cluster device mesh configuration from compiler manifests or disk override.

    Returns:
        dict[str, AttrType]: Parsed device mesh configuration.
    """
    yaml_path: str = os.path.join(os.path.dirname(__file__), "device_mesh.yaml")
    raw = (
        read_structured_file(yaml_path)
        if os.path.exists(yaml_path)
        else get_manifest_entry_dict("distributed_topologies", "device_mesh")
    )
    return dict(to_bounded_json_dict(raw)) if isinstance(raw, Mapping) else {}


def _load_webrtc_topology() -> dict[str, AttrType]:
    """Load the WebRTC topology configuration for browser edge targets.

    Returns:
        dict[str, AttrType]: Parsed WebRTC topology configuration.
    """
    yaml_path = os.path.join(os.path.dirname(__file__), "webrtc_topology.yaml")
    raw = (
        read_structured_file(yaml_path)
        if os.path.exists(yaml_path)
        else get_manifest_entry_dict("distributed_topologies", "webrtc_topology")
    )
    return dict(to_bounded_json_dict(raw)) if isinstance(raw, Mapping) else {}


class ParameterServerStrategy(Distribution):
    """Parameter server strategy."""

    def __init__(self, cluster_resolver: OpValue = None) -> None:
        """Initialize ParameterServerStrategy.

        Args:
            cluster_resolver (OpValue): Input `cluster_resolver` argument (cluster resolver).
        """
        super().__init__()
        self.cluster_resolver = cluster_resolver
        raw_ps_cfg = _load_strategy_config().get("ParameterServerStrategy", {})
        self.config: dict[str, AttrType] = (
            {str(k): v for k, v in raw_ps_cfg.items()} if isinstance(raw_ps_cfg, dict) else {}
        )
        self.device_mesh = _load_device_mesh_config()
        cluster_meshes = self.device_mesh.get("cluster_meshes", {})
        self.ps_mesh = cluster_meshes.get("default", {}) if isinstance(cluster_meshes, dict) else {}

    @staticmethod
    def _is_parameter_node(node: IRNode) -> bool:
        """Explicitly identify whether an IRNode represents a trainable model parameter.

        Args:
            node (IRNode): The node to evaluate.

        Returns:
            bool: True if the node is a parameter.
        """
        attrs = node.attributes
        if (
            attrs.get("is_parameter") is False
            or attrs.get("is_scalar") is True
            or attrs.get("is_scalar_constant") is True
        ):
            return False
        if (
            node.op_type in ("Parameter", "Variable", "Weight")
            or attrs.get("is_parameter") is True
            or attrs.get("trainable") is True
            or attrs.get("role") in ("parameter", "weight", "bias")
        ):
            return True
        if node.op_type == "Constant":
            shape = node.shape_metadata
            return not (shape is not None and len(shape) == 0)
        return False

    def pull_weights(self, graph: IRGraph) -> bool:
        """Asynchronously pull weights from parameter servers by injecting Recv ops.

        Args:
            graph (IRGraph): The IR graph to mutate.

        Returns:
            bool: True if mutated.
        """
        backend = registry.get_active_backend()
        hooks = self.config.get("registry_hooks", {})
        hook_name = hooks.get("pull") if isinstance(hooks, dict) else None
        hook_fn = _resolve_backend_hook(backend, hook_name)
        if hook_fn is not None:
            return bool(hook_fn(graph, self.cluster_resolver))

        from ml_switcheroo_ir import IRNode

        modified = False
        new_nodes = dict(graph.nodes)

        devices = self.ps_mesh.get("devices", [0]) if isinstance(self.ps_mesh, dict) else [0]
        ps_rank = devices[0] if isinstance(devices, (list, tuple)) and devices else 0
        tag_counter = 0

        for node in list(graph.nodes.values()):
            if self._is_parameter_node(node):
                # Inject a Recv node for weights
                recv_id = f"{node.id}_recv"
                recv_node = IRNode(
                    id=recv_id,
                    op_type="Recv",
                    inputs=[],
                    shape_metadata=node.shape_metadata,
                    attributes={
                        "src_rank": ps_rank,
                        "tag": tag_counter,
                        "async_pull": self.config.get("async_pull", True),
                    },
                )
                tag_counter += 1
                new_nodes[recv_id] = recv_node

                # Rewire consumers
                for consumer in list(graph.nodes.values()):
                    if node.id in consumer.inputs:
                        consumer.inputs = [recv_id if inp == node.id else inp for inp in consumer.inputs]

                modified = True

        if modified:
            graph.nodes = NodeDict(new_nodes)

        return modified

    def push_gradients(self, graph: IRGraph) -> bool:
        """Asynchronously push gradients to parameter servers by injecting Send ops.

        Args:
            graph (IRGraph): The IR graph to mutate.

        Returns:
            bool: True if mutated.
        """
        backend = registry.get_active_backend()
        hooks = self.config.get("registry_hooks", {})
        hook_name = hooks.get("push") if isinstance(hooks, dict) else None
        hook_fn = _resolve_backend_hook(backend, hook_name)
        if hook_fn is not None:
            return bool(hook_fn(graph, self.cluster_resolver))

        from ml_switcheroo_ir import IRNode

        modified = False
        new_nodes = dict(graph.nodes)

        devices = self.ps_mesh.get("devices", [0]) if isinstance(self.ps_mesh, dict) else [0]
        ps_rank = devices[0] if isinstance(devices, (list, tuple)) and devices else 0
        tag_counter = 0

        for node in list(graph.nodes.values()):
            if node.op_type == "Grad":
                send_id = f"{node.id}_send"
                send_node = IRNode(
                    id=send_id,
                    op_type="Send",
                    inputs=[node.id],
                    shape_metadata=node.shape_metadata,
                    attributes={
                        "dst_rank": ps_rank,
                        "tag": tag_counter,
                        "method": self.config.get("gradient_push_method", "async"),
                    },
                )
                tag_counter += 1
                new_nodes[send_id] = send_node
                modified = True

        if modified:
            graph.nodes = NodeDict(new_nodes)

        return modified


class DataParallelStrategy(Distribution):
    """Universal data parallel distribution strategy parameterized by mesh axis."""

    def __init__(
        self,
        mesh_axis: str = "data",
        all_reduce_algorithm: str = "ring",
        target_env: str = "host",
        cluster_resolver: OpValue = None,
    ) -> None:
        """Initialize DataParallelStrategy.

        Args:
            mesh_axis (str): Logical mesh axis name for gradient synchronization.
            all_reduce_algorithm (str): Reduction algorithm name ('ring', 'tree').
            target_env (str): Deployment environment ('host' or 'browser').
            cluster_resolver (OpValue): Cluster configuration or resolver object.
        """
        super().__init__()
        self.mesh_axis: str = mesh_axis
        self.all_reduce_algorithm: str = all_reduce_algorithm
        self.target_env: str = target_env
        self.cluster_resolver = cluster_resolver
        raw_dp_cfg = _load_strategy_config().get("DataParallelStrategy", {})
        self.config: dict[str, AttrType] = (
            {str(k): v for k, v in raw_dp_cfg.items()} if isinstance(raw_dp_cfg, dict) else {}
        )

    def get_communication_protocol(self) -> str:
        """Get the communication protocol based on the target environment.

        Returns:
            str: Communication protocol string.
        """
        if self.target_env == "browser":
            return "webrtc"
        return "tcp"

    def sync_gradients(self, graph: IRGraph) -> bool:
        """Inject AllReduce nodes or synchronize gradients across workers.

        Args:
            graph (IRGraph): The IR graph to mutate.

        Returns:
            bool: True if the graph was mutated.
        """
        backend = registry.get_active_backend()
        hooks = self.config.get("registry_hooks", {})
        hook_name = hooks.get("sync") if isinstance(hooks, dict) else None
        hook_fn = _resolve_backend_hook(backend, hook_name)
        if hook_fn is not None:
            return bool(hook_fn(graph, self.cluster_resolver))

        from ml_switcheroo_ir import IRNode

        modified = False
        new_nodes = dict(graph.nodes)

        for node in list(graph.nodes.values()):
            if node.op_type == "Grad":
                ar_id = f"{node.id}_all_reduce"
                algo = str(self.config.get("all_reduce_algorithm", self.all_reduce_algorithm))
                ar_node = IRNode(
                    id=ar_id,
                    op_type="AllReduce",
                    inputs=[node.id],
                    attributes={"algorithm": algo, "mesh_axis": self.mesh_axis},
                )
                new_nodes[ar_id] = ar_node
                modified = True

                # Rewire consumers of Grad to AllReduce
                for consumer in list(graph.nodes.values()):
                    if node.id in consumer.inputs:
                        consumer.inputs = [ar_id if inp == node.id else inp for inp in consumer.inputs]

        if modified:
            graph.nodes = NodeDict(new_nodes)

        return modified


MultiWorkerMirroredStrategy = DataParallelStrategy


class ModelParallelStrategy(Distribution):
    """Universal model parallel strategy implementing Megatron-style tensor splits."""

    def __init__(
        self,
        mesh_axis: str = "model",
        row_parallel_dim: int = 0,
        col_parallel_dim: int = 1,
    ) -> None:
        """Initialize ModelParallelStrategy.

        Args:
            mesh_axis (str): Logical mesh axis name for tensor parallelism.
            row_parallel_dim (int): Sharding dimension for row-parallel partitions.
            col_parallel_dim (int): Sharding dimension for column-parallel partitions.
        """
        super().__init__()
        self.mesh_axis: str = mesh_axis
        self.row_parallel_dim: int = row_parallel_dim
        self.col_parallel_dim: int = col_parallel_dim

    def partition_linear(self, graph: IRGraph) -> bool:
        """Apply Megatron-style column/row parallel decomposition on Linear/MatMul ops.

        Args:
            graph (IRGraph): The IR graph to mutate.

        Returns:
            bool: True if the graph was mutated.
        """
        from ml_switcheroo_ir import IRNode

        modified = False
        new_nodes = dict(graph.nodes)

        for node in list(graph.nodes.values()):
            if node.op_type in ("MatMul", "Linear", "Dense"):
                node.attributes["mesh_axis"] = self.mesh_axis
                node.attributes["row_parallel_dim"] = self.row_parallel_dim
                node.attributes["col_parallel_dim"] = self.col_parallel_dim
                ar_id = f"{node.id}_tp_all_reduce"
                ar_node = IRNode(
                    id=ar_id,
                    op_type="AllReduce",
                    inputs=[node.id],
                    attributes={"algorithm": "ring", "mesh_axis": self.mesh_axis},
                )
                new_nodes[ar_id] = ar_node
                for consumer in list(graph.nodes.values()):
                    if node.id in consumer.inputs and consumer.id != ar_id:
                        consumer.inputs = [ar_id if inp == node.id else inp for inp in consumer.inputs]
                modified = True

        if modified:
            graph.nodes = NodeDict(new_nodes)
        return modified


class PreemptionCheckpointHandler:
    """Handle asynchronous checkpointing for preemptible instances."""

    def __init__(self, cluster_resolver: OpValue, checkpoint_dir: str) -> None:
        """Initialize PreemptionCheckpointHandler.

        Args:
            cluster_resolver (OpValue): The cluster resolver.
            checkpoint_dir (str): The directory to save checkpoints.
        """
        self.cluster_resolver = cluster_resolver
        self.checkpoint_dir = checkpoint_dir

    def save_preemption_checkpoint(
        self,
        checkpoint_data: dict[str, AttrType] | None = None,
        checkpoint_id: str | None = None,
    ) -> str:
        """Save a preemption checkpoint file containing cluster and state metadata.

        Args:
            checkpoint_data (Optional[dict[str, AttrType]]): Optional dictionary of tensor states or parameters.
            checkpoint_id (Optional[str]): Optional custom checkpoint identifier.

        Returns:
            str: Path to the saved checkpoint file.
        """
        import json
        import time

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        cp_id: str = checkpoint_id or f"preempt_cp_{int(time.time() * 1000)}"
        cp_path: str = os.path.join(self.checkpoint_dir, f"{cp_id}.json")
        payload: dict[str, AttrType] = {
            "checkpoint_id": cp_id,
            "timestamp": time.time(),
            "cluster_resolver": str(describe_type_name(self.cluster_resolver)),
            "data": checkpoint_data or {},
        }
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return cp_path

    def restore_latest_checkpoint(self) -> dict[str, AttrType] | None:
        """Find and restore the latest checkpoint dictionary from the checkpoint directory.

        Returns:
            Optional[dict[str, AttrType]]: Parsed checkpoint payload, or None if no checkpoints exist.
        """
        import json

        if not os.path.isdir(self.checkpoint_dir):
            return None
        cp_files: list[str] = [
            f for f in os.listdir(self.checkpoint_dir) if f.startswith("preempt_cp_") and f.endswith(".json")
        ]
        if not cp_files:
            return None
        latest_file = sorted(cp_files, key=lambda f: os.path.getmtime(os.path.join(self.checkpoint_dir, f)))[-1]
        with open(os.path.join(self.checkpoint_dir, latest_file), encoding="utf-8") as f:
            data: dict[str, AttrType] = json.load(f)
        return data

    def register_signal_handlers(self) -> None:
        """Register signal handlers for graceful cluster preemption."""
        import signal

        try:
            signal.signal(signal.SIGTERM, self._handle_preemption_signal)
            signal.signal(signal.SIGINT, self._handle_preemption_signal)
        except (ValueError, AttributeError, TypeError):
            logging.getLogger(__name__).debug("Ignored exception in %s", __name__)

    def _handle_preemption_signal(self, signum: int, frame: types.FrameType | None) -> None:
        """Internal callback invoked upon receiving a preemption signal.

        Args:
            signum (int): The received signal number.
            frame (types.FrameType | None): Current execution frame.
        """
        _ = frame
        self.save_preemption_checkpoint({"signal": signum, "status": "preempted"})


class Server:
    """Distributed execution server."""

    def __init__(
        self,
        server_def: dict[str, AttrType] | str | None = None,
        job_name: str | None = None,
        task_index: int | None = None,
    ) -> None:
        """Initialize Server.

        Args:
            server_def (Union[dict[str, AttrType], str, None]): Input `server_def` argument (server def).
            job_name (Optional[str]): Input `job_name` argument (job name).
            task_index (Optional[int]): Input `task_index` argument (task index).
        """
        self.server_def = server_def
        self.job_name = job_name
        self.task_index = task_index
        import queue
        import socket
        import threading

        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False

        self.inbox: queue.Queue[tuple[str, AttrType]] = queue.Queue()
        self.state_store: dict[str, AttrType] = {}

    def start(self) -> None:
        """Start the server."""
        import socket
        import threading

        import ml_switcheroo_compiler.backends.registry as registry

        try:
            backend: OpValue = registry.get_active_backend()
            if _is_custom_server_backend(backend) and callable(backend.start_server):
                backend.start_server(self)
                return
        except (ImportError, ModuleNotFoundError, OSError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            import warnings

            warnings.warn(f"Backend failed to start custom server: {e}", stacklevel=2)

        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.bind(("0.0.0.0", 0))
        self._server.listen(5)
        self._running = True
        self._thread = threading.Thread(target=self._run_server, daemon=True)
        self._thread.start()

    def _handle_pull_action(self, conn: _SocketConnectionProtocol, tensor_id: str, backend_mod: ModuleType) -> None:
        """Handle a parameter pull request over a client socket.

        Args:
            conn (_SocketConnectionProtocol): Active client socket connection.
            tensor_id (str): Identifier of the requested tensor weight.
            backend_mod (ModuleType): Backend module instance used for serialization.

        Raises:
            KeyError: If a required identifier or parameter key is missing in `_handle_pull_action`.
        """
        import io

        try:
            if tensor_id not in self.state_store:
                raise KeyError(f"Weight {tensor_id} not found on parameter server.")
            tensor_data = self.state_store[tensor_id]
            bio = io.BytesIO()
            backend_mod.save(bio, tensor_data, allow_pickle=False)
            data = bio.getvalue()
            conn.sendall(len(data).to_bytes(8, "big"))
            conn.sendall(data)
        except (
            AttributeError,
            ImportError,
            LookupError,
            OSError,
            ArithmeticError,
            RuntimeError,
            SyntaxError,
            TypeError,
            ValueError,
        ):
            logging.getLogger(__name__).debug("Failed to pull weight", exc_info=True)

    def _handle_push_or_send_action(
        self, conn: _SocketConnectionProtocol, action: str, tensor_id: str, backend_mod: ModuleType
    ) -> None:
        """Handle a gradient push or tensor send request over a client socket.

        Args:
            conn (_SocketConnectionProtocol): Active client socket connection.
            action (str): Action type ('push' or 'send').
            tensor_id (str): Identifier of the incoming tensor.
            backend_mod (ModuleType): Backend module instance used for deserialization.
        """
        import io

        data_len_b: OpValue = conn.recv(8)
        if not data_len_b or not isinstance(data_len_b, (bytes, bytearray)):
            return
        data_len = int.from_bytes(data_len_b, "big")
        payload = bytearray()
        while len(payload) < data_len:
            chunk: OpValue = conn.recv(min(4096, data_len - len(payload)))
            if chunk and isinstance(chunk, (bytes, bytearray)):
                payload.extend(chunk)
            else:
                data_len = 0
        bio = io.BytesIO(bytes(payload))
        arr = backend_mod.load(bio, allow_pickle=False)
        self.inbox.put((tensor_id, arr))
        if action == "push":
            if tensor_id in self.state_store:
                self.state_store[tensor_id] = self.state_store[tensor_id] + arr
            else:
                self.state_store[tensor_id] = arr

    def _process_client_connection(self, conn: _SocketConnectionProtocol, np: ModuleType) -> None:
        """Read header and dispatch action for an accepted client socket.

        Args:
            conn (_SocketConnectionProtocol): Accepted client socket connection.
            np (ModuleType): Backend module instance.
        """
        import json

        with conn:
            conn.setblocking(True)
            header_len_b: OpValue = conn.recv(4)
            if not header_len_b or not isinstance(header_len_b, (bytes, bytearray)):
                return
            header_len = int.from_bytes(header_len_b, "big")
            raw_hdr: OpValue = conn.recv(header_len)
            header_str = raw_hdr.decode("utf-8") if isinstance(raw_hdr, (bytes, bytearray)) else str(raw_hdr)
            header = json.loads(header_str)

            action = header.get("action")
            tensor_id = header.get("tensor_id", "")

            if action == "pull":
                self._handle_pull_action(conn, tensor_id, np)
            elif action in ("push", "send"):
                self._handle_push_or_send_action(conn, action, tensor_id, np)
            del header

    def _run_server(self) -> None:
        """Run the server."""
        import select

        backend_mod = registry.get_active_backend().get_module()

        if not self._server:
            return

        self._server.setblocking(False)
        while self._running:
            try:
                ready, _, _ = select.select([self._server], [], [], 0.1)
                if ready:
                    conn, _ = self._server.accept()
                    self._process_client_connection(conn, backend_mod)
            except (
                EOFError,
                ImportError,
                ModuleNotFoundError,
                OSError,
                AttributeError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as e:
                import warnings

                warnings.warn(f"Server loop error: {e}", stacklevel=2)

    def join(self) -> None:
        """Block until the server terminates."""
        import ml_switcheroo_compiler.backends.registry as registry

        try:
            backend: OpValue = registry.get_active_backend()
            if _is_custom_join_server_backend(backend) and callable(backend.join_server):
                backend.join_server(self)
                return
        except (ImportError, ModuleNotFoundError, OSError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            import warnings

            warnings.warn(f"Backend failed to start custom server: {e}", stacklevel=2)

        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._server:
            try:
                self._server.close()
            except (
                EOFError,
                ImportError,
                ModuleNotFoundError,
                OSError,
                AttributeError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as e:
                import warnings

                warnings.warn(f"Server loop error: {e}", stacklevel=2)


class Coordinator:
    """Coordinator for distributed synchronization."""

    def __init__(self) -> None:
        """Initialize coordinator."""
        self.joined = False

    def join(self) -> None:
        """Wait for all threads to terminate."""
        self.joined = True


class PerWorkerValue:
    """Represents a value that varies across workers."""

    def __init__(self, values: list[AttrType]) -> None:
        """Initialize PerWorkerValue.

        Args:
            values (list[AttrType]): The list of values across workers.
        """
        self.values = values


class RemoteValue:
    """Represents a value that resides on a remote worker."""

    def __init__(self) -> None:
        """Initialize."""
        self.value = None


@typing.runtime_checkable
class _HasTargetEnvProtocol(typing.Protocol):
    """Protocol for strategy instances carrying a `target_env` attribute."""

    target_env: str


@typing.runtime_checkable
class _HasTopologyConfigProtocol(typing.Protocol):
    """Protocol for strategy instances carrying a `config` attribute."""

    config: TopologyConfig


def _ensure_graph_attributes(graph: IRGraph) -> dict[str, AttributeValue]:
    """Return mutable ``graph.attributes`` dictionary.

    Args:
        graph (IRGraph): Target computation graph.

    Returns:
        dict[str, AttributeValue]: Graph attributes dictionary.
    """
    return graph.attributes


def _set_node_sharding(node: IRNode, sharding_spec: PartitionSpec | AttrType | None) -> None:
    """Assign ``sharding_spec`` onto ``node.sharding``.

    Args:
        node (IRNode): Target IRNode.
        sharding_spec (PartitionSpec | AttrType | None): Sharding specification to assign.
    """
    from ml_switcheroo_ir import Err

    from ml_switcheroo_compiler.core.errors import (
        InvariantViolationFault,
        describe_type_name,
        raise_compiler_boundary,
    )

    if not isinstance(sharding_spec, (PartitionSpec, dict, str)) and sharding_spec is not None:
        raise_compiler_boundary(
            Err(
                InvariantViolationFault(
                    subsystem="distributed.strategy",
                    invariant="valid_sharding_spec",
                    context=describe_type_name(sharding_spec),
                )
            )
        )
    node.sharding = sharding_spec


def _eval_schedule_count_ast(node: ast.AST, env: dict[str, int]) -> int:
    """Recursively evaluate a simple arithmetic AST node for schedule phase counts.

    Args:
        node (ast.AST): Parsed AST node.
        env (dict[str, int]): Mapping of variable names to integer values.

    Returns:
        int: Evaluated integer value.
    """
    from ml_switcheroo_compiler.core.errors import require_instance

    if isinstance(node, ast.Expression):
        return _eval_schedule_count_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    bin_node = require_instance(node, ast.BinOp, "distributed.strategy", "_eval_schedule_count_ast")
    left = _eval_schedule_count_ast(bin_node.left, env)
    right = _eval_schedule_count_ast(bin_node.right, env)
    return left + right if isinstance(bin_node.op, ast.Add) else left - right


class PipelineParallelStrategy(Distribution):
    """Pipeline parallelism strategy for large models."""

    def __init__(
        self,
        topology_name: str = "default",
        num_microbatches: int | None = None,
        devices_per_stage: int | None = None,
        target_env: str = "host",
    ) -> None:
        """Initialize pipeline parallelism strategy.

        Args:
            topology_name (str): Name of the topology configuration in YAML.
            num_microbatches (int | None): Number of microbatches.
            devices_per_stage (int | None): Number of devices per stage.
            target_env (str): Deployment environment.

        Raises:
            ValueError: If input arguments, shapes, or configuration values in `__init__` are invalid.
        """
        super().__init__()
        from ml_switcheroo_compiler.distributed.config_models import PipelineTopologiesConfig, TopologyConfig

        yaml_path = os.path.join(os.path.dirname(__file__), "pipeline_topologies.yaml")
        raw_topologies = (
            read_structured_file(yaml_path)
            if os.path.exists(yaml_path)
            else get_manifest_entry_dict("distributed_topologies", "pipeline_topologies")
        )
        parsed_root: dict[str, TopologyConfig] = (
            {str(k): TopologyConfig.model_validate(v) for k, v in raw_topologies.items()}
            if isinstance(raw_topologies, Mapping)
            else {}
        )
        topologies = PipelineTopologiesConfig(root=parsed_root)

        config = topologies.get(topology_name) or topologies.get("default")
        if config is None:
            raise ValueError(f"Topology {topology_name} not found.")

        self.config = config
        # Pydantic models use dot notation
        self.num_microbatches = (
            num_microbatches if num_microbatches is not None else config.microbatch_splitting.num_microbatches
        )
        self.devices_per_stage = (
            devices_per_stage if devices_per_stage is not None else config.mesh_mapping.devices_per_stage
        )
        self.strategy = config.microbatch_splitting.strategy
        self.target_env = target_env
        self.protocol = config.stage_communication.protocol

    def unroll_pipeline(self, graph: IRGraph, num_stages: int) -> None:
        """Unroll the pipeline using 1F1B schedule.

        Args:
            graph (IRGraph): The partitioned IR graph with Send/Recv nodes.
            num_stages (int): Number of pipeline stages.
        """
        stages_nodes = self.split_into_stages(graph, num_stages)
        self.insert_send_recv(graph, stages_nodes)

        from ml_switcheroo_ir import IRNode

        from ml_switcheroo_compiler.ir.core import clone_logical_node

        microbatches = self.num_microbatches
        new_nodes = {}
        for mb in range(microbatches):
            for stage_idx in range(num_stages):
                for node_id in stages_nodes[stage_idx]:
                    if node_id not in graph.nodes:
                        continue
                    n = graph.nodes[node_id]
                    new_n = clone_logical_node(n, id=f"{n.id}_mb{mb}")
                    new_n.inputs = [f"{inp}_mb{mb}" if inp in graph.nodes else inp for inp in n.inputs]

                    # Ensure true dependency cross microbatches for 1F1B schedules
                    if mb > 0 and self.strategy == "1f1b":
                        if node_id == stages_nodes[stage_idx][0]:
                            barrier_id = f"barrier_{stage_idx}_mb{mb}"
                            prev_node = f"{stages_nodes[stage_idx][-1]}_mb{mb - 1}"
                            if barrier_id not in new_nodes:
                                barrier_node = IRNode(
                                    id=barrier_id, op_type="Barrier", inputs=[prev_node], attributes={}
                                )
                                new_nodes[barrier_id] = barrier_node
                            new_n.inputs.append(barrier_id)

                    new_nodes[new_n.id] = new_n

        graph.nodes = NodeDict(new_nodes)
        graph.outputs = [f"{out}_mb{microbatches - 1}" for out in graph.outputs]

    def split_into_stages(self, graph: IRGraph, num_stages: int) -> list[list[str]]:
        """Split a graph into multiple pipeline stages.

        Args:
            graph (IRGraph): The IR graph to split.
            num_stages (int): Number of pipeline stages.

        Returns:
            list[list[str]]: A list of node IDs for each stage.

        Raises:
            ValueError: If num_stages is less than or equal to 0.
        """
        if num_stages <= 0:
            raise ValueError("Number of stages must be positive.")

        nodes = list(graph.nodes.keys())
        stages = []
        chunk_size = max(1, len(nodes) // num_stages)
        for i in range(num_stages):
            if i == num_stages - 1:
                stages.append(nodes[i * chunk_size :])
            else:
                stages.append(nodes[i * chunk_size : (i + 1) * chunk_size])
        return stages

    def insert_send_recv(self, graph: IRGraph, stages: list[list[str]]) -> None:
        """Implement actual Send and Recv IR node insertion across stage boundaries.

        Args:
            graph (IRGraph): Input `graph` argument (graph).
            stages (list[list[str]]): Input `stages` argument (stages).
        """
        from ml_switcheroo_ir import IRNode

        node_to_stage = {}
        for stage_idx, stage_nodes in enumerate(stages):
            for node_id in stage_nodes:
                node_to_stage[node_id] = stage_idx

        new_nodes = {}

        for node_id, node in list(graph.nodes.items()):
            new_nodes[node_id] = node
            new_inputs = list(node.inputs)
            modified = False
            for i, inp_id in enumerate(list(node.inputs)):
                if inp_id in node_to_stage and node_id in node_to_stage:
                    if node_to_stage[inp_id] != node_to_stage[node_id]:
                        send_id = f"{inp_id}_send_{node_to_stage[inp_id]}_to_{node_to_stage[node_id]}"
                        recv_id = f"{inp_id}_recv_{node_to_stage[inp_id]}_to_{node_to_stage[node_id]}"

                        if send_id not in new_nodes:
                            send_node = IRNode(
                                id=send_id,
                                op_type="Send",
                                inputs=[inp_id],
                                attributes={"target_stage": node_to_stage[node_id]},
                            )
                            recv_node = IRNode(
                                id=recv_id,
                                op_type="Recv",
                                inputs=[],
                                attributes={
                                    "source_stage": node_to_stage[inp_id],
                                    "target_stage": node_to_stage[node_id],
                                },
                            )

                            new_nodes[send_id] = send_node
                            new_nodes[recv_id] = recv_node

                        new_inputs[i] = recv_id
                        modified = True

            if modified:
                node.inputs = new_inputs

        graph.nodes = NodeDict(new_nodes)

    def generate_microbatch_loop(self, graph: IRGraph) -> None:
        """Implement microbatch loop generation (splitting global batch size into sequential chunks).

        Args:
            graph (IRGraph): Input `graph` argument (graph).

        Returns:
            tuple[int, ...]: Computed `tuple[int, ...]` output.
        """
        from ml_switcheroo_ir import IRGraph, IRNode

        if self.num_microbatches <= 1:
            return

        inputs = [n for n in graph.nodes.values() if n.op_type == "Input"]
        compute_nodes = {nid: n for nid, n in graph.nodes.items() if n.op_type != "Input"}

        graph.nodes = NodeDict({n.id: n for n in inputs})

        body_graph = IRGraph()
        body_inputs = []
        for inp in inputs:
            body_in = IRNode(id=f"{inp.id}_b", op_type="Input")
            body_graph.nodes[body_in.id] = body_in
            body_inputs.append(body_in)

            slice_id = f"{inp.id}_slice"
            slice_node = IRNode(
                id=slice_id,
                op_type="Slice",
                inputs=[body_in.id, "microbatch_idx"],
                attributes={"axis": 0, "num_chunks": self.num_microbatches},
            )
            body_graph.nodes[slice_id] = slice_node

            for n in compute_nodes.values():
                for i, in_id in enumerate(n.inputs):
                    if in_id == inp.id:
                        n.inputs[i] = slice_id

        for n in compute_nodes.values():
            body_graph.nodes[n.id] = n

        body_graph.inputs = [i.id for i in body_inputs]
        body_graph.outputs = graph.outputs

        cond_graph = IRGraph()
        cond_in = IRNode(id="idx_cond", op_type="Input")
        cond_cmp = IRNode(id="cond_cmp", op_type="Less", inputs=["idx_cond", "max_iters"], attributes={})
        cond_graph.nodes = NodeDict({"idx_cond": cond_in, "cond_cmp": cond_cmp})
        cond_graph.inputs = ["idx_cond"]
        cond_graph.outputs = ["cond_cmp"]

        loop_attrs: dict[str, AttributeValue] = {
            "num_iterations": self.num_microbatches,
            "microbatch": True,
        }
        loop_node = IRNode(
            id="microbatch_loop",
            op_type="WhileLoop",
            inputs=[i.id for i in inputs],
            attributes=loop_attrs,
        )
        loop_node.attributes["body"] = body_graph
        loop_node.attributes["cond"] = cond_graph
        graph.nodes[loop_node.id] = loop_node

        if graph.outputs:
            new_outputs = []
            for out_id in graph.outputs:
                concat_id = f"{out_id}_concat"
                concat_node = IRNode(
                    id=concat_id,
                    op_type="Concat",
                    inputs=[loop_node.id],
                    attributes={"axis": 0, "num_chunks": self.num_microbatches, "original_out": out_id},
                )
                graph.nodes[concat_id] = concat_node
                new_outputs.append(concat_id)
            graph.outputs = new_outputs

    def _build_fallback_schedule(self, num_stages: int) -> list[tuple[str, int]]:
        """Generate fallback 1F1B pipeline schedule when no schedule config is present.

        Args:
            num_stages (int): Number of pipeline stages.

        Returns:
            list[tuple[str, int]]: Sequence of (operation, stage_index) pairs.
        """
        schedule: list[tuple[str, int]] = []
        for i in range(num_stages - 1):
            schedule.append(("forward", i))
        for _ in range(self.num_microbatches - num_stages + 1):
            schedule.append(("forward", num_stages - 1))
            schedule.append(("backward", num_stages - 1))
            for j in reversed(range(num_stages - 1)):
                schedule.append(("forward", j))
                schedule.append(("backward", j))
        for j in reversed(range(num_stages - 1)):
            schedule.append(("backward", j))
        return schedule

    @staticmethod
    def _append_steady_steps(
        schedule: list[tuple[str, int]],
        count: int,
        operations: list[str],
        num_stages: int,
    ) -> None:
        """Append execution steps for a steady YAML schedule phase.

        Args:
            schedule (list[tuple[str, int]]): Schedule list to mutate.
            count (int): Number of iterations for the steady phase.
            operations (list[str]): Operations to schedule in this phase.
            num_stages (int): Total number of pipeline stages.

        Returns:
            None: Mutates schedule in-place.
        """
        for _ in range(count):
            for op in operations:
                schedule.append((op, num_stages - 1))
            for j in reversed(range(num_stages - 1)):
                for op in operations:
                    schedule.append((op, j))

    @classmethod
    def _append_phase_steps(
        cls,
        schedule: list[tuple[str, int]],
        phase_type: str,
        count: int,
        operations: list[str],
        num_stages: int,
    ) -> None:
        """Append execution steps for a single YAML schedule phase.

        Args:
            schedule (list[tuple[str, int]]): Schedule list to mutate.
            phase_type (str): Phase type ('warmup', 'steady', or 'cooldown').
            count (int): Number of iterations for this phase.
            operations (list[str]): Operations to schedule in this phase.
            num_stages (int): Total number of pipeline stages.

        Returns:
            None: Mutates schedule in-place.
        """
        if phase_type == "warmup":
            for i in range(count):
                for op in operations:
                    schedule.append((op, i))
        elif phase_type == "steady":
            cls._append_steady_steps(schedule, count, operations, num_stages)
        elif phase_type == "cooldown":
            for j in reversed(range(count)):
                for op in operations:
                    schedule.append((op, j))

    def generate_schedule(self, graph: IRGraph) -> list[tuple[str, int]]:
        """Generate schedule based on YAML configuration.

        Args:
            graph (IRGraph): Input `graph` argument (graph).

        Returns:
            list[tuple[str, int]]: Schedule.
        """
        num_stages = max(2, len(graph.nodes) // 10) if graph.nodes else 2

        raw_self: PipelineParallelStrategy | OpValue = self
        if not isinstance(raw_self, _HasTopologyConfigProtocol) or raw_self.config.schedule is None:
            return self._build_fallback_schedule(num_stages)

        schedule: list[tuple[str, int]] = []
        env = {"num_stages": num_stages, "num_microbatches": self.num_microbatches}
        for phase in raw_self.config.schedule.phases:
            count = _eval_schedule_count_ast(ast.parse(phase.count_expression, mode="eval"), env)
            self._append_phase_steps(schedule, phase.type, count, list(phase.operations), num_stages)

        return schedule

    def lower(self, graph: IRGraph) -> bool:
        """Lower the graph using the pipeline execution engine.

        Args:
            graph (IRGraph): The IR graph to lower.

        Returns:
            bool: True if modified.
        """
        if not graph.nodes:
            return False

        num_stages = max(2, len(graph.nodes) // 10) if graph.nodes else 2

        # 1. Unroll pipeline and inject cross-stage Syncs
        self.unroll_pipeline(graph, num_stages)

        # 2. Add gradient accumulation bounds
        self.track_gradient_accumulation(graph)

        # 3. Microbatch loops setup
        self.generate_microbatch_loop(graph)

        # 4. Generate interleaved execution schedule
        schedule = self.generate_schedule(graph)

        # Emit schedule metadata into graph attributes for the executor
        g_attrs = _ensure_graph_attributes(graph)
        schedule_attr: list[AttributeValue] = [(op_s, st_idx) for op_s, st_idx in schedule]
        g_attrs["pipeline_schedule"] = schedule_attr
        g_attrs["num_pipeline_stages"] = num_stages

        return True

    def get_communication_protocol(self) -> str:
        """Get the communication protocol based on the target environment.

        Returns:
            str: Computed result.
        """
        raw_self: PipelineParallelStrategy | OpValue = self
        if isinstance(raw_self, _HasTargetEnvProtocol) and raw_self.target_env == "browser":
            return "webrtc"
        return "tcp"

    def track_gradient_accumulation(self, graph: IRGraph) -> None:
        """Implement gradient accumulation tracking across pipeline stages.

        Args:
            graph (IRGraph): Input `graph` argument (graph).
        """
        from ml_switcheroo_ir import IRNode

        grad_nodes = [n for n in graph.nodes.values() if n.op_type == "Grad"]
        for g in grad_nodes:
            accum_id = f"{g.id}_accum"
            accum_node = IRNode(
                id=accum_id,
                op_type="Add",
                inputs=[g.id, f"{g.id}_state"],
                attributes={"is_gradient_accumulation": True},
            )
            graph.nodes[accum_id] = accum_node


PipelineParallelismStrategy = PipelineParallelStrategy


class SPMDShardingStrategy(Distribution):
    """1D/2D Mesh Sharding Strategy for SPMD Graph Partitioning and Lowering."""

    def __init__(
        self,
        mesh: dict[str, AttrType] | list[AttrType] | tuple[AttrType, ...] | None = None,
        layout_map: dict[str, AttrType] | None = None,
    ) -> None:
        """Initialize SPMDShardingStrategy.

        Args:
            mesh (dict[str, AttrType] | list[AttrType] | tuple[AttrType, ...] | None): Input `mesh` argument (mesh).
            layout_map (dict[str, AttrType] | None): Input `layout_map` argument (layout map).
        """
        super().__init__()
        self.mesh = mesh
        self.layout_map = layout_map

    def propagate_layouts(self, graph: IRGraph) -> None:
        """Propagate sharding specifications along the graph dimensions.

        This pass traverses the graph, and if a node's inputs have sharding constraints
        or are sharded, it propagates that layout to the node itself if not already specified.

        Args:
            graph (IRGraph): The IR graph to process.
        """
        for node in graph.nodes.values():
            if node.sharding is not None:
                continue

            for inp_id in node.inputs:
                inp_node = graph.nodes.get(inp_id)
                if inp_node is not None and inp_node.sharding is not None:
                    _set_node_sharding(node, inp_node.sharding)
                    break

            if self.layout_map:
                spec = self.layout_map.get(node.id)
                if spec:
                    _set_node_sharding(node, spec)

    def lower_sharding(self, graph: IRGraph) -> bool:
        """Execute SPMD graph partitioning, lowering 1D/2D mesh sharding to explicit collectives.

        Args:
            graph (IRGraph): The IR graph to partition.

        Returns:
            bool: True if the graph was modified, False otherwise.
        """
        self.propagate_layouts(graph)

        from ml_switcheroo_compiler.transforms.passes.spmd import spmd_partitioning_pass

        return spmd_partitioning_pass(graph)


MeshShardingStrategy = SPMDShardingStrategy
