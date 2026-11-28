"""Tests for test_rnn_exports."""

from __future__ import annotations

import ml_switcheroo_compiler.ops.nn.rnn as rnn_module
import ml_switcheroo_compiler.ops.nn.rnn_cell as rnn_cell_module
from tests.testing_utils import get_module_all, get_public_symbols


def test_rnn_exports() -> None:
    """Test RNN module exports and aliased step definitions."""
    assert rnn_module.rnn_step is rnn_cell_module.simple_rnn_cell
    assert rnn_module.lstm_step is rnn_module.lstm_cell
    assert rnn_module.gru_step is rnn_module.gru_cell

    for item in get_module_all(rnn_module):
        assert item in get_public_symbols(rnn_module)
