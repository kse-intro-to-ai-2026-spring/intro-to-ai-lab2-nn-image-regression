import pytest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from grader_utils import load_notebook_functions

hw = load_notebook_functions("lab.ipynb")


# ---------------------------------------------------------------------------
# Task 1 — prepare_data (1 point)
# ---------------------------------------------------------------------------
def test_prepare_data():
    assert hasattr(hw, "prepare_data"), "Function 'prepare_data' not found in lab.ipynb"

    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(10, 32, 32, 3), dtype=np.uint8)
    result = hw.prepare_data(images)

    assert result is not None, "prepare_data returned None"
    assert result.shape == (10, 3072), f"Expected shape (10, 3072), got {result.shape}"
    assert result.dtype == np.float32, f"Expected float32, got {result.dtype}"
    assert result.min() >= 0.0 and result.max() <= 1.0, (
        f"Values must be in [0, 1], got [{result.min():.4f}, {result.max():.4f}]"
    )


# ---------------------------------------------------------------------------
# Task 2 — train_sklearn_mlp (2 points)
# ---------------------------------------------------------------------------
def test_train_sklearn_mlp():
    assert hasattr(hw, "train_sklearn_mlp"), "Function 'train_sklearn_mlp' not found in lab.ipynb"

    rng = np.random.default_rng(1)
    X_tr = rng.random((60, 3072), dtype=np.float32)
    y_tr = rng.uniform(5, 70, size=(60,)).astype(np.float32)
    X_te = rng.random((20, 3072), dtype=np.float32)
    y_te = rng.uniform(5, 70, size=(20,)).astype(np.float32)

    result = hw.train_sklearn_mlp(X_tr, y_tr, X_te, y_te)

    assert result is not None, "train_sklearn_mlp returned None"
    assert len(result) == 3, f"Expected tuple of 3, got length {len(result)}"

    model, train_mae, test_mae = result
    assert model is not None, "model is None"
    assert type(model).__name__ == "MLPRegressor", (
        f"Expected MLPRegressor, got {type(model).__name__}"
    )
    assert isinstance(train_mae, float) and train_mae >= 0, f"train_mae must be a non-negative float, got {train_mae}"
    assert isinstance(test_mae, float) and test_mae >= 0, f"test_mae must be a non-negative float, got {test_mae}"

    # Verify all required MLPRegressor configuration
    assert hasattr(model, "hidden_layer_sizes"), "model has no hidden_layer_sizes attribute"
    assert model.hidden_layer_sizes == (512, 256, 128), (
        f"Expected hidden_layer_sizes=(512, 256, 128), got {model.hidden_layer_sizes}"
    )
    assert model.activation == "relu", (
        f"Expected activation='relu', got '{model.activation}'"
    )
    assert model.solver == "adam", (
        f"Expected solver='adam', got '{model.solver}'"
    )
    assert model.max_iter == 300, (
        f"Expected max_iter=300, got {model.max_iter}"
    )
    assert model.random_state == 42, (
        f"Expected random_state=42, got {model.random_state}"
    )


# ---------------------------------------------------------------------------
# Task 3 — create_model (1 point)
# ---------------------------------------------------------------------------
def test_create_model():
    assert hasattr(hw, "create_model"), "Function 'create_model' not found in lab.ipynb"

    model = hw.create_model()
    assert model is not None, "create_model returned None"
    assert isinstance(model, nn.Sequential), f"Expected nn.Sequential, got {type(model)}"

    # Check forward pass shape
    dummy = torch.randn(4, 3072)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == torch.Size([4, 1]), f"Expected output shape [4, 1], got {out.shape}"

    # Precise layer-by-layer architecture check:
    # Linear(3072→512) → ReLU → Linear(512→256) → ReLU → Linear(256→128) → ReLU → Linear(128→1)
    layers = list(model.children())
    expected = [
        (nn.Linear, dict(in_features=3072, out_features=512)),
        (nn.ReLU,   {}),
        (nn.Linear, dict(in_features=512,  out_features=256)),
        (nn.ReLU,   {}),
        (nn.Linear, dict(in_features=256,  out_features=128)),
        (nn.ReLU,   {}),
        (nn.Linear, dict(in_features=128,  out_features=1)),
    ]
    assert len(layers) == len(expected), (
        f"Expected {len(expected)} layers in Sequential, got {len(layers)}: {layers}"
    )
    for i, (layer, (exp_type, exp_attrs)) in enumerate(zip(layers, expected)):
        assert isinstance(layer, exp_type), (
            f"Layer {i}: expected {exp_type.__name__}, got {type(layer).__name__}"
        )
        for attr, val in exp_attrs.items():
            actual = getattr(layer, attr)
            assert actual == val, (
                f"Layer {i} ({exp_type.__name__}).{attr}: expected {val}, got {actual}"
            )
    # Confirm no Dropout in the base model
    dropouts = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    assert len(dropouts) == 0, f"create_model() should have no Dropout layers, found {len(dropouts)}"


# ---------------------------------------------------------------------------
# Task 4 — train_model (1 point)
# ---------------------------------------------------------------------------
def test_train_model():
    assert hasattr(hw, "train_model"), "Function 'train_model' not found in lab.ipynb"
    assert hasattr(hw, "create_model"), "Function 'create_model' not found in lab.ipynb"

    # Tiny synthetic DataLoaders
    rng = torch.Generator().manual_seed(42)
    X = torch.randn(24, 3072)
    y = torch.rand(24) * 60.0

    train_ds = TensorDataset(X[:16], y[:16])
    test_ds  = TensorDataset(X[16:], y[16:])
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=8, shuffle=False)

    model = hw.create_model()
    result = hw.train_model(model, train_loader, test_loader, num_epochs=2, lr=0.001)

    assert result is not None, "train_model returned None"
    assert len(result) == 3, f"Expected tuple of 3, got {len(result)}"

    trained_model, train_losses, test_losses = result
    assert isinstance(trained_model, nn.Module), "First element must be an nn.Module"
    assert isinstance(train_losses, list) and len(train_losses) == 2, (
        f"train_losses should be a list of length 2, got {train_losses}"
    )
    assert isinstance(test_losses, list) and len(test_losses) == 2, (
        f"test_losses should be a list of length 2, got {test_losses}"
    )
    assert all(isinstance(v, float) for v in train_losses), "train_losses should contain floats"

    # Ensure model is back on CPU
    params = list(trained_model.parameters())
    assert params[0].device.type == "cpu", "Model should be moved back to CPU after training"


# ---------------------------------------------------------------------------
# Task 5 — create_model_with_dropout (1 point)
# ---------------------------------------------------------------------------
def test_create_model_with_dropout():
    assert hasattr(hw, "create_model_with_dropout"), (
        "Function 'create_model_with_dropout' not found in lab.ipynb"
    )

    model = hw.create_model_with_dropout(0.2)
    assert model is not None, "create_model_with_dropout returned None"
    assert isinstance(model, nn.Sequential), f"Expected nn.Sequential, got {type(model)}"

    # Check forward pass shape
    dummy = torch.randn(4, 3072)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == torch.Size([4, 1]), f"Expected output [4, 1], got {out.shape}"

    # Precise layer-by-layer architecture check:
    # Linear(3072→512) → ReLU → Dropout(p) → Linear(512→256) → ReLU → Dropout(p)
    # → Linear(256→128) → ReLU → Dropout(p) → Linear(128→1)
    layers = list(model.children())
    expected = [
        (nn.Linear,  dict(in_features=3072, out_features=512)),
        (nn.ReLU,    {}),
        (nn.Dropout, dict(p=0.2)),
        (nn.Linear,  dict(in_features=512,  out_features=256)),
        (nn.ReLU,    {}),
        (nn.Dropout, dict(p=0.2)),
        (nn.Linear,  dict(in_features=256,  out_features=128)),
        (nn.ReLU,    {}),
        (nn.Dropout, dict(p=0.2)),
        (nn.Linear,  dict(in_features=128,  out_features=1)),
    ]
    assert len(layers) == len(expected), (
        f"Expected {len(expected)} layers in Sequential, got {len(layers)}: {layers}"
    )
    for i, (layer, (exp_type, exp_attrs)) in enumerate(zip(layers, expected)):
        assert isinstance(layer, exp_type), (
            f"Layer {i}: expected {exp_type.__name__}, got {type(layer).__name__}"
        )
        for attr, val in exp_attrs.items():
            actual = getattr(layer, attr)
            assert abs(actual - val) < 1e-6 if isinstance(val, float) else actual == val, (
                f"Layer {i} ({exp_type.__name__}).{attr}: expected {val}, got {actual}"
            )

    # Check that dropout_rate is actually used (different rate → different p)
    model2 = hw.create_model_with_dropout(0.5)
    dropouts2 = [m for m in model2.modules() if isinstance(m, nn.Dropout)]
    assert len(dropouts2) == 3, f"Expected 3 Dropout layers for p=0.5, got {len(dropouts2)}"
    for d in dropouts2:
        assert abs(d.p - 0.5) < 1e-6, f"Dropout p should be 0.5, got {d.p}"
