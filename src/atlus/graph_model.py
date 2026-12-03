"""Small GraphSAGE regressor, training-only normalization, portable inference."""

import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool

from .data import file_hash, fingerprint, write_json
from .graph_data import GRAPH_FEATURES, NODE_FEATURES, code_hash, graph_arrays, schema


class GraphRegressor(nn.Module):
    def __init__(self, hidden=32, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(len(NODE_FEATURES), hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x = self.dropout(self.conv1(data.x, data.edge_index).relu())
        x = self.conv2(x, data.edge_index).relu()
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch),
                            data.graph_stats[:, :2]], dim=1)
        return self.head(pooled).flatten()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # Sparse CUDA reductions may still vary slightly across hardware/runs.


@lru_cache(maxsize=256)
def read_arrays(cache, city_id):
    """Bounded RAM cache of converted arrays avoids repeated Drive reads each epoch."""
    with np.load(Path(cache) / f"{city_id}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("x", "edge_index", "stats")}


def fit_normalizers(rows, cache):
    """Each training node contributes to node scaling; each city to graph/target scaling."""
    node_scaler = StandardScaler()
    for city in rows.city_id:
        node_scaler.partial_fit(read_arrays(cache, city)["x"])
    stats = np.stack([read_arrays(cache, city)["stats"] for city in rows.city_id])
    graph_scaler = StandardScaler().fit(stats)
    y = rows.traffic_index.to_numpy(dtype=float)
    return dict(node_mean=node_scaler.mean_.tolist(), node_scale=node_scaler.scale_.tolist(),
                graph_mean=graph_scaler.mean_.tolist(), graph_scale=graph_scaler.scale_.tolist(),
                target_mean=float(y.mean()), target_scale=float(y.std()) or 1.0,
                fitted_city_ids=rows.city_id.tolist())


def as_data(arrays, normalizers, target=None):
    x = (arrays["x"] - np.array(normalizers["node_mean"])) / np.array(normalizers["node_scale"])
    stats = (arrays["stats"] - np.array(normalizers["graph_mean"])) / np.array(normalizers["graph_scale"])
    data = Data(x=torch.as_tensor(x, dtype=torch.float32),
                edge_index=torch.as_tensor(arrays["edge_index"], dtype=torch.long),
                graph_stats=torch.as_tensor(stats[None, :], dtype=torch.float32))
    if target is not None:
        data.y = torch.tensor([(target - normalizers["target_mean"]) / normalizers["target_scale"]], dtype=torch.float32)
    return data


class CityGraphs(torch.utils.data.Dataset):
    def __init__(self, rows, cache, normalizers):
        self.rows = rows.reset_index(drop=True)
        self.cache, self.normalizers = cache, normalizers

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        return as_data(read_arrays(self.cache, row.city_id), self.normalizers, float(row.traffic_index))


def loader(rows, cache, normalizers, batch_size, shuffle=False, seed=42):
    return DataLoader(CityGraphs(rows, cache, normalizers), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=torch.Generator().manual_seed(seed))


def predict_rows(model, rows, cache, normalizers, batch_size, device):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in loader(rows, cache, normalizers, batch_size):
            predictions.extend(model(batch.to(device)).cpu().numpy().astype(float))
    return np.array(predictions) * normalizers["target_scale"] + normalizers["target_mean"]


def train_model(train, cache, settings, device, epochs, valid=None):
    """If valid is supplied, select epochs there; never pass an outer CV fold here."""
    set_seed(settings["seed"])
    normalizers = fit_normalizers(train, cache)
    model = GraphRegressor(settings["hidden"], settings["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batches = loader(train, cache, normalizers, settings["batch_size"], True, settings["seed"])
    history, best_score, best_epoch, stale = [], float("inf"), 1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        absolute_loss, cities = 0.0, 0
        for batch in batches:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(model(batch), batch.y.flatten())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite GNN loss; inspect graph features and learning rate")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            absolute_loss += float(loss.detach()) * batch.num_graphs
            cities += batch.num_graphs
        record = dict(epoch=epoch, train_mae=absolute_loss / cities * normalizers["target_scale"])
        if valid is not None:
            predictions = predict_rows(model, valid, cache, normalizers, settings["batch_size"], device)
            score = float(np.abs(predictions - valid.traffic_index.to_numpy()).mean())
            record["inner_validation_mae"] = score
            if score < best_score - 1e-4:
                best_score, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
        history.append(record)
        if valid is not None and stale >= settings["patience"]:
            break
    # Selection models are discarded; outer/final models are refitted for fixed epochs.
    return model, normalizers, history, best_epoch if valid is not None else epochs


def save_model(model, normalizers, settings, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "weights.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, temporary)
    temporary.replace(path)
    write_json(directory / "model.json", dict(schema=schema(), conversion_code=code_hash(),
        model_code=fingerprint(Path(__file__).read_text(encoding="utf-8")),
        settings=settings, normalizers=normalizers, weights_sha256=file_hash(path),
        torch_version=str(torch.__version__), prediction_units="original Traffic Index units"))


def load_model(model_dir, device="cpu"):
    directory = Path(model_dir)
    info = json.loads((directory / "model.json").read_text())
    if (info["schema"] != schema() or info["conversion_code"] != code_hash()
            or info["model_code"] != fingerprint(Path(__file__).read_text(encoding="utf-8"))):
        raise ValueError("Saved graph feature schema/code is incompatible; use the matching source revision")
    if file_hash(directory / "weights.pt") != info["weights_sha256"]:
        raise ValueError("Modified/incomplete saved model weights")
    settings = info["settings"]
    model = GraphRegressor(settings["hidden"], settings["dropout"]).to(device)
    model.load_state_dict(torch.load(directory / "weights.pt", map_location=device, weights_only=True))
    model.eval()
    return model, info["normalizers"]


def predict_traffic_index_from_graph(graphml_path, model_dir):
    """Offline graph-only inference; no city identity, labels, or lookup CSVs needed."""
    model, normalizers = load_model(model_dir)
    data = as_data(graph_arrays(graphml_path), normalizers)
    from torch_geometric.data import Batch
    with torch.inference_mode():
        value = model(Batch.from_data_list([data])).item()
    return float(value * normalizers["target_scale"] + normalizers["target_mean"])
