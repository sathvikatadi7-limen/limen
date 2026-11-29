import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI()

import pathlib
static_path = pathlib.Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_path), name="static")

templates = Jinja2Templates(directory=pathlib.Path(__file__).resolve().parent / "templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.get("/health", response_model=dict)
async def health_check():
    return {"status": "ok", "application": "LIMEN"}

from backend import dataset, model as model_mod, client as client_mod, validation as val_mod
import torch
from backend import privacy as priv_mod
from backend import partitioning as part_mod
from backend import blockchain as bc_mod
from backend import aggregators as agg_mod

# Global trust ledger instance
ledger = bc_mod.TrustLedger()

@app.post("/federated-round", response_model=dict)
async def federated_round(
    num_clients: int = 5,
    epochs: int = 3,
    batch_size: int = 256,
    lr: float = 1e-3,
    aggregation_method: str = "limen",
    threshold_factor: float = 1.0,
    epsilon: float = 0.0,
    model_kind: str = "cnn_gru",
    cluster: bool = False,
):
    """Run a federated learning round.

    Parameters
    ----------
    num_clients : int
        Number of client updates to generate.
    epochs, batch_size, lr : training hyper‑parameters.
    aggregation_method : str
        One of "limen", "fedavg", "fedprox", "krum", "trimmed".
    threshold_factor : float
        Multiplier for the median damage in LIMEN.
    epsilon : float
        Differential‑privacy budget. ``0`` disables noise.
    model_kind : str
        "cnn_gru" (default) or "tiny_transformer".
    cluster : bool
        If True, use the clustering client selector; otherwise pick the first N clients.
    """
    try:
        # Load dataset once for feature dimensions
        train_df, _ = dataset.load_full_dataset()
        label_col = "label" if "label" in train_df.columns else "class"
        num_features = train_df.shape[1] - 1
        num_classes = train_df[label_col].nunique()

        # Choose client IDs
        if cluster:
            client_ids = part_mod.select_clients(train_df, num_clients=num_clients)
        else:
            client_ids = list(range(num_clients))

        client_state_dicts = []
        client_metrics = []
        for cid in client_ids:
            net = model_mod.create_model(num_features=num_features,
                                         num_classes=num_classes,
                                         kind=model_kind)
            state_dict, metrics = client_mod.train_local_model(
                model=net,
                train_df=train_df,
                label_col=label_col,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            )
            client_state_dicts.append(state_dict)
            client_metrics.append({"client": cid, **metrics})
            # Update trust ledger with a placeholder (damage will be computed later)
            # For now we just record a neutral score.
            ledger.update(cid, damage=0.0)  # no damage yet

        # Apply DP noise if requested
        if epsilon > 0:
            client_state_dicts = [priv_mod.add_dp_noise(sd, epsilon) for sd in client_state_dicts]

        # Validation loader for aggregation
        val_loader = val_mod.get_validation_loader(batch_size=batch_size)

        # Aggregate using selected method
        agg_state = agg_mod.aggregate(
            state_dicts=client_state_dicts,
            method=aggregation_method,
            validation_loader=val_loader,
            model_factory=model_mod.create_model,
            num_features=num_features,
            num_classes=num_classes,
            threshold_factor=threshold_factor,
        )

        # Evaluate aggregated model on validation set
        agg_model = model_mod.create_model(num_features=num_features,
                                           num_classes=num_classes,
                                           kind=model_kind)
        agg_model.load_state_dict(agg_state)
        agg_model.eval()
        loss_fn = torch.nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = agg_model(x)
                loss = loss_fn(logits.squeeze(1), y)
                total_loss += loss.item() * y.size(0)
                preds = logits.squeeze(1).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        global_metrics = {
            "loss": total_loss / total if total else 0.0,
            "accuracy": correct / total if total else 0.0,
        }
        return {
            "aggregation": aggregation_method,
            "client_metrics": client_metrics,
            "global_metrics": global_metrics,
            "ledger": ledger.snapshot(),
        }
    except Exception as exc:
        return {"error": str(exc)}

    """Run a federated learning round.

    For each client we train a local model on the full dataset (placeholder for
    non‑IID partitioning). After training, client state_dicts are aggregated
    using the selected method (default LIMEN). The function returns per‑client
    metrics and the globally aggregated model metrics evaluated on the
    validation set.
    """
    try:
        # Load dataset once for feature dimensions
        train_df, _ = dataset.load_full_dataset()
        label_col = "label" if "label" in train_df.columns else "class"
        num_features = train_df.shape[1] - 1
        num_classes = train_df[label_col].nunique()

        client_state_dicts = []
        client_metrics = []
        for i in range(num_clients):
            # Local training (using the full dataset for now)
            net = model_mod.create_model(num_features=num_features, num_classes=num_classes)
            state_dict, metrics = client_mod.train_local_model(
                model=net,
                train_df=train_df,
                label_col=label_col,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            )
            client_state_dicts.append(state_dict)
            client_metrics.append({"client": i, **metrics})

        # Validation loader for aggregation
        val_loader = val_mod.get_validation_loader(batch_size=batch_size)

        # Aggregate using selected method
        agg_state = agg_mod.aggregate(
            state_dicts=client_state_dicts,
            method=aggregation_method,
            validation_loader=val_loader,
            model_factory=model_mod.create_model,
            num_features=num_features,
            num_classes=num_classes,
            threshold_factor=threshold_factor,
        )

        # Evaluate aggregated model on validation set
        agg_model = model_mod.create_model(num_features=num_features, num_classes=num_classes)
        agg_model.load_state_dict(agg_state)
        agg_model.eval()
        loss_fn = torch.nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = agg_model(x)
                loss = loss_fn(logits.squeeze(1), y)
                total_loss += loss.item() * y.size(0)
                preds = logits.squeeze(1).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        global_metrics = {
            "loss": total_loss / total if total else 0.0,
            "accuracy": correct / total if total else 0.0,
        }
        return {
            "aggregation": aggregation_method,
            "client_metrics": client_metrics,
            "global_metrics": global_metrics,
        }
    except Exception as exc:
        return {"error": str(exc)}

import torch

@app.get("/dataset/status", response_model=dict)
async def dataset_status(split: bool = False):
    """Return a quick summary of the loaded UNSW‑NB15 dataset.

    Parameters
    ----------
    split: bool, optional
        If True the dataset is loaded with a stratified train‑test split and
        the summary of both splits is returned.  When False only the full
        dataset summary is provided.
    """
    try:
        if split:
            train_df, test_df = dataset.load_full_dataset(train_test_split=True)
            return {
                "train": dataset.dataset_summary(train_df),
                "test": dataset.dataset_summary(test_df),
            }
        else:
            full_df, _ = dataset.load_full_dataset()
            return {"full": dataset.dataset_summary(full_df)}
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/train", response_model=dict)
async def train_endpoint(split: bool = False, epochs: int = 5, batch_size: int = 256, lr: float = 1e-3):
    """Train a local model on the UNSW‑NB15 data.

    Parameters
    ----------
    split: bool, optional
        If True, load a stratified train/test split and train on the training set.
        If False, train on the entire dataset.
    epochs, batch_size, lr: training hyper‑parameters passed to client.train_local_model.
    """
    try:
        if split:
            train_df, _ = dataset.load_full_dataset(train_test_split=True)
        else:
            train_df, _ = dataset.load_full_dataset()
        # infer dimensions
        num_features = train_df.shape[1] - 1  # assume label column is last or excluded
        label_col = "label" if "label" in train_df.columns else "class"
        num_classes = train_df[label_col].nunique()
        net = model_mod.create_model(num_features=num_features, num_classes=num_classes)
        state_dict, metrics = client_mod.train_local_model(
            model=net,
            train_df=train_df,
            label_col=label_col,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        return {"status": "training_complete", "metrics": metrics}
    except Exception as exc:
        return {"error": str(exc)}

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
