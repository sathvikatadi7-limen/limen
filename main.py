"""LIMEN FastAPI application.

Endpoints:
* GET  /                  – UI
* GET  /health            – liveness
* GET  /dataset/status    – processed UNSW-NB15 summary
* POST /train             – single local model training (legacy)
* POST /federated-round   – advance the federated session by N rounds
* POST /session/reset     – drop the current federated session
* GET  /session/status    – current session summary
* GET  /results           – list persisted session result files

Safety: one round at a time (non-blocking lock), fail-closed free-RAM gate
before any training (ctypes, no extra dependencies), torch limited to 2
threads so the laptop stays usable.
"""

from __future__ import annotations

import ctypes
import json
import pathlib
import threading
import time
from typing import Optional

import numpy as np
import torch
import uvicorn
import logging
from fastapi import FastAPI, Request, BackgroundTasks, Depends, HTTPException
# (Removed duplicated API key security block)

import uuid
try:
    from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
    ENABLE_METRICS = True
    REQUEST_COUNT = Counter(
        "limen_requests_total",
        "Total number of HTTP requests",
        ["method", "endpoint", "http_status"],
    )
    REQUEST_LATENCY = Histogram(
        "limen_request_duration_seconds",
        "Histogram of request processing time",
        ["method", "endpoint"],
    )
except ImportError:
    ENABLE_METRICS = False
    REQUEST_COUNT = None
    REQUEST_LATENCY = None
    generate_latest = None
    CONTENT_TYPE_LATEST = "text/plain"
from fastapi.middleware.cors import CORSMiddleware
import logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s in %(module)s: %(message)s')
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import aggregators, client as client_mod, dataset, model as model_mod
from backend import validation as val_mod
from backend.partitioning import dirichlet_partition
from backend.clustering import extract_client_profiles, select_clients_hybrid_clustering
from backend.privacy import clip_and_add_dp_noise, apply_secure_aggregation
from backend.explainability import compute_causal_feature_attribution, compute_counterfactual_intervention
from backend.blockchain import TrustLedger

torch.set_num_threads(2)

BASE_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MIN_FREE_MIB = 1024  # fail-closed floor before any training starts

app = FastAPI()

# -------------------------------------------------
# CORS middleware (allow all origins for dev)
# -------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------
# Request instrumentation middleware
# -------------------------------------------------
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    if not ENABLE_METRICS or REQUEST_LATENCY is None or REQUEST_COUNT is None:
        return await call_next(request)
    method = request.method
    endpoint = request.url.path
    with REQUEST_LATENCY.labels(method=method, endpoint=endpoint).time():
        response = await call_next(request)
    status_code = str(response.status_code)
    REQUEST_COUNT.labels(method=method, endpoint=endpoint, http_status=status_code).inc()
    return response

# -------------------------------------------------
# Global exception handler
# -------------------------------------------------
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logging.exception("Unhandled exception")
    return JSONResponse(status_code=500, content={"error": "internal_server_error", "detail": str(exc)})

# -------------------------------------------------
# Metrics endpoint
# -------------------------------------------------
@app.get("/metrics")
async def metrics():
    if not ENABLE_METRICS or generate_latest is None:
        return Response(content="Metrics disabled (prometheus_client not available)\n", media_type="text/plain")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Background training worker
def _run_training_job(job_id: str, split: bool, epochs: int, batch_size: int, lr: float, target: str):
    try:
        free = _free_mib()
        if free < MIN_FREE_MIB:
            _TRAIN_JOBS[job_id] = {"status": "failed", "error": f"Insufficient free RAM: {free:.0f} MiB < {MIN_FREE_MIB} MiB"}
            return
        if split:
            train_df, _ = dataset.load_full_dataset(train_test_split=True, target=target)
        else:
            train_df, _ = dataset.load_full_dataset(target=target)
        num_features = train_df.shape[1] - 1
        num_classes = int(train_df["label"].nunique())
        net = model_mod.create_model(num_features=num_features, num_classes=num_classes)
        _, metrics = client_mod.train_local_model(
            model=net,
            train_df=train_df,
            label_col="label",
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        _TRAIN_JOBS[job_id] = {"status": "completed", "metrics": metrics}
    except Exception as exc:
        logging.exception("Training job failed")
        _TRAIN_JOBS[job_id] = {"status": "failed", "error": str(exc)}
_SESSION: dict = {}
_TRAIN_JOBS: dict = {}
_TRAIN_JOBS_LOCK = threading.Lock()
_ROUND_LOCK = threading.Lock()
_TRUST_LEDGER = TrustLedger()


# ---------------------------------------------------------------------------
# Memory gate (fail-closed)
# ---------------------------------------------------------------------------

class _MEMORYSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _free_mib() -> float:
    ms = _MEMORYSTATUS()
    ms.dwLength = ctypes.sizeof(_MEMORYSTATUS)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    if not ok:
        raise RuntimeError("GlobalMemoryStatusEx failed; cannot measure free RAM")
    return ms.ullAvailPhys / (1024 ** 2)


# ---------------------------------------------------------------------------
# Basic routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/health", response_model=dict)
async def health_check():
    return {"status": "ok", "application": "LIMEN"}


@app.get("/dataset/status", response_model=dict)
def dataset_status(split: bool = False, target: str = "label"):
    try:
        arrays = dataset.get_arrays(target)
        counts = np.bincount(arrays["y_train"],
                             minlength=len(arrays["class_names"])).tolist()
        summary = {"rows": int(len(arrays["y_train"])),
                   "columns": int(arrays["feature_dim"]),
                   "class_names": arrays["class_names"],
                   "label_counts": dict(zip(arrays["class_names"], counts))}
        if split:
            test_counts = np.bincount(arrays["y_test"],
                                      minlength=len(arrays["class_names"])).tolist()
            return {"train": summary,
                    "test": {"rows": int(len(arrays["y_test"])),
                             "columns": int(arrays["feature_dim"]),
                             "label_counts": dict(zip(arrays["class_names"], test_counts))}}
        return {"full": summary}
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/train", response_model=dict)
def train_endpoint(split: bool = False, epochs: int = 5, batch_size: int = 256,
                   lr: float = 1e-3, target: str = "label", model_type: str = "transformer"):
    try:
        free = _free_mib()
        if free < MIN_FREE_MIB:
            return {"error": f"insufficient free RAM: {free:.0f} MiB < {MIN_FREE_MIB} MiB "
                             f"required; training not started (fail-closed)"}
        if split:
            train_df, _ = dataset.load_full_dataset(train_test_split=True, target=target)
        else:
            train_df, _ = dataset.load_full_dataset(target=target)
        num_features = train_df.shape[1] - 1
        num_classes = int(train_df["label"].nunique())
        net = model_mod.create_model(num_features=num_features, num_classes=num_classes, model_type=model_type)
        _, metrics = client_mod.train_local_model(
            model=net, train_df=train_df, label_col="label",
            epochs=epochs, batch_size=batch_size, lr=lr)
        return {"status": "training_complete", "model_type": model_type, "metrics": metrics}
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Federated session
# ---------------------------------------------------------------------------

class RoundRequest(BaseModel):
    num_clients: int = Field(5, ge=3, le=20)
    clients_per_round: Optional[int] = Field(None, ge=2, le=20)
    client_selection: str = "clustering"  # "clustering", "all", or "random"
    enable_dp: bool = False
    dp_clip_norm: float = Field(1.0, gt=0)
    dp_noise_multiplier: float = Field(0.01, ge=0)
    enable_secagg: bool = False
    epochs: int = Field(1, ge=1, le=10)
    batch_size: int = Field(256, ge=16, le=4096)
    lr: float = Field(1e-3, gt=0)
    model_type: str = "transformer"
    aggregation_method: str = "limen"
    rounds: int = Field(1, ge=1, le=50)
    alpha: float = Field(0.5, gt=0)
    seed: int = 42
    target: str = "label"
    sample_cap: int = Field(4096, ge=128, le=65536)
    num_malicious: int = Field(1, ge=0, le=5)
    trim_ratio: float = Field(0.2, ge=0, lt=0.5)
    tau_factor: float = Field(0.5, gt=0, le=1)
    rho: float = Field(1.5, gt=0)
    fedprox_mu: float = Field(0.01, ge=0)


def _session_key(req: RoundRequest) -> tuple:
    return (req.target, req.alpha, req.seed, req.num_clients, req.model_type)


def _build_session(req: RoundRequest) -> dict:
    arrays = dataset.get_arrays(req.target)
    parts = dirichlet_partition(arrays["y_train"], req.num_clients, req.alpha, req.seed)
    torch.manual_seed(req.seed)
    net = model_mod.create_model(num_features=arrays["feature_dim"],
                                 num_classes=len(arrays["class_names"]),
                                 model_type=req.model_type)
    session_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return {
        "id": session_id, "key": _session_key(req), "arrays": arrays,
        "parts": parts, "sizes": [len(p) for p in parts],
        "global_state": net.state_dict(), "round": 0, "history": [],
        "val_loader": val_mod.get_validation_loader(target=req.target),
        "result_path": str(RESULTS_DIR / f"session_{session_id}.json"),
        "config": req.model_dump(),
        "model_type": req.model_type,
    }


def _persist_session(sess: dict) -> None:
    payload = {"session_id": sess["id"], "config": sess["config"],
               "rounds_completed": sess["round"], "partition_sizes": sess["sizes"],
               "class_names": sess["arrays"]["class_names"],
               "history": sess["history"]}
    tmp = sess["result_path"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, allow_nan=False)
    pathlib.Path(tmp).replace(sess["result_path"])


@torch.no_grad()
def _evaluate_global(state: dict, arrays: dict, model_type: str = "transformer") -> dict:
    net = model_mod.create_model(num_features=arrays["feature_dim"],
                                 num_classes=len(arrays["class_names"]),
                                 model_type=model_type)
    net.load_state_dict(state)
    net.eval()
    X, y = arrays["X_test"], arrays["y_test"]
    preds = np.empty(len(X), dtype=np.int64)
    loss_sum = 0.0
    for start in range(0, len(X), 8192):
        xb = torch.from_numpy(X[start:start + 8192]).unsqueeze(1)
        yb = torch.from_numpy(y[start:start + 8192])
        logits, _ = net(xb)
        loss_sum += torch.nn.functional.cross_entropy(
            logits, yb, reduction="sum").item()
        preds[start:start + 8192] = logits.argmax(dim=1).numpy()
    from sklearn.metrics import f1_score
    n_classes = len(arrays["class_names"])
    per_class = {}
    for c, name in enumerate(arrays["class_names"]):
        mask = y == c
        per_class[name] = float((preds[mask] == c).mean()) if mask.any() else None
    return {"loss": loss_sum / len(X), "accuracy": float((preds == y).mean()),
            "macro_f1": float(f1_score(y, preds, average="macro",
                                       labels=list(range(n_classes)), zero_division=0)),
            "per_class_recall": per_class}


@app.post("/federated-round", response_model=dict)
def federated_round(req: RoundRequest):
    if req.aggregation_method not in ("limen", "fedavg", "fedprox", "krum", "trimmed"):
        return {"error": f"unknown aggregation method: {req.aggregation_method}"}
    if not _ROUND_LOCK.acquire(blocking=False):
        return {"error": "a federated round is already running; one worker only"}
    try:
        free = _free_mib()
        if free < MIN_FREE_MIB:
            return {"error": f"insufficient free RAM: {free:.0f} MiB < {MIN_FREE_MIB} MiB "
                             f"required; round not started (fail-closed)"}
        global _SESSION
        if not _SESSION or _SESSION["key"] != _session_key(req):
            _SESSION = _build_session(req)
        sess = _SESSION
        arrays = sess["arrays"]
        n_classes = len(arrays["class_names"])
        client_metrics, weights, limen_info = [], None, None

        for _ in range(req.rounds):
            rnd = sess["round"] + 1
            state_dicts = []
            client_metrics = []
            prox_mu = req.fedprox_mu if req.aggregation_method == "fedprox" else 0.0

            # 1. Client selection (clustering-guided, random, or all)
            k_select = req.clients_per_round if req.clients_per_round and req.clients_per_round < req.num_clients else req.num_clients
            if req.client_selection == "clustering" and k_select < req.num_clients:
                profs = extract_client_profiles(arrays["y_train"], sess["parts"], n_classes)
                chosen_clients, cluster_info = select_clients_hybrid_clustering(
                    profs, num_to_select=k_select, seed=req.seed + rnd * 10
                )
            elif req.client_selection == "random" and k_select < req.num_clients:
                rng_sel = np.random.default_rng(req.seed + rnd * 10)
                chosen_clients = sorted(rng_sel.choice(req.num_clients, size=k_select, replace=False).tolist())
                cluster_info = None
            else:
                chosen_clients = list(range(req.num_clients))
                cluster_info = None

            # 2. Local client training
            for i in chosen_clients:
                net = model_mod.create_model(num_features=arrays["feature_dim"],
                                             num_classes=n_classes,
                                             model_type=req.model_type)
                net.load_state_dict(sess["global_state"])
                sd, m = client_mod.train_local_arrays(
                    net, arrays["X_train"], arrays["y_train"], sess["parts"][i],
                    epochs=req.epochs, batch_size=req.batch_size, lr=req.lr,
                    prox_mu=prox_mu, sample_cap=req.sample_cap,
                    seed=req.seed * 1_000_003 + rnd * 100 + i)

                # 3. Optional Differential Privacy
                if req.enable_dp:
                    sd = clip_and_add_dp_noise(
                        sd,
                        global_state_dict=sess["global_state"],
                        clip_norm=req.dp_clip_norm,
                        noise_multiplier=req.dp_noise_multiplier,
                        seed=req.seed + rnd * 100 + i,
                    )

                state_dicts.append(sd)
                client_metrics.append({"client": i, "loss": m["final_loss"],
                                       "accuracy": m["final_accuracy"],
                                       "n_samples": m["n_samples"]})

            # 4. Optional Secure Aggregation
            if req.enable_secagg:
                state_dicts = apply_secure_aggregation(state_dicts)

            participating_sizes = [sess["sizes"][i] for i in chosen_clients]

            if req.aggregation_method == "limen":
                agg_state, limen_info = aggregators.limen_aggregation_with_info(
                    state_dicts, sess["val_loader"],
                    lambda num_features, num_classes: model_mod.create_model(
                        num_features, num_classes, model_type=req.model_type
                    ),
                    num_features=arrays["feature_dim"], num_classes=n_classes,
                    tau_factor=req.tau_factor, rho=req.rho, sizes=participating_sizes)
                weights = limen_info["weights"]
            elif req.aggregation_method == "krum":
                agg_state = aggregators.krum(state_dicts, num_malicious=req.num_malicious)
            elif req.aggregation_method == "trimmed":
                agg_state = aggregators.trimmed_mean(state_dicts, trim_ratio=req.trim_ratio)
            else:
                agg_state = aggregators.fed_average(state_dicts, sizes=participating_sizes)
                s = np.asarray(participating_sizes, dtype=np.float64)
                weights = (s / s.sum()).tolist()

            sess["global_state"] = agg_state
            sess["round"] = rnd
            global_metrics = _evaluate_global(agg_state, arrays, model_type=req.model_type)
            entry = {"round": rnd, "aggregation": req.aggregation_method,
                     "client_metrics": client_metrics, "global_metrics": global_metrics,
                     "weights": weights, "chosen_clients": chosen_clients}
            if cluster_info is not None:
                entry["cluster_info"] = cluster_info
            if limen_info is not None:
                entry["limen"] = {k: limen_info[k] for k in
                                  ("tau", "slacks", "fedavg_damage", "projection_scales",
                                   "solver_success")}
            sess["history"].append(entry)
            _persist_session(sess)

            # Record round into tamper-evident trust ledger
            _TRUST_LEDGER.record_round(
                round_number=rnd,
                aggregation_method=req.aggregation_method,
                model_type=req.model_type,
                participating_clients=chosen_clients,
                client_state_dicts=state_dicts,
                global_state_dict=agg_state,
                global_metrics=global_metrics,
                limen_certificate=entry.get("limen", None),
            )

        resp = {"aggregation": req.aggregation_method, "session_id": sess["id"],
                "round": sess["round"], "client_metrics": client_metrics,
                "global_metrics": global_metrics, "weights": weights,
                "partition_sizes": sess["sizes"],
                "class_names": arrays["class_names"],
                "result_file": pathlib.Path(sess["result_path"]).name}
        if limen_info is not None:
            resp["limen"] = entry["limen"]
        return resp
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        _ROUND_LOCK.release()


@app.post("/session/reset", response_model=dict)
def session_reset():
    global _SESSION
    if not _ROUND_LOCK.acquire(blocking=False):
        return {"error": "a federated round is running; try again when it finishes"}
    try:
        _SESSION = {}
        return {"status": "reset"}
    finally:
        _ROUND_LOCK.release()


@app.get("/session/status", response_model=dict)
def session_status():
    if not _SESSION:
        return {"active": False}
    sess = _SESSION
    return {"active": True, "session_id": sess["id"], "round": sess["round"],
            "config": sess["config"], "partition_sizes": sess["sizes"],
            "result_file": pathlib.Path(sess["result_path"]).name}


@app.get("/explain", response_model=dict)
def explain_model():
    """Generates causal feature attribution metrics on the active global model."""
    if not _SESSION or "global_state" not in _SESSION:
        return {"error": "no active federated session; run a federated round first"}
    try:
        sess = _SESSION
        arrays = sess["arrays"]
        net = model_mod.create_model(
            num_features=arrays["feature_dim"],
            num_classes=len(arrays["class_names"]),
            model_type=sess.get("model_type", "transformer"),
        )
        net.load_state_dict(sess["global_state"])
        feature_names = arrays.get("feature_names", None)
        attribution = compute_causal_feature_attribution(
            net, arrays["X_test"], arrays["y_test"],
            feature_names=feature_names, num_samples=512
        )
        return {"status": "success", "session_id": sess["id"], "round": sess["round"], **attribution}
    except Exception as exc:
        return {"error": str(exc)}


@app.get("/results", response_model=dict)
def list_results():
    files = sorted(p.name for p in RESULTS_DIR.glob("session_*.json"))
    return {"results": files}


class PredictRequest(BaseModel):
    features: Optional[List[float]] = None
    use_random_test_sample: bool = True
    target: str = "label"


@app.post("/predict", response_model=dict)
def predict_flow(req: PredictRequest):
    """Real-time live inference on IoT traffic flow."""
    try:
        arrays = dataset.get_arrays(req.target)
        n_features = int(arrays["feature_dim"])
        class_names = arrays["class_names"]

        if req.use_random_test_sample or req.features is None:
            idx = int(np.random.randint(0, len(arrays["X_test"])))
            flow_features = arrays["X_test"][idx].tolist()
            true_label = class_names[int(arrays["y_test"][idx])]
        else:
            flow_features = req.features
            true_label = None

        model_type = _SESSION.get("model_type", "transformer") if _SESSION else "transformer"
        net = model_mod.create_model(num_features=n_features, num_classes=len(class_names), model_type=model_type)

        if _SESSION and "global_state" in _SESSION:
            net.load_state_dict(_SESSION["global_state"])

        net.eval()
        t0 = time.time()
        x_tensor = torch.tensor([flow_features], dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            logits, embedding = net(x_tensor)
            probs = torch.softmax(logits, dim=1)[0].numpy()
            pred_idx = int(np.argmax(probs))
            predicted_class = class_names[pred_idx]
            confidence = float(probs[pred_idx])
        latency_ms = (time.time() - t0) * 1000

        prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        return {
            "status": "success",
            "predicted_class": predicted_class,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 2),
            "true_label": true_label,
            "is_anomaly": (predicted_class.lower() not in ("normal", "benign", "0")),
            "class_probabilities": prob_dict,
            "model_type": model_type,
            "features_used": flow_features[:8],  # preview top 8 features
        }
    except Exception as exc:
        return {"error": str(exc)}


@app.get("/ledger", response_model=dict)
def get_trust_ledger():
    """Returns the tamper-evident blockchain trust ledger and verifies chain integrity."""
    is_valid, error = _TRUST_LEDGER.verify_integrity()
    return {
        "status": "valid" if is_valid else "tampered",
        "chain_length": len(_TRUST_LEDGER.chain),
        "integrity_verified": is_valid,
        "verification_error": error,
        "blocks": _TRUST_LEDGER.to_list(),
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)

# Rate limiting (slowapi)
try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, lambda request, exc: JSONResponse(status_code=429, content={"error": "rate_limited", "detail": str(exc)}))
except ImportError:
    logging.warning("slowapi not installed – rate limiting disabled")
