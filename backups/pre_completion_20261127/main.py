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

# -------------------------------------------------------------------
# Basic routes
# -------------------------------------------------------------------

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

# -------------------------------------------------------------------
# Dataset status endpoint (kept unchanged)
# -------------------------------------------------------------------

from backend import dataset, model as model_mod, client as client_mod, validation as val_mod

@app.get("/dataset/status", response_model=dict)
async def dataset_status(split: bool = False):
    """Return a quick summary of the loaded UNSW‑NB15 dataset.

    Parameters
    ----------
    split: bool, optional
        If True the dataset is loaded with a stratified train‑test split and
        the summary of both splits is returned. When False only the full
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

# -------------------------------------------------------------------
# Training endpoint (uses existing client utilities)
# -------------------------------------------------------------------

@app.post("/train", response_model=dict)
async def train_endpoint(
    split: bool = False,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
):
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

# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
