"""
Loader & engine inferensi terkalibrasi (CPU-friendly, lazy-import) untuk 3 model proyek:
  1. Model 1 — Baseline: Logistic Regression Tuned (logreg_baseline.joblib)
  2. Model 2 — Advanced: XGBoost Classifier (xgboost_best.json / xgboost_fold_1..5.json)
  3. Model 3 — Deep Learning: TabularResMLP 4-Layer PyTorch (dl_spatial_bag_5fold.pt / dl_best_single.pt)

PyTorch & XGBoost di-import secara lazy saat file modelnya ditemukan agar UI Streamlit
langsung tampil instan tanpa layar kosong saat startup.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np


def _safe_joblib_load(path: Path) -> Any:
    """Memuat file joblib dengan shim kompatibilitas numpy._core untuk NumPy 1.x."""
    if "numpy._core" not in sys.modules:
        try:
            import numpy._core  # noqa: F401
        except ModuleNotFoundError:
            import numpy.core as _np_core
            sys.modules["numpy._core"] = _np_core
            if hasattr(_np_core, "multiarray"):
                sys.modules["numpy._core.multiarray"] = _np_core.multiarray
            if hasattr(_np_core, "_multiarray_umath"):
                sys.modules["numpy._core._multiarray_umath"] = _np_core._multiarray_umath
    return joblib.load(path)


# ==============================================================================
# BUILDER ARSITEKTUR PYTORCH (LAZY IMPORT — IDENTIK NOTEBOOK 04)
# ==============================================================================
def _build_torch_model(cfg: dict, input_dim: int, prior_prob: float):
    import torch
    import torch.nn as nn

    class GaussianFeatureNoise(nn.Module):
        def __init__(self, std: float = 0.0):
            super().__init__()
            self.std = float(std)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training and self.std > 0.0:
                return x + torch.randn_like(x) * self.std
            return x

    def make_activation(name: str) -> nn.Module:
        name = name.lower()
        if name == "relu":
            return nn.ReLU(inplace=True)
        if name == "silu":
            return nn.SiLU(inplace=True)
        if name == "gelu":
            return nn.GELU()
        raise ValueError(f"Aktivasi tidak dikenali: {name}")

    class TabularMLP(nn.Module):
        def __init__(
            self,
            input_dim: int,
            hidden_dims=(128, 64, 32),
            dropout: float = 0.30,
            activation: str = "relu",
            use_batchnorm: bool = True,
            input_noise: float = 0.0,
        ):
            super().__init__()
            self.input_noise = GaussianFeatureNoise(input_noise)
            blocks = []
            in_dim = input_dim
            for h_dim in hidden_dims:
                layers = [nn.Linear(in_dim, h_dim)]
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(h_dim))
                layers.append(make_activation(activation))
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                blocks.append(nn.Sequential(*layers))
                in_dim = h_dim
            self.hidden_blocks = nn.ModuleList(blocks)
            self.output_layer = nn.Linear(in_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_noise(x)
            for blk in self.hidden_blocks:
                h = blk(h)
            return self.output_layer(h).squeeze(-1)

    class PreActResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.35, activation: str = "silu"):
            super().__init__()
            self.block = nn.Sequential(
                nn.BatchNorm1d(dim),
                make_activation(activation),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.BatchNorm1d(dim),
                make_activation(activation),
                nn.Dropout(dropout * 0.6),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    class TabularResMLP(nn.Module):
        def __init__(
            self,
            input_dim: int,
            stem_dim: int = 256,
            bottleneck_dim: int = 64,
            n_res_blocks: int = 1,
            dropout: float = 0.35,
            activation: str = "silu",
            input_noise: float = 0.05,
        ):
            super().__init__()
            self.input_noise = GaussianFeatureNoise(input_noise)
            self.stem = nn.Linear(input_dim, stem_dim)
            self.res_blocks = nn.ModuleList(
                [PreActResBlock(stem_dim, dropout=dropout, activation=activation) for _ in range(n_res_blocks)]
            )
            self.head = nn.Sequential(
                nn.BatchNorm1d(stem_dim),
                make_activation(activation),
                nn.Dropout(dropout * 0.7),
                nn.Linear(stem_dim, bottleneck_dim),
                nn.BatchNorm1d(bottleneck_dim),
                make_activation(activation),
                nn.Dropout(dropout * 0.5),
            )
            self.output_layer = nn.Linear(bottleneck_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(self.input_noise(x))
            for rb in self.res_blocks:
                h = rb(h)
            return self.output_layer(self.head(h)).squeeze(-1)

    if cfg["arch"] == "mlp":
        return TabularMLP(
            input_dim=input_dim,
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
            activation=cfg["activation"],
            use_batchnorm=cfg.get("use_batchnorm", True),
            input_noise=cfg.get("input_noise", 0.0),
        )
    if cfg["arch"] == "resmlp":
        return TabularResMLP(
            input_dim=input_dim,
            stem_dim=cfg.get("stem_dim", 256),
            bottleneck_dim=cfg.get("bottleneck_dim", 64),
            n_res_blocks=cfg.get("n_res_blocks", 1),
            dropout=cfg["dropout"],
            activation=cfg["activation"],
            input_noise=cfg.get("input_noise", 0.05),
        )
    raise ValueError(f"Arsitektur tidak dikenali: {cfg['arch']}")


# ==============================================================================
# KALIBRASI PROBABILITAS & KEBIJAKAN RISIKO SDG 15
# ==============================================================================
def sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -50.0, 50.0)))


def calibrate_spw(proba: np.ndarray, spw: float) -> np.ndarray:
    if spw <= 1.0:
        return np.asarray(proba, dtype=np.float64)
    p = np.clip(np.asarray(proba, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return sigmoid_np(np.log(p / (1.0 - p)) - math.log(float(spw)))


def calibrate_dl_logits(logits: np.ndarray, cfg: dict, platt_dict: Optional[dict] = None) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if platt_dict is not None:
        coef = float(np.asarray(platt_dict["coef"]).ravel()[0])
        intercept = float(np.asarray(platt_dict["intercept"]).ravel()[0])
        return sigmoid_np(logits * coef + intercept)
    pw = float(cfg.get("pos_weight", 1.0)) if cfg.get("loss_type", "bce") == "bce" else 1.0
    return sigmoid_np(logits - math.log(pw)) if pw > 1.0 else sigmoid_np(logits)


def resolve_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


class ModelHub:
    """Mengelola pemuatan preprocessor dan ketiga model secara otomatis pada CPU."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.artifact_dir = repo_root / "artifacts"
        self.report_dir = repo_root / "reports"

        self.prep_bundle: Optional[Dict[str, Any]] = None
        self.prep_path: Optional[Path] = None
        self.models: Dict[str, Dict[str, Any]] = {}
        self.load_errors: Dict[str, str] = {}

        self._load_all()

    def _find_artifact(self, filename: str, extra_candidates: Optional[List[Path]] = None) -> Optional[Path]:
        cands = [
            self.artifact_dir / filename,
            self.repo_root / "models" / filename,
        ]
        if extra_candidates:
            cands.extend(extra_candidates)
        return resolve_first_existing(cands)

    def _load_all(self) -> None:
        # 1. Preprocessor & prep_params
        # Prioritas 1: preprocessor_params.json (portabel, 100% bebas error versi pandas/sklearn/numpy)
        prep_json_p = self._find_artifact("preprocessor_params.json")
        if prep_json_p is not None:
            try:
                with open(prep_json_p, "r", encoding="utf-8") as f:
                    bundle = json.load(f)
                if isinstance(bundle, dict) and "scaler_mean" in bundle and "prep_params" in bundle:
                    self.prep_bundle = bundle
                    self.prep_path = prep_json_p
                else:
                    self.load_errors["preprocessor_json"] = (
                        f"{prep_json_p.name} tidak memiliki format portable_preprocessor_v1 yang valid."
                    )
            except Exception as exc:
                self.load_errors["preprocessor_json"] = f"Gagal memuat {prep_json_p.name}: {exc}"

        # Prioritas 2 (fallback): prepared_splits.joblib jika JSON tidak tersedia
        if self.prep_bundle is None:
            self.prep_path = self._find_artifact(
                "prepared_splits.joblib",
                extra_candidates=[
                    self.artifact_dir / "preprocessor.joblib",
                    self.repo_root / "data" / "processed" / "prepared_splits.joblib",
                ],
            )
            if self.prep_path is not None:
                try:
                    bundle = _safe_joblib_load(self.prep_path)
                    if isinstance(bundle, dict) and "preprocessor" in bundle and "prep_params" in bundle:
                        self.prep_bundle = bundle
                    else:
                        self.load_errors["preprocessor"] = (
                            f"{self.prep_path.name} tidak memuat kunci 'preprocessor' & 'prep_params'."
                        )
                except Exception as exc:
                    self.load_errors["preprocessor"] = (
                        f"File prepared_splits.joblib tidak terbaca "
                        f"(kemungkinan perbedaan versi pandas/scikit-learn): {exc}"
                    )

        # 2. Model 3 — Deep Learning (PyTorch di-import hanya jika file .pt tersedia)
        dl_bag_p = self._find_artifact("dl_spatial_bag_5fold.pt")
        dl_sgl_p = self._find_artifact("dl_best_single.pt")
        if dl_bag_p is not None or dl_sgl_p is not None:
            try:
                import torch

                if dl_bag_p is not None:
                    ckpt = torch.load(dl_bag_p, map_location="cpu", weights_only=False)
                    fold_models = []
                    for st in ckpt["fold_states"]:
                        m = _build_torch_model(ckpt["cfg"], ckpt["input_dim"], ckpt["prior_prob"])
                        m.load_state_dict(st)
                        m.eval()
                        fold_models.append(m)
                    self.models["Deep Learning — ResMLP 5-Fold Bag (Terbaik)"] = {
                        "type": "dl_bag",
                        "path": dl_bag_p,
                        "fold_models": fold_models,
                        "fold_platt": ckpt["fold_platt"],
                        "cfg": ckpt["cfg"],
                        "thr_f1": float(ckpt["threshold_f1_oof"]),
                        "thr_recall": {str(k): float(v) for k, v in ckpt["thresholds_recall"].items()},
                        "short_name": "Deep Learning (ResMLP 5-Fold)",
                    }
                elif dl_sgl_p is not None:
                    ckpt = torch.load(dl_sgl_p, map_location="cpu", weights_only=False)
                    m = _build_torch_model(ckpt["cfg"], ckpt["input_dim"], ckpt["prior_prob"])
                    m.load_state_dict(ckpt["state_dict"])
                    m.eval()
                    platt = (
                        {"coef": ckpt["platt_coef"], "intercept": ckpt["platt_intercept"]}
                        if ckpt.get("platt_coef") is not None
                        else None
                    )
                    self.models["Deep Learning — ResMLP Single (Terbaik)"] = {
                        "type": "dl_single",
                        "path": dl_sgl_p,
                        "model": m,
                        "platt": platt,
                        "cfg": ckpt["cfg"],
                        "thr_f1": float(ckpt["threshold_f1_oof"]),
                        "thr_recall": {str(k): float(v) for k, v in ckpt["thresholds_recall"].items()},
                        "short_name": "Deep Learning (ResMLP Single)",
                    }
            except Exception as exc:
                self.load_errors["deep_learning"] = f"Gagal memuat PyTorch model: {exc}"

        # 3. Model 1 — Baseline Logistic Regression
        lr_p = self._find_artifact("logreg_baseline.joblib")
        if lr_p is not None:
            try:
                lr_b = _safe_joblib_load(lr_p)
                if isinstance(lr_b, dict) and "model" in lr_b:
                    self.models["Baseline — Logistic Regression Tuned"] = {
                        "type": "logreg",
                        "path": lr_p,
                        "model": lr_b["model"],
                        "thr_f1": float(lr_b.get("threshold_f1_oof", 0.1550)),
                        "thr_recall": {
                            str(k): float(v)
                            for k, v in lr_b.get(
                                "thresholds_recall", {"0.5": 0.0986, "0.7": 0.0472, "0.8": 0.0285}
                            ).items()
                        },
                        "short_name": "Baseline (LR Tuned)",
                    }
            except Exception as exc:
                self.load_errors["logreg"] = str(exc)

        # 4. Model 2 — Advanced XGBoost (di-import hanya jika file .json model tersedia)
        fold_paths = [self._find_artifact(f"xgboost_fold_{i}.json") for i in range(1, 6)]
        xgb_p = self._find_artifact("xgboost_best.json")
        if all(p is not None for p in fold_paths) or xgb_p is not None:
            try:
                import xgboost as xgb

                xgb_meta_p = resolve_first_existing([
                    self.artifact_dir / "best_params_colab.json",
                    self.report_dir / "xgboost_cv" / "best_params_colab.json",
                ])
                xgb_meta = json.load(open(xgb_meta_p)) if xgb_meta_p else {
                    "params": {"scale_pos_weight": 5.0},
                    "threshold_f1_oof": 0.1477,
                    "thresholds_recall": {"0.5": 0.0906, "0.7": 0.0383, "0.8": 0.0215},
                }
                spw = float(xgb_meta.get("params", {}).get("scale_pos_weight", 5.0))
                thr_f1 = float(xgb_meta.get("threshold_f1_oof", 0.1477))
                thr_rec = {
                    str(k): float(v)
                    for k, v in xgb_meta.get(
                        "thresholds_recall", {"0.5": 0.0906, "0.7": 0.0383, "0.8": 0.0215}
                    ).items()
                }

                if all(p is not None for p in fold_paths):
                    fms = []
                    for p in fold_paths:
                        fm = xgb.XGBClassifier()
                        fm.load_model(str(p))
                        fms.append(fm)
                    self.models["Advanced — XGBoost 5-Fold Spatial Bag"] = {
                        "type": "xgb_bag",
                        "path": fold_paths[0],
                        "fold_models": fms,
                        "spw": spw,
                        "thr_f1": thr_f1,
                        "thr_recall": thr_rec,
                        "short_name": "Advanced (XGBoost 5-Fold)",
                    }
                elif xgb_p is not None:
                    xm = xgb.XGBClassifier()
                    xm.load_model(str(xgb_p))
                    self.models["Advanced — XGBoost Tuned Single"] = {
                        "type": "xgb_single",
                        "path": xgb_p,
                        "model": xm,
                        "spw": spw,
                        "thr_f1": thr_f1,
                        "thr_recall": thr_rec,
                        "short_name": "Advanced (XGBoost Single)",
                    }
            except Exception as exc:
                self.load_errors["xgboost"] = str(exc)

    def is_ready(self) -> bool:
        return self.prep_bundle is not None and len(self.models) > 0

    def predict_proba(self, model_key: str, X_ready: np.ndarray) -> np.ndarray:
        info = self.models[model_key]
        mtype = info["type"]

        if mtype == "logreg":
            return info["model"].predict_proba(X_ready)[:, 1].astype(np.float64)

        if mtype == "xgb_single":
            return calibrate_spw(info["model"].predict_proba(X_ready)[:, 1], info["spw"])

        if mtype == "xgb_bag":
            probs = [calibrate_spw(fm.predict_proba(X_ready)[:, 1], info["spw"]) for fm in info["fold_models"]]
            return np.mean(probs, axis=0)

        if mtype in ("dl_single", "dl_bag"):
            import torch

            xb = torch.from_numpy(X_ready)
            if mtype == "dl_single":
                with torch.no_grad():
                    logits = info["model"](xb).numpy()
                return calibrate_dl_logits(logits, info["cfg"], platt_dict=info["platt"])

            probs = []
            with torch.no_grad():
                for fm, pm in zip(info["fold_models"], info["fold_platt"]):
                    logits = fm(xb).numpy()
                    probs.append(calibrate_dl_logits(logits, info["cfg"], platt_dict=pm))
            return np.mean(probs, axis=0)

        raise ValueError(f"Tipe model tidak dikenali: {mtype}")

    def get_thresholds(self, model_key: str, policy_mode: str) -> Tuple[float, float]:
        """Mengembalikan (thr_high, thr_med) berdasarkan kebijakan operasional yang dipilih."""
        info = self.models[model_key]
        thr_f1 = info["thr_f1"]
        thr_70 = info["thr_recall"].get("0.7", thr_f1 * 0.35)
        thr_80 = info["thr_recall"].get("0.8", thr_f1 * 0.18)

        if "70%" in policy_mode:
            return thr_70, thr_80
        if "80%" in policy_mode:
            return thr_80, max(thr_80 * 0.5, 0.01)
        return thr_f1, thr_80


def assign_risk_category(proba: float, thr_high: float, thr_med: float) -> Tuple[str, str, str]:
    """Mengembalikan (level, hex_color, rekomendasi_sdg15)."""
    if proba >= thr_high:
        return (
            "TINGGI",
            "#d62728",
            "Prioritas utama patroli pencegahan, verifikasi batas lahan lapangan, dan intervensi restorasi/sekat kanal (SDG 15.1 & 15.2).",
        )
    if proba >= thr_med:
        return (
            "SEDANG",
            "#ff7f0e",
            "Masuk daftar pengawasan dini (*early-warning*): pantau citra satelit berkala 3–6 bulan dan koordinasi pendampingan kelompok tani lokal.",
        )
    return (
        "RENDAH",
        "#2ca02c",
        "Risiko konversi sawit rendah; cukup pemantauan rutin suksesi vegetasi alami pasca-kebakaran.",
    )
