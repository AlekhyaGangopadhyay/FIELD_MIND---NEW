"""Optional local inference. Only score complete, measured feature vectors."""
import json
import logging
import sys
from pathlib import Path

GAS = Path(__file__).resolve().parents[1] / "gas_sensors"
REGISTRY = json.loads((GAS / "models/model_registry.json").read_text(encoding="utf8"))
GASES = ("Methane", "CO", "CO2", "H2", "H2S", "NH3", "LPG", "CNG")
MULTI = ("MQ4_CH4_ppm", "MQ7_CO_ppm", "MG811_CO2_ppm", "H2_ppm", "MQ136_H2S_ppm",
         "MQ135_NH3_ppm", "MQ2_LPG_ppm", "CNG_ppm")
FEATURES = {
    **{"severity_" + gas: (key,) for gas, key in zip(("ch4", "co", "co2", "h2", "h2s"), MULTI)},
    "multi_gas_detector": MULTI,
    "co2_hazard": ("MG811_CO2_ppm",),
    "nh3_hazard": ("MQ135_NH3_ppm",),
    "smoke_env_hazard": ("PM25_Dust_ugm3", "temp", "humidity"),
    "mine_baseline_iforest": tuple(REGISTRY["mine_baseline_iforest"]["features"]),
    "mq4_gas_classification": tuple(REGISTRY["mq4_gas_classification"]["features"]),
}
FEATURES["part1_warmup"] = FEATURES["mine_baseline_iforest"]


def artifact(name):
    info = REGISTRY[name]
    filename = info.get("file") or info["model_path"].replace(chr(92), "/").split("/")[-1]
    return GAS / "models" / filename


class GasModels:
    def __init__(self, outputs):
        import joblib
        import numpy as np
        import torch

        self.outputs = outputs
        self.np = np
        sys.path.insert(0, str(GAS))
        torch.set_num_threads(1)
        self.models = {}
        self.unavailable = []
        for name in FEATURES:
            try:
                model = joblib.load(artifact(name))
                self.models[name] = model["model"] if isinstance(model, dict) else model
            except Exception:
                logging.exception("Cannot load %s", name)
                self.unavailable.append(name)

    def predict(self, readings):
        result, failed = {}, list(self.unavailable)
        for name, model in self.models.items():
            features = FEATURES[name]
            if not all(type(readings.get(key)) in (int, float) for key in features):
                continue
            try:
                vector = self.np.array([[readings[k] for k in features]], dtype=float)
                if not self.np.isfinite(vector).all():
                    raise ValueError("Non-finite feature")
                if hasattr(model, "feature_names_in_"):
                    if tuple(model.feature_names_in_) != features:
                        raise ValueError("Serialized feature order differs from the registry")
                prediction = model.predict(vector)[0]
                if name == "multi_gas_detector":
                    probs = model.predict_proba(vector)[0]
                    if not self.np.isfinite(probs).all() or not self.np.isfinite(prediction).all():
                        raise ValueError("Non-finite multigas output")
                    for gas, flag, prob in zip(GASES, prediction, probs, strict=True):
                        result["multigas_" + gas] = int(flag)
                        result[gas + "_prob"] = float(prob)
                elif name == "mine_baseline_iforest":
                    result[self.outputs[name]] = int(prediction == -1)
                else:
                    result[self.outputs[name]] = int(prediction)
            except Exception:
                logging.exception("Cannot score %s", name)
                failed.append(name)
        return result, failed
