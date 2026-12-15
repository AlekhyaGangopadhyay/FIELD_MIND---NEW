import os
import sys
import warnings
import joblib
import pandas as pd
import numpy as np

# Ensure gas_sensors and root directories are in sys.path
workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)
gas_sensors_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "gas_sensors"))
if gas_sensors_dir not in sys.path:
    sys.path.insert(0, gas_sensors_dir)

try:
    import dl_wrappers
except ImportError:
    pass

from vibration.structural_monitor import SW420VibrationMonitor, UltrasonicDisplacementModel

# Suppress scikit-learn feature name validation UserWarnings
warnings.simplefilter("ignore", category=UserWarning)

class Tier1Monitor:
    """
    Tier 1 continuous monitoring wrapper.
    Loads and runs all pre-trained scikit-learn models across Gas, Env, Vibration, and Ultrasonic domains.
    Implements robust fallbacks for missing keys/shapes to ensure zero runtime crashes.
    """
    def __init__(self, root_dir, *, load_gas=True):
        self.root_dir = root_dir
        self.models = {}
        self.vibration_monitor = SW420VibrationMonitor()
        self.displacement_model = UltrasonicDisplacementModel()
        self.load_all_models(load_gas=load_gas)
        
    def load_all_models(self, *, load_gas=True):
        """Loads all project models from their serialized joblib locations."""
        print("Loading Tier 1 pre-trained model registry...")
        
        # 1. Gas Models (Production Core Suite)
        gas_dir = os.path.join(self.root_dir, "gas_sensors", "models")
        gas_files = {
            'multi_gas'       : 'multi_gas_detector.joblib',
            'baseline_iforest': 'mine_baseline_iforest.joblib',
            'severity_ch4'    : 'severity_ch4.joblib',
            'severity_co'     : 'severity_co.joblib',
            'severity_co2'    : 'severity_co2.joblib',
            'severity_h2'     : 'severity_h2.joblib',
            'severity_h2s'    : 'severity_h2s.joblib',
            'nh3_hazard'      : 'nh3_hazard.joblib',
            'co2_hazard'      : 'co2_hazard.joblib',
            'smoke_env'       : 'smoke_env_hazard.joblib',
        }
        if load_gas:
            for key, name in gas_files.items():
                path = os.path.join(gas_dir, name)
                self._load_single_model('gas_' + key, path)
            
        # 2. Environmental Models
        env_dir = os.path.join(self.root_dir, "temperature_humidity", "models")
        env_files = {
            'iforest': 'isolation_forest_iot.joblib',
            'occupancy': 'random_forest.joblib'
        }
        for key, name in env_files.items():
            path = os.path.join(env_dir, name)
            self._load_single_model('env_' + key, path)
            
        # 3. Vibration Models
        vib_dir = os.path.join(self.root_dir, "vibration", "models")
        vib_files = {
            'classifier': 'best_random_forest_classifier.joblib',
            'regressor': 'best_gradient_boosting_regressor.joblib'
        }
        for key, name in vib_files.items():
            path = os.path.join(vib_dir, name)
            self._load_single_model('vib_' + key, path)
            
        # 4. Ultrasonic Models
        ultra_dir = os.path.join(self.root_dir, "ultrasonic_sensors", "models")
        ultra_files = {
            'ultra_2': 'best_ultrasonic_2.joblib',
            'ultra_4': 'best_ultrasonic_4.joblib',
            'ultra_24': 'best_ultrasonic_24.joblib'
        }
        for key, name in ultra_files.items():
            path = os.path.join(ultra_dir, name)
            self._load_single_model(key, path)
            
    def _load_single_model(self, key, path):
        if os.path.exists(path):
            try:
                loaded = joblib.load(path)
                self.models[key] = loaded
                print(f"  Loaded model: {key:<15} from {os.path.basename(path)}")
            except Exception as e:
                print(f"  Error loading model {key} from {path}: {e}")
        else:
            # Vibration classifier/regressor artifacts are optional: the
            # structural monitor remains available without them.
            if key not in {'vib_classifier', 'vib_regressor'}:
                print(f"  Warning: Model {key:<15} not found at {path}")

    # --- INFERENCE RUNNERS ---

    def evaluate_gas(self, gas_features):
        """
        Evaluates gas concentration inputs across multiple specialized models.
        """
        hazards = {}
        
        # A. Gas Methane (128 features)
        if 'gas_methane' in self.models:
            if isinstance(gas_features, dict) and 'mq4_features' in gas_features:
                X = np.array(gas_features['mq4_features']).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 128:
                X = np.array(gas_features).reshape(1, -1)
            else:
                # Fallback to zero vector if dimension doesn't match
                X = np.zeros((1, 128))
            methane_pred = self.models['gas_methane'].predict(X)[0]
            hazards['methane_hazard'] = int(methane_pred == 1)
            
        # B. Smoke/Fire (36 features)
        if 'gas_smoke_fire' in self.models:
            if isinstance(gas_features, dict) and 'smoke_features' in gas_features:
                X = np.array(gas_features['smoke_features']).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 36:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 36))
            smoke_pred = self.models['gas_smoke_fire'].predict(X)[0]
            hazards['smoke_alarm'] = int(smoke_pred == 1)
            
        # C. LPG/CNG Hazard (2 features: MQ2_LPG_ppm, MQ4_CH4_ppm)
        if 'gas_lpg_cng' in self.models:
            if isinstance(gas_features, dict) and 'MQ2_LPG_ppm' in gas_features:
                X = np.array([gas_features['MQ2_LPG_ppm'], gas_features.get('MQ4_CH4_ppm', 0.0)]).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 2:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 2))
            lpg_pred = self.models['gas_lpg_cng'].predict(X)[0]
            hazards['lpg_hazard'] = int(lpg_pred == 1)
            
        # D. CO/NOx Hazard (3 features: MQ7_CO_ppm, MQ135_NOx_ppm, MQ3_Benzene_ppm)
        if 'gas_co_nox' in self.models:
            if isinstance(gas_features, dict) and 'MQ7_CO_ppm' in gas_features:
                X = np.array([gas_features['MQ7_CO_ppm'], gas_features.get('MQ135_NOx_ppm', 0.0), gas_features.get('MQ3_Benzene_ppm', 0.0)]).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 3:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 3))
            co_pred = self.models['gas_co_nox'].predict(X)[0]
            hazards['co_nox_hazard'] = int(co_pred == 1)
            
        # E. Smoke/Env Hazard (3 features: PM25_Dust_ugm3, Temp_C, Humidity_pct)
        if 'gas_smoke_env' in self.models:
            if isinstance(gas_features, dict) and 'PM25_Dust_ugm3' in gas_features:
                X = np.array([gas_features['PM25_Dust_ugm3'], gas_features.get('Temp_C', 0.0), gas_features.get('Humidity_pct', 0.0)]).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 3:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 3))
            se_pred = self.models['gas_smoke_env'].predict(X)[0]
            hazards['smoke_env_hazard'] = int(se_pred == 1)
            
        # F. Air Quality Regressor (7 features)
        if 'gas_air_quality' in self.models:
            if isinstance(gas_features, dict) and 'air_quality_features' in gas_features:
                X = np.array(gas_features['air_quality_features']).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 7:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 7))
            aq_score = self.models['gas_air_quality'].predict(X)[0]
            hazards['air_quality_score'] = float(aq_score)
            
        # G. NH3 Hazard (1 feature: MQ135_NH3_ppm)
        if 'gas_nh3_hazard' in self.models:
            if isinstance(gas_features, dict) and 'MQ135_NH3_ppm' in gas_features:
                X = np.array([gas_features['MQ135_NH3_ppm']]).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 1:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 1))
            try:
                nh3_pred = self.models['gas_nh3_hazard'].predict(X)[0]
                hazards['nh3_hazard'] = int(nh3_pred == 1)
            except Exception:
                hazards['nh3_hazard'] = 0
            
        # H. CO2 Hazard (1 feature: MG811_CO2_ppm)
        if 'gas_co2_hazard' in self.models:
            if isinstance(gas_features, dict) and 'MG811_CO2_ppm' in gas_features:
                X = np.array([gas_features['MG811_CO2_ppm']]).reshape(1, -1)
            elif not isinstance(gas_features, dict) and len(gas_features) == 1:
                X = np.array(gas_features).reshape(1, -1)
            else:
                X = np.zeros((1, 1))
            try:
                co2_pred = self.models['gas_co2_hazard'].predict(X)[0]
                hazards['co2_hazard'] = int(co2_pred == 1)
            except Exception:
                hazards['co2_hazard'] = 0

        # I. Multi-Gas presence detector (8 features: CH4_ppm, CO_ppm, CO2_ppm, H2_ppm, H2S_ppm, NH3_ppm, LPG_ppm, CNG_ppm)
        if 'gas_multi_gas' in self.models:
            if isinstance(gas_features, dict):
                ch4_val = float(gas_features.get('CH4_ppm', gas_features.get('MQ4_CH4_ppm', 0.0)))
                co_val = float(gas_features.get('CO_ppm', gas_features.get('MQ7_CO_ppm', 0.0)))
                co2_val = float(gas_features.get('CO2_ppm', gas_features.get('MG811_CO2_ppm', 400.0)))
                # LPG is not hydrogen.  Do not manufacture an H2 signal when
                # legacy telemetry does not contain an H2 channel.
                h2_val = float(gas_features.get('H2_ppm', 0.0))
                h2s_val = float(gas_features.get('H2S_ppm', gas_features.get('MQ136_H2S_ppm', 0.0)))
                nh3_val = float(gas_features.get('NH3_ppm', gas_features.get('MQ135_NH3_ppm', 0.0)))
                lpg_val = float(gas_features.get('LPG_ppm', gas_features.get('MQ2_LPG_ppm', 0.0)))
                cng_val = float(gas_features.get('CNG_ppm', 0.0))
                
                X_multigas = np.array([[ch4_val, co_val, co2_val, h2_val, h2s_val, nh3_val, lpg_val, cng_val]])
            elif not isinstance(gas_features, dict) and len(gas_features) == 8:
                X_multigas = np.array(gas_features).reshape(1, -1)
            else:
                X_multigas = np.zeros((1, 8))
                
            try:
                preds = self.models['gas_multi_gas'].predict(X_multigas)[0]
                gas_names = ["Methane", "CO", "CO2", "H2", "H2S", "NH3", "LPG", "CNG"]
                for name, pred in zip(gas_names, preds):
                    hazards[f'multigas_{name}'] = int(pred)
                # Preserve the legacy result keys consumed by ATR while
                # exposing the complete multi-label result above.
                hazards['methane_hazard'] = hazards.get('multigas_Methane', 0)
                hazards['co_nox_hazard'] = hazards.get('multigas_CO', 0)
                hazards['lpg_hazard'] = int(
                    hazards.get('multigas_LPG', 0) or hazards.get('multigas_CNG', 0)
                )
            except Exception:
                pass

        # J. Concentration-based severity heads.  These are intentionally
        # independent of the presence detector so a warning/critical level is
        # still reported when a multi-label model is unavailable.
        severity_inputs = {
            'ch4': ('MQ4_CH4_ppm', 'CH4_ppm'),
            'co': ('MQ7_CO_ppm', 'CO_ppm'),
            'co2': ('MG811_CO2_ppm', 'CO2_ppm'),
            'h2': ('H2_ppm',),
            'h2s': ('MQ136_H2S_ppm', 'H2S_ppm'),
        }
        for gas_name, aliases in severity_inputs.items():
            model_key = f'gas_severity_{gas_name}'
            if model_key not in self.models:
                continue
            value = 0.0
            if isinstance(gas_features, dict):
                for alias in aliases:
                    if alias in gas_features:
                        value = float(gas_features[alias])
                        break
            elif len(gas_features) == 1:
                value = float(gas_features[0])
            try:
                level = int(self.models[model_key].predict(np.array([[value]]))[0])
                hazards[f'{gas_name}_severity'] = level
                hazards[f'{gas_name}_hazard'] = int(level >= 1)
            except Exception:
                hazards[f'{gas_name}_severity'] = 0
                hazards[f'{gas_name}_hazard'] = 0

        return hazards

    def evaluate_env(self, env_features):
        """
        Evaluates environmental sensors.
        """
        res = {}
        
        # A. Isolation Forest (9 features)
        if 'env_iforest' in self.models:
            if isinstance(env_features, dict) and 'temp' in env_features:
                # Construct 9 features in order
                f_list = [
                    env_features.get('temp', 0.0),
                    env_features.get('humidity', 0.0),
                    env_features.get('temp_hum_product', 0.0),
                    env_features.get('temp_hum_ratio', 0.0),
                    env_features.get('humidex', 0.0),
                    env_features.get('temp_roll_mean_5', 0.0),
                    env_features.get('temp_roll_std_5', 0.0),
                    env_features.get('humidity_roll_mean_5', 0.0),
                    env_features.get('humidity_roll_std_5', 0.0)
                ]
                X = np.array(f_list).reshape(1, -1)
            elif not isinstance(env_features, dict) and len(env_features) == 9:
                X = np.array(env_features).reshape(1, -1)
            else:
                X = np.zeros((1, 9))
                
            iforest_pred = self.models['env_iforest'].predict(X)[0]
            res['anomaly_detected'] = int(iforest_pred == -1)
            
        # B. Occupancy RF (23 features)
        if 'env_occupancy' in self.models:
            if isinstance(env_features, dict) and 'occupancy_features' in env_features:
                X = np.array(env_features['occupancy_features']).reshape(1, -1)
            elif not isinstance(env_features, dict) and len(env_features) == 23:
                X = np.array(env_features).reshape(1, -1)
            else:
                X = np.zeros((1, 23))
                
            occupancy_pred = self.models['env_occupancy'].predict(X)[0]
            res['occupancy_state'] = int(occupancy_pred)
            
        return res

    def evaluate_vibration(self, vibration_features):
        """
        Evaluates seismic/blast vibration sensor metrics, SW-420 pulses, and ultrasonic displacement.
        """
        res = {}
        
        # 1. SW-420 shock evaluation
        vibration_pulses = float(vibration_features.get('vibration_pulses', 0.0)) if isinstance(vibration_features, dict) else 0.0
        shock_res = self.vibration_monitor.evaluate(vibration_pulses)
        res['shock_level'] = shock_res['shock_level']
        res['shock_alert'] = int(shock_res['shock_alert'])
        res['vibration_pulses'] = vibration_pulses
        
        # 2. Ultrasonic geomechanical displacement rate evaluation
        node_id = vibration_features.get('node_id', 'default') if isinstance(vibration_features, dict) else 'default'
        distance = float(vibration_features.get('ultrasonic_distance', 2.0)) if isinstance(vibration_features, dict) else 2.0
        timestamp = float(vibration_features.get('timestamp', 0.0)) if isinstance(vibration_features, dict) else 0.0
        self.displacement_model.add_reading(distance, timestamp, node_id)
        disp_res = self.displacement_model.evaluate(node_id)
        
        res['velocity'] = disp_res.get('velocity', 0.0)
        res['acceleration'] = disp_res.get('acceleration', 0.0)
        res['blockage_detected'] = int(disp_res.get('blockage_detected', False))
        res['collapse_imminent'] = int(disp_res.get('collapse_imminent', False))
        res['ultrasonic_distance'] = distance

        # 3. Legacy RF PPV Hazard Classifier (14 features) fallback
        if 'vib_classifier' in self.models:
            if isinstance(vibration_features, dict) and 'offset' in vibration_features:
                f_list = [
                    vibration_features.get('offset', 0.0),
                    vibration_features.get('max_charge', 0.0),
                    vibration_features.get('total_charge', 0.0),
                    vibration_features.get('num_holes', 0.0),
                    vibration_features.get('detonator_code', 0.0),
                    vibration_features.get('trid_12', 0.0),
                    vibration_features.get('trid_13', 0.0),
                    vibration_features.get('trid_14', 0.0),
                    vibration_features.get('gx', 0.0),
                    vibration_features.get('gy', 0.0),
                    vibration_features.get('gelev', 0.0),
                    vibration_features.get('sx', 0.0),
                    vibration_features.get('sy', 0.0),
                    vibration_features.get('selev', 0.0)
                ]
                X = np.array(f_list).reshape(1, -1)
            elif not isinstance(vibration_features, dict) and len(vibration_features) == 14:
                X = np.array(vibration_features).reshape(1, -1)
            else:
                X = np.zeros((1, 14))
                
            vib_pred = self.models['vib_classifier'].predict(X)[0]
            res['vibration_hazard'] = int(vib_pred == 1)
            
        # 4. Legacy Gradient Boosting PPV Regressor (17 features) fallback
        if 'vib_regressor' in self.models:
            if isinstance(vibration_features, dict) and 'offset' in vibration_features:
                f_list = [
                    vibration_features.get('offset', 0.0),
                    vibration_features.get('max_charge', 0.0),
                    vibration_features.get('total_charge', 0.0),
                    vibration_features.get('num_holes', 0.0),
                    vibration_features.get('detonator_code', 0.0),
                    vibration_features.get('trid_12', 0.0),
                    vibration_features.get('trid_13', 0.0),
                    vibration_features.get('trid_14', 0.0),
                    vibration_features.get('gx', 0.0),
                    vibration_features.get('gy', 0.0),
                    vibration_features.get('gelev', 0.0),
                    vibration_features.get('sx', 0.0),
                    vibration_features.get('sy', 0.0),
                    vibration_features.get('selev', 0.0),
                    vibration_features.get('scaled_distance_usbm', 0.0),
                    vibration_features.get('scaled_distance_langefors', 0.0),
                    vibration_features.get('elevation_diff', 0.0)
                ]
                X = np.array(f_list).reshape(1, -1)
            elif not isinstance(vibration_features, dict) and len(vibration_features) == 17:
                X = np.array(vibration_features).reshape(1, -1)
            else:
                X = np.zeros((1, 17))
                
            log_ppv_pred = self.models['vib_regressor'].predict(X)[0]
            res['predicted_ppv'] = float(np.exp(log_ppv_pred))
            
        return res

    def evaluate_ultrasonic(self, ultrasonic_features, config_type=24):
        """
        Evaluates ultrasonic sensors to predict robot steering decisions.
        """
        model_key = f'ultra_{config_type}'
        if model_key not in self.models:
            return {}
            
        expected_len = config_type
        
        if isinstance(ultrasonic_features, dict):
            if config_type == 2:
                features_vector = [ultrasonic_features.get('SD_front', 0.0), ultrasonic_features.get('SD_left', 0.0)]
            elif config_type == 4:
                features_vector = [
                    ultrasonic_features.get('SD_front', 0.0), ultrasonic_features.get('SD_left', 0.0),
                    ultrasonic_features.get('SD_right', 0.0), ultrasonic_features.get('SD_back', 0.0)
                ]
            else:
                features_vector = [ultrasonic_features.get(f'US{i}', 0.0) for i in range(1, 25)]
        elif not isinstance(ultrasonic_features, dict) and len(ultrasonic_features) == expected_len:
            features_vector = list(ultrasonic_features)
        else:
            features_vector = [0.0] * expected_len
            
        X = np.array(features_vector).reshape(1, -1)
        res = {}
        
        model_data = self.models[model_key]
        if isinstance(model_data, dict) and 'model' in model_data:
            model = model_data['model']
            classes_map = model_data.get('classes', {})
        else:
            model = model_data
            classes_map = {}
            
        pred_encoded = model.predict(X)[0]
        pred_label = classes_map.get(int(pred_encoded), str(pred_encoded))
        
        res['steering_decision'] = pred_label
        res['sharp_turn_required'] = int(pred_label == 'Sharp-Right-Turn')
        
        return res
