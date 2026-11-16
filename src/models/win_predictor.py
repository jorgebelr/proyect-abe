"""
win_predictor.py
Modelo estadístico interpretable para predecir la probabilidad de victoria
en cada encuentro de la Liga ABE, basado en Regresión Logística.
Extrae factores cuantitativos: Diferencial de Net Rating, Racha reciente,
Diferencial de eFG%, cuidado de balón y factor cancha local.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score, log_loss


class ABEWinPredictor:
    def __init__(self):
        self.feature_names = [
            "Dif. Net Rating",
            "Factor Cancha Local",
            "Dif. % Victorias",
            "Dif. Forma Reciente (L5)",
            "Dif. Eficiencia Tiro (eFG%)",
            "Cuidado de Balón (Dif. Pérdidas)"
        ]
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=200)
        self.is_trained = False
        self.metrics = {}
        
    def _extract_dataset_features(self, matches_df, standings_df):
        """
        Extrae la matriz de características y la variable objetivo (1 si gana local, 0 si gana visita).
        """
        finished = matches_df[matches_df["status"] == "FINISHED"].copy()
        
        # Diccionario de búsqueda rápida de métricas de equipos
        team_stats = standings_df.set_index("team_id").to_dict(orient="index")
        
        X = []
        y = []
        
        for _, match in finished.iterrows():
            h_id = match["home_id"]
            a_id = match["away_id"]
            
            if h_id not in team_stats or a_id not in team_stats:
                continue
                
            h_stat = team_stats[h_id]
            a_stat = team_stats[a_id]
            
            # 1. Dif Net Rating
            diff_net = h_stat["Net_Rating"] - a_stat["Net_Rating"]
            # 2. Factor Localía
            home_adv = 1.0
            # 3. Dif % Victorias
            diff_pct = h_stat["PCT"] - a_stat["PCT"]
            # 4. Dif Forma Reciente
            h_l5_w = int(h_stat["L5"].split("-")[0])
            a_l5_w = int(a_stat["L5"].split("-")[0])
            diff_l5 = (h_l5_w - a_l5_w) / 5.0
            # 5. Dif eFG%
            diff_efg = h_stat["eFG_Pct"] - a_stat["eFG_Pct"]
            # 6. Cuidado de balón (menos pérdidas es mejor)
            diff_tov = a_stat["TOV_PG"] - h_stat["TOV_PG"]
            
            features = [diff_net, home_adv, diff_pct, diff_l5, diff_efg, diff_tov]
            target = 1 if match["home_score"] > match["away_score"] else 0
            
            X.append(features)
            y.append(target)
            
        return np.array(X), np.array(y)

    def train(self, matches_df, standings_df):
        """Entrena el modelo interpretable y evalúa su rendimiento."""
        X, y = self._extract_dataset_features(matches_df, standings_df)
        if len(X) < 20:
            raise ValueError("No hay suficientes partidos jugados para entrenar el modelo.")
            
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        # Evaluar métricas
        y_pred = self.model.predict(X_scaled)
        y_prob = self.model.predict_proba(X_scaled)[:, 1]
        
        self.metrics = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 3),
            "brier_score": round(float(brier_score_loss(y, y_prob)), 3),
            "roc_auc": round(float(roc_auc_score(y, y_prob)), 3),
            "log_loss": round(float(log_loss(y, y_prob)), 3),
            "n_samples": len(y),
            "home_win_rate": round(float(y.mean()), 3)
        }
        
        self.last_X = X_scaled
        self.last_y = y
        self.last_y_prob = y_prob
        return self.metrics

    def predict_matchup(self, home_team_id, away_team_id, standings_df, neutral_court=False):
        """
        Predice la probabilidad de victoria para un enfrentamiento específico.
        Retorna probabilidades, intervalo de confianza del 90% y factores clave.
        """
        if not self.is_trained:
            raise RuntimeError("El modelo debe entrenarse antes de predecir.")
            
        team_stats = standings_df.set_index("team_id").to_dict(orient="index")
        if home_team_id not in team_stats or away_team_id not in team_stats:
            raise ValueError("Uno o ambos equipos no existen en la tabla.")
            
        h_stat = team_stats[home_team_id]
        a_stat = team_stats[away_team_id]
        
        diff_net = h_stat["Net_Rating"] - a_stat["Net_Rating"]
        home_adv = 0.0 if neutral_court else 1.0
        diff_pct = h_stat["PCT"] - a_stat["PCT"]
        
        h_l5_w = int(h_stat["L5"].split("-")[0])
        a_l5_w = int(a_stat["L5"].split("-")[0])
        diff_l5 = (h_l5_w - a_l5_w) / 5.0
        
        diff_efg = h_stat["eFG_Pct"] - a_stat["eFG_Pct"]
        diff_tov = a_stat["TOV_PG"] - h_stat["TOV_PG"]
        
        raw_features = np.array([[diff_net, home_adv, diff_pct, diff_l5, diff_efg, diff_tov]])
        features_scaled = self.scaler.transform(raw_features)
        
        prob_home = float(self.model.predict_proba(features_scaled)[0, 1])
        prob_away = 1.0 - prob_home
        
        # Margen de incertidumbre estadística (intervalo aproximado del 90%)
        # En muestras deportivas, la incertidumbre estándar típica es ~4-7%
        uncertainty = 0.05 + 0.03 * (1.0 - abs(prob_home - 0.5) * 2)
        ci_lower = max(0.05, prob_home - 1.645 * uncertainty)
        ci_upper = min(0.95, prob_home + 1.645 * uncertainty)
        
        # Desglose de contribución por factor (impacto en el logit)
        coefs = self.model.coef_[0]
        factor_impacts = {}
        for name, feat_val, coef in zip(self.feature_names, features_scaled[0], coefs):
            factor_impacts[name] = round(float(feat_val * coef), 3)
            
        return {
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "home_win_prob": round(prob_home, 3),
            "away_win_prob": round(prob_away, 3),
            "home_prob_pct": round(prob_home * 100, 1),
            "away_prob_pct": round(prob_away * 100, 1),
            "ci_90": (round(ci_lower * 100, 1), round(ci_upper * 100, 1)),
            "factor_impacts": factor_impacts,
            "expected_point_margin": round((prob_home - 0.5) * 20.0, 1)  # Estimación de spread
        }

    def get_coefficients_summary(self):
        """Retorna un DataFrame con los coeficientes e interpretación de Odds Ratios."""
        if not self.is_trained:
            return pd.DataFrame()
            
        coefs = self.model.coef_[0]
        odds_ratios = np.exp(coefs)
        
        df = pd.DataFrame({
            "Variable": self.feature_names,
            "Coeficiente (Log-Odds)": coefs.round(3),
            "Odds Ratio (e^β)": odds_ratios.round(3),
            "Impacto Relativo": np.abs(coefs) / np.abs(coefs).sum()
        })
        return df.sort_values(by="Impacto Relativo", ascending=False).reset_index(drop=True)
