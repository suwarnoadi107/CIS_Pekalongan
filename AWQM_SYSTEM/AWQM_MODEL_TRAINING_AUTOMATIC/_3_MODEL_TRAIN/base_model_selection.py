"""
Module: base_model_selection
----------------------------
Modul untuk melakukan seleksi fitur berdasarkan korelasi dan seleksi kombinasi model dasar
(base models) menggunakan strategi backward elimination ensemble per lead time (t+1 hingga t+24).

Modul ini menangani:
1. Seleksi fitur terbaik berbasis nilai korelasi (Pearson) terhadap target di setiap lead time.
2. Pelatihan komparatif berbagai kombinasi model regresi (Stacking, Voting, Model Satuan).
3. Pemulihan otomatis dari log CSV (recovery mode / checkpoint) jika eksperimen terhenti di tengah jalan.
4. Penyimpanan ringkasan performa model terbaik per lead time.
"""

from model_config import *

class ModelSelector:
    """
    Kelas untuk melakukan seleksi fitur dan eliminasi bertahap (backward elimination)
    kombinasi model ensemble pada setiap horizon waktu prakiraan (lead time).

    Attributes:
        df_data (pd.DataFrame): DataFrame input berisi data histori sensor dan cuaca.
        awq_station (str): Kode stasiun AWQ (misal 'AWQ1', 'AWQ2', 'SRGI').
        features (list): Daftar seluruh nama kolom fitur kandidat.
        weather_features (list): Daftar nama variabel cuaca pendukung.
        variable (str): Nama variabel target kualitas air yang diprediksi (misal 'DO (mg/L)').
        lead_time_targets (list): List integer lead time target (misal [1, 2, ..., 24]).
        safe_var (str): String variabel aman untuk penamaan path direktori/file.
        model_var_path (str): Path direktori output spesifik stasiun dan variabel.
        best_models_per_lead_time (list): Menyimpan dictionary metadata model terbaik per lead time.
        best_regressors (dict): Dictionary penampung instance objek regressor terbaik.
    """

    def __init__(
        self,
        df_data=pd.DataFrame(),
        awq_station=None,
        features=None,
        weather_features=None,
        variable=None,
        lead_time_targets=active_lead_times,
        model_result_path=MODEL_RESULT_FOLDER,
    ):
        """
        Inisialisasi instance model_selector.

        Args:
            df_data (pd.DataFrame, optional): Dataset input yang telah dipreproses. Defaults to pd.DataFrame().
            awq_station (str, optional): Nama stasiun pemantauan AWQ. Defaults to None.
            features (list, optional): List nama fitur predictor awal. Defaults to None.
            weather_features (list, optional): List nama variabel cuaca pendukung. Defaults to None.
            variable (str, optional): Nama variabel target kualitas air. Defaults to None.
            lead_time_targets (list, optional): List target jam prakiraan. Defaults to active_lead_times.
            model_result_path (str, optional): Root folder output hasil training. Defaults to MODEL_RESULT_FOLDER.
        """
        self.df_data = df_data
        self.awq_station = awq_station
        self.features = features if features is not None else []
        self.weather_features = weather_features if weather_features is not None else []
        self.variable = variable
        self.lead_time_targets = lead_time_targets
        self.safe_var = str(variable).replace("/", "-") if variable else ""
        self.model_var_path = os.path.join(
            model_result_path, str(awq_station), self.safe_var
        )
        os.makedirs(self.model_var_path, exist_ok=True)

        self.best_models_per_lead_time = []
        self.best_regressors = {}

    def features_correlation(self, lead_time=None):
        """
        Melakukan seleksi fitur teratas berdasarkan nilai korelasi Pearson terhadap target
        pada lead time tertentu.

        Memilih lag fitur cuaca dan variabel target yang paling berkorelasi tinggi
        (absolut >= 0.10) serta menyertakan fitur siklus waktu (sinus/cosinus).

        Args:
            lead_time (int, optional): Horizon waktu prakiraan dalam jam (misal 1, 2, ..., 24).

        Returns:
            None: Menyimpan daftar fitur terpilih pada `self.feature_selected` dan string-nya di `self.features_joined_str`.
        """
        self.lead_time = lead_time
        self.df_model = self.df_data[self.features].copy()
        self.df_model["target"] = self.df_data[self.variable].shift(-(self.lead_time))
        self.df_model = self.df_model.dropna()

        correlation_df = self.df_model.select_dtypes(include=np.number)
        correlation_matrix = correlation_df.corr()

        all_top_correlations = []
        feature_search_groups = list(self.weather_features) + [self.variable]
        domain_prefixes = [
            "cop_", "tide_", "diff24h", "solar_", "DO_", "ratio", "factor",
            "tendency", "accum_", "flush", "photo_", "hypoxia", "velocity", "shear", "EC25", "flux",
            "watershed_", "rain_", "weather_", "cross_", "diff_", "pekalongan_", "h2s_"
        ]
        for pfx in domain_prefixes:
            matching = [col for col in correlation_df.columns if pfx in col and col != "target"]
            if matching:
                feature_search_groups.append(pfx)

        for single_feature in feature_search_groups:
            features_search = [
                col
                for col in correlation_df.columns
                if single_feature in col and col != "target"
            ]
            if not features_search:
                continue

            correlations_with_series = correlation_matrix.loc[
                "target", features_search
            ]

            if single_feature in self.weather_features:
                if single_feature == "Curah Hujan (mm/jam)":
                    n_vars_lag = 1
                elif single_feature in [
                    "Radiasi Matahari (W/m2)",
                    "Kecapatan Angin (m/s)",
                ]:
                    n_vars_lag = 2
                else:
                    n_vars_lag = 3
            elif single_feature in domain_prefixes:
                n_vars_lag = 3
            else:
                n_vars_lag = 8

            top_correlations = correlations_with_series.abs().nlargest(n_vars_lag)
            for featureme, abs_corr_value in top_correlations.items():
                original_corr_value = correlations_with_series[featureme]
                all_top_correlations.append(
                    {
                        "lead_time": self.lead_time,
                        "weather_group": single_feature,
                        "feature_name": featureme,
                        "correlation": original_corr_value,
                        "absolute_correlation": abs_corr_value,
                    }
                )

        df_top_corr = pd.DataFrame(all_top_correlations)
        df_top_corr = df_top_corr.sort_values(
            by="absolute_correlation", ascending=False
        ).drop_duplicates(subset=["feature_name"])
        df_filtered = df_top_corr.loc[
            df_top_corr["absolute_correlation"] >= 0.10, :
        ]
        if len(df_filtered) < 5:
            df_filtered = df_top_corr.head(8)
        else:
            df_filtered = df_filtered.head(20)

        self.feature_selected = df_filtered["feature_name"].tolist()
        lag1_col = f"{self.variable}_lag1"
        if lag1_col in self.df_model.columns and lag1_col not in self.feature_selected:
            self.feature_selected.insert(0, lag1_col)
        features_time = [
            col for col in self.df_data.columns if "sin" in col or "cos" in col
        ]
        self.feature_selected.extend(features_time)
        self.feature_selected = list(dict.fromkeys(self.feature_selected))
        print(
            f"[{self.awq_station} | {self.variable} | t+{self.lead_time}] Fitur terpilih ({len(self.feature_selected)}): {self.feature_selected}"
        )

        self.features_joined_str = ", ".join(self.feature_selected)

    def train_model_per_lead_time(self, lead_time=None):
        """
        Melatih dan mengevaluasi berbagai kombinasi model regresi untuk satu lead time spesifik.

        Menggunakan teknik Backward Elimination untuk mencari kombinasi base model terbaik
        dengan memilih kandidat berdasarkan metrik Test R2 tertinggi. Mendukung mode recovery
        jika log hasil eksekusi terdahulu sudah tersedia di disk.

        Args:
            lead_time (int, optional): Horizon waktu prakiraan target (misal 1, 2, ..., 24). Defaults to 1.

        Returns:
            None: Menyimpan model regressor terbaik pada `self.best_regressors` dan metriknya di `self.best_models_per_lead_time`.
        """
        X = self.df_model[self.feature_selected]
        y = self.df_model["target"]

        split = int(len(self.df_model) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # Path Log File untuk Checkpoint Tracker
        self.selection_model_path = os.path.join(
            self.model_var_path, "selection_model"
        )
        os.makedirs(self.selection_model_path, exist_ok=True)
        self.csv_path = os.path.join(
            self.selection_model_path,
            f"{self.awq_station}_{self.safe_var}_{lead_time}_all_backward_eval.csv",
        )

        # =================================================================
        # JALUR A: JIKA FILE LOG SUDAH ADA (RECOVERY MODE)
        # =================================================================
        if os.path.exists(self.csv_path):
            print(
                f"--> [CHECKPOINT FOUND] Lead time t+{lead_time} sudah pernah selesai."
            )
            print(f"    Memulihkan data model terbaik langsung dari log CSV...")

            df_past = pd.read_csv(self.csv_path)

            # Hitung selection_score jika belum ada di log CSV lama (Pilar 3)
            if "selection_score" not in df_past.columns:
                df_past["selection_score"] = df_past.apply(
                    lambda r: compute_selection_score(r.get("test_R2"), r.get("train_R2"), lead_time),
                    axis=1
                )

            best_row = df_past.sort_values(
                by=["selection_score", "test_R2", "train_R2"], ascending=[False, False, False]
            ).iloc[0]
            lead_time_best_info = best_row.to_dict()

            existing_pkl = os.path.join(self.model_var_path, f"EnsembleNowcast_LT-{lead_time}.pkl")
            loaded_existing = False
            if os.path.exists(existing_pkl) and os.path.getsize(existing_pkl) > 100:
                try:
                    with open(existing_pkl, "rb") as epf:
                        lead_time_best_regressor = pickle.load(epf)
                    loaded_existing = True
                except Exception:
                    loaded_existing = False

            if not loaded_existing:
                best_base_names = [b.strip() for b in str(lead_time_best_info["base_models"]).split("+") if b.strip()]
                best_ensemble = lead_time_best_info["metode_ensemble"]

                current_pool_recovered = [
                    (name, clone(get_master_model_by_name(name)))
                    for name in best_base_names
                ]

                if best_ensemble == "Stacking":
                    lead_time_best_regressor = StackingRegressor(
                        estimators=current_pool_recovered,
                        final_estimator=Ridge(alpha=1.0),
                        cv=3,
                    )
                elif best_ensemble == "Voting":
                    lead_time_best_regressor = VotingRegressor(
                        estimators=current_pool_recovered
                    )
                else:
                    lead_time_best_regressor = clone(get_master_model_by_name(best_base_names[0]))

                lead_time_best_regressor.fit(X_train, y_train)

        else:
            all_evaluation_summary = []
            lead_time_best_score = -float("inf")
            lead_time_best_r2 = -float("inf")
            lead_time_best_regressor = None
            lead_time_best_info = {}

            # Pilar 2: Pool model adaptif & metode ensemble terkelola sesuai horizon
            current_pool = list(get_base_models_pool(lead_time))
            allowable_ensembles = get_allowable_ensembles(lead_time)

            def _eval_and_record(skema_lbl, combo_lbl, ens_lbl, reg_obj):
                nonlocal lead_time_best_score, lead_time_best_r2, lead_time_best_regressor, lead_time_best_info
                reg_obj.fit(X_train, y_train)
                train_preds = reg_obj.predict(X_train)
                test_preds = reg_obj.predict(X_test)

                train_mae = mean_absolute_error(y_train, train_preds)
                train_rmse = root_mean_squared_error(y_train, train_preds)
                train_r2 = r2_score(y_train, train_preds)
                train_cc = (
                    pearsonr(y_train, train_preds)[0]
                    if np.std(train_preds) > 0 and np.std(y_train) > 0
                    else 0.0
                )

                test_mae = mean_absolute_error(y_test, test_preds)
                test_rmse = root_mean_squared_error(y_test, test_preds)
                test_r2 = r2_score(y_test, test_preds)
                test_cc = (
                    pearsonr(y_test, test_preds)[0]
                    if np.std(test_preds) > 0 and np.std(y_test) > 0
                    else 0.0
                )

                sel_score = compute_selection_score(test_r2, train_r2, lead_time)
                row_res = {
                    "lead_time": f"t+{lead_time}",
                    "skema": skema_lbl,
                    "base_models": combo_lbl,
                    "metode_ensemble": ens_lbl,
                    "features_selected": self.features_joined_str,
                    "selection_score": sel_score,
                    "train_MAE": train_mae,
                    "train_RMSE": train_rmse,
                    "train_R2": train_r2,
                    "train_CC": train_cc,
                    "test_MAE": test_mae,
                    "test_RMSE": test_rmse,
                    "test_R2": test_r2,
                    "test_CC": test_cc,
                }
                all_evaluation_summary.append(row_res)
                if sel_score > lead_time_best_score:
                    lead_time_best_score = sel_score
                    lead_time_best_r2 = test_r2
                    lead_time_best_regressor = reg_obj
                    lead_time_best_info = row_res
                return sel_score

            # 1. Evaluasi seluruh Base Model satuan
            scored_bases = []
            for b_name, b_mdl in current_pool:
                sc = _eval_and_record("Model Satuan", b_name, "None", clone(b_mdl))
                scored_bases.append((sc, b_name, b_mdl))

            # 2. Urutkan Base Model terbaik dan bentuk kandidat Ensemble Top-3 & Top-2
            scored_bases.sort(key=lambda x: x[0], reverse=True)
            for k_top in [3, 2]:
                if len(scored_bases) >= k_top:
                    top_k_pool = [(nm, clone(md)) for _, nm, md in scored_bases[:k_top]]
                    combo_names = "+".join([nm for nm, _ in top_k_pool])
                    skema_label = f"Ensemble {k_top}"
                    if "Voting" in allowable_ensembles:
                        _eval_and_record(
                            skema_label,
                            combo_names,
                            "Voting",
                            VotingRegressor(estimators=[(nm, clone(md)) for nm, md in top_k_pool]),
                        )
                    if "Stacking" in allowable_ensembles:
                        _eval_and_record(
                            skema_label,
                            combo_names,
                            "Stacking",
                            StackingRegressor(
                                estimators=[(nm, clone(md)) for nm, md in top_k_pool],
                                final_estimator=Ridge(alpha=1.0),
                                cv=3,
                            ),
                        )

            # 3. Evaluasi arsitektur Champion produksi sebelumnya (jika ada) pada fitur baru
            prod_json = os.path.abspath(
                os.path.join(
                    file_dir, "..", "..", "AWQM_NOWCAST", "NOWCAST_MODEL",
                    str(self.awq_station), self.safe_var, f"BestParams_LT-{lead_time}.json"
                )
            )
            if os.path.exists(prod_json):
                try:
                    with open(prod_json, "r", encoding="utf-8") as pjf:
                        prev_meta = json.load(pjf)
                    prev_bases = [b.strip() for b in str(prev_meta.get("base_models", "")).split("+") if b.strip()]
                    prev_ens = str(prev_meta.get("metode_ensemble", "Voting"))
                    if prev_bases:
                        prev_combo_str = "+".join(prev_bases)
                        already_tested = any(
                            r["base_models"] == prev_combo_str and r["metode_ensemble"] == prev_ens
                            for r in all_evaluation_summary
                        )
                        if not already_tested:
                            prev_pool = [(nm, clone(get_master_model_by_name(nm))) for nm in prev_bases]
                            if len(prev_pool) == 1 or prev_ens == "None":
                                _eval_and_record("Champion Prev", prev_combo_str, "None", prev_pool[0][1])
                            elif prev_ens == "Stacking" and "Stacking" in allowable_ensembles:
                                _eval_and_record(
                                    "Champion Prev",
                                    prev_combo_str,
                                    "Stacking",
                                    StackingRegressor(estimators=prev_pool, final_estimator=Ridge(alpha=1.0), cv=3),
                                )
                            else:
                                _eval_and_record(
                                    "Champion Prev",
                                    prev_combo_str,
                                    "Voting",
                                    VotingRegressor(estimators=prev_pool),
                                )
                except Exception:
                    pass

            # EKSPORT LOG EKSPERIMEN JIKA BARU SELESAI TRAINING
            df_all_results = pd.DataFrame(all_evaluation_summary)
            df_all_results.to_csv(self.csv_path, index=False)

        self.best_regressors[lead_time] = lead_time_best_regressor
        self.best_models_per_lead_time.append(lead_time_best_info)

        # Simpan objek model regressor terbaik ke file pickle dan parameter JSON
        if lead_time_best_regressor is not None:
            pkl_path = os.path.join(self.model_var_path, f"EnsembleNowcast_LT-{lead_time}.pkl")
            with open(pkl_path, "wb") as pf:
                pickle.dump(lead_time_best_regressor, pf)

            json_path = os.path.join(self.model_var_path, f"BestParams_LT-{lead_time}.json")
            try:
                with open(json_path, "w", encoding="utf-8") as jf:
                    json.dump(lead_time_best_info, jf, indent=2)
            except Exception:
                pass

        score_disp = lead_time_best_info.get('selection_score', lead_time_best_info.get('test_R2', 0.0))
        print(
            f"--> [BEST DI t+{lead_time}]: {lead_time_best_info['base_models']} ({lead_time_best_info['metode_ensemble']}) | Test R2: {float(lead_time_best_info['test_R2']):.4f} | Score: {float(score_disp):.4f}"
        )

    def run_model_selection(self):
        """
        Menjalankan alur lengkap seleksi fitur dan model untuk seluruh lead time target.

        Iterasi dilakukan pada setiap lead time (t+1..t+24). Hasil akhir ringkasan model terbaik
        disimpan ke dalam file CSV summary di folder output.

        Returns:
            pd.DataFrame: DataFrame berisi ringkasan model terbaik per lead time.
        """
        for lt in self.lead_time_targets:
            self.features_correlation(lead_time=lt)
            self.train_model_per_lead_time(lead_time=lt)

        summary_path = os.path.join(
            self.model_var_path,
            f"{self.awq_station}_{self.safe_var}_best_models_summary.csv",
        )
        df_best_summary = pd.DataFrame(self.best_models_per_lead_time)
        df_best_summary.to_csv(summary_path, index=False)
        sel_summary_path = os.path.join(
            self.selection_model_path,
            f"{self.awq_station}_{self.safe_var}_best_models_summary.csv",
        )
        df_best_summary.to_csv(sel_summary_path, index=False)
        print(
            f"\n--> Ringkasan akhir model terbaik berhasil disimpan di: {summary_path}"
        )
        return df_best_summary

