# Roadmap

## Stage I - done
- [x] Public dataset (IMaTS-McGill) cleaned, split into trips, leakage-checked features (base + extended)
- [x] Five base regressors tuned with RandomizedSearchCV + GroupKFold (boosters), fixed settings for RF/ET
- [x] Voting, Stacking, Extension Voting, Extension Stacking (group-aware meta-learner folds)
- [x] Trip-wise and vehicle-wise evaluation, T+0 (estimate) and T+5 (forecast), repeated-split robustness check
- [x] SHAP (exact for the stack) and LIME in the notebooks
- [x] Shared `fuelco2` package with unit tests (trip boundaries, target alignment, feature causality, split integrity)

## Stage II - next
- [ ] FastAPI backend: `/predict`, `/explain`, `/health`; upload validation (columns, units, 1 Hz)
- [ ] Compact serving model (the full Extension Stacking bundle is large)
- [ ] React dashboard: upload, time series, residuals, explanations
- [ ] Chatbot grounded on computed results (predictions, SHAP, LIME, findings); numbers checked against the facts
- [ ] Docker + free cloud deployment, CI

See `docs/` for the architecture options considered.
