# Submission Readiness Notes

This project is a Streamlit prototype for the **AI-Powered Urban Air Quality Intelligence for Smart City Intervention** challenge.

## What is demonstrated

- Delhi R K Puram PM2.5 forecasting using XGBoost models at 24h, 48h, and 72h horizons.
- RMSE evaluation against a persistence baseline in `models/multi_city_evaluation.csv`.
- Live Indian city station lookup through OpenAQ/Open-Meteo when API access is configured.
- Citizen advisories in English, Hindi, Marathi, Telugu, Tamil, and Bengali.
- Municipal officer mode with GRAP-stage mapping, source-aware intervention shortlist, and timestamped demo dispatch logging.
- Architecture diagram in `architecture_diagram.md`.

## Current limitations to state honestly

- Source attribution is a transparent heuristic estimate, not validated ground-truth source apportionment.
- Trained-model validation is currently Delhi-only; searched cities use live data plus a damped trend estimate.
- Response-time reduction is a demo KPI and timestamped simulation, not a production webhook integration.
- A presentation deck, deployed Streamlit URL, and demo video should be added before final submission.

## Judge-facing positioning

Lead with the value chain:

`sensor signal → forecast → source triage → GRAP action → dispatch event log`

Do not lead with “multi-city trained model” or “ground-truth source attribution” until those are actually validated.
