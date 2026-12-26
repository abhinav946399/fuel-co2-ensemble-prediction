"""fuelco2 - shared pipeline for fuel-rate and CO2-rate forecasting from OBD/PEMS telemetry.

The same code is used for training (CLI) and for inference (the web app), so a model is
always fed features built exactly the way it was trained.
"""

__version__ = "0.1.0"
