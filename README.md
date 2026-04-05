# IPL Predictor Engine

A full-stack machine learning engine that predicts IPL match outcomes. 

Features include:
- Historical Cricsheet data processing
- 4-Model Ensemble (XGBoost, RandomForest, Logistic Regression, Gradient Boosting)
- Monte Carlo Win Probability Simulation
- Real-time scrapers for Toss, Playing XI, and Pitch Condition tuning
- OpenWeatherMap integration for live environmental adjustments (Dew/Rain)

## Quick Start
```bash
conda activate ipl_env
pip install -r requirements.txt

# Run predictions
python predict.py MI CSK --venue "Wankhede Stadium, Mumbai" --scrape --weather
```
