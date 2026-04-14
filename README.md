# PromptShield

A FastAPI-based machine learning system for detecting and classifying text prompts, with built-in model retraining capabilities.

## Project Structure

```
promptshield/
├── app.py                    # FastAPI server (entry point)
├── model.py                  # Model loading, saving, and predictions
├── features.py               # Text feature extraction (TF-IDF)
├── retrain.py                # Model retraining logic
├── utils.py                  # Logging, config, shared utilities
│
├── data/
│   ├── train.csv             # Initial labeled training data
│   ├── feedback_log.csv      # All predictions made in production
│   └── corrections.csv       # Human-corrected labels
│
└── models/
    ├── classifier.pkl        # Trained sklearn SGDClassifier
    ├── vectorizer.pkl        # Fitted TF-IDF vectorizer
    └── metadata.json         # Training info (date, accuracy, version)
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.json` to customize:
- `prediction_threshold`: Confidence threshold for flagging (default: 0.5)
- `max_features`: Max features for TF-IDF vectorizer (default: 1000)
- `batch_size`: Batch size for incremental retraining (default: 10)

## Usage

### Start the server
```bash
python app.py
```

Server runs on `http://localhost:8000`

### API Endpoints

- **POST /predict** - Make a prediction
  ```json
  {"text": "Your text here"}
  ```

- **POST /feedback** - Log feedback for retraining
  ```json
  {"text": "Your text here"}
  ```

- **POST /retrain** - Trigger full model retraining

- **GET /health** - Health check

## Workflow

1. **Training**: Run `python retrain.py` to train the model on `data/train.csv`
2. **Prediction**: Send text to `/predict` endpoint
3. **Feedback**: Log predictions to `data/feedback_log.csv`
4. **Correction**: Manually correct labels in `data/corrections.csv`
5. **Retraining**: Call `/retrain` or run `python retrain.py` to update the model

## Requirements

- Python 3.8+
- FastAPI
- scikit-learn
- pandas
- numpy

## Development

Install dev dependencies:
```bash
pip install -r requirements-dev.txt
```

Run tests:
```bash
pytest tests/
```
