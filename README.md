# IoT-Driven Disease Prediction Local Demonstration

This project is a standalone Python demonstration that simulates a full project pipeline: **Data Acquisition → Hybrid ML Analysis → Dashboard Visualization**.

## Features
- **Hybrid AI Pipeline**: Simulates CNN (Image), LSTM (Time-series), and XGBoost (Meta-classifier) fusion.
- **Dynamic Image Upload**: Users can upload leaf images to see how the CNN branch processes different samples.
- **Real-time Dashboard**: Interactive web interface built with Flask, Bootstrap, and Plotly.
- **Lightweight & Portable**: Refactored to use Keras-compatible logic without the heavy 1GB+ TensorFlow dependency.
- **Beautiful & Responsive**: Modern dark-themed UI (TikTok-inspired) optimized for project defense demonstrations.

## Project Structure
- `app.py`: Flask server and API routes.
- `engine.py`: Core Hybrid AI logic (CNN + LSTM + XGBoost simulation).
- `data/sensor_data.csv`: Simulated historical environmental data.
- `templates/index.html`: Frontend dashboard template.
- `static/`: CSS, JS, and sample leaf images.

## How to Run
1. Ensure Python 3.12+ is installed.
2. Create virtual environment:
   ```bash
   python -m venv .venv or py -3.12 -m venv .venv
   ```
3. Install dependencies:
   ```bash
   pip install flask pandas numpy xgboost plotly scikit-learn
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Open your browser and navigate to `http://localhost:5000`.
