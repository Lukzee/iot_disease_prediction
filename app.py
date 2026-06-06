from flask import Flask, render_template, jsonify, request, url_for
import pandas as pd
import numpy as np
from engine import engine
import json
import plotly
import plotly.express as px
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global state to track current leaf image
current_image = 'images/leaf_sample.jpg'

# Load data
df = pd.read_csv('data/sensor_data.csv')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global current_image
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        current_image = f'uploads/{filename}'
        return jsonify({'success': True, 'image_url': url_for('static', filename=current_image)})

@app.route('/api/dashboard_data')
def dashboard_data():
    global current_image
    # Simulate latest data for Zone A
    zone_a_data = df[df['zone'] == 'A'].tail(10)
    latest_row = zone_a_data.iloc[-1]
    
    # Prepare sensor sequence for LSTM
    sensor_sequence = zone_a_data[['temperature', 'humidity', 'leaf_wetness']].values
    
    # Get prediction from Hybrid Engine
    image_full_path = os.path.join('static', current_image)
    risk_score, cnn_vec, lstm_vec = engine.predict_risk(image_full_path, sensor_sequence)
    alert_level, recommendation, alert_class = engine.get_alert_level(risk_score)
    
    # Create Time-Series Plotly Chart
    fig = px.line(zone_a_data, x='timestamp', y=['temperature', 'humidity'], 
                 title='Environmental Trends (LSTM Input)',
                 template='plotly_dark')
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        margin=dict(l=20, r=20, t=40, b=20),
        height=300
    )
    graph_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    return jsonify({
        'latest_stats': {
            'temp': float(latest_row['temperature']),
            'hum': float(latest_row['humidity']),
            'wet': float(latest_row['leaf_wetness']),
            'zone': str(latest_row['zone'])
        },
        'prediction': {
            'risk_score': risk_score,
            'alert_level': alert_level,
            'recommendation': recommendation,
            'alert_class': alert_class,
            'cnn_vector': [round(x, 2) for x in cnn_vec],
            'lstm_vector': [round(x, 2) for x in lstm_vec]
        },
        'current_image': url_for('static', filename=current_image),
        'graph': graph_json
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
