# =============================================================================
# app.py — Flask Backend untuk Prediksi Produksi Padi
# =============================================================================

from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

# =============================================================================
# TRAIN MODEL SAAT APLIKASI DIMULAI
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(BASE_DIR, 'data padi.csv')

def train_models():
    """Melatih kedua model dan mengembalikan objek yang diperlukan."""
    df = pd.read_csv(CSV_PATH)

    # Bersihkan missing value
    df = df.dropna(axis=1, how='all').dropna().reset_index(drop=True)

    # Label encoding untuk Provinsi
    le = LabelEncoder()
    df['Provinsi_enc'] = le.fit_transform(df['Provinsi'])

    FITUR  = ['Provinsi_enc', 'Tahun', 'Luas Panen', 'Curah hujan', 'Kelembapan', 'Suhu rata-rata']
    TARGET = 'Produksi'

    X = df[FITUR]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling untuk Linear Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Latih Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    # Latih Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Evaluasi kedua model
    y_pred_lr = lr.predict(X_test_scaled)
    y_pred_rf = rf.predict(X_test)

    metrics = {
        'lr': {
            'mae':  round(float(mean_absolute_error(y_test, y_pred_lr)), 2),
            'rmse': round(float(np.sqrt(mean_squared_error(y_test, y_pred_lr))), 2),
            'r2':   round(float(r2_score(y_test, y_pred_lr)), 4),
        },
        'rf': {
            'mae':  round(float(mean_absolute_error(y_test, y_pred_rf)), 2),
            'rmse': round(float(np.sqrt(mean_squared_error(y_test, y_pred_rf))), 2),
            'r2':   round(float(r2_score(y_test, y_pred_rf)), 4),
        }
    }

    # Feature importance RF
    feat_imp = pd.Series(rf.feature_importances_, index=FITUR).sort_values(ascending=False)
    feat_imp_dict = {k: round(float(v) * 100, 2) for k, v in feat_imp.items()}

    return {
        'lr': lr,
        'rf': rf,
        'scaler': scaler,
        'le': le,
        'fitur': FITUR,
        'provinsi_list': sorted(df['Provinsi'].unique().tolist()),
        'metrics': metrics,
        'feat_imp': feat_imp_dict,
        'data_info': {
            'total_rows': len(df),
            'tahun_range': [int(df['Tahun'].min()), int(df['Tahun'].max())],
        }
    }

print("[INFO] Melatih model, mohon tunggu...")
MODEL_DATA = train_models()
print("[INFO] Model berhasil dilatih!")

# =============================================================================
# ROUTES
# =============================================================================

@app.route('/')
def index():
    return render_template('index.html',
                           provinsi_list=MODEL_DATA['provinsi_list'],
                           metrics=MODEL_DATA['metrics'],
                           feat_imp=MODEL_DATA['feat_imp'],
                           data_info=MODEL_DATA['data_info'])


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        provinsi     = data.get('provinsi')
        tahun        = int(data.get('tahun'))
        luas_panen   = float(data.get('luas_panen'))
        curah_hujan  = float(data.get('curah_hujan'))
        kelembapan   = float(data.get('kelembapan'))
        suhu         = float(data.get('suhu'))

        # Encode provinsi
        le = MODEL_DATA['le']
        if provinsi not in le.classes_:
            # Provinsi tidak dikenal, kembalikan error
            return jsonify({'error': f"Provinsi '{provinsi}' tidak ada dalam dataset pelatihan."}), 400

        provinsi_enc = int(le.transform([provinsi])[0])

        # Susun input sebagai array
        X_input = np.array([[provinsi_enc, tahun, luas_panen, curah_hujan, kelembapan, suhu]])

        # Prediksi Linear Regression (perlu di-scale dulu)
        X_input_scaled = MODEL_DATA['scaler'].transform(X_input)
        pred_lr = float(MODEL_DATA['lr'].predict(X_input_scaled)[0])

        # Prediksi Random Forest (tidak perlu scaling)
        pred_rf = float(MODEL_DATA['rf'].predict(X_input)[0])

        return jsonify({
            'success': True,
            'linear_regression': round(pred_lr, 2),
            'random_forest':     round(pred_rf, 2),
            'rata_rata':         round((pred_lr + pred_rf) / 2, 2),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/info')
def info():
    return jsonify({
        'provinsi_list': MODEL_DATA['provinsi_list'],
        'metrics':       MODEL_DATA['metrics'],
        'feat_imp':      MODEL_DATA['feat_imp'],
        'data_info':     MODEL_DATA['data_info'],
    })


if __name__ == '__main__':
    # Ambil port dari environment variable (untuk deployment seperti Render/Railway)
    port = int(os.environ.get('PORT', 5000))
    # Gunakan debug mode hanya jika diatur di environment
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() in ['true', '1', 't']
    
    print("=" * 60)
    print(" Aplikasi Prediksi Produksi Padi siap dijalankan!")
    print(f" Menjalankan pada host 0.0.0.0 dan port {port}")
    print("=" * 60)
    app.run(debug=debug_mode, host='0.0.0.0', port=port)
