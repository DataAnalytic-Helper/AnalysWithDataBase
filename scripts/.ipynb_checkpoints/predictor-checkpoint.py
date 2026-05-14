import pandas as pd
import numpy as np
import psycopg2
import os
import time
import requests
import joblib  # Для сохранения весов модели
from datetime import datetime, timedelta
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split  # Для разделения данных
from sklearn.metrics import mean_absolute_error        # Для расчета точности
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --- КОНФИГУРАЦИЯ ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_URL = os.getenv("DB_URL", "dbname=user02 user=user02 password=gqtpb4m2z9wj host=10.207.225.233 port=5432")
HORIZON = 30  # Меняем на 30 минут по заданию


def get_omsk_weather():
    """Получение реальной погоды в Омске"""
    try:
        API_KEY = "646399b642646279f976527b9c669116"
        url = f"http://openweathermap.org{API_KEY}&units=metric"
        data = requests.get(url, timeout=5).json()
        return float(data['main']['temp']), float(data.get('rain', {}).get('1h', 0))
    except:
        return 15.0, 0.0  # Заглушка при ошибке сети


def train_model():
    try:
        with psycopg2.connect(DB_URL) as conn:
            query = ("SELECT timestamp, temperature, precipitation, cars, trucks, busses, intensity_30min "
                     "FROM user02.traffic_full_30min")
            df = pd.read_sql(query, conn)

        if df.empty or len(df) < 5:
            print("⚠️ Мало данных")
            return None, 0

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek

        features = ['hour', 'day_of_week', 'temperature', 'precipitation', 'cars', 'trucks', 'busses']
        X = df[features]
        y = df['intensity_30min']

        # --- РАСЧЕТ МЕТРИК ---
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Вычисляем точность (Accuracy)
        y_pred = model.predict(X_test)
        wape = (np.sum(np.abs(y_test - y_pred)) / np.sum(y_test)) * 100
        accuracy_val = round(100 - wape, 2)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        # --- СОХРАНЕНИЕ ВЕСОВ В SCRIPTS ---
        model_path = os.path.join(BASE_DIR, "traffic_model.joblib")
        joblib.dump(model, model_path)

        print(f"✅ Модель обучена. Точность: {accuracy_val}%. Веса: {model_path}")
        print("-" * 30)
        print(f"📊 ОТЧЕТ ПО КАЧЕСТВУ МОДЕЛИ (Валидация):")
        print(f"   MAE:  {mae:.2f} (средняя ошибка в ТС)")
        print(f"   RMSE: {rmse:.2f}")
        print(f"   WAPE: {wape:.2f}%")
        print(f"   ИТОГОВАЯ ТОЧНОСТЬ: {accuracy_val}%")
        print("-" * 30)
        # Возвращаем ДВА значения
        return model, accuracy_val

    except Exception as e:
        print(f"❌ Ошибка обучения: {e}")
        return None, 0


def predict_and_store(model, accuracy_val):
    try:
        # Инициализация переменных (чтобы не были красными)
        p_car, p_truck, p_bus, int_score = 0, 0, 0, 1
        pred_total, pred_speed = 0, 0.0

        now = datetime.now()
        # СТРОГО 30 МИНУТ
        target_time = now + timedelta(minutes=30)

        temp, prec = get_omsk_weather()

        with psycopg2.connect(DB_URL) as conn:
            with conn.cursor() as cur:
                cur.execute("SET search_path TO user43, public;")

                # 1. Получаем текущий состав (база для пропорций)
                cur.execute("""
                            SELECT COUNT(CASE WHEN object_type = 'car' THEN 1 END),
                                   COUNT(CASE WHEN object_type = 'truck' THEN 1 END),
                                   COUNT(CASE WHEN object_type = 'bus' THEN 1 END),
                                   AVG(speed_km_h)
                            FROM user02.full_tracking_data
                            WHERE detection_time > NOW() - INTERVAL '15 minutes'
                            """)
                res = cur.fetchone()
                c_now, t_now, b_now, s_now = res[0] or 0, res[1] or 0, res[2] or 0, float(res[3] or 45)

                # 2. ПРЕДСКАЗАНИЕ (Общее число)
                input_df = pd.DataFrame([[now.hour, now.weekday(), temp, prec, c_now, t_now, b_now]],
                                        columns=['hour', 'day_of_week', 'temperature', 'precipitation', 'cars',
                                                 'trucks', 'busses'])

                pred_total = max(0, int(model.predict(input_df)[0]))

                # 3. ПРЕДСКАЗАНИЕ ПО ТИПАМ (Распределение долей)
                total_now = c_now + t_now + b_now
                if total_now > 0:
                    p_car = int(pred_total * (c_now / total_now))
                    p_truck = int(pred_total * (t_now / total_now))
                    p_bus = max(0, pred_total - (p_car + p_truck))
                else:
                    # Если данных нет, используем стандартную структуру потока
                    p_car, p_truck, p_bus = int(pred_total * 0.8), int(pred_total * 0.15), int(pred_total * 0.05)

                # 4. СКОРОСТЬ И БАЛЛ
                current_hour = now.hour
                pred_speed = round(s_now * (0.9 if pred_total > 50 else 1.0), 1)
                int_score = min(10, max(1, int(pred_total / 10)))
                is_peak = (7 <= current_hour <= 10) or (17 <= current_hour <= 20)

                # --- ВСТАВКА ДАННЫХ В БД ---
                cur.execute("""
                            INSERT INTO user02.traffic_predictions
                            (video_id, prediction_start, prediction_end, total_count,
                             cars_count, trucks_count, bus_count, intensity_score,
                             avg_speed_pred, accuracy_pct, is_peak_hour, direction)
                            VALUES (1, NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s, 'Правая полоса')
                            """, (
                                target_time,  # datetime (уже стандартный)
                                int(pred_total),  # Принудительно в стандартный int
                                int(p_car),  # Принудительно в стандартный int
                                int(p_truck),  # Принудительно в стандартный int
                                int(p_bus),  # Принудительно в standard int
                                int(int_score),  # Принудительно в standard int
                                float(pred_speed),  # Принудительно в standard float
                                float(accuracy_val),  # Принудительно в standard float
                                bool(is_peak)  # Принудительно в standard bool
                            ))

                print(
                    f"🔮 Прогноз на {target_time.strftime('%H:%M')}: {pred_total} ТС (C:{p_car}, T:{p_truck}, B:{p_bus})")

    except Exception as e:
        print(f"❌ Ошибка предсказания: {e}")


if __name__ == "__main__":
    # 1. Распаковываем ДВА значения из функции (модель и число)
    # Если написать просто model = train_model(), будет ошибка!
    model, accuracy_val = train_model()

    if model is not None:
        print(f"🚀 Запуск цикла. Точность модели: {accuracy_val}%")
        while True:
            # 2. Передаем в предсказание саму модель и её точность
            predict_and_store(model, accuracy_val)
            time.sleep(60)

