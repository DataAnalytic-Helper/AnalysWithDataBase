import cv2
import numpy as np
import time
import os
import io
import psycopg2
import requests  # Библиотека для запросов к API погоды
from datetime import datetime, timedelta
from ultralytics import YOLO
from minio import Minio

# --- КОНФИГУРАЦИЯ СИСТЕМЫ ---
os.environ['QT_QPA_FONTDIR'] = '/home/user/anaconda3/envs/spark_env/fonts/'
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# --- КОНФИГУРАЦИЯ БАЗЫ И ХРАНИЛИЩА ---
DB_URL = os.getenv("DB_URL", "dbname=user02 user=user02 password=gqtpb4m2z9wj host=10.207.225.233 port=5432")
RTMP_URL = os.getenv("RTMP_URL", "rtmp://195.122.224.227:6666/live/test")
MINIO_ENDPOINT = "10.207.225.233:9000"
MINIO_KEY = "user02"
MINIO_SECRET = "gqtpb4m2z9wj"
BUCKET_NAME = "user02"

# --- НАСТРОЙКИ ПОГОДЫ (API) ---
# Для работы нужен ключ с сайта openweathermap.org
WEATHER_API_KEY = "ВАШ_КЛЮЧ_API"
CITY_NAME = "Moscow"
WEATHER_UPDATE_INTERVAL = 900  # 15 минут в секундах

# --- ГЕОМЕТРИЧЕСКИЕ КОНСТАНТЫ ---
ROI_PERCENT_POINTS = [(0, 0.55), (0.8, 0.2), (1, 1), (0, 1)]
LINE_START_PCT = [(0.3, 0.42), (0.67, 0.75)]
LINE_END_PCT = [(0.45, 0.35), (0.8, 0.55)]
CRITICAL_DIST_M = 2
REAL_DIST_M = 3.0
LINE_THRESHOLD = 10
PIXELS_PER_METER = 50
UPLOAD_INTERVAL_MIN = 15
INCIDENT_COOLDOWN = 5


# --- ФУНКЦИИ РАБОТЫ С ПОГОДОЙ ---

def get_weather(city, api_key):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric&lang=ru"
        response = requests.get(url, timeout=5)

        # Если код 200 — всё отлично
        if response.status_code == 200:
            data = response.json()
            return {
                "temp": data['main']['temp'],
                "hum": data['main']['humidity'],
                "desc": data['weather'][0]['description']
            }
        else:
            # Если код не 200, выводим причину в консоль
            print(f"⚠️ Ошибка API Погоды! Код: {response.status_code}, Сообщение: {response.text}")

    except Exception as e:
        print(f"❌ Сетевая ошибка (нет интернета или таймаут): {e}")

    return {"temp": 0, "hum": 0, "desc": "Данные недоступны"}


# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ---

def get_pixel_coords(pts, w, h):
    return np.array([(int(p[0] * w), int(p[1] * h)) for p in pts], np.int32)


def point_line_distance(px, py, x1, y1, x2, y2):
    line_vec = np.array([x2 - x1, y2 - y1])
    p_vec = np.array([px - x1, py - y1])
    line_len_sq = np.sum(line_vec ** 2)
    if line_len_sq == 0: return np.linalg.norm(p_vec)
    t = np.clip(np.dot(p_vec, line_vec) / line_len_sq, 0, 1)
    nearest = line_vec * t
    return np.linalg.norm(p_vec - nearest)


def log_event(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def upload_snapshot(minio_client, frame):
    now = datetime.now()
    filename = f"traffic_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
    try:
        success, buffer = cv2.imencode('.jpg', frame)
        if success:
            file_data = io.BytesIO(buffer)
            minio_client.put_object(BUCKET_NAME, filename, file_data, length=len(buffer), content_type='image/jpeg')
            log_event(f"☁️ Снимок отправлен: {filename}")
    except Exception as e:
        log_event(f"❌ Ошибка MinIO: {e}")


# --- ОСНОВНОЙ ЦИКЛ ДЕТЕКЦИИ ---

def run_detector():
    # Инициализация моделей и соединений
    model = YOLO("yolo11s.pt").to('cpu')
    cap = cv2.VideoCapture(RTMP_URL)

    # Переменные для погоды
    weather_data = {"temp": 0, "hum": 0, "desc": "Загрузка..."}
    last_weather_update = 0

    # Подключение к MinIO
    minio_client = None
    try:
        minio_client = Minio(MINIO_ENDPOINT, access_key=MINIO_KEY, secret_key=MINIO_SECRET, secure=False)
        log_event("✅ MinIO подключен")
    except:
        log_event("⚠️ MinIO недоступен")

    # Подключение к БД
    db_conn, cursor, db_active = None, None, False
    try:
        db_conn = psycopg2.connect(DB_URL, connect_timeout=5)
        db_conn.autocommit = True
        cursor = db_conn.cursor()
        db_active = True
        log_event("✅ БД подключена")
    except Exception as e:
        log_event(f"⚠️ БД ошибка: {e}")

    # Трекинг
    entry_frames = {}
    processed_ids = set()
    final_speeds = {}
    speed_display_times = {}
    last_incident_time = {}
    last_upload_time = datetime.now() - timedelta(hours=1)
    frame_counter = 0

    try:
        while True:
            # 1. Обновление погоды по таймеру
            current_ts = time.time()
            if current_ts - last_weather_update > WEATHER_UPDATE_INTERVAL:
                weather_data = get_weather(CITY_NAME, WEATHER_API_KEY)
                last_weather_update = current_ts
                log_event(f"Обновлена погода: {weather_data['temp']}°C, {weather_data['desc']}")

            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.5)
                cap = cv2.VideoCapture(RTMP_URL)
                continue

            frame_counter += 1
            h, w = frame.shape[:2]

            # Координаты зон
            roi_pixels = get_pixel_coords(ROI_PERCENT_POINTS, w, h)
            l_start_pts = get_pixel_coords(LINE_START_PCT, w, h)
            l_end_pts = get_pixel_coords(LINE_END_PCT, w, h)

            # Детекция и трекинг
            results = model.track(frame, persist=True, verbose=False, classes=[2, 3, 5, 7])

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                clss = results[0].boxes.cls.cpu().numpy().astype(int)
                active_objects = []

                for i in range(len(ids)):
                    x1, y1, x2, y2 = boxes[i]
                    t_id, cx, cy = ids[i], (x1 + x2) / 2, (y1 + y2) / 2
                    obj_type = model.names[clss[i]]

                    if cv2.pointPolygonTest(roi_pixels, (int(cx), int(cy)), False) < 0:
                        continue

                    # Расчет скорости
                    d_start = point_line_distance(cx, cy, *l_start_pts.flatten())
                    d_end = point_line_distance(cx, cy, *l_end_pts.flatten())

                    if d_start < LINE_THRESHOLD and t_id not in entry_frames:
                        entry_frames[t_id] = frame_counter

                    if d_end < LINE_THRESHOLD and t_id in entry_frames and t_id not in processed_ids:
                        frames_elapsed = frame_counter - entry_frames[t_id]
                        if frames_elapsed > 3:
                            duration = frames_elapsed / 25.0  # Исправлено на константный FPS
                            speed_val = (REAL_DIST_M / duration) * 3.6
                            final_speeds[t_id] = round(speed_val, 1)
                            processed_ids.add(t_id)
                            speed_display_times[t_id] = current_ts

                    # Сохранение в БД с учетом погоды
                    db_record_id = None
                    if db_active:
                        try:
                            cursor.execute("""
                                INSERT INTO full_tracking_data 
                                (video_id, track_id, object_type, speed_km_h, 
                                 temperature, humidity, weather_desc, detection_time)
                                VALUES (12, %s, %s, %s, %s, %s, %s, NOW()) RETURNING id
                            """, (int(t_id), obj_type, float(final_speeds.get(t_id, 0)),
                                  weather_data['temp'], weather_data['hum'], weather_data['desc']))
                            res = cursor.fetchone()
                            if res: db_record_id = res[0]
                        except:
                            pass

                    active_objects.append({'id': t_id, 'db_id': db_record_id, 'cx': cx, 'cy': cy})

                    # Отрисовка
                    show_speed = t_id in speed_display_times and (current_ts - speed_display_times[t_id] < 2.0)
                    color = (0, 255, 255) if show_speed else (0, 255, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"ID:{t_id} {obj_type} {final_speeds.get(t_id, '')} km/h"
                    cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Визуализация интерфейса
            # Вывод погоды на экран
            w_label = f"Weather: {weather_data['temp']}C, {weather_data['desc']}"
            cv2.putText(frame, w_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # Отрисовка зон
            overlay = frame.copy()
            cv2.fillPoly(overlay, [roi_pixels], (255, 191, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.line(frame, tuple(l_start_pts[0]), tuple(l_start_pts[1]), (0, 255, 0), 2)
            cv2.line(frame, tuple(l_end_pts[0]), tuple(l_end_pts[1]), (0, 0, 255), 2)

            cv2.imshow('Traffic Analytics + Weather', cv2.resize(frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if db_conn: db_conn.close()


if __name__ == "__main__":
    run_detector()