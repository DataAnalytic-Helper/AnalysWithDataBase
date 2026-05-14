import cv2
import numpy as np
import time
import os
import io
import psycopg2
from datetime import datetime, timedelta
from ultralytics import YOLO
from minio import Minio
import requests
from confluent_kafka import Producer
import json
import base64

# Лечение ошибок системы
os.environ['QT_QPA_FONTDIR'] = '/home/user/anaconda3/envs/spark_env/fonts/'
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# --- KAFKA ---
KAFKA_CONFIG = {
    'bootstrap.servers': 'localhost:9092',
    'client.id': 'traffic_detector_v1',
    'message.max.bytes': 10485760  # Увеличиваем лимит сообщения
}
producer = Producer(KAFKA_CONFIG)


def delivery_report(err, msg):
    if err is not None:
        print(f"❌ Ошибка доставки: {err}")
    else:
        print(f"✅ Данные в Kafka! (Topic: {msg.topic()})")


# --- КОНФИГУРАЦИЯ ---
DB_URL = os.getenv("DB_URL", "dbname=user02 user=user02 password=gqtpb4m2z9wj host=2.nntc.nnov.ru port=5555")
RTMP_URL = os.getenv("RTMP_URL", "rtmp://195.122.224.227:6666/live/test")
MINIO_ENDPOINT = "2.nntc.nnov.ru:9000"
MINIO_KEY = "user02"
MINIO_SECRET = "gqtpb4m2z9wj"
BUCKET_NAME = "user02"

ROI_PERCENT_POINTS = [(0, 0.55), (0.8, 0.2), (1, 1), (0, 1)]
LINE_START_PCT = [(0.3, 0.42), (0.67, 0.75)]
LINE_END_PCT = [(0.45, 0.35), (0.8, 0.55)]
CRITICAL_DIST_M = 2
REAL_DIST_M = 3.0
LINE_THRESHOLD = 10
PIXELS_PER_METER = 50
UPLOAD_INTERVAL_MIN = 15
INCIDENT_COOLDOWN = 5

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


def get_weather():
    API_KEY = "26b896959a46c7eb4b2230606438d586"
    LAT, LON = 56.0024, 44.1986
    url = f"https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": LAT, "lon": LON, "appid": API_KEY, "units": "metric", "lang": "ru"}
    try:
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return {"temperature": data["main"]["temp"], "humidity": data["main"]["humidity"],
                    "description": data["weather"][0]["description"]}
        return None
    except:
        return None


def upload_snapshot(minio_client, frame):
    now = datetime.now()
    filename = f"traffic_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
    try:
        success, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if success:
            minio_client.put_object(BUCKET_NAME, filename, io.BytesIO(buffer), length=len(buffer),
                                    content_type='image/jpeg')
            log_event(f"☁️ Снимок отправлен: {filename}")
    except Exception as e:
        log_event(f"❌ Ошибка MinIO: {e}")


# --- ОСНОВНОЙ ДЕТЕКТОР ---
def run_detector():
    model = YOLO("yolo11s.pt").to('cpu')
    cap = cv2.VideoCapture(RTMP_URL)
    last_upload_time = datetime.now() - timedelta(hours=1)

    prev_time = 0
    actual_fps = 60
    total_cars_count = 0

    minio_client = None
    try:
        minio_client = Minio(MINIO_ENDPOINT, access_key=MINIO_KEY, secret_key=MINIO_SECRET, secure=False)
        log_event("✅ MinIO подключен")
    except:
        log_event("⚠️ MinIO недоступен")

    frame_counter = 0
    entry_frames, last_incident_time, processed_ids = {}, {}, set()
    final_speeds, speed_display_times = {}, {}

    current_weather = get_weather()
    last_weather_update = time.time()

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.5)
                cap = cv2.VideoCapture(RTMP_URL)
                continue

            if time.time() - last_weather_update > 1800:
                current_weather = get_weather()
                last_weather_update = time.time()

            frame_counter += 1
            h, w = frame.shape[:2]
            now_ts, now_dt = time.time(), datetime.now()

            curr_time = time.time()
            if prev_time != 0:
                time_diff = curr_time - prev_time
                if time_diff > 0:
                    actual_fps = 0.9 * actual_fps + 0.1 * (1.0 / time_diff)
            prev_time = curr_time

            roi_pixels = get_pixel_coords(ROI_PERCENT_POINTS, w, h)
            l_start_pts = get_pixel_coords(LINE_START_PCT, w, h)
            l_end_pts = get_pixel_coords(LINE_END_PCT, w, h)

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

                    # 1. ВЫЧИСЛЕНИЕ ГАБАРИТОВ ОБЪЕКТА (для колонок width и length)
                    obj_w = float(x2 - x1)
                    obj_h = float(y2 - y1)

                    # 2. ВЫЧИСЛЕНИЕ НАПРАВЛЕНИЯ (Правая полоса / Левая полоса)
                    # Если центр объекта правее середины экрана - правая полоса.
                    direction = "Правая полоса" if cx > (w / 2) else "Левая полоса"

                    # --- ЛОГИКА СКОРОСТИ ---
                    d_start = point_line_distance(cx, cy, *l_start_pts.flatten())
                    d_end = point_line_distance(cx, cy, *l_end_pts.flatten())

                    if d_start < LINE_THRESHOLD and t_id not in entry_frames:
                        entry_frames[t_id] = frame_counter

                    if d_end < LINE_THRESHOLD and t_id in entry_frames and t_id not in processed_ids:
                        frames_elapsed = frame_counter - entry_frames[t_id]
                        if frames_elapsed > 3:
                            duration = frames_elapsed / 60.0
                            speed_val = (REAL_DIST_M / duration) * 3.6
                            final_speeds[t_id] = round(speed_val, 1)
                            processed_ids.add(t_id)
                            speed_display_times[t_id] = now_ts
                            total_cars_count += 1

                            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                            image_base64 = base64.b64encode(buffer).decode('utf-8')

                            kafka_payload = {
                                "event_type": "speed",
                                "track_id": int(t_id),
                                "object_type": obj_type,
                                "speed": float(final_speeds[t_id]),
                                "direction": direction, # Передаем вычисленное направление
                                "width": round(obj_w, 6), # Передаем вычисленную ширину
                                "length": round(obj_h, 6), # Передаем вычисленную длину
                                "x_cord_m": round(float(cx), 5),
                                "y_cord_m": round(float(cy), 5),
                                "weather": {
                                    "temp": current_weather["temperature"] if current_weather else None,
                                    "hum": current_weather["humidity"] if current_weather else None,
                                    "desc": current_weather["description"] if current_weather else None
                                },
                                "image_data": image_base64,
                                "timestamp": datetime.now().isoformat()
                            }
                            print(final_speeds[t_id])
                            producer.produce('traffic_raw', json.dumps(kafka_payload).encode('utf-8'),
                                             callback=delivery_report)
                            producer.poll(0)

                    # 3. ДОБАВЛЯЕМ direction В СПИСОК АКТИВНЫХ ОБЪЕКТОВ ДЛЯ ИНЦИДЕНТОВ
                    active_objects.append({'id': t_id, 'type': obj_type, 'cx': cx, 'cy': cy, 'dir': direction})

                    # ОТРИСОВКА (Без изменений)
                    show_speed = t_id in speed_display_times and (now_ts - speed_display_times[t_id] < 2.0)
                    color = (0, 255, 255) if show_speed else (0, 255, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"ID:{t_id} {obj_type}" + (f" | {final_speeds[t_id]} km/h" if show_speed else "")
                    cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # --- ОПАСНЫЕ СБЛИЖЕНИЯ ---
                for i in range(len(active_objects)):
                    for j in range(i + 1, len(active_objects)):
                        o1, o2 = active_objects[i], active_objects[j]
                        dist_m = (((o1['cx'] - o2['cx']) ** 2 + (o1['cy'] - o2['cy']) ** 2) ** 0.5) / PIXELS_PER_METER
                        if dist_m < CRITICAL_DIST_M:
                            pair = tuple(sorted((o1['id'], o2['id'])))
                            if pair not in last_incident_time or (
                                    now_ts - last_incident_time[pair]) > INCIDENT_COOLDOWN:

                                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                                _, buffer = cv2.imencode('.jpg', frame, encode_param)

                                incident_payload = {
                                    "event_type": "incident",
                                    "car1": {"id": int(o1['id']), "type": o1['type']},
                                    "car2": {"id": int(o2['id']), "type": o2['type']},
                                    "distance_m": round(float(dist_m), 2),
                                    "direction": o1['dir'], # ДОБАВЛЕНО НАПРАВЛЕНИЕ В ИНЦИДЕНТ
                                    "image_data": base64.b64encode(buffer).decode('utf-8'),
                                    "weather": current_weather,
                                    "timestamp": datetime.now().isoformat()
                                }
                                producer.produce('traffic_raw', json.dumps(incident_payload).encode('utf-8'),
                                                 callback=delivery_report)
                                producer.poll(0)
                                last_incident_time[pair] = now_ts

                                if (now_dt - last_upload_time).total_seconds() >= UPLOAD_INTERVAL_MIN * 60:
                                    upload_snapshot(minio_client, frame)
                                    last_upload_time = now_dt

            # Отрисовка ROI и линий (Без изменений)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [roi_pixels], (255, 191, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [roi_pixels], True, (255, 191, 0), 2)
            cv2.line(frame, tuple(l_start_pts[0]), tuple(l_start_pts[1]), (0, 255, 0), 3)
            cv2.line(frame, tuple(l_end_pts[0]), tuple(l_end_pts[1]), (0, 0, 255), 3)

            # Вывод инфо (Без изменений)
            cv2.putText(frame, f"FPS: {int(actual_fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Cars: {total_cars_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            cv2.imshow('Traffic Analytics', cv2.resize(frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        producer.flush()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detector()