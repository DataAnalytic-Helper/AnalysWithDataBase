import cv2
import numpy as np
import time
import os
import io
import psycopg2
from datetime import datetime, timedelta
from ultralytics import YOLO
from minio import Minio

#Лечение ошибок системы
os.environ['QT_QPA_FONTDIR'] = '/home/user/anaconda3/envs/spark_env/fonts/'
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


# --- КОНФИГУРАЦИЯ ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_URL = os.getenv("DB_URL", "dbname=user02 user=user02 password=gqtpb4m2z9wj host=10.207.225.233 port=5432")
RTMP_URL = os.getenv("RTMP_URL", "rtmp://10.207.225.233:1935/stream")

MINIO_ENDPOINT = "10.207.225.233:9000"
MINIO_KEY = "user02"
MINIO_SECRET = "gqtpb4m2z9wj"
BUCKET_NAME = "user02"

# --- КОНСТАНТЫ (ПРОЦЕНТЫ) ---
ROI_PERCENT_POINTS = [(0, 0.55), (0.8, 0.2), (1, 1), (0, 1)]
LINE_START_PCT = [(0.3, 0.42), (0.67, 0.75)]
LINE_END_PCT = [(0.45, 0.35), (0.8, 0.55)]
CRITICAL_DIST_M = 2
REAL_DIST_M = 3.0
LINE_THRESHOLD = 10  # Порог срабатывания в пикселях
PIXELS_PER_METER = 50
UPLOAD_INTERVAL_MIN = 15
INCIDENT_COOLDOWN = 5


# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ---

def get_pixel_coords(pts, w, h):
    """Преобразует список процентов в массив пикселей (N, 2)."""
    return np.array([(int(p[0] * w), int(p[1] * h)) for p in pts], np.int32)


def point_line_distance(px, py, x1, y1, x2, y2):
    """Расстояние от центра объекта до отрезка."""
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
    """Отправка кадра в MinIO."""
    now = datetime.now()
    filename = f"traffic_{now.strftime('%Y%m%d_%H%M%S')}.jpg"

    try:
        # 1. Кодируем изображение в формат JPG
        success, buffer = cv2.imencode('.jpg', frame)
        if success:
            # 2. Превращаем буфер в поток байтов
            file_data = io.BytesIO(buffer)

            # 3. Отправляем (добавлен параметр length!)
            minio_client.put_object(
                BUCKET_NAME,
                filename,
                file_data,
                length=len(buffer),  # <--- БЕЗ ЭТОГО БУДЕТ ОШИБКА
                content_type='image/jpeg'
            )
            log_event(f"☁️ Снимок успешно отправлен: {filename}")
    except Exception as e:
        # Выводим реальную причину ошибки для отладки
        log_event(f"❌ Ошибка MinIO: {e}")


# --- ОСНОВНОЙ ДЕТЕКТОР ---

def run_detector():
    model = YOLO("yolo11s.pt").to('cpu')
    cap = cv2.VideoCapture(RTMP_URL)
    last_upload_time = datetime.now() - timedelta(hours=1)
    prev_time = 0
    actual_fps = 60  # Лучше 25 для RTMP, 60 — это слишком много
    frame_counter = 0
    # Пытаемся получить FPS из потока
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps < 10 or fps > 100: fps = 25

    # MinIO
    minio_client = None
    try:
        minio_client = Minio(MINIO_ENDPOINT, access_key=MINIO_KEY, secret_key=MINIO_SECRET, secure=False)
        log_event("✅ MinIO подключен")
    except:
        log_event("⚠️ MinIO недоступен")

    # DB
    db_conn, cursor, db_active = None, None, False
    try:
        db_conn = psycopg2.connect(DB_URL, connect_timeout=5)
        db_conn.autocommit = True
        cursor = db_conn.cursor()
        db_active = True
        log_event("✅ БД подключена")
    except Exception as e:
        log_event(f"⚠️ БД ошибка: {e}")

    # Трекинг переменные
    frame_counter = 0
    total_cars_count = 0
    entry_frames = {}
    last_incident_time = {}
    processed_ids = set()
    final_speeds = {}
    speed_display_times = {}

# ---ДЕТЕКЦИЯ---
    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.5)
                cap = cv2.VideoCapture(RTMP_URL)
                continue

            frame_counter += 1
            h, w = frame.shape[:2]
            now_ts, now_dt = time.time(), datetime.now()
            curr_time = time.time()
            if prev_time != 0:
                time_diff = curr_time - prev_time
                if time_diff > 0:
                    actual_fps = 0.9 * actual_fps + 0.1 * (1.0 / time_diff)
            prev_time = curr_time
            # --- 1. ВОССТАНОВЛЕНИЕ КООРДИНАТ (ЛИНИИ И ROI) ---
            roi_pixels = get_pixel_coords(ROI_PERCENT_POINTS, w, h)
            l_start_pts = get_pixel_coords(LINE_START_PCT, w, h)
            l_end_pts = get_pixel_coords(LINE_END_PCT, w, h)

            # --- 2. ИНФЕРЕНС ---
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

                    # Фильтр ROI
                    if cv2.pointPolygonTest(roi_pixels, (int(cx), int(cy)), False) < 0:
                        continue

                    # --- 3. ЛОГИКА СКОРОСТИ (ПО ЛИНИЯМ) ---
                    d_start = point_line_distance(cx, cy, *l_start_pts.flatten())
                    d_end = point_line_distance(cx, cy, *l_end_pts.flatten())

                    if d_start < LINE_THRESHOLD and t_id not in entry_frames:
                        entry_frames[t_id] = frame_counter

                        # Пересечение линии финиша
                    if d_end < LINE_THRESHOLD and t_id in entry_frames and t_id not in processed_ids:
                        frames_elapsed = frame_counter - entry_frames[t_id]
                        if frames_elapsed > 3:
                            # Используем фиксированный FPS (например, 25) для стабильности
                            duration = frames_elapsed / 60.0
                            speed_val = (REAL_DIST_M / duration) * 3.6
                            final_speeds[t_id] = round(speed_val, 1)
                            processed_ids.add(t_id)
                            speed_display_times[t_id] = now_ts
                            total_cars_count += 1
                            log_event(f"🚗 ID {t_id}: {final_speeds[t_id]} km/h")

                    # --- 4. ЗАПИСЬ В БД ---
                    db_record_id = None
                    if db_active:
                        try:
                            obj_w = float((x2 - x1) / PIXELS_PER_METER)
                            obj_l = float((y2 - y1) / PIXELS_PER_METER)
                            cursor.execute("""
                                           INSERT INTO full_tracking_data
                                           (video_id, title, track_id, object_type, width, length, detection_time,
                                            x_cord_m, y_cord_m, speed_km_h, direction)
                                           VALUES (12, 'Main Stream', %s, %s, %s, %s, NOW(), %s, %s, %s,
                                                   'Правая полоса') RETURNING id
                                           """, (int(t_id), obj_type, obj_w, obj_l, float(cx / PIXELS_PER_METER),
                                                 float(cy / PIXELS_PER_METER), float(final_speeds.get(t_id, 0))))
                            res = cursor.fetchone()
                            if res: db_record_id = res[0]
                        except:
                            pass

                    active_objects.append({'id': t_id, 'db_id': db_record_id, 'cx': cx, 'cy': cy})

                    # --- 5. ОТРИСОВКА МАШИН ---
                    show_speed = t_id in speed_display_times and (now_ts - speed_display_times[t_id] < 2.0)
                    color = (0, 255, 255) if show_speed else (0, 255, 0)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"ID:{t_id} {obj_type}" + (f" | {final_speeds[t_id]} km/h" if show_speed else "")
                    cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # --- 6. ОПАСНЫЕ СБЛИЖЕНИЯ ---
                for i in range(len(active_objects)):
                    for j in range(i + 1, len(active_objects)):
                        o1, o2 = active_objects[i], active_objects[j]
                        dist_m = (((o1['cx'] - o2['cx']) ** 2 + (o1['cy'] - o2['cy']) ** 2) ** 0.5) / PIXELS_PER_METER
                        if dist_m < CRITICAL_DIST_M and o1['db_id'] and o2['db_id']:
                            pair = tuple(sorted((o1['id'], o2['id'])))
                            if pair not in last_incident_time or (
                                    now_ts - last_incident_time[pair]) > INCIDENT_COOLDOWN:
                                if db_active:
                                    try:
                                        cursor.execute(
                                            "INSERT INTO dangerous_encounters (incident_time, car1_id, car2_id, distance_m, direction) VALUES (NOW(), %s, %s, %s, 'Правая полоса')",
                                            (o1['db_id'], o2['db_id'], float(dist_m)))
                                    except:
                                        pass
                                last_incident_time[pair] = now_ts
                                if (now_dt - last_upload_time).total_seconds() >= UPLOAD_INTERVAL_MIN * 60:
                                    print("🚀 Сработал таймер! Отправка кадра в MinIO...")
                                    upload_snapshot(minio_client, frame)
                                    last_upload_time = now_dt

            # --- 7. ОТРИСОВКА ИНТЕРФЕЙСА (ЗОНЫ И ЛИНИИ) ---
            overlay = frame.copy()
            cv2.fillPoly(overlay, [roi_pixels], (255, 191, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [roi_pixels], True, (255, 191, 0), 2)

            # РИСУЕМ ЛИНИИ СТАРТА И ФИНИША
            cv2.line(frame, tuple(l_start_pts[0]), tuple(l_start_pts[1]), (0, 255, 0), 3)
            cv2.line(frame, tuple(l_end_pts[0]), tuple(l_end_pts[1]), (0, 0, 255), 3)

            cv2.imshow('Traffic Analytics', cv2.resize(frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'): break


    finally:
        cap.release()
        cv2.destroyAllWindows()
        if db_conn: db_conn.close()


if __name__ == "__main__":
    run_detector()
