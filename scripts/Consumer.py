import json
import io
import base64
import psycopg2
from datetime import datetime
from confluent_kafka import Consumer, KafkaError
from minio import Minio

# --- КОНФИГУРАЦИЯ ---
KAFKA_CONFIG = {
    'bootstrap.servers': 'localhost:9092',
    'group.id': 'storage_group',
    'auto.offset.reset': 'earliest'
}

DB_URL = "dbname=user02 user=user02 password=gqtpb4m2z9wj host=2.nntc.nnov.ru port=5555"
MINIO_ENDPOINT = "2.nntc.nnov.ru:9000"
MINIO_KEY = "user02"
MINIO_SECRET = "gqtpb4m2z9wj"
BUCKET_NAME = "user02"

# Глобальный кэш погоды
last_known_weather = {
    'temp': None,
    'hum': None,
    'desc': "Нет данных"
}

# Инициализация
consumer = Consumer(KAFKA_CONFIG)
consumer.subscribe(['traffic_raw'])
minio_client = Minio(MINIO_ENDPOINT, access_key=MINIO_KEY, secret_key=MINIO_SECRET, secure=False)
db_conn = psycopg2.connect(DB_URL)
db_conn.autocommit = True
cursor = db_conn.cursor()

def get_actual_system_id(track_id, obj_type, ts, payload, img_path):
    """Находит или создает системный ID со всеми метаданными"""
    cursor.execute("""
        SELECT id FROM full_tracking_data 
        WHERE track_id = %s 
        AND detection_time > (CAST(%s AS TIMESTAMP) - INTERVAL '5 minutes')
        ORDER BY detection_time DESC LIMIT 1
    """, (track_id, ts))
    res = cursor.fetchone()

    if res:
        return res[0]
    else:
        # Пишем в full_tracking_data, используя кэш погоды
        cursor.execute(
            """INSERT INTO full_tracking_data 
               (track_id, object_type, detection_time, speed_km_h, direction, 
                width, length, x_cord_m, y_cord_m, 
                temperature, humidity, weather_desc, path) 
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (track_id, obj_type, ts, payload.get('speed'), payload.get('direction'),
             payload.get('width'), payload.get('length'), payload.get('x_cord_m'), payload.get('y_cord_m'),
             last_known_weather['temp'], last_known_weather['hum'], last_known_weather['desc'], img_path)
        )
        return cursor.fetchone()[0]

def process_message(msg_data):
    global last_known_weather
    event_type = msg_data.get("event_type")
    ts = msg_data.get("timestamp")

    # Обновление погоды
    weather_update = msg_data.get("weather")
    if weather_update and isinstance(weather_update, dict):
        if weather_update.get('temp') is not None: last_known_weather['temp'] = weather_update.get('temp')
        if weather_update.get('hum') is not None: last_known_weather['hum'] = weather_update.get('hum')
        if weather_update.get('desc') is not None: last_known_weather['desc'] = weather_update.get('desc')

    # MinIO
    file_name = f"data_logs/{event_type}/{ts.replace(':', '-')}_{msg_data.get('track_id', 'incident')}.json"
    img_b64 = msg_data.get("image_data")
    img_path = None
    if img_b64:
        img_path = f"images/{event_type}/{ts.replace(':', '-')}.jpg"
        img_bytes = base64.b64decode(img_b64)
        minio_client.put_object(BUCKET_NAME, img_path, io.BytesIO(img_bytes), length=len(img_bytes), content_type='image/jpeg')

    log_payload = msg_data.copy()
    log_payload['applied_weather'] = last_known_weather
    if 'image_data' in log_payload: del log_payload['image_data']

    try:
        json_data = json.dumps(log_payload, ensure_ascii=False).encode('utf-8')
        minio_client.put_object(BUCKET_NAME, file_name, io.BytesIO(json_data), length=len(json_data), content_type='application/json')
    except Exception as e: print(f"❌ Ошибка MinIO: {e}")

    # БД
    try:
        if event_type == "speed":
            get_actual_system_id(msg_data.get('track_id'), msg_data.get('object_type'), ts, msg_data, img_path)
            print(f"✅ Скорость {msg_data.get('track_id')} сохранена")

        elif event_type == "incident":
            sys_id1 = get_actual_system_id(msg_data['car1']['id'], msg_data['car1']['type'], ts, msg_data, img_path)
            sys_id2 = get_actual_system_id(msg_data['car2']['id'], msg_data['car2']['type'], ts, msg_data, img_path)

            # ИСПРАВЛЕНО: Теперь тут incident_time
            cursor.execute(
                """INSERT INTO dangerous_encounters (incident_time, car1_id, car2_id, distance_m, direction) 
                   VALUES (%s, %s, %s, %s, %s)""",
                (ts, sys_id1, sys_id2, msg_data.get('distance_m'), "Правая полоса")
            )
            print(f"🚨 Инцидент {sys_id1}-{sys_id2} записан")

    except Exception as e: print(f"❌ Ошибка БД: {e}")

def run_consumer():
    print("🚀 Consumer запущен...")
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None: continue
            if msg.error(): print(msg.error()); break
            try:
                data = json.loads(msg.value().decode('utf-8'))
                process_message(data)
            except Exception as e: print(f"❌ Ошибка парсинга: {e}")
    finally:
        consumer.close()
        db_conn.close()

if __name__ == "__main__":
    run_consumer()