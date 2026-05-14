import requests
import pandas as pd
from sqlalchemy import create_engine
import sys

# 1. КОНФИГУРАЦИЯ ПОДКЛЮЧЕНИЯ
# Указываем параметры твоей базы данных
DB_CONFIG = {
    'user': 'postgres',
    'password': 'root',
    'host': 'localhost',
    'port': '5432',
    'database': 'user02'
}


def get_weather_data():
    """Функция для получения данных из API (Open-Meteo)"""
    print("Шаг 1: Запрос данных из API...")
    # Пример: координаты (55.75, 37.61 - Москва)
    url = "https://api.open-meteo.com/v1/forecast?latitude=55.75&longitude=37.61&hourly=temperature_2m,surface_pressure"

    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        # Извлекаем почасовые данные
        hourly_data = data['hourly']
        df = pd.DataFrame(hourly_data)
        print(f"Успешно получено строк: {len(df)}")
        return df
    else:
        print(f"Ошибка API: {response.status_code}")
        sys.exit()


def save_to_postgres(df, table_name):
    """Функция для сохранения DataFrame в PostgreSQL"""
    print(f"Шаг 2: Подключение к базе данных {DB_CONFIG['database']}...")

    # Создаем строку подключения (URL)
    connection_url = (
        f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@"
        f"{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    )

    try:
        # Создаем движок SQLAlchemy
        engine = create_engine(connection_url)

        print(f"Шаг 3: Запись данных в таблицу '{table_name}'...")
        # if_exists='replace' удалит старую таблицу и создаст новую
        # index=False не записывает технический индекс Pandas в БД
        df.to_sql(table_name, engine, if_exists='replace', index=False)

        print("✅ Процесс завершен успешно!")

    except Exception as error:
        print(f"❌ Ошибка при работе с БД: {error}")


if __name__ == "__main__":
    # Запуск процесса
    weather_df = get_weather_data()
    save_to_postgres(weather_df, 'weather_forecast')