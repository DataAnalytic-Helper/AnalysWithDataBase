import cv2

# Загрузка изображения (убедитесь, что файл существует)
rtmp_url = 'rtmp://10.207.225.233:1935/stream'

if rtmp_url is not None:
    cv2.imshow('Test Window', rtmp_url)
    cv2.waitKey(0)  # Ждет нажатия любой клавиши
    cv2.destroyAllWindows()
else:
    print("Ошибка: Изображение не загружено!")