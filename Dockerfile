# Базовый образ с Python 3.10
FROM eclipse-temurin:17-jdk-jammy

# Устанавливаем Python + pip
RUN apt-get update && apt-get install -y python3 python3-pip curl git && \
    ln -s /usr/bin/python3 /usr/bin/python


# Копируем requirements в контейнер
COPY requirements.txt /app/requirements.txt

# Устанавливаем зависимости
RUN pip3 install --no-cache-dir -r /app/requirements.txt

# Создаем рабочую директорию
WORKDIR /app

# Копируем проект
COPY . /app

# Устанавливаем переменные окружения для Spark
ENV PYSPARK_PYTHON=python
ENV PYSPARK_DRIVER_PYTHON=python

# Команда по умолчанию
CMD ["python3", "src/main.py"]