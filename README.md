\# Vehicle Detection Project



Система обнаружения автомобилей различных типов на изображениях и видео с использованием современных архитектур детекции объектов.



\## Содержание



\- \[Описание проекта](#описание-проекта)

\- \[Архитектура](#архитектура)

\- \[Установка и запуск](#установка-и-запуск)

\- \[Использование](#использование)

\- \[Эксперименты](#эксперименты)

\- \[Деплой](#деплой)



\## Описание проекта



Проект разработан в рамках практики 09.04.01, 09.04.02 и включает:



\- Сравнение архитектур детекции: YOLO, RT-DETR, Faster R-CNN, RetinaNet

\- Обучение и дообучение моделей на COCO датасете

\- Полный MLOps пайплайн с MLflow и DVC

\- REST API сервис с FastAPI

\- Docker контейнеризация

\- Веб-интерфейс на Streamlit

\- Мониторинг с Prometheus и Grafana





\## Установка и запуск



\### Требования

\- Docker 20.10+

\- NVIDIA Docker (для GPU)

\- Python 3.9+

\- CUDA 11.8 (для GPU)



\### Быстрый старт



```bash

\# Клонирование репозитория

git clone https://github.com/your-username/vehicle-detection-project.git

cd vehicle-detection-project



\# Запуск с Docker Compose

docker-compose -f docker/docker-compose.yml up -d



\# Запуск Smoke Tests

python tests/smoke\_test.py



