# Квадрокоптер со зрением на Milk‑V Duo 256M

Цель проекта — стабилизация коптера и распознавание объектов на одной плате с **Sophgo SG2002**. Большое ядро под Linux обслуживает камеру GC2083 и запускает YOLO11n INT8 на TPU. Малое ядро под FreeRTOS получает оценки ориентации и рассчитывает команды для четырёх моторов.

## Запуск до появления платы

Установите Python 3.12, GCC и зависимости. Если уже установили PyTorch для ДЗ1, используйте то же окружение. Для симуляции и проверки ONNX достаточно CPU.

```powershell
python -m pip install -r requirements-sg2002.txt
python -m unittest discover -s tests -v
python -m flight.simulate --csv build/sg2002/flight.csv
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m scripts.sg2002_model build/sg2002/student320.onnx --weights yolo11n.pt --size 320
```

Симулятор MuJoCo запускает C-контроллер на 250 Гц и записывает траекторию после толчка. Последняя команда экспортирует граф для компилятора Sophgo и выводит структуру модели, оценки размера весов и вычислений. Чтобы проверить детекцию и снять задержку на ПК, добавьте `--image <путь-к-фото>`.

[Архитектура SG2002, проверка бюджета, дистилляция и перенос на плату](docs/sg2002.md).

## ДЗ1. Многоклассовая воздушная детекция и анализ YOLO11s

Основной результат — [аналитический отчёт](REPORT.md). Выполнены анализ и профилирование 10-классовой архитектуры. Обучение, дистилляция и оценка mAP оставлены для ДЗ2. Веса случайно инициализированы; измерения нельзя считать качеством готового детектора.

## Что включено

- `REPORT.md` — все семь пунктов ДЗ1, результаты, гипотезы и источники.
- `scripts/profile_model.py` — воспроизводимое профилирование CUDA-forward и архитектуры.
- `scripts/plot_results.py` — графики из сохранённых измерений.
- `results/benchmark.json`, `benchmark_summary.csv` — сводные результаты и окружение.
- `results/latency_samples.csv` — 4 000 индивидуальных измерений.
- `results/architecture.json` — формы, параметры и Conv MAC по блокам.
- `results/operator_profile.*`, `profiler_metadata.json`, `profile_trace.json` — диагностический profiler; CUDA-столбцы в данном Windows-окружении являются fallback, в trace нет GPU kernels.
- `assets/latency_memory.png` и `.svg` — иллюстрация для отчёта.
- `CHECKLIST.md` — соответствие требованиям сдачи.

## Установка

Проверенное окружение: Python 3.12.9, Windows 11, NVIDIA RTX 4060 Ti, драйвер 610.88. Нужен CUDA-совместимый PyTorch. Используйте отдельное окружение:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Затем:

```powershell
python scripts/profile_model.py --output results_reproduced
python scripts/plot_results.py --results results_reproduced --output assets_reproduced
```

Не направляйте новый запуск в `results`, если хотите сохранить приложенный оригинальный эксперимент. Для быстрой проверки используйте `--warmup 10 --iterations 10 --rounds 1 --skip-profiler`; это smoke-run, его статистика не заменяет основной эксперимент.

В benchmark нет NMS, preprocessing, чтения изображений и CPU→GPU: вход уже на GPU. Масштаб `s`, 10 классов, batch=1; случайная инициализация seed=42. Данные VisDrone и обученные веса для этого измерения не требуются.

Прогрев и ожидание завершения CUDA включены в методику. Ведутся отдельные wall-clock и CUDA Event времена. CUDA Event измеряет интервал stream, включая возможные паузы между командами, а не только сумму длительностей kernels. Частоты GPU не фиксируются; повторные результаты могут отличаться.

## Сдача

Публичный репозиторий: [BorisTerminator/visdrone-yolo-distillation](https://github.com/BorisTerminator/visdrone-yolo-distillation).

Основной файл для проверки ДЗ1 — [REPORT.md](REPORT.md). Форма сдачи в исходных материалах не предоставлена; отправка формы пока не выполнена.

Чужие датасеты, веса и исходники Ultralytics в пакет не включены. Для них действуют условия соответствующих проектов; ссылки приведены в отчёте.
