# ДЗ1: многоклассовая воздушная детекция и анализ YOLO11s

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
