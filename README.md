# NLP-2, ДЗ 1 — языковая модель на TinyStories

Домашка по курсу NLP-2 (ВШЭ, магистратура «Искусственный интеллект»).
Курс: https://github.com/greedisneutral/NLP-course

Базовый декодер трансформера дополнен современными компонентами, конфигурации
сравнены при одинаковом числе обучающих токенов, лучшая обучена на TinyStories.
Всё в ноутбуке `NLP-2_hw_1.ipynb`: реализации, эксперименты, расчёты сложности, выводы.

## Что реализовано

RMSNorm, SwiGLU, RoPE, GQA, схемы внимания (local / top-k / чередование local+full),
MoE с top-1 роутингом и штрафом балансировки.

## Результат

Итоговая модель: RoPE + RMSNorm + SwiGLU + GQA (2 KV-головы) + чередование local/full,
2.4 млн параметров. Тест: NLL 2.467, PPL 11.79.
Обучение: 4000 шагов, 16.4 млн токенов, 75 с на RTX 4060 Ti.

Пример генерации:

> Once upon a time, a little fox found a blue key under a tree. The fox was scared,
> but the little fox just smiled and said "Don't worry, I'll help you get the key."

## Запуск

Нужен [uv](https://docs.astral.sh/uv/) и драйвер NVIDIA. CUDA-тулкит не нужен —
torch с CUDA приедет сам.

```bash
uv sync
```

Открыть ноутбук в VS Code или Jupyter, выбрать кернел `.venv`, выполнить ячейки
по порядку. Данные (~100 МБ) скачаются сами и закешируются в `nlp2_data/`,
чекпойнты пишутся в `nlp2_runs/` (обе папки в `.gitignore`).