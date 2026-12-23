# Вызовы инструментов с Qwen3.5-0.8B

Ермолаев Фёдор Андреевич, М05-604б

[Архив адаптера LoRA, r = 8](https://github.com/equsatui/llm-hw3-lora/releases/download/v1.0/adapter.zip). Распакуйте его в корне проекта. В папке adapter должны оказаться adapter_config.json и adapter_model.safetensors.

Из [папки ДЗ 3](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools) скопируйте data и score.py в корень проекта для локального запуска. Не включайте данные в репозиторий.

## Colab с GPU

В Colab запуск не проверялся. Модель загрузится из Hugging Face.

```bash
pip install -r requirements.txt
python predict.py --adapter adapter --input data/test_inputs.jsonl --output answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output base.jsonl
```

Вместо папки adapter можно указать идентификатор адаптера на Hugging Face.

### Повторное обучение и оценка на проверочной выборке

```bash
python train.py --rank 8 --attention --size 800 --output trained
python predict.py --adapter trained --input data/dev.jsonl --output dev.jsonl
python score.py --pred dev.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Для оценки базовой модели замените `--adapter trained` на `--adapter none`. Для трёх примеров добавьте `--three data/train.jsonl`. Без `--attention` адаптер обучается также на MLP.

### QLoRA с NF4

Для этого опыта нужен отдельный адаптер. При обучении и проверке флаг `--quant` загружает базовые веса в NF4 через bitsandbytes.

```bash
python train.py --quant --rank 16 --size 800 --output qlora_nf4
python predict.py --quant --adapter qlora_nf4 --input data/dev.jsonl --output nf4.jsonl
python score.py --pred nf4.jsonl --ref data/dev.jsonl --errors nf4_errors.jsonl
```

## Запуск экспериментов на Mac

Замеры и файлы ответов получены на Mac. Для этого нужны Python 3.11, mlx 0.32.4, mlx-lm 0.32.2 и transformers 5.21.0. В папку ../model положите [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) с токенизатором.

```bash
python mac.py --input data/test_inputs.jsonl --output base.jsonl
python mac.py --adapter adapter --input data/test_inputs.jsonl --output answers.jsonl
```

Для повторного обучения и проверки

```bash
python mac.py --rank 8 --attention --size 800 --adapter trained
python mac.py --adapter trained --input data/dev.jsonl --output dev.jsonl
python score.py --pred dev.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Для сравнения с базой на проверочной выборке пропустите `--adapter trained`, для трёх примеров добавьте `--three`.

Для опытов с MLP уберите `--attention`, укажите ранг 8 или 16 и отдельную папку адаптера для каждого запуска. Для 4-битного опыта с рангом 16 добавьте `--quant` при обучении и генерации. В таблице приведён результат аффинной квантизации MLX на Mac. Для NF4 замеров нет.
