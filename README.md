## Данные

- [Исходный Supervisely Person Dataset](https://github.com/supervisely-ecosystem/persons): полная версия 5711 изображений; GitHub-пример содержит лишь 595.
- [Полная версия, зеркало издателя](https://github.com/dataset-ninja/supervisely-persons/blob/main/DOWNLOAD.md).
- [Формат Supervisely](https://developer.supervisely.com/api-references/supervisely-annotation-json-format).

## Установка

Python 3.12. В отдельном окружении:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Модель и эксперименты

U-Net с энкодером ResNet-18, предварительно обученным **на классификации ImageNet**, и случайно инициализированным декодером. Четыре блока декодера объединяют признаки энкодера через skip connections. Выход — один канал logits, sigmoid и фиксированный порог 0,5. Для инференса поля удаляются и вероятности возвращаются в исходное разрешение до пороговой обработки.

| Эксперимент       | Эпохи | Функция ошибки  | Аугментации                                |
| ----------------- | ----: | --------------- | ------------------------------------------ |
| baseline_bce      |     5 | BCE             | нет                                        |
| unet_bce_dice_aug |    15 | BCE + soft Dice | горизонтальное отражение, яркость/контраст |

Оба запуска: AdamW, lr=0,0003, weight_decay=0,0001, cosine decay, batch=16, mixed precision на CUDA. Это сравнение двух практических режимов, **не изолированная абляция**: одновременно меняются длительность, loss и аугментации, поэтому нельзя приписывать разницу единственному фактору.

Лучший checkpoint каждого запуска выбирается по foreground IoU на validation. Итоговая модель — checkpoint с максимальным validation IoU среди запусков. Test не используется для выбора эпохи, порога или конфигурации. Оценка обеих заранее определённых конфигураций на test выполняется после завершения обучения.

## Метрики и результаты

`results/metrics.csv`: foreground IoU, Dice, precision, recall и pixel accuracy, суммирование TP/FP/FN/TN по всем допустимым пикселям test (**micro**). IoU = TP/(TP+FP+FN); Dice = 2TP/(2TP+FP+FN). Значения при нулевом знаменателе определены как 0. Pixel accuracy приводится справочно: большое количество фона делает её недостаточной оценкой качества.

Метрики считаются при разрешении модели **256×256**, без neutral и полей. Это не оценка точности границ в исходном разрешении. `selected_model.json` также содержит средние IoU/Dice по изображениям. Контрольные варианты «всё фон» и «всё человек» помогают проверить осмысленность результата.

`*_per_image.csv` содержит ошибки по каждому изображению. `*_examples.jpg` показывает три худших, три средних и три лучших примера по IoU — это явно выбранные диагностические примеры, а не случайная иллюстрация качества. Порядок колонок: фото, эталон, прогноз, ошибки. Красный — ложное выделение, синий — пропуск, серый — ignore. `learning_curves.png` — динамика обучения. Значения loss двух режимов напрямую не сравниваются, поскольку функции ошибки различаются.

## Запуск

```bash
python infer.py --weights ../person-unet-weights.pt --image photo.jpg --out prediction.png
```

## Методические источники

- Ronneberger O., Fischer P., Brox T. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015. В проекте используется модификация с ResNet-энкодером, а не точная исходная архитектура статьи.
- [Torchvision 0.21: ResNet-18 и ImageNet-веса](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html).
