# Фото для Golden Dataset

Для ручного тестирования доступны [шесть реальных неисправностей с фотографиями и пояснениями](diagnostics/README.md). Они не входят в автоматическую оценку.

В манифесте 13 кейсов. Для G11 уже используется фото платы из `web_samples/14_mini_breadboard_led_resistor.jpg`, а для G12 — синтетическое изображение платы со стикером из теста OCR. Оба кейса должны блокироваться до построения Netlist. Проверка с настоящим OCR:

```powershell
python -m evaluation.run --vision app.agents.vision:eval_factory --only G11 G12
```

Для G13 подключено [фото Arduino Uno с красным LED](web_samples_extended/01_bb_adafruit_arduino_led.jpg). В уроке автора указаны источник 5 В и последовательный резистор 270 Ом. [Схема и фотография Adafruit](https://learn.adafruit.com/adafruit-arduino-lesson-2-leds/leds?view=all)

Для G04 используется [оригинальный снимок Utku](G04_rail_short.jpg). Автор указал напряжение 5 В. Оба полюса источника и выводы амперметра оказались на одном участке шины. [Описание случая](https://electronics.stackexchange.com/q/207432) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

Для G10 используется [оригинальный снимок user98663](G10_unknown_module.jpg). Автор сообщил о маркировке M7 на обороте. Три вывода видны, допустимый ток по этому изображению не установлен. [Описание детали](https://electronics.stackexchange.com/q/281386) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

Для остальных восьми кейсов (G01–G03 и G05–G09) нужны подтверждённые снимки по таблице. Для ошибочных схем используйте фотографии обесточенных учебных макетов или снимки, уже размеченные преподавателем. Включать питание для фото не требуется. В режиме по умолчанию раннер воспроизводит эталонный Netlist; в режиме реального Vision отсутствие указанного фото останавливает прогон.

| Файл | Что снять |
| --- | --- |
| `G01_led_reversed.jpg` | Светодиод с резистором 220 Ом, светодиод перевёрнут (длинная ножка на минусе) |
| `G02_resistor_10ohm.jpg` | Та же схема, резистор 10 Ом (коричневый, чёрный, чёрный) |
| `G03_bc547_ce_swapped.jpg` | Ключ на BC547, коллектор и эмиттер перепутаны |
| `G05_led_no_resistor.jpg` | Светодиод напрямую от 5 В |
| `G06_cap_reversed.jpg` | Электролитический конденсатор полосой «−» на плюс |
| `G07_wire_covers_cathode.jpg` | Провод лежит поверх контакта катода |
| `G08_blurry_resistor.jpg` | Резистор не в фокусе, полосы не читаются |
| `G09_led_polarity_hidden.jpg` | Ножки светодиода не видны (закрыты корпусом или проводом) |


## Расширенные реальные фото для CV и YOLO

- `web_samples/` — базовые **16 реальных фото** (`01`–`16`), проверяются в юнит-тестах [tests/test_yolo_and_cv_examples.py](../../tests/test_yolo_and_cv_examples.py).
- `web_samples_extended/` — расширенный набор из **37 новых реальных фото** по 5 категориям (breadboard, perfboard/stripboard, однослойные PCB, модули ESP32/Pico/LM2596/реле, сгоревшие/проблемные платы) с источниками в [web_samples_extended/SOURCES.md](web_samples_extended/SOURCES.md).
