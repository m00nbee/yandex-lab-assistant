# База даташитов для RAG

16 документов, 588 страниц. Требование курса: не меньше 10 документов и 50 страниц. Все файлы взяты с сайтов производителей или дистрибьюторов (по состоянию на 05.12.2026).

| Файл | Деталь | Стр. | Источник |
| --- | --- | ---: | --- |
| `led_red_5mm_rapid.pdf` | Светодиод 5 мм красный OSSR5164A | 1 | <https://static.rapidonline.com/pdf/55-1796.pdf> |
| `led_red_5mm_optosupply.pdf` | Светодиод 5 мм красный OSR5JA5E34B | 2 | <https://akizukidenshi.com/goodsaffix/OSR5JA5E34B.pdf> |
| `led_red_5mm_foryard.pdf` | Светодиод 5 мм красный FYL-5013HD1C | 5 | <https://ece.au.dk/fileadmin/www.ase.au.dk/Billeder/Laboratorier_og_vaerksteder/Elektronikvaerktedet/Datasheet/halvleder/rodLED_3036853.pdf> |
| `resistor_carbon_film_yageo_cfr.pdf` | Углеродистые резисторы Yageo CFR | 16 | <https://cdn.sparkfun.com/assets/a/9/3/0/e/yageo-cfr_datasheet.pdf> |
| `electrolytic_capacitor_tdk_general.pdf` | Электролитические конденсаторы: общие сведения, полярность | 40 | <https://www.tdk-electronics.tdk.com/download/530704/99d088dd0d238ab7f88c9bdaf8d0da02/pdf-generaltechnicalinformation.pdf> |
| `electrolytic_capacitor_vishay_142rhs.pdf` | Конденсаторы Vishay 142 RHS | 9 | <https://www.vishay.com/docs/28402/142rhs.pdf> |
| `bc547_onsemi.pdf` | BC546–BC548 | 8 | <https://www.onsemi.com/pdf/datasheet/bc546-d.pdf> |
| `2n2222_onsemi.pdf` | P2N2222A | 8 | <https://www.onsemi.com/pdf/datasheet/p2n2222a-d.pdf> |
| `2n3904_onsemi.pdf` | 2N3903, 2N3904 | 9 | <https://www.onsemi.com/pdf/datasheet/2n3903-d.pdf> |
| `1n4007_onsemi.pdf` | 1N4001–1N4007 | 7 | <https://www.onsemi.com/pdf/datasheet/1n4001-d.pdf> |
| `lm7805_onsemi.pdf` | MC7800 (7805) | 29 | <https://www.onsemi.com/pdf/datasheet/mc7800-d.pdf> |
| `lm317_ti.pdf` | LM317 | 45 | <https://www.ti.com/lit/ds/symlink/lm317.pdf> |
| `ams1117.pdf` | AMS1117 | 8 | <http://www.advanced-monolithic.com/pdf/ds1117.pdf> |
| `ne555_ti.pdf` | NE555 | 39 | <https://www.ti.com/lit/ds/symlink/ne555.pdf> |
| `lm358_ti.pdf` | LM358 | 68 | <https://www.ti.com/lit/ds/symlink/lm358.pdf> |
| `atmega328p_microchip.pdf` | ATmega328P (Arduino Uno) | 294 | <https://ww1.microchip.com/downloads/en/DeviceDoc/Atmel-7810-Automotive-Microcontrollers-ATmega328P_Datasheet.pdf> |

Имя файла должно содержать маркировку детали: по нему Golden Dataset проверяет ссылки (`file_contains`). Не добавляйте модуль `XQ-9000` из G10: этот кейс проверяет честный ответ «нет данных». Номер страницы в ссылках — физическая страница PDF, а не номер, напечатанный в колонтитуле.

## Пересборка и проверка

```powershell
python -m app.rag build
python -m app.rag stats
python -m app.rag search "распиновка BC547"
```

Сканы без текстового слоя в поиск не попадут: `build` предупредит о таких страницах. Сейчас таких 8 — это пустые страницы в документах TI. Фрагменты, в которых Safety Guard нашёл инъекцию, индексируются с пометкой и не выдаются поиском. Сейчас помечено 8 фрагментов ATmega328P (стр. 228–240): это ложные срабатывания на фразу «bit is ignored … SPM instruction».

Даташиты на английском. Русский запрос дополняется английскими терминами из словаря в `app/rag/text.py`. Для полноценного межъязыкового поиска можно включить эмбеддинги: `pip install sentence-transformers`, затем `python -m app.rag build --embeddings intfloat/multilingual-e5-small`.
