"""Выгрузка отчёта в XLSX без временных файлов."""

from io import BytesIO
import json
import re
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from .batch import NAMES


SUMMARY = {
    "total": "Всего обращений", "processed": "Обработано", "errors": "Ошибки",
    "drafts": "Черновики", "refused": "Отказы", "review": "На проверку",
    "warnings": "С предупреждениями", "with_reference": "С эталоном",
    "differences": "С расхождениями", "median_ms": "Медиана времени, мс",
}
FIELDS = {
    "id": "ID", "text": "Обращение", "status": "Статус", "intent": "Категория",
    "sub_intent": "Подкатегория", "sentiment": "Тональность", "model_urgency": "Срочность модели",
    "urgency": "Итоговая срочность", "entities": "Сущности", "queue": "Подразделение",
    "priority": "Приоритет", "sla_minutes": "SLA, мин", "requires_review": "На проверку",
    "citations": "Источники", "draft_answer": "Черновик", "refusal_reason": "Причина отказа",
    "clarification": "Уточнение", "word_f1": "F1 по словам", "latency_ms": "Время, мс",
    "differences": "Расхождения", "warnings": "Предупреждения", "error": "Ошибка",
    "retrieved_articles": "Результаты поиска", "context": "Контекст",
}


def tables(report):
    summary = [["Раздел", "Показатель", "Значение", "Число примеров"]]
    for key, value in report["summary"].items():
        summary.append(["Обработка", SUMMARY[key], value])
    for field, metrics in report["metrics"].items():
        for metric, value in metrics.items():
            if metric != "n":
                summary.append([NAMES[field], metric, value, metrics["n"]])
                if metric in report.get("metric_notes", {}):
                    summary.append(["Примечание", metric, report["metric_notes"][metric]])
    for field, values in report["distributions"].items():
        label = "Итоговая срочность" if field == "urgency" else NAMES[field]
        for category, count in values.items():
            summary.append(["Распределение", label, category, count])
    results = [list(FIELDS.values())]
    references = [["ID", *NAMES.values()]]
    issues = [["ID", "Поле", "Эталон", "Результат"]]
    for row in report["results"]:
        key, gold = row["id"], row["expected"]
        results.append([row.get(field) for field in FIELDS])
        if gold:
            references.append([key, *(gold.get(field) for field in NAMES)])
        if row.get("error"):
            issues.append([key, "Ошибка", "", row["error"]])
        for warning in row["warnings"]:
            issues.append([key, "Предупреждение", "", warning])
        for field in row["differences"]:
            value = row.get(field)
            if field == "urgency":
                value = row["model_urgency"]
            elif field == "answer":
                value = row["draft_answer"]
            elif field == "answerable":
                value = row["status"] == "ok"
            elif field == "relevant_kb_ids":
                value = row["citations"]
            issues.append([key, NAMES[field], gold[field], value])
    if report["summary"]["with_reference"]:
        for key in report["missing_reference_ids"]:
            issues.append([key, "Нет эталона"])
    for key in report["unused_reference_ids"]:
        issues.append([key, "Нет обращения"])
    return {"Сводка": summary, "Результаты": results, "Эталоны": references, "Расхождения": issues}


def cell(value, address, header):
    """Сохраняет текст как строку, включая значения, начинающиеся со знака равенства."""
    if value is None:
        return ""
    if type(value) in (int, float):
        return f'<c r="{address}"><v>{value}</v></c>'
    if isinstance(value, bool):
        value = "Да" if value else "Нет"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False) if value else ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", str(value))
    if len(text) > 32767:
        text = text[:32740] + "… (полностью в JSON)"
    return (f'<c r="{address}" t="inlineStr" s="{int(header)}">'
            f'<is><t xml:space="preserve">{escape(text)}</t></is></c>')


MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006"
MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml."


def worksheet(rows):
    widths = {"ID": 39, "Эталон": 54, "Результат": 54, "Обращение": 55, "Черновик": 65,
              "Значение": 32, "Текст ответа": 55, "Показатель": 29, "Сущности": 42}
    cols = "".join(f'<col min="{i}" max="{i}" width="{widths.get(name, 23)}" customWidth="1"/>'
                   for i, name in enumerate(rows[0], 1))
    parts = [f'<worksheet xmlns="{MAIN}"><sheetViews><sheetView workbookViewId="0">'
             '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
             f'</sheetView></sheetViews><cols>{cols}</cols><sheetData>']
    for n, row in enumerate(rows, 1):
        cells = "".join(cell(v, f"{chr(65 + i)}{n}", n == 1) for i, v in enumerate(row))
        parts.append(f'<row r="{n}">{cells}</row>')
    parts.append(f'</sheetData><autoFilter ref="A1:{chr(64 + len(rows[0]))}{len(rows)}"/></worksheet>')
    return "".join(parts)


def workbook(report):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as book:
        book.writestr("_rels/.rels", f'<Relationships xmlns="{PACKAGE}/relationships">'
                      f'<Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/>'
                      '</Relationships>')
        types = [f'<Types xmlns="{PACKAGE}/content-types">',
                 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
                 '<Default Extension="xml" ContentType="application/xml"/>',
                 f'<Override PartName="/xl/workbook.xml" ContentType="{MIME}sheet.main+xml"/>',
                 f'<Override PartName="/xl/styles.xml" ContentType="{MIME}styles+xml"/>']
        sheets = [f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>']
        links = [f'<Relationships xmlns="{PACKAGE}/relationships">',
                 f'<Relationship Id="styles" Type="{REL}/styles" Target="styles.xml"/>']
        for i, (name, rows) in enumerate(tables(report).items(), 1):
            path = f"worksheets/sheet{i}.xml"
            sheets.append(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>')
            links.append(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="{path}"/>')
            types.append(f'<Override PartName="/xl/{path}" ContentType="{MIME}worksheet+xml"/>')
            book.writestr("xl/" + path, worksheet(rows))
        book.writestr("[Content_Types].xml", "".join(types) + "</Types>")
        book.writestr("xl/workbook.xml", "".join(sheets) + "</sheets></workbook>")
        book.writestr("xl/_rels/workbook.xml.rels", "".join(links) + "</Relationships>")
        book.writestr("xl/styles.xml", f'''<styleSheet xmlns="{MAIN}">
          <fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>
          <font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>
          <fills count="3"><fill><patternFill patternType="none"/></fill>
          <fill><patternFill patternType="gray125"/></fill>
          <fill><patternFill patternType="solid"><fgColor rgb="FF006B5A"/></patternFill></fill></fills>
          <borders count="1"><border/></borders>
          <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
          <cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
          <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>
          <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
          </styleSheet>''')
    return buffer.getvalue()
