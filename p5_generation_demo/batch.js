(() => {
  const $ = byId;
  const titles = {
    intent:"Категория", sub_intent:"Подкатегория", sentiment:"Тональность",
    urgency:"Срочность обращения", entities:"Именованные сущности", priority:"Приоритет обработки",
    queue:"Маршрутизация", answer:"Текст ответа", answerable:"Необходимость уточнения",
    relevant_kb_ids:"Релевантность статей"
  };
  const metrics = {
    accuracy:"Accuracy", macro_f1:"Macro-F1", micro_f1:"Micro-F1", precision:"Precision",
    recall:"Recall", refusal_f1:"F1 для отказов", recall_at_5:"Hit Rate@5",
    relevant_citation_rate:"Доля ответов с релевантной ссылкой", exact_match:"Доля точных совпадений",
    word_f1:"Лексическая F1"
  };
  const taskHints = {
    intent:"Тематический класс обращения",
    sub_intent:"Конкретный тип запроса в пределах тематического класса",
    sentiment:"Эмоциональная окраска сообщения клиента",
    urgency:"Степень срочности до применения правил маршрутизации",
    queue:"Подразделение, ответственное за обработку обращения",
    priority:"Очередность обработки с учётом правил маршрутизации",
    entities:"Тип и границы каждой сущности в тексте сообщения",
    answerable:"Выбор между формированием ответа и запросом уточнения",
    relevant_kb_ids:"Соответствие найденных и процитированных статей эталонному перечню",
    answer:"Лексическое сходство сформированного и эталонного ответов"
  };
  const metricHints = {
    accuracy:"Доля прогнозов, совпавших с эталонной меткой.",
    macro_f1:"Среднее арифметическое F1 по классам, представленным в разметке или прогнозах. Все классы имеют равный вес.",
    precision:"Доля корректно выделенных сущностей среди всех сущностей, выделенных моделью.",
    recall:"Доля обнаруженных сущностей среди всех сущностей эталонной разметки.",
    micro_f1:"F1, рассчитанная по суммарному числу верных, ложных и пропущенных выделений сущностей всех типов.",
    refusal_f1:"F1 для класса отказа от формирования ответа. Положительный класс соответствует необходимости уточнения.",
    recall_at_5:"Доля запросов, для которых первая пятёрка результатов поиска содержит хотя бы одну эталонную статью.",
    relevant_citation_rate:"Доля запросов, для которых ответ содержит ссылку хотя бы на одну эталонную статью.",
    exact_match:"Доля ответов, полностью совпавших с эталоном после нормализации пробельных символов.",
    word_f1:"Среднее значение F1 по совпадающим словам без учёта регистра и ссылок на статьи. Показатель не отражает смысловую эквивалентность ответов."
  };
  function mode(batch) {
    $("singlePanel").hidden = batch;
    $("batchPanel").hidden = !batch;
    for (const [id, on] of [["singleMode", !batch], ["batchMode", batch]]) {
      $(id).classList.toggle("picked", on);
      $(id).setAttribute("aria-pressed", String(on));
    }
  }
  $("singleMode").onclick = () => mode(false);
  $("batchMode").onclick = () => mode(true);

  function save(name, blob) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }
  function saveJSON(name, data) {
    save(name, new Blob([JSON.stringify(data, null, 2)], {type:"application/json"}));
  }
  $("sampleTickets").onclick = () => saveJSON("tickets.json", [
    {id:"T-01", text:"My 5G mobile internet is very slow. Videos keep buffering."},
    {id:"T-02", text:"What is the weather forecast for tomorrow?"}
  ]);
  $("sampleAnswers").onclick = () => saveJSON("answers.json", [
    {id:"T-02", intent:"other", sub_intent:"off_topic", answerable:false},
    {id:"T-01", intent:"mobile_data", sub_intent:"slow_speed", answerable:true,
     answer:"Check signal strength and try restarting your phone."}
  ]);

  async function read(file, answers) {
    if (file.size > 32*1024**2) throw Error("Размер файла превышает 32 МБ.");
    const raw = (await file.text()).trim();
    if (!raw) throw Error(file.name + " пуст.");
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      data = [];
      for (const [i, line] of raw.split(/\r?\n/).entries()) {
        if (!line.trim()) continue;
        try { data.push(JSON.parse(line)); }
        catch { throw Error(file.name + " · Проверьте JSON или JSONL, строка " + (i+1)); }
      }
    }
    if (Array.isArray(data)) return data;
    if (data && typeof data === "object") {
      if ("id" in data || (!answers && ("text" in data || "message" in data))) return [data];
      const keys = answers ? ["answers","records","results"] : ["records","tickets","messages","requests"];
      for (const key of keys) if (Array.isArray(data[key])) return data[key];
      if (answers) return Object.entries(data).map(([id,v]) =>
        typeof v === "string" ? {id, answer:v} : {...v, id});
    }
    throw Error(file.name + " · Ожидается массив записей JSON или файл JSONL.");
  }

  function table(target, headers, rows) {
    const el = typeof target === "string" ? $(target) : target;
    el.replaceChildren();
    if (!rows.length) return;
    const grid = add(el, "table", "");
    const head = grid.createTHead().insertRow();
    for (const label of headers) add(head, "th", label);
    const body = grid.createTBody();
    for (const values of rows) {
      const tr = body.insertRow();
      for (const v of values) {
        if (v instanceof Node) tr.insertCell().append(v);
        else add(tr, "td", v ?? "-");
      }
    }
  }

  function categories(row, source) {
    const box = document.createElement("div");
    for (const field of ["intent","sub_intent"]) {
      const changed = row.differences.includes(field);
      add(box, "small", field === "intent" ? "Категория" : "Подкатегория");
      add(box, "span", source[field] ?? "Нет данных", changed ? "mismatch" : field === "intent" ? "category" : "");
    }
    return box;
  }

  function comparison(row) {
    const box = document.createElement("div");
    const gold = row.expected;
    const note = text => add(box, "p", text, "difference");
    if (!Object.keys(gold).length) note("Нет эталона");
    if (row.error) note("Оценка пропущена");
    for (const field of row.differences) {
      if (field === "entities") {
        const chars = Array.from(row.text);
        const same = (a,b) => a.start === b.start && a.end === b.end && a.label === b.label;
        const describe = e => "«" + chars.slice(e.start,e.end).join("") + "» (" + e.label + ")";
        for (const e of gold.entities) {
          if (!row.entities.some(p => same(p,e))) note("Пропущено " + describe(e));
        }
        for (const e of row.entities) {
          if (!gold.entities.some(g => same(g,e))) note("Лишнее выделение " + describe(e));
        }
        continue;
      }
      let predicted = row[field], expected = gold[field];
      if (field === "urgency") predicted = row.model_urgency;
      if (field === "answer") {
        note("Текст ответа отличается.\nЭталон: " + expected);
        continue;
      }
      if (field === "answerable") {
        predicted = row.status === "ok" ? "ответ" : "отказ";
        expected = expected ? "ответ" : "отказ";
      }
      if (field === "relevant_kb_ids") {
        predicted = row.citations.join(", ") || "нет ссылок";
        expected = expected.join(", ");
      }
      note(titles[field] + "\nПрогноз: " + predicted + "\nЭталон: " + expected);
    }
    for (const warning of row.warnings) note(warning);
    if (!box.childElementCount) add(box, "span", "Совпадает с эталоном", "match");
    return box;
  }

  function preview(report) {
    const rows = report.results.filter(r => !$("onlyIssues").checked || r.error || r.warnings.length ||
      r.differences.length || (report.summary.with_reference && !Object.keys(r.expected).length));
    table("rowTable", ["ID","Текст обращения","Прогнозируемые категории","Эталонные категории","Результат обработки","Характер расхождения"],
      rows.slice(0,100).map(r => {
        const answer = r.error || r.draft_answer || [r.refusal_reason,r.clarification].join(" ");
        return [r.id, r.text, categories(r,r), categories(r,r.expected), answer, comparison(r)];
      }));
    $("previewNote").textContent = rows.length > 100 ? "Первые 100 из " + rows.length +
      ". Полные данные доступны в Excel и JSON." : "Строк в таблице: " + rows.length;
  }

  const tooltip = add(document.body, "div", "");
  tooltip.id = "metricTooltip";
  tooltip.role = "tooltip";
  tooltip.hidden = true;
  let activeCell;

  function hideMetric() {
    tooltip.hidden = true;
    activeCell?.removeAttribute("aria-describedby");
    activeCell = null;
  }

  function showMetric(cell) {
    hideMetric();
    activeCell = cell;
    tooltip.replaceChildren();
    add(tooltip, "strong", cell.dataset.metric);
    tooltip.append(cell.dataset.hint);
    cell.setAttribute("aria-describedby", tooltip.id);
    tooltip.hidden = false;
    const rect = cell.getBoundingClientRect();
    const left = rect.left + (rect.width - tooltip.offsetWidth) / 2;
    const above = rect.top - tooltip.offsetHeight - 8;
    tooltip.style.left = Math.max(12, Math.min(left, innerWidth - tooltip.offsetWidth - 12)) + "px";
    tooltip.style.top = (above >= 8 ? above : rect.bottom + 8) + "px";
  }

  function bindMetric(cell, title, hint) {
    cell.dataset.metric = title;
    cell.dataset.hint = hint;
    cell.tabIndex = 0;
    cell.onpointerenter = e => { if (e.pointerType !== "touch") showMetric(cell); };
    cell.onpointerleave = e => { if (e.pointerType !== "touch" && activeCell === cell) hideMetric(); };
    cell.onfocus = cell.onclick = () => showMetric(cell);
    cell.onblur = () => { if (activeCell === cell) hideMetric(); };
  }

  document.addEventListener("pointerdown", e => { if (!activeCell?.contains(e.target)) hideMetric(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") hideMetric(); });
  window.addEventListener("scroll", hideMetric, true);
  window.addEventListener("resize", hideMetric);

  function qualityTables(report) {
    hideMetric();
    const rows = Object.entries(report.metrics).map(([field, data]) => {
      const task = document.createElement("span");
      task.textContent = titles[field];
      bindMetric(task, titles[field], taskHints[field]);
      const count = document.createElement("span");
      count.textContent = data.n;
      let matches = "";
      if (data.accuracy != null) {
        const errors = report.results.filter(r => r.differences.includes(field)).length;
        matches = " Совпадений: " + (data.n - errors) + ". Ошибок прогноза: " + errors + ".";
      }
      bindMetric(count, "Число обращений", "В расчёт включены обращения с прогнозом и эталоном по данной задаче." + matches);
      const scores = document.createElement("div");
      for (const [key,value] of Object.entries(data)) {
        if (key === "n") continue;
        if (scores.childElementCount) scores.append(" · ");
        const note = report.metric_notes?.[key];
        const number = value == null ? "не рассчитывается" : value.toFixed(4).replace(".", ",");
        const score = add(scores, "span", metrics[key] + " " + number + (note ? "*" : ""));
        let hint = metricHints[key];
        if (note) hint += " " + note;
        if (key === "refusal_f1" && value == null) hint += " В прогнозах и эталонах нет отказов.";
        if (key === "accuracy") hint += matches;
        if (key.includes("f1")) hint += " F1 представляет собой гармоническое среднее точности и полноты.";
        bindMetric(score, metrics[key], hint);
      }
      return [task, count, scores];
    });
    table("metricTable", ["Задача","Сравнено","Метрики"], rows);
    const notes = Object.entries(report.metric_notes || {});
    if (notes.length) {
      const names = notes.map(([key]) => metrics[key]).join(", ");
      const explanation = report.metric_notes.micro_f1 || notes[0][1];
      add($("metricTable"), "p", "* " + names + ". " + explanation, "hint");
    }
    $("qualitySection").hidden = !rows.length;
  }

  function displayReport({report, xlsx}) {
    const s = report.summary;
    table("batchStats", ["Показатель", "Число обращений", "Критерий учёта"], [
      ["Объём выборки", s.total, "Все обращения, включённые во входной файл."],
      ["Сформированные ответы", s.drafts, "Система подготовила текст ответа для проверки оператором."],
      ["Запросы на уточнение", s.refused, "Система сформировала уточняющий вопрос и указала причину отказа от ответа."],
      ["Ошибки обработки", s.errors, "Обработка прервана из-за некорректных входных данных или технического сбоя."],
      ["Обращения с эталонной разметкой", s.with_reference, "По идентификатору обращения найдена хотя бы одна эталонная метка или текст ответа."]
    ]);
    $("batchStats").firstChild.createCaption().textContent = "Таблица 1. Сводные показатели обработки обращений";
    $("alignment").textContent = s.with_reference ?
      "Обращений без эталонной разметки: " + report.missing_reference_ids.length +
      ". Эталонных записей без соответствующего обращения: " + report.unused_reference_ids.length +
      ". Обращений с предупреждениями: " + s.warnings + "." :
      "Эталонная разметка отсутствует. Оценка качества прогнозов не проводилась.";
    qualityTables(report);
    $("onlyIssues").checked = false;
    $("onlyIssues").onchange = () => preview(report);
    preview(report);
    $("downloadJSON").onclick = () => saveJSON("triage_report.json", report);
    $("downloadExcel").onclick = () => save("triage_report.xlsx", new Blob([
      Uint8Array.from(atob(xlsx), c => c.charCodeAt(0))
    ], {type:"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}));
    $("batchReport").hidden = false;
  }

  function reset() {
    $("batchReport").hidden = true;
    $("batchState").textContent = "";
    $("downloadJSON").onclick = $("downloadExcel").onclick = $("onlyIssues").onchange = null;
    $("rowTable").replaceChildren();
  }
  $("ticketsFile").onchange = $("answersFile").onchange = reset;
  const countInput = $("testCount");
  function selectSource() {
    const upload = $("fileSource").checked;
    $("testOptions").hidden = upload;
    $("fileOptions").hidden = $("uploadLimit").hidden = !upload;
    $("runBatch").textContent = upload ? "Обработать файл" : "Обработать обращения";
    reset();
  }
  $("sources").onchange = selectSource;
  countInput.oninput = reset;
  $("allTests").onclick = () => {
    countInput.value = countInput.max;
    reset();
  };
  serverInfo.then(({test_count: total}) => {
    if (!total) {
      $("testHint").textContent = total === 0
        ? "Выборка Gold недоступна. Проверьте data/processed/gold.jsonl или загрузите файлы."
        : "Для доступа к тестовой выборке перезапустите сервер P5.";
      return;
    }
    countInput.max = total;
    countInput.defaultValue = Math.min(5, total);
    $("allTests").textContent = "Выбрать все (" + total + ")";
    $("allTests").disabled = false;
    $("testHint").textContent = "Доступно обращений: " + total +
      ". Источник эталонной разметки Gold: data/processed/gold.jsonl. Записи обрабатываются в исходном порядке.";
  }).catch(() => { $("testHint").textContent = "Нет связи с сервером P5."; });
  $("resetBatch").onclick = () => {
    $("ticketsFile").value = $("answersFile").value = "";
    countInput.value = countInput.defaultValue;
    $("testSource").checked = true;
    selectSource();
  };

  $("runBatch").onclick = async () => {
    reset();
    const state = $("batchState"), bar = $("batchProgress");
    const controls = ["singleMode","runBatch","resetBatch","ticketsFile","answersFile","sources","testCount","allTests"];
    const controller = new AbortController();
    $("cancelBatch").onclick = () => controller.abort();
    try {
      const test = $("testSource").checked;
      if (test && !countInput.max) throw Error($("testHint").textContent);
      if (test && !countInput.reportValidity()) return;
      for (const id of controls) $(id).disabled = true;
      let total, body;
      if (test) {
        total = countInput.valueAsNumber;
        body = JSON.stringify({test_count:total});
      } else {
        const input = $("ticketsFile").files[0], refs = $("answersFile").files[0];
        if (!input) throw Error("Выберите файл обращений.");
        const records = await read(input, false);
        const answers = refs ? await read(refs, true) : undefined;
        total = records.length;
        body = JSON.stringify({records, answers});
      }
      if (new Blob([body]).size > 32*1024**2) throw Error("Разделите данные на запросы до 32 МБ.");
      bar.value = 0;
      bar.max = total || 1;
      bar.hidden = $("cancelBatch").hidden = false;
      state.textContent = "Подготовка моделей и обработка обращений…";
      const startedAt = performance.now();
      let average = "";
      const response = await fetch("/batch/stream", {
        method:"POST", headers:{"Content-Type":"application/json"}, body, signal:controller.signal
      });
      if (!response.ok) throw Error((await response.json()).error || "Ошибка обработки.");
      const reader = response.body.getReader(), decoder = new TextDecoder();
      let pending = "";
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        pending += decoder.decode(value, {stream:true});
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) {
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.error) throw Error(event.error);
          if (event.done) {
            bar.value = event.done;
            const ms = (performance.now() - startedAt) / event.done;
            const duration = ms < 1000 ? Math.round(ms) + " мс" :
              (ms / 1000).toLocaleString("ru-RU", {maximumFractionDigits:2}) + " с";
            average = " · В среднем " + duration + " на обращение";
            state.textContent = "Обработано " + event.done + " из " + total + average +
              (event.done === total ? " · Формирование отчётов…" : "");
          }
          if (event.report) displayReport(event);
        }
      }
      if ($("batchReport").hidden) throw Error("Соединение прервано до получения отчёта.");
      state.textContent = "Отчёты готовы" + average;
    } catch (error) {
      state.textContent = error.name === "AbortError" ? "Обработка остановлена." : error.message;
    } finally {
      bar.hidden = $("cancelBatch").hidden = true;
      for (const id of controls) $(id).disabled = false;
      $("allTests").disabled = !countInput.max;
    }
  };
})();
