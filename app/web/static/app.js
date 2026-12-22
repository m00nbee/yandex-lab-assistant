"use strict";
// Replies, sources and datasheet snippets are untrusted data. Everything is built
// with createElement/textContent; innerHTML is never used.

const $ = (id) => document.getElementById(id);
let sessionId = null;
let profile = null;
let questionTurn = null;
let attachedUrl = null;

const STATUS = {
  done: "диагностика завершена",
  waiting_clarification: "ждёт вашего ответа",
  waiting_confirmation: "ждёт подтверждения",
  blocked: "заблокировано",
  failed: "ошибка анализа",
  limit_reached: "достигнут лимит диагностики",
};
const FLAGS = {
  waiting_clarification: "Уточняющий вопрос",
  waiting_confirmation: "Нужно подтверждение",
  blocked: "Заблокировано проверкой безопасности",
  failed: "Анализ не завершён",
  limit_reached: "Проверка остановлена",
};
const EXAMPLES = [
  ["Светодиод не горит", "Питание 5 В, резистор 220 Ом, красный светодиод 5 мм."],
  ["Стабилизатор сильно греется", "AMS1117-3.3 на макетной плате, от него питается Arduino."],
  ["Транзистор не открывается", "BC547 работает ключом, база через 1 кОм от пина Arduino."],
];

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function clock(iso) {
  const date = iso ? new Date(iso) : new Date();
  return date.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = response.headers.get("content-type")?.includes("json") ? await response.json() : null;
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `Ошибка ${response.status}`);
  }
  return body;
}

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

let toastTimer = null;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 2600);
}

// ---- Safe text rendering: paragraphs, "- " lists, **bold**, `code` ----

function renderInline(parent, line) {
  let last = 0;
  for (const match of line.matchAll(/(\*\*[^*]+\*\*|`[^`]+`)/g)) {
    parent.append(line.slice(last, match.index));
    const token = match[0];
    parent.append(token.startsWith("**") ? el("strong", null, token.slice(2, -2)) : el("code", null, token.slice(1, -1)));
    last = match.index + token.length;
  }
  parent.append(line.slice(last));
}

function renderText(text) {
  const root = el("div", "text");
  const bullet = /^\s*[-*•]\s+/;
  const numbered = /^\s*\d+[.)]\s+/;
  for (const block of text.trim().split(/\n{2,}/)) {
    const lines = block.split("\n");
    if (lines.every((line) => bullet.test(line)) || lines.every((line) => numbered.test(line))) {
      const list = el(bullet.test(lines[0]) ? "ul" : "ol");
      for (const line of lines) {
        const item = el("li");
        renderInline(item, line.replace(bullet, "").replace(numbered, ""));
        list.append(item);
      }
      root.append(list);
    } else {
      const paragraph = el("p");
      renderInline(paragraph, block);
      root.append(paragraph);
    }
  }
  return root;
}

// The Tutor appends a plain "Источники" list; structured sources replace it with footnotes.
function stripCitationList(text) {
  return text.replace(/\n*Источники\n+(?:- .*(?:\n|$))+\s*$/, "").trimEnd();
}

// ---- Sources ----

function pageOf(item) {
  return item.page ?? item.page_number;
}

function sourceLink(item) {
  const name = item.source ?? item.file;
  if (!item.url) return el("strong", null, name);
  const link = el("a", null, name);
  link.href = item.url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function sourceItem(item, number) {
  const li = el("li");
  const head = el("div", "ref-head");
  if (number) head.append(el("span", "num", `[${number}]`));
  head.append(sourceLink(item));
  if (pageOf(item)) head.append(el("span", "page", `с. ${pageOf(item)}`));
  li.append(head);
  if (item.section) li.append(el("div", "ref-meta", item.section));
  li.append(el("p", "snippet", item.text));
  return li;
}

function renderSources(list, highlight = -1) {
  const target = $("sources");
  target.replaceChildren();
  if (!list || !list.length) return;
  list.forEach((item, index) => {
    const li = sourceItem(item, index + 1);
    if (index === highlight) li.classList.add("mark");
    target.append(li);
  });
  if (highlight >= 0) target.children[highlight]?.scrollIntoView({ block: "nearest" });
}

function footnotes(sources) {
  const list = el("ol", "refs");
  sources.forEach((item, index) => {
    const li = el("li");
    const open = el("button", null, item.source ?? item.file);
    open.type = "button";
    open.title = "Показать фрагмент";
    open.addEventListener("click", () => {
      selectTab("sources");
      renderSources(sources, index);
      if (window.matchMedia("(max-width: 1180px)").matches) openDrawer("panel");
    });
    li.append(open);
    if (pageOf(item)) li.append(el("span", "page", `с. ${pageOf(item)}`));
    if (item.url) {
      const pdf = el("a", null, "открыть PDF");
      pdf.href = item.url;
      pdf.target = "_blank";
      pdf.rel = "noopener noreferrer";
      li.append(pdf);
    }
    list.append(li);
  });
  return list;
}

// ---- Journal ----

function scrollToBottom() {
  $("messages").scrollTop = $("messages").scrollHeight;
}

function showStart() {
  const box = el("section", "start");
  box.append(el("h2", null, "Что не работает в схеме?"));
  const items = el("ul", "examples");
  for (const [title, detail] of EXAMPLES) {
    const li = el("li");
    const button = el("button", null, title);
    button.type = "button";
    button.append(el("small", null, detail));
    button.addEventListener("click", () => {
      $("text").value = `${title}. ${detail}`;
      autosize();
      $("text").focus();
    });
    li.append(button);
    items.append(li);
  }
  box.append(items);
  $("messages").append(box);
}

function entry(role, time) {
  const article = el("article", `entry ${role}`);
  const who = el("div", "who");
  who.append(el("span", "name", role === "user" ? "Вы" : "Лаборант"));
  const stamp = el("time", null, clock(time));
  if (time) stamp.dateTime = time;
  who.append(stamp);
  const body = el("div", "body");
  article.append(who, body);
  return [article, body];
}

function addMessage(message) {
  $("messages").querySelector(".start")?.remove();
  const [article, body] = entry(message.role, message.time);
  if (message.role === "assistant" && FLAGS[message.status]) {
    article.classList.add(message.status);
    body.append(el("p", "flag", FLAGS[message.status]));
  }
  const sources = message.sources || [];
  body.append(renderText(sources.length ? stripCitationList(message.text) : message.text));
  if (message.image && message.turn) {
    const img = el("img", "photo");
    img.alt = "Фото платы";
    img.src = `/api/sessions/${sessionId}/turns/${message.turn}/image`;
    // A late-loading photo pushes the journal down: keep the latest entry in view.
    img.addEventListener("load", scrollToBottom, { once: true });
    body.append(img);
    if (message.annotated) {
      const link = el("a", "note", "Открыть фото с обозначениями деталей");
      link.href = img.src + "?annotated=true";
      link.target = "_blank";
      link.rel = "noopener";
      body.append(link);
    }
  }
  if (message.kit_item) body.append(el("p", "note", `Деталь для набора: ${message.kit_item}`));
  if (sources.length) {
    body.append(footnotes(sources));
    renderSources(sources);
  }
  const m = message.metrics;
  if (m) {
    const stats = [(m.duration_ms / 1000).toFixed(2) + " с"];
    if (m.total_tokens != null) stats.push("Токены " + m.total_tokens);
    if (m.max_tokens != null) stats.push("Бюджет диагностики " + m.diagnosis_tokens + "/" + m.max_tokens);
    if (m.clarification_count) stats.push("Уточнения " + m.clarification_count + "/" + m.max_clarifications);
    if (m.estimated_rub != null) stats.push("≈ " + m.estimated_rub.toFixed(4) + " ₽");
    body.append(el("small", "note", stats.join(" · ")));
  }
  $("messages").append(article);
  scrollToBottom();
}

let hazardPattern, hazardWarning;

function showBusy(text, file, requestId) {
  $("messages").querySelector(".start")?.remove();
  const [article, body] = entry("assistant");
  article.classList.add("pending-entry");
  if (hazardPattern?.test(text)) {
    const warning = el("strong", "", hazardWarning);
    warning.setAttribute("role", "alert");
    body.append(warning);
  }
  const busy = el("p", "busy");
  const label = el("span", "stage", file ? "Загружаю фото…" : "Отправляю сообщение…");
  busy.setAttribute("role", "status");
  busy.append(el("span", "spinner"), label);
  body.append(busy);
  $("messages").append(article);
  scrollToBottom();
  const stages = {
    processing: "Проверяю запрос…",
    ocr: "Читаю надписи на фото…",
    vision: file ? "Анализирую фото…" : questionTurn ? "Учитываю уточнение…" : "Разбираю описание схемы…",
    vlm: "Проверяю соединения на фото…",
    docs_sim: "Ищу данные в справочниках…",
    web_search: "Ищу даташиты в интернете…",
    simulation: "Рассчитываю параметры схемы…",
    tutor: "Готовлю ответ…",
  };
  const path = `/api/sessions/${sessionId}/progress/${requestId}`;
  let timer;
  async function refresh() {
    try {
      const { stage } = await api(path, { cache: "no-store" });
      if (stages[stage] && label.textContent !== stages[stage]) label.textContent = stages[stage];
    } catch {
      // The message request can still succeed if a progress check fails.
    }
    if (article.isConnected) timer = setTimeout(refresh, 500);
  }
  timer = setTimeout(refresh, 250);
  return () => {
    clearTimeout(timer);
    article.remove();
  };
}

function actionBox(action) {
  const box = el("div", `action ${action.kind}`);
  const power = action.kind === "confirm_power_off";
  box.append(el("p", null, power
    ? "Отключите питание схемы и только потом продолжайте проверку."
    : "Запомнить эту деталь в вашем наборе?"));
  const buttons = el("div", "buttons");
  const approve = el("button", power ? "btn power" : "btn solid", action.label);
  const reject = el("button", "btn", power ? "Не сейчас" : "Не сохранять");
  approve.type = reject.type = "button";
  approve.addEventListener("click", () => decide(action.id, "approve", box));
  reject.addEventListener("click", () => decide(action.id, "reject", box));
  buttons.append(approve, reject);
  box.append(buttons);
  return box;
}

function renderState(state, title) {
  questionTurn = state.question_turn;
  document.querySelectorAll(".action").forEach((box) => box.remove());
  const bodies = $("messages").querySelectorAll(".entry.assistant .body");
  const last = bodies[bodies.length - 1];
  if (last) state.pending.forEach((action) => last.append(actionBox(action)));
  scrollToBottom();

  const readonly = Boolean(state.readonly);
  [...$("composer").elements].forEach((control) => { control.disabled = readonly; });
  $("composer").dataset.readonly = readonly ? "1" : "";
  $("text").placeholder = readonly
    ? "Демо-диалог (только просмотр) — создайте новый диалог"
    : (state.question ? "Ваш ответ" : "Опишите проблему");
  if (title !== undefined) $("chat-title").textContent = title;
  const status = $("chat-status");
  status.replaceChildren();
  if (STATUS[state.status]) status.append(el("span", `led ${state.status}`), STATUS[state.status]);
  status.hidden = !STATUS[state.status];
}

async function decide(actionId, decision, box) {
  showError();
  box.querySelectorAll("button").forEach((button) => { button.disabled = true; });
  try {
    const result = await api(`/api/sessions/${sessionId}/actions/${actionId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    });
    result.messages.forEach(addMessage);
    renderState(result.state);
    await Promise.all([loadProfile(), loadSessions()]);
  } catch (error) {
    box.querySelectorAll("button").forEach((button) => { button.disabled = false; });
    showError(error.message);
  }
}

// ---- Sessions ----

async function openSession(id) {
  sessionId = id;
  const data = await api(`/api/sessions/${id}`);
  $("messages").replaceChildren();
  renderSources([]);
  showError();
  if (!data.messages.length) showStart();
  data.messages.forEach(addMessage);
  const first = data.messages.find((message) => message.role === "user");
  renderState(data.state, first ? first.text : "Новый диалог");
  closeDrawers();
  await loadSessions();
}

async function loadSessions() {
  const list = await api("/api/sessions");
  const target = $("sessions");
  target.replaceChildren();
  for (const item of list) {
    const li = el("li", item.id === sessionId ? "active" : "");
    const button = el("button");
    button.title = STATUS[item.status] || "новый диалог";
    button.append(el("span", `led ${item.status}`), el("span", "label", item.title));
    button.addEventListener("click", () => openSession(item.id));
    li.append(button);
    target.append(li);
  }
  return list;
}

async function newSession() {
  const state = await api("/api/sessions", { method: "POST" });
  await openSession(state.id);
  if (matchMedia("(pointer: fine)").matches) $("text").focus();
}

// ---- Composer ----

function autosize() {
  const area = $("text");
  area.style.height = "auto";
  area.style.height = `${Math.min(area.scrollHeight + 2, 220)}px`;
}

function clearAttachment() {
  if (attachedUrl) URL.revokeObjectURL(attachedUrl);
  attachedUrl = null;
  $("image").value = "";
  $("attachment").hidden = true;
}

function onAttach() {
  const file = $("image").files[0];
  if (!file) return clearAttachment();
  if (attachedUrl) URL.revokeObjectURL(attachedUrl);
  attachedUrl = URL.createObjectURL(file);
  $("attachment-thumb").src = attachedUrl;
  $("attachment-name").textContent = file.name;
  $("attachment").hidden = false;
}

async function send(event) {
  event.preventDefault();
  if ($("send").disabled || !sessionId) return;
  showError();
  const text = $("text").value.trim();
  if (!text) return showError("Опишите симптом или ответьте на вопрос текстом.");
  const form = new FormData();
  form.append("text", text);
  form.append("kit_item", $("kit-item").value.trim());
  if (questionTurn) form.append("question_turn", questionTurn);
  const file = $("image").files[0];
  if (file) form.append("image", file);
  // getRandomValues also works when a phone opens the app over local HTTP.
  const requestId = Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, "0")).join("");
  form.append("request_id", requestId);
  const controls = [...$("composer").elements, $("new-session"), $("open-sidebar")];
  controls.forEach(control => { control.disabled = true; });
  $("sessions").inert = true;
  const hideBusy = showBusy(text, file, requestId);
  try {
    const result = await api(`/api/sessions/${sessionId}/messages`, { method: "POST", body: form });
    hideBusy();
    result.messages.forEach(addMessage);
    const untitled = $("chat-title").textContent === "Новый диалог";
    renderState(result.state, untitled ? text : undefined);
    $("text").value = "";
    $("kit-item").value = "";
    $("kit-row").hidden = true;
    $("kit-toggle").setAttribute("aria-expanded", "false");
    clearAttachment();
    autosize();
    await loadSessions();
  } catch (error) {
    hideBusy();
    showError(error.message);
  } finally {
    const readonly = $("composer").dataset.readonly === "1";
    [...$("composer").elements].forEach(control => { control.disabled = readonly; });
    $("new-session").disabled = false;
    $("open-sidebar").disabled = false;
    $("sessions").inert = false;
    if (!readonly && matchMedia("(pointer: fine)").matches) $("text").focus();
  }
}

// ---- Memory ----

function renderList(targetId, key) {
  const target = $(targetId);
  target.replaceChildren();
  profile[key].forEach((value, index) => {
    const li = el("li");
    const remove = el("button", "remove", "удалить");
    remove.type = "button";
    remove.addEventListener("click", async () => {
      profile[key].splice(index, 1);
      await saveProfile("Запись удалена");
    });
    li.append(el("span", null, value), remove);
    target.append(li);
  });
}

function renderProfile() {
  $("skill-level").value = profile.skill_level || "";
  $("preferred-units").value = profile.preferred_units || "";
  renderList("kit-list", "available_kit");
  renderList("mistakes-list", "past_mistakes");
}

async function loadProfile() {
  profile = await api("/api/profile");
  renderProfile();
}

async function saveProfile(message = "Память сохранена") {
  profile.skill_level = $("skill-level").value.trim() || null;
  profile.preferred_units = $("preferred-units").value.trim() || null;
  try {
    profile = await api("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    });
    toast(message);
  } catch (error) {
    toast(error.message);
    profile = await api("/api/profile");
  }
  renderProfile();
}

// ---- Datasheet search ----

async function ragSearch(event) {
  event.preventDefault();
  const query = $("rag-query").value.trim();
  if (!query) return;
  const target = $("rag-results");
  target.replaceChildren(el("li", "empty", "Ищу…"));
  try {
    const hits = await api(`/api/rag/search?q=${encodeURIComponent(query)}&top_k=5`);
    target.replaceChildren();
    if (!hits.length) target.append(el("li", "empty", "Ничего не найдено"));
    hits.forEach((hit) => target.append(sourceItem(hit)));
  } catch (error) {
    target.replaceChildren(el("li", "empty", error.message));
  }
}

// ---- Layout ----

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === name);
  });
  document.querySelectorAll(".tab").forEach((tab) => { tab.hidden = tab.id !== `tab-${name}`; });
}

function openDrawer(name) {
  document.body.classList.add(`${name}-open`);
  $("backdrop").hidden = false;
}

function closeDrawers() {
  document.body.classList.remove("sidebar-open", "panel-open");
  $("backdrop").hidden = true;
}

async function init() {
  // On iOS the keyboard shrinks the visual viewport but leaves 100dvh unchanged.
  const viewport = window.visualViewport;
  if (viewport && navigator.maxTouchPoints) {
    const fitKeyboard = () => {
      if (viewport.scale !== 1) return;
      document.body.style.height = `${viewport.height}px`;
      if (document.activeElement === $("text")) scrollToBottom();
    };
    viewport.addEventListener("resize", fitKeyboard);
    fitKeyboard();
  }
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.tab));
  });
  $("composer").addEventListener("submit", send);
  $("text").addEventListener("input", autosize);
  $("text").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("composer").requestSubmit();
    }
  });
  $("image").addEventListener("change", onAttach);
  $("attachment-remove").addEventListener("click", clearAttachment);
  $("kit-toggle").addEventListener("click", () => {
    $("kit-row").hidden = !$("kit-row").hidden;
    $("kit-toggle").setAttribute("aria-expanded", String(!$("kit-row").hidden));
    if (!$("kit-row").hidden) $("kit-item").focus();
  });
  $("new-session").addEventListener("click", newSession);
  $("open-sidebar").addEventListener("click", () => openDrawer("sidebar"));
  $("open-panel").addEventListener("click", () => openDrawer("panel"));
  $("backdrop").addEventListener("click", closeDrawers);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeDrawers(); });
  $("rag-form").addEventListener("submit", ragSearch);
  $("save-profile").addEventListener("click", () => saveProfile());
  $("clear-profile").addEventListener("click", async () => {
    if (!confirm("Удалить всю долговременную память?")) return;
    profile = await api("/api/profile", { method: "DELETE" });
    renderProfile();
    toast("Память очищена");
  });
  document.querySelectorAll("form.add").forEach((form) => {
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const input = form.querySelector("input");
      const value = input.value.trim();
      if (!value) return;
      profile[form.dataset.list].push(value);
      input.value = "";
      await saveProfile("Запись добавлена");
    });
  });

  const config = await api("/api/config");
  hazardPattern = new RegExp(config.hazard_pattern, "iu");
  hazardWarning = config.hazard_warning;
  if (config.notice) {
    $("notice").textContent = config.notice;
    $("mode").hidden = false;
    $("mode").open = !matchMedia("(max-width: 760px)").matches;
    if (config.notice.startsWith("Демо")) $("mode").querySelector("summary").textContent = "Демо-режим";
  }
  await loadProfile();
  const sessions = await loadSessions();
  if (sessions.length) await openSession(sessions[0].id);
  else await newSession();
}

init().catch((error) => showError(error.message));
