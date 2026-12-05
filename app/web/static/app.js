"use strict";
// All server and model text is inserted with textContent: replies, sources and
// datasheet snippets are untrusted data and must never be parsed as HTML.

const $ = (id) => document.getElementById(id);
let sessionId = null;
let profile = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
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

const STATUS = {
  blocked: "Заблокировано проверкой безопасности",
  failed: "Ошибка анализа",
  waiting_clarification: "Уточняющий вопрос",
  waiting_confirmation: "Нужно подтверждение",
};

function sourceItem(item) {
  const li = el("li");
  const page = item.page ?? item.page_number;
  const name = item.source ?? item.file;
  const title = page ? `${name}, стр. ${page}` : name;
  if (item.url) {
    const link = el("a", null, title);
    link.href = item.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    li.append(link);
  } else {
    li.append(el("strong", null, title));
  }
  if (item.kind) li.append(el("span", "badge", item.kind === "rag" ? "RAG" : "веб"));
  if (item.section) li.append(el("div", "muted", item.section));
  li.append(el("div", "snippet", item.text));
  return li;
}

function renderSources(list) {
  const target = $("sources");
  target.replaceChildren();
  if (!list || !list.length) {
    target.append(el("li", "muted", "Нет источников для этого ответа"));
    return;
  }
  list.forEach((item) => target.append(sourceItem(item)));
}

function addMessage(message) {
  const box = el("div", `message ${message.role}`);
  if (message.status && STATUS[message.status]) {
    box.classList.add(message.status);
    box.append(el("div", "status", STATUS[message.status]));
  }
  box.append(el("div", "text", message.text));
  if (message.image && message.turn) {
    const img = el("img", "thumb");
    img.alt = "Фото платы";
    img.src = `/api/sessions/${sessionId}/turns/${message.turn}/image`;
    box.append(img);
  }
  if (message.kit_item) box.append(el("div", "muted", `Деталь из набора: ${message.kit_item}`));
  if (message.sources && message.sources.length) {
    const button = el("button", "link", `Источники (${message.sources.length})`);
    button.type = "button";
    button.addEventListener("click", () => { selectTab("sources"); renderSources(message.sources); });
    box.append(button);
    renderSources(message.sources);
  }
  $("messages").append(box);
  box.scrollIntoView({ block: "end" });
}

function renderState(state) {
  const actions = $("actions");
  actions.replaceChildren();
  for (const action of state.pending) {
    const card = el("div", `action ${action.kind}`);
    if (action.kind === "confirm_power_off") {
      card.append(el("div", "warning", "⚠ Перед проверкой отключите питание схемы."));
    }
    const approve = el("button", "primary", action.label);
    const reject = el("button", null, "Отклонить");
    approve.addEventListener("click", () => decide(action.id, "approve"));
    reject.addEventListener("click", () => decide(action.id, "reject"));
    card.append(approve, reject);
    actions.append(card);
  }
  const clarifying = Boolean(state.question);
  $("clarify-hint").hidden = !clarifying;
  $("text").placeholder = clarifying
    ? "Ваш ответ на уточняющий вопрос…"
    : "Опишите симптом: «светодиод не горит», «стабилизатор греется»…";
}

async function decide(actionId, decision) {
  showError();
  try {
    const result = await api(`/api/sessions/${sessionId}/actions/${actionId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    });
    result.messages.forEach(addMessage);
    renderState(result.state);
    await loadProfile();
  } catch (error) {
    showError(error.message);
  }
}

async function openSession(id) {
  sessionId = id;
  const data = await api(`/api/sessions/${id}`);
  $("messages").replaceChildren();
  renderSources([]);
  if (!data.messages.length) {
    $("messages").append(el("div", "message assistant",
      "Загрузите фото платы и опишите симптом. Я задам уточняющие вопросы, если что-то не видно."));
  }
  data.messages.forEach(addMessage);
  renderState(data.state);
  await loadSessions();
}

async function loadSessions() {
  const list = await api("/api/sessions");
  const target = $("sessions");
  target.replaceChildren();
  for (const item of list) {
    const li = el("li", item.id === sessionId ? "active" : "");
    const button = el("button", null, item.title);
    button.title = STATUS[item.status] || item.status;
    button.addEventListener("click", () => openSession(item.id));
    li.append(button);
    target.append(li);
  }
  return list;
}

async function newSession() {
  const state = await api("/api/sessions", { method: "POST" });
  await openSession(state.id);
}

async function send(event) {
  event.preventDefault();
  showError();
  const text = $("text").value.trim();
  if (!text) return showError("Опишите симптом или ответьте на вопрос текстом");
  const form = new FormData();
  form.append("text", text);
  form.append("kit_item", $("kit-item").value.trim());
  const file = $("image").files[0];
  if (file) form.append("image", file);
  $("send").disabled = true;
  $("send").textContent = "Анализ…";
  try {
    const result = await api(`/api/sessions/${sessionId}/messages`, { method: "POST", body: form });
    result.messages.forEach(addMessage);
    renderState(result.state);
    $("text").value = "";
    $("kit-item").value = "";
    $("image").value = "";
    $("file-name").textContent = "Фото платы";
    await loadSessions();
  } catch (error) {
    showError(error.message);
  } finally {
    $("send").disabled = false;
    $("send").textContent = "Отправить";
  }
}

// ---- Memory panel ----

function renderList(targetId, key) {
  const target = $(targetId);
  target.replaceChildren();
  profile[key].forEach((value, index) => {
    const li = el("li", null);
    li.append(el("span", null, value));
    const remove = el("button", "icon", "×");
    remove.title = "Удалить запись";
    remove.addEventListener("click", async () => {
      profile[key].splice(index, 1);
      await saveProfile("Запись удалена");
    });
    li.append(remove);
    target.append(li);
  });
  if (!profile[key].length) target.append(el("li", "muted", "Пусто"));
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

async function saveProfile(message = "Сохранено") {
  profile.skill_level = $("skill-level").value.trim() || null;
  profile.preferred_units = $("preferred-units").value.trim() || null;
  try {
    profile = await api("/api/profile", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    });
    $("profile-status").textContent = message;
  } catch (error) {
    $("profile-status").textContent = error.message;
    profile = await api("/api/profile");
  }
  renderProfile();
}

// ---- Knowledge base ----

async function loadRagStats() {
  const stats = await api("/api/rag/stats");
  $("rag-stats").textContent = stats.built
    ? `В базе ${stats.total_documents} документов, ${stats.total_pages} страниц`
    : "Индекс не построен: python -m app.rag build";
}

async function ragSearch(event) {
  event.preventDefault();
  const query = $("rag-query").value.trim();
  if (!query) return;
  const target = $("rag-results");
  target.replaceChildren();
  try {
    const hits = await api(`/api/rag/search?q=${encodeURIComponent(query)}&top_k=5`);
    if (!hits.length) target.append(el("li", "muted", "Ничего не найдено"));
    hits.forEach((hit) => target.append(sourceItem(hit)));
  } catch (error) {
    target.append(el("li", "error", error.message));
  }
}

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === name);
  });
  document.querySelectorAll(".tab").forEach((tab) => { tab.hidden = tab.id !== `tab-${name}`; });
}

async function init() {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.addEventListener("click", () => selectTab(button.dataset.tab));
  });
  $("composer").addEventListener("submit", send);
  $("text").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("composer").requestSubmit();
  });
  $("image").addEventListener("change", () => {
    $("file-name").textContent = $("image").files[0]?.name || "Фото платы";
  });
  $("new-session").addEventListener("click", newSession);
  $("rag-form").addEventListener("submit", ragSearch);
  $("save-profile").addEventListener("click", () => saveProfile());
  $("clear-profile").addEventListener("click", async () => {
    if (!confirm("Удалить всю долговременную память?")) return;
    profile = await api("/api/profile", { method: "DELETE" });
    renderProfile();
    $("profile-status").textContent = "Память очищена";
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
  if (config.mode_label) {
    $("mode").textContent = config.mode_label;
    $("mode").hidden = false;
  }
  await Promise.all([loadProfile(), loadRagStats()]);
  const sessions = await loadSessions();
  if (sessions.length) await openSession(sessions[0].id);
  else await newSession();
}

init().catch((error) => showError(error.message));
