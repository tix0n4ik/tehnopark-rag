'use strict';

const $ = (id) => document.getElementById(id);
const questionInput = $('question');
const transcript = $('chat');
const fileInput = $('file-input');
const hybrid = $('hybrid-search');
const modelChoice = $('model-choice');
const main = document.querySelector('.main');
const chatList = $('chat-list');
const historyToggle = $('history-toggle');
const historyPanel = $('history-panel');
const historyClose = $('history-close');
const historyBackdrop = $('history-backdrop');
const mobileLayout = matchMedia('(max-width: 720px)');
let historySwipe = null;
const attachmentMenu = document.querySelector('.attachment-menu');
const attachmentSummary = attachmentMenu.querySelector('summary');
const form = $('ask-form');
const preferences = document.querySelector('.preferences-panel');
const chatPath = (id, suffix = '') => '/api/chats/' + encodeURIComponent(id) + suffix;

let chatIndex = [];
let current = null;
let defaultStatus = null;
let draftMode = null;
let draftModel = 'default';
let busy = true;
let pendingQuestion = '';
let uploading = '';
let dragDepth = 0;

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}

async function api(url, method = 'GET', body) {
  const options = { method };
  if (body instanceof FormData) options.body = body;
  else if (body !== undefined) {
    options.headers = { 'Content-Type': 'application/json' };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : 'Ошибка сервера (' + response.status + ')');
  return data;
}

function showNotice(message = '') {
  $('upload-error').textContent = message;
  $('upload-error').hidden = !message;
}

function mode() {
  return current?.search_mode || draftMode || current?.status?.search_mode || defaultStatus?.search_mode || 'hybrid';
}

function renderChatList() {
  chatList.replaceChildren();
  $('new-chat').disabled = busy || !current;
  for (const chat of chatIndex) {
    const button = element('button', null, chat.title);
    button.type = 'button';
    button.title = chat.title;
    button.disabled = busy;
    if (chat.id === current?.id) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => selectChat(chat.id));
    chatList.append(button);
  }
}

function renderAttachments() {
  const list = $('attachment');
  list.replaceChildren();
  for (const name of current?.status?.files || []) {
    const chip = element('div', 'file-chip');
    const label = element('span', 'file-chip-name', name);
    label.title = name;
    const remove = element('button');
    remove.type = 'button';
    remove.disabled = busy;
    remove.setAttribute('aria-label', 'Удалить файл ' + name);
    remove.textContent = '×';
    remove.addEventListener('click', () => removeFile(name));
    chip.append(label, remove);
    list.append(chip);
  }
  if (uploading) list.append(element('div', 'file-chip', uploading));
}

function renderAnswer(node, text) {
  let offset = 0;
  for (const match of text.matchAll(/`([^`\n]+)`|\*\*([^*\n]+)\*\*/g)) {
    node.append(text.slice(offset, match.index));
    node.append(match[1] === undefined ? element('strong', null, match[2]) : element('code', null, match[1]));
    offset = match.index + match[0].length;
  }
  node.append(text.slice(offset));
}

function appendTurn(turn) {
  transcript.append(element('div', 'msg user', turn.question));
  const assistant = element('div', 'msg assistant');
  renderAnswer(assistant, turn.answer);
  const details = element('div', 'answer-details');
  if (turn.sources.length) {
    const sources = element('div', 'sources');
    sources.append('Источники');
    const list = element('ul');
    for (const source of new Set(turn.sources)) {
      const link = element('a', null, source);
      const index = turn.sources.indexOf(source);
      const page = source.match(/\.pdf, стр\. ([1-9][0-9]*)$/i)?.[1];
      link.href = chatPath(current.id, '/turns/' + turn.id + '/sources/' + index) + (page ? '#page=' + page : '');
      link.target = '_blank';
      link.rel = 'noopener';
      const row = element('li');
      row.append(link);
      list.append(row);
    }
    sources.append(list);
    details.append(sources);
  }
  if (turn.model) {
    const name = displayModel(turn.model);
    const label = element('p', 'answer-model', 'Модель: ' + name);
    label.title = turn.model;
    details.append(label);
  }
  if (details.childElementCount) assistant.append(details);
  transcript.append(assistant);
}

function displayModel(id) {
  const short = id.split('/').at(-1).replace(/:free$/, '');
  switch (short) {
    case 'gemma-4-26b-a4b-it': return 'Gemma 4 26B';
    case 'gemma-4-31b-it': return 'Gemma 4 31B';
    case 'nemotron-3-ultra-550b-a55b': return 'Nemotron 3 Ultra';
    default: return short;
  }
}

function renderTranscript() {
  transcript.replaceChildren();
  for (const turn of current?.turns || []) appendTurn(turn);
  if (pendingQuestion) {
    transcript.append(element('div', 'msg user', pendingQuestion), element('div', 'msg pending', 'Подготовка ответа…'));
  }
  const conversation = transcript.parentElement;
  conversation.scrollTop = conversation.scrollHeight;
}

function updateSubmit() {
  questionInput.style.height = 'auto';
  questionInput.style.height = Math.min(questionInput.scrollHeight + 2, 120) + 'px';
  $('submit-btn').disabled = busy || !questionInput.value.trim();
}

function setHistoryOpen(open, animateOpening = false) {
  const wasOpen = historyPanel.classList.contains('is-open');
  historyPanel.classList.toggle('animate-opening', open && animateOpening);
  historyPanel.classList.toggle('is-open', open);
  historyBackdrop.classList.toggle('is-open', open);
  historyToggle.setAttribute('aria-expanded', String(open));
  main.inert = open;
  historyPanel.inert = !open && mobileLayout.matches;
  if (open) {
    historyPanel.setAttribute('role', 'dialog');
    historyPanel.setAttribute('aria-modal', 'true');
    historyClose.focus();
  } else {
    historyPanel.removeAttribute('role');
    historyPanel.removeAttribute('aria-modal');
    if (wasOpen && mobileLayout.matches) historyToggle.focus();
  }
}

function renderControls() {
  const status = current?.status || defaultStatus;
  updateSubmit();
  hybrid.disabled = busy;
  attachmentSummary.setAttribute('aria-disabled', String(busy));
  $('pdf-manual').hidden = !status?.vision_enabled;
  if (busy) attachmentMenu.open = false;
  hybrid.checked = mode() === 'hybrid';
  modelChoice.disabled = busy || !status;
  modelChoice.value = current?.model_choice || draftModel;
  modelChoice.options[0].textContent = status?.model
    ? 'По умолчанию · ' + displayModel(status.model)
    : 'По умолчанию';
  renderChatList();
  renderAttachments();
}

async function updateIndex() {
  chatIndex = await api('/api/chats');
}

async function selectChat(id) {
  if (busy) return;
  setHistoryOpen(false);
  if (current?.id === id) return;
  busy = true;
  showNotice();
  renderControls();
  try {
    current = id ? await api(chatPath(id)) : null;
    draftMode = null;
    draftModel = 'default';
    localStorage.setItem('tehnopark.activeChat', id || 'new');
    questionInput.value = '';
    updateSubmit();
    renderTranscript();
  } catch (error) {
    showNotice(error.message);
  } finally {
    busy = false;
    renderControls();
  }
}

async function ensureChat() {
  if (current) return;
  const chat = await api('/api/chats', 'POST', { search_mode: mode(), model_choice: draftModel });
  current = { ...chat, turns: [], status: { ...defaultStatus, files: [] } };
  chatIndex.unshift(chat);
  localStorage.setItem('tehnopark.activeChat', chat.id);
  renderControls();
}

function choosePdfPages(filename) {
  const dialog = $('pdf-options');
  $('pdf-pages-label').textContent = 'Страницы с графиками или схемами · ' + filename;
  $('pdf-pages').value = '';
  return new Promise((resolve) => {
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    function complete(value) {
      listeners.abort();
      dialog.close();
      resolve(value);
    }
    dialog.addEventListener('submit', (event) => {
      event.preventDefault();
      complete($('pdf-pages').value.trim());
    }, options);
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      complete(null);
    }, options);
    $('cancel-pdf-upload').addEventListener('click', () => complete(null), options);
    dialog.showModal();
  });
}

async function uploadFiles(files, choosePages = false) {
  if (busy || !files.length) return;
  busy = true;
  showNotice();
  renderControls();
  const errors = [];
  try {
    for (const [index, file] of files.entries()) {
      if (!/\.(pdf|txt|md|jpe?g|png)$/i.test(file.name)) {
        errors.push('Формат файла «' + file.name + '» не поддерживается.');
        continue;
      }
      try {
        const pages = choosePages && /\.pdf$/i.test(file.name) ? await choosePdfPages(file.name) : '';
        if (pages === null) continue;
        await ensureChat();
        uploading = 'Загрузка ' + (index + 1) + ' из ' + files.length + ' · ' + file.name;
        renderAttachments();
        const data = new FormData();
        data.append('file', file);
        if (pages) data.append('visual_pages', pages);
        const uploaded = await api(chatPath(current.id, '/upload'), 'POST', data);
        current.status.files = [...new Set([...(current.status.files || []), uploaded.filename])];
      } catch (error) {
        errors.push(file.name + ': ' + error.message);
      }
    }
  } finally {
    uploading = '';
    busy = false;
    showNotice(errors.join('\n'));
    renderControls();
  }
}

async function removeFile(name) {
  if (!current || busy) return;
  busy = true;
  showNotice();
  renderControls();
  try {
    await api(chatPath(current.id, '/remove'), 'POST', { filename: name });
    current.status.files = current.status.files.filter((file) => file !== name);
  } catch (error) {
    showNotice('Ошибка удаления: ' + error.message);
  } finally {
    busy = false;
    renderControls();
  }
}

async function submit(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy) return;
  busy = true;
  pendingQuestion = question;
  questionInput.value = '';
  updateSubmit();
  showNotice();
  renderControls();
  renderTranscript();
  try {
    await ensureChat();
    current.status = await api(chatPath(current.id, '/status'));
    renderAttachments();
    const turn = await api(chatPath(current.id, '/ask'), 'POST', { question });
    current.turns.push(turn);
    try {
      await updateIndex();
      current.title = chatIndex.find((chat) => chat.id === current.id)?.title || current.title;
    } catch (error) {
      showNotice('Ответ сохранён. История обновится при перезагрузке страницы.');
    }
  } catch (error) {
    questionInput.value = question;
    showNotice('Ошибка ответа: ' + error.message);
  } finally {
    pendingQuestion = '';
    busy = false;
    updateSubmit();
    renderControls();
    renderTranscript();
    questionInput.focus();
  }
}

attachmentSummary.addEventListener('click', (event) => {
  if (busy) event.preventDefault();
});
for (const option of attachmentMenu.querySelectorAll('[data-accept]')) {
  option.addEventListener('click', () => {
    if (busy) return;
    attachmentMenu.open = false;
    fileInput.accept = option.dataset.accept;
    fileInput.dataset.choosePages = String(option.id === 'pdf-manual');
    fileInput.click();
  });
}
fileInput.addEventListener('change', () => {
  const files = Array.from(fileInput.files);
  fileInput.value = '';
  uploadFiles(files, fileInput.dataset.choosePages === 'true');
});

const hasFiles = (event) => event.dataTransfer?.types.includes('Files');
for (const type of ['dragover', 'drop']) {
  window.addEventListener(type, (event) => {
    if (hasFiles(event)) event.preventDefault();
  });
}
main.addEventListener('dragenter', (event) => {
  if (!hasFiles(event) || busy) return;
  dragDepth += 1;
  form.classList.add('dragging');
});
main.addEventListener('dragleave', (event) => {
  if (!hasFiles(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) form.classList.remove('dragging');
});
window.addEventListener('drop', (event) => {
  dragDepth = 0;
  form.classList.remove('dragging');
  if (hasFiles(event) && main.contains(event.target)) uploadFiles(Array.from(event.dataTransfer.files));
});

async function saveSetting(key, choice) {
  busy = true;
  showNotice();
  renderControls();
  try {
    const saved = await api(chatPath(current.id, '/settings'), 'PATCH', { [key]: choice });
    current[key] = saved[key];
  } catch (error) {
    showNotice(error.message);
  } finally {
    busy = false;
    renderControls();
  }
}
hybrid.addEventListener('change', () => {
  const chosen = hybrid.checked ? 'hybrid' : 'dense';
  if (current) saveSetting('search_mode', chosen);
  else draftMode = chosen;
});
modelChoice.addEventListener('change', () => {
  if (current) saveSetting('model_choice', modelChoice.value);
  else draftModel = modelChoice.value;
});
const theme = $('theme');
const storedTheme = localStorage.getItem('tehnopark.theme');
if (['system', 'light', 'dark'].includes(storedTheme)) theme.value = storedTheme;
document.documentElement.dataset.theme = theme.value;
theme.addEventListener('change', () => {
  document.documentElement.dataset.theme = theme.value;
  localStorage.setItem('tehnopark.theme', theme.value);
});
$('new-chat').addEventListener('click', () => selectChat(null));
historyToggle.addEventListener('click', () => {
  setHistoryOpen(true);
});
historyClose.addEventListener('click', () => setHistoryOpen(false));
historyBackdrop.addEventListener('click', () => setHistoryOpen(false));
mobileLayout.addEventListener('change', () => setHistoryOpen(false));
historyPanel.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && historyPanel.classList.contains('is-open')) setHistoryOpen(false);
});
document.addEventListener('pointerdown', (event) => {
  historySwipe = null;
  if (!mobileLayout.matches || event.pointerType !== 'touch' || !event.isPrimary) return;
  const open = historyPanel.classList.contains('is-open');
  const startsAtEdge = event.clientX >= 14 && event.clientX <= 38 &&
    event.target.closest('.conversation') && !event.target.closest('a, button');
  if (open ? historyPanel.contains(event.target) : startsAtEdge) {
    historySwipe = { id: event.pointerId, x: event.clientX, y: event.clientY, open };
  }
});
document.addEventListener('pointermove', (event) => {
  if (historySwipe?.id !== event.pointerId) return;
  const { x, y, open } = historySwipe;
  const deltaX = event.clientX - x;
  const deltaY = event.clientY - y;
  if ((open ? -deltaX : deltaX) < 38 || Math.abs(deltaX) < Math.abs(deltaY) * 1.5) return;
  historySwipe = null;
  setHistoryOpen(!open, true);
});
document.addEventListener('pointerup', () => { historySwipe = null; });
document.addEventListener('pointercancel', () => { historySwipe = null; });
form.addEventListener('submit', submit);
const resizePreferences = () => {
  const room = Math.max(0, form.getBoundingClientRect().top - 18);
  preferences.style.setProperty('--preferences-room', room + 'px');
};
const preferencesObserver = new ResizeObserver(resizePreferences);
preferencesObserver.observe(main);
preferencesObserver.observe(form.parentElement);
preferences.parentElement.addEventListener('toggle', resizePreferences);
questionInput.addEventListener('input', updateSubmit);
questionInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && !mobileLayout.matches) {
    event.preventDefault();
    if (questionInput.value.trim() && !busy) form.requestSubmit();
  }
});
for (const menu of document.querySelectorAll('.settings')) {
  document.addEventListener('click', (event) => {
    if (!menu.contains(event.target)) menu.open = false;
  });
  menu.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && menu.open) {
      menu.open = false;
      menu.querySelector('summary').focus();
    }
  });
}

(async () => {
  try {
    const [status] = await Promise.all([api('/status'), updateIndex()]);
    defaultStatus = status;
    const saved = localStorage.getItem('tehnopark.activeChat');
    const active = chatIndex.find((chat) => chat.id === saved) || (saved !== 'new' ? chatIndex[0] : null);
    if (active) current = await api(chatPath(active.id));
  } catch (error) {
    showNotice('Не удалось открыть чат: ' + error.message);
  } finally {
    busy = false;
    renderControls();
    renderTranscript();
    updateSubmit();
  }
})();
