// RAG-сервис на Node.js. Его вызывает FastAPI (код/app/main.py), браузер сюда
// напрямую не ходит. Слушает только 127.0.0.1 — снаружи недоступен.
//
// База знаний загружается из index/<корпус>.json. Вложения бесед
// индексируются отдельно и сохраняются локально. Старый API использует память.

import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

dotenv.config({ path: path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '.env'), quiet: true });

const { default: express } = await import('express');
const { chunkText, stripWikiHeaders } = await import('./chunk.js');
const { getCorpus, CORPUS } = await import('./corpus.js');
const { embed, warmUp } = await import('./embed.js');
const { VectorStore } = await import('./vectorStore.js');
const { MODEL, CHAT_MODELS, buildPrompt, callLLM, splitAnswerAndSources } = await import('./llm.js');
const { splitQuestion } = await import('./questionParts.js');

const PORT = Number(process.env.RAG_PORT || 3001);
const TOP_K = 5;
const PART_TOP_K = 3;
const GREETING = /^(?:привет|приветствую|здравствуй(?:те)?|доброе утро|добрый (?:день|вечер))[.!?,…\s]*$/iu;
const VISUAL_TERMS = /(?:график|диаграмм|рисунок|рисунке|рисунка|иллюстрац|схем|chart|diagram|figure)/iu;
const CAPTION_START = /(?:^|\n)[ \t]*(?:рис(?:унок)?\.?|график|диаграмма|схема|fig(?:ure)?\.?|chart)[ \t]*(?:\d|[:–—])/iu;
const CAPTION_END = /[:–—][ \t]*(?:chart|diagram|график|диаграмма)[ \t]*(?=\r?\n|$)/iu;
const SEARCH_MODE = process.env.RAG_SEARCH_MODE || 'hybrid';
if (!['dense', 'hybrid'].includes(SEARCH_MODE)) throw new Error('RAG_SEARCH_MODE must be dense or hybrid');

const corpus = getCorpus();
const knowledgeBase = VectorStore.load(corpus.indexFile);
const uploads = new VectorStore();
let attachmentRevision = randomUUID();
const attachmentDirectory = path.join(
  process.env.RAG_STORAGE_DIR || fileURLToPath(new URL('../../.rag-storage/', import.meta.url)), 'attachments',
);

class BadRequest extends Error {}

function getUploads(chatId) {
  if (chatId === undefined) return { store: uploads, revision: attachmentRevision };
  if (typeof chatId !== 'string' || !/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(chatId)) {
    throw new BadRequest('invalid chat id');
  }
  const file = path.join(attachmentDirectory, `${chatId}.json`);
  const stat = fs.statSync(file, { bigint: true, throwIfNoEntry: false });
  return {
    file,
    store: stat ? VectorStore.load(file) : new VectorStore(),
    revision: stat ? `${CORPUS}:${stat.ino}:${stat.mtimeNs}` : `corpus:${CORPUS}`,
  };
}

function saveUploads({ file, store }) {
  if (file) store.save(file);
  else attachmentRevision = randomUUID();
}

function uniqueHits(hits) {
  const seen = new Set();
  return hits.filter(({ source, text }) => {
    const key = JSON.stringify([source, text]);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

async function answer(question, history, searchMode, attachments, visualContext, model) {
  if (GREETING.test(question)) {
    return {
      answer: 'Здравствуйте! Вы можете задать вопрос по базе знаний или прикрепить документ.',
      sources: [],
    };
  }

  const fromUploads = attachments.size > 0;
  const store = fromUploads ? attachments : knowledgeBase;
  const topic = fromUploads
    ? `загруженные файлы: ${attachments.sources().map((f) => `«${f}»`).join(', ')}`
    : corpus.topicName;

  const earlierQuestions = history.map((turn) => turn.question).reverse().join(' ');
  const contextQueries = history.length ? [question + '\n' + earlierQuestions] : [];
  const parts = splitQuestion(question);
  const [currentVector, ...extraVectors] = await embed([question, ...contextQueries, ...parts]);
  const citePages = ({ source, page, text }) => ({
    source: page === undefined ? source : `${source}, стр. ${page}`,
    text,
  });
  const search = (vector, topK, query, options) =>
    store.search(vector, topK, searchMode === 'hybrid' ? query : undefined, options).map(citePages);
  let hits = search(currentVector, TOP_K, question);
  if (contextQueries.length) {
    const contextualHits = search(extraVectors[0], 2, contextQueries[0]);
    hits = uniqueHits([...contextualHits, ...hits]).slice(0, TOP_K);
  }
  if (parts.length) {
    const partHits = parts.flatMap((part, index) =>
      search(extraVectors[contextQueries.length + index], PART_TOP_K, part, { reserveLexical: true }),
    );
    hits = uniqueHits([...partHits, ...hits]);
  }
  hits = [
    ...visualContext.map(({ source, page, text }) =>
      citePages({ source, page, text: `Описание страницы, составленное моделью:\n${text}` })),
    ...hits,
  ];

  // 2) Generation: куски + вопрос → промпт → LLM.
  const sources = [...new Set(hits.map((hit) => hit.source))];
  const sourceNumbers = new Map(sources.map((source, index) => [source, index + 1]));
  const context = hits
    .map(({ source, text }) => `[${sourceNumbers.get(source)}] ${source}\n${stripWikiHeaders(text)}`)
    .join('\n\n');
  const generated = await callLLM(buildPrompt(topic, context, question, history), model);
  return { ...splitAnswerAndSources(generated.text, sources), model: generated.model };
}

const app = express();
app.use(express.json({ limit: '13mb' }));

app.get('/health', (req, res) => res.json({ status: 'ok' }));

app.get('/status', (req, res) => {
  const { store, revision } = getUploads(req.query.chat_id);
  res.json({
    mode: store.size > 0 ? 'upload' : 'corpus',
    files: store.sources(),
    model: MODEL,
    search_mode: SEARCH_MODE,
    attachment_revision: revision,
  });
});

app.post('/source-text', async (req, res) => {
  const { filename, page, question, chat_id: chatId } = req.body ?? {};
  if (typeof filename !== 'string' || typeof question !== 'string' ||
      (page !== null && (!Number.isSafeInteger(page) || page < 1))) {
    throw new BadRequest('invalid source request');
  }
  const { store } = getUploads(chatId);
  const matching = store.items.filter((item) => item.source === filename && (page === null || item.page === page));
  if (!matching.length) return res.json({ fragments: [] });
  const excerpts = new VectorStore();
  excerpts.add(matching);
  const [vector] = await embed([question]);
  const hits = excerpts.search(vector, TOP_K, question);
  res.json({ fragments: hits.map(({ text }) => stripWikiHeaders(text)) });
});

app.post('/pdf-candidates', async (req, res) => {
  const { question, history = [], files, chat_id: chatId } = req.body ?? {};
  if (typeof question !== 'string' || !Array.isArray(files)) throw new BadRequest('invalid PDF candidate request');
  if (GREETING.test(question)) return res.json({ pages: [] });
  const { store } = getUploads(chatId);
  const earlier = history.slice(-1).map(({ question }) => question).join(' ');
  const query = [question, earlier].filter(Boolean).join('\n');
  const explicit = VISUAL_TERMS.test(query);
  const [vector] = await embed([query]);
  const allowed = new Set(files);
  const pages = [];
  const seen = new Set();
  const ranked = store.search(vector, store.size, query)
    .filter(({ source, page }) => allowed.has(source) && page !== undefined);
  const captions = ranked.slice(0, 12).filter(({ text }) => CAPTION_START.test(text) || CAPTION_END.test(text));
  const chosen = captions.length || !explicit ? captions : ranked.slice(0, TOP_K);
  const described = new Set(ranked.filter(({ text }) => text.startsWith('Описание страницы, составленное моделью:'))
    .map(({ source, page }) => JSON.stringify([source, page])));
  for (const { source, page } of chosen) {
    const key = JSON.stringify([source, page]);
    if (seen.has(key) || described.has(key)) continue;
    pages.push({ source, page });
    seen.add(key);
    if (pages.length === 2) break;
  }
  res.json({ pages });
});

app.post('/ask', async (req, res) => {
  const { question, history = [], search_mode: searchMode = SEARCH_MODE, chat_id: chatId, visual_context: visualContext = [], model_choice: modelChoice = 'default' } = req.body ?? {};
  if (typeof question !== 'string' || !question.trim()) throw new BadRequest('question must not be empty');
  if (!['dense', 'hybrid'].includes(searchMode)) throw new BadRequest('invalid search mode');
  if (typeof modelChoice !== 'string' || !Object.hasOwn(CHAT_MODELS, modelChoice)) throw new BadRequest('invalid model choice');
  if (!Array.isArray(history) || history.length > 4 || history.some((turn) =>
    typeof turn?.question !== 'string' || turn.question.length > 1000 ||
    typeof turn.answer !== 'string' || turn.answer.length > 2000
  )) throw new BadRequest('invalid chat history');
  if (!Array.isArray(visualContext) || visualContext.length > 2 || visualContext.some((item) =>
    typeof item?.source !== 'string' || !Number.isSafeInteger(item.page) || item.page < 1 || typeof item.text !== 'string'
  )) throw new BadRequest('invalid visual context');
  res.json(await answer(question.trim(), history, searchMode, getUploads(chatId).store, visualContext, CHAT_MODELS[modelChoice]));
});

app.post('/ingest', async (req, res) => {
  const { filename, text, pages, chat_id: chatId } = req.body ?? {};
  if (typeof filename !== 'string' || !filename) throw new BadRequest('filename is required');

  const sections = pages === undefined ? [{ text }] : pages;
  if (!Array.isArray(sections) || sections.some((section) =>
    typeof section?.text !== 'string' ||
    (pages !== undefined && (!Number.isSafeInteger(section.page) || section.page < 1))
  )) throw new BadRequest('valid document text or pages are required');

  const pieces = sections.flatMap((section) =>
    chunkText(section.text).map((text) => ({ text, page: section.page })),
  );
  if (!pieces.length) throw new BadRequest('file has no extractable text');

  const vectors = await embed(pieces.map((piece) => piece.text));
  const attachments = getUploads(chatId);
  attachments.store.removeSource(filename);
  attachments.store.add(pieces.map((piece, i) => ({
    ...piece, id: `${filename}::${i}`, source: filename, chunkIndex: i, vector: vectors[i],
  })));
  saveUploads(attachments);
  res.json({ filename, chunks: pieces.length });
});

app.post('/remove', (req, res) => {
  const attachments = getUploads(req.body?.chat_id);
  const previousSize = attachments.store.size;
  attachments.store.removeSource(req.body?.filename);
  if (attachments.store.size !== previousSize) saveUploads(attachments);
  res.json({ status: 'ok' });
});

app.post('/reset', (req, res) => {
  if (uploads.size) attachmentRevision = randomUUID();
  uploads.clear();
  res.json({ status: 'ok' });
});

// Ошибки отдаём JSON-ом с настоящей причиной: 400 — ошибка во входных данных, 502 — сбой LLM/внутри.
app.use((err, req, res, next) => {
  let status = 502;
  if (err instanceof BadRequest || err.type === 'entity.parse.failed') status = 400;
  if (err.type === 'entity.too.large') status = 413;
  if (status === 502) console.error(err);
  res.status(status).json({ detail: err.message });
});

console.log('→ Загружаю модель эмбеддингов. При пустом кэше потребуется скачать модель.');
await warmUp();
app.listen(PORT, '127.0.0.1', (error) => {
  if (error) throw error;
  console.log(`RAG service (JS) on http://127.0.0.1:${PORT} — corpus '${CORPUS}', ${knowledgeBase.size} chunks, search ${SEARCH_MODE}, model ${MODEL}`);
});
