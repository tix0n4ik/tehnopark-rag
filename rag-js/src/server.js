// RAG-сервис на Node.js. Его вызывает FastAPI (код/app/main.py), браузер сюда
// напрямую не ходит. Слушает только 127.0.0.1 — снаружи недоступен.
//
// Два хранилища:
//  - база знаний (корпус статей) — грузится из index/<корпус>.json;
//  - загруженные пользователем файлы — в памяти, пропадают при перезапуске
//    (однопользовательское демо, как было в Python-версии).
// Если загружен хотя бы один файл, вопросы идут по файлам, иначе — по базе знаний.

import { randomUUID } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

dotenv.config({ path: path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '.env'), quiet: true });

const { default: express } = await import('express');
const { chunkText, stripWikiHeaders } = await import('./chunk.js');
const { getCorpus, CORPUS } = await import('./corpus.js');
const { embed, warmUp } = await import('./embed.js');
const { VectorStore } = await import('./vectorStore.js');
const { MODEL, buildPrompt, callLLM, splitAnswerAndSources } = await import('./llm.js');
const { splitQuestion } = await import('./questionParts.js');

const PORT = Number(process.env.RAG_PORT || 3001);
const TOP_K = 5;
const PART_TOP_K = 3;
const SEARCH_MODE = process.env.RAG_SEARCH_MODE || 'hybrid';
if (!['dense', 'hybrid'].includes(SEARCH_MODE)) throw new Error('RAG_SEARCH_MODE must be dense or hybrid');

const corpus = getCorpus();
const knowledgeBase = VectorStore.load(corpus.indexFile);
const uploads = new VectorStore();
let attachmentRevision = randomUUID();

class BadRequest extends Error {}

function uniqueHits(hits) {
  const seen = new Set();
  return hits.filter(({ source, text }) => {
    const key = JSON.stringify([source, text]);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

async function answer(question, history, searchMode) {
  const fromUploads = uploads.size > 0;
  const store = fromUploads ? uploads : knowledgeBase;
  const topic = fromUploads
    ? `загруженные файлы: ${uploads.sources().map((f) => `«${f}»`).join(', ')}`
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

  // 2) Generation: куски + вопрос → промпт → LLM.
  const sources = [...new Set(hits.map((hit) => hit.source))];
  const sourceNumbers = new Map(sources.map((source, index) => [source, index + 1]));
  const context = hits
    .map(({ source, text }) => `[${sourceNumbers.get(source)}] ${source}\n${stripWikiHeaders(text)}`)
    .join('\n\n');
  const raw = await callLLM(buildPrompt(topic, context, question, history));
  return splitAnswerAndSources(raw, sources);
}

const app = express();
app.use(express.json({ limit: '13mb' }));

app.get('/health', (req, res) => res.json({ status: 'ok' }));

app.get('/status', (req, res) => {
  res.json({
    mode: uploads.size > 0 ? 'upload' : 'corpus',
    files: uploads.sources(),
    model: MODEL,
    search_mode: SEARCH_MODE,
    attachment_revision: attachmentRevision,
  });
});

app.post('/ask', async (req, res) => {
  const { question, history = [], search_mode: searchMode = SEARCH_MODE } = req.body ?? {};
  if (typeof question !== 'string' || !question.trim()) throw new BadRequest('question must not be empty');
  if (!['dense', 'hybrid'].includes(searchMode)) throw new BadRequest('invalid search mode');
  if (!Array.isArray(history) || history.length > 4 || history.some((turn) =>
    typeof turn?.question !== 'string' || turn.question.length > 1000 ||
    typeof turn.answer !== 'string' || turn.answer.length > 2000
  )) throw new BadRequest('invalid chat history');
  res.json(await answer(question.trim(), history, searchMode));
});

app.post('/ingest', async (req, res) => {
  const { filename, text, pages } = req.body ?? {};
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
  uploads.removeSource(filename); // повторная загрузка того же файла заменяет старую версию
  uploads.add(pieces.map((piece, i) => ({
    ...piece, id: `${filename}::${i}`, source: filename, chunkIndex: i, vector: vectors[i],
  })));
  attachmentRevision = randomUUID();
  res.json({ filename, chunks: pieces.length });
});

app.post('/remove', (req, res) => {
  const previousSize = uploads.size;
  uploads.removeSource(req.body?.filename);
  if (uploads.size !== previousSize) attachmentRevision = randomUUID();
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
