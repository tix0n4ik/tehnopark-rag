// Векторное хранилище вместо ChromaDB — написано вручную.
//
// Как работает поиск: все векторы нормализованы (длина 1), поэтому косинусное
// сходство вопроса и куска = скалярное произведение (сумма попарных произведений).
// Считаем его со ВСЕМИ кусками и берём top-k самых похожих — это точный поиск
// перебором. Для сотен/тысяч кусков он занимает доли миллисекунды. На миллионах
// понадобился бы приближённый индекс (HNSW, как внутри Chroma) — это шаг для масштабирования.

import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { BM25 } from './bm25.js';

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export class VectorStore {
  #bm25;

  constructor() {
    this.items = []; // { id, text, source, page?, chunkIndex, vector }
  }

  add(items) {
    this.items.push(...items);
    this.#bm25 = undefined;
  }

  removeSource(source) {
    this.items = this.items.filter((it) => it.source !== source);
    this.#bm25 = undefined;
  }

  clear() {
    this.items = [];
    this.#bm25 = undefined;
  }

  sources() {
    return [...new Set(this.items.map((it) => it.source))];
  }

  get size() {
    return this.items.length;
  }

  search(queryVector, topK = 5, lexicalQuery, { reserveLexical = false } = {}) {
    const ranked = this.items.map((item, index) => ({ index, score: dot(queryVector, item.vector) }))
      .sort((a, b) => b.score - a.score);
    let bestLexicalIndex;

    if (lexicalQuery) {
      this.#bm25 ??= new BM25(this.items.map((item) => item.text));
      const lexical = this.#bm25.rank(lexicalQuery);
      if (lexical.length) {
        [bestLexicalIndex] = lexical;
        // Reciprocal Rank Fusion объединяет позиции, поскольку шкалы BM25 и cosine различаются.
        const reciprocalRank = (index) => 1 / (60 + index + 1);
        const lexicalScores = new Map(lexical.map((index, rank) => [index, reciprocalRank(rank)]));
        ranked.forEach((hit, rank) => {
          hit.score = reciprocalRank(rank) + (lexicalScores.get(hit.index) ?? 0);
        });
        ranked.sort((a, b) => b.score - a.score);
      }
    }

    const hits = ranked.slice(0, topK);
    if (reserveLexical && hits.length && bestLexicalIndex !== undefined &&
      !hits.some(({ index }) => index === bestLexicalIndex)) {
      hits[hits.length - 1] = ranked.find(({ index }) => index === bestLexicalIndex);
    }

    return hits.map(({ index, score }) => {
      const { text, source, page } = this.items[index];
      return { text, source, page, score };
    });
  }

  save(file) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const temporaryFile = `${file}.${randomUUID()}.tmp`;
    try {
      fs.writeFileSync(temporaryFile, JSON.stringify(this.items));
      fs.renameSync(temporaryFile, file);
    } finally {
      fs.rmSync(temporaryFile, { force: true });
    }
  }

  static load(file) {
    const store = new VectorStore();
    store.items = JSON.parse(fs.readFileSync(file, 'utf-8'));
    return store;
  }
}
