// Векторное хранилище вместо ChromaDB — написано вручную.
//
// Как работает поиск: все векторы нормализованы (длина 1), поэтому косинусное
// сходство вопроса и куска = скалярное произведение (сумма попарных произведений).
// Считаем его со ВСЕМИ кусками и берём top-k самых похожих — это точный поиск
// перебором. Для сотен/тысяч кусков он занимает доли миллисекунды. На миллионах
// понадобился бы приближённый индекс (HNSW, как внутри Chroma) — это шаг для масштабирования.

import fs from 'node:fs';
import path from 'node:path';

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export class VectorStore {
  constructor() {
    this.items = []; // { id, text, source, chunkIndex, vector }
  }

  add(items) {
    this.items.push(...items);
  }

  removeSource(source) {
    this.items = this.items.filter((it) => it.source !== source);
  }

  clear() {
    this.items = [];
  }

  sources() {
    return [...new Set(this.items.map((it) => it.source))];
  }

  get size() {
    return this.items.length;
  }

  search(queryVector, topK = 5) {
    return this.items
      .map((it) => ({ text: it.text, source: it.source, score: dot(queryVector, it.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }

  save(file) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(this.items));
  }

  static load(file) {
    const store = new VectorStore();
    store.items = JSON.parse(fs.readFileSync(file, 'utf-8'));
    return store;
  }
}
