// Построение индекса базы знаний: статьи → куски → векторы → index/<корпус>.json.
// Запуск: CORPUS=ai_ml node src/buildIndex.js   (или npm run index)

import fs from 'node:fs';
import path from 'node:path';
import { chunkText } from './chunk.js';
import { getCorpus, CORPUS } from './corpus.js';
import { embed } from './embed.js';
import { VectorStore } from './vectorStore.js';

const corpus = getCorpus();
const manifest = JSON.parse(fs.readFileSync(corpus.manifestFile, 'utf-8'));

const chunks = [];
for (const info of Object.values(manifest)) {
  if (info.status !== 'ok') continue;
  const text = fs.readFileSync(path.join(corpus.rawDir, info.file), 'utf-8');
  chunkText(text).forEach((piece, i) =>
    chunks.push({ id: `${info.file}::${i}`, text: piece, source: info.resolved_title, chunkIndex: i }),
  );
}

console.log(`[${CORPUS}] ${chunks.length} chunks, embedding...`);
const t = Date.now();
const vectors = await embed(chunks.map((c) => c.text));

const store = new VectorStore();
store.add(chunks.map((c, i) => ({ ...c, vector: vectors[i] })));
store.save(corpus.indexFile);
console.log(`[${CORPUS}] indexed ${store.size} chunks in ${((Date.now() - t) / 1000).toFixed(1)}s → ${corpus.indexFile}`);
