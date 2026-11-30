import fs from 'node:fs';
import path from 'node:path';
import { CORPUS, getCorpus } from './corpus.js';
import { embed } from './embed.js';
import { VectorStore } from './vectorStore.js';

const { indexFile, manifestFile } = getCorpus();
const store = VectorStore.load(indexFile);
const questions = JSON.parse(fs.readFileSync(path.join(path.dirname(manifestFile), 'eval_questions.json'), 'utf8'));
const vectors = await embed(questions.map(({ question }) => question));
const topKs = [5, 10];
const rows = questions.map(({ id, question, expected_article: expected }, index) => {
  const vector = vectors[index];
  const rank = (hits) => {
    const index = hits.findIndex(({ source }) => source === expected);
    return index === -1 ? null : index + 1;
  };
  return {
    id, question, expected,
    dense: rank(store.search(vector, store.size)),
    hybrid: rank(store.search(vector, store.size, question)),
  };
});
const recall = Object.fromEntries(topKs.map((k) => [k, Object.fromEntries(['dense', 'hybrid'].map((mode) => [
  mode, rows.filter((row) => row[mode] !== null && row[mode] <= k).length,
]))]));

console.log(JSON.stringify({ corpus: CORPUS, chunks: store.size, total: rows.length, recall, rows }, null, 2));
