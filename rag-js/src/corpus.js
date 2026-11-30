// Какая база знаний активна: переменная окружения CORPUS (ai_ml по умолчанию
// или manors) — как app/corpus.py. Сырые тексты статей общие с Python-версией (код/data).

import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DATA = path.resolve(ROOT, '..', 'data');

const REGISTRY = {
  ai_ml: {
    topicName: 'Искусственный интеллект и машинное обучение',
    rawDir: path.join(DATA, 'raw'),
    manifestFile: path.join(DATA, 'raw_manifest.json'),
  },
  manors: {
    topicName: 'Усадьбы и дворцово-парковые комплексы Беларуси',
    rawDir: path.join(DATA, 'manors', 'raw'),
    manifestFile: path.join(DATA, 'manors', 'raw_manifest.json'),
  },
};

export const CORPUS = process.env.CORPUS || 'ai_ml';

export function getCorpus() {
  if (!Object.hasOwn(REGISTRY, CORPUS)) throw new Error(`Unknown CORPUS=${CORPUS}, expected one of ${Object.keys(REGISTRY).join(', ')}`);
  return { ...REGISTRY[CORPUS], indexFile: path.join(ROOT, 'index', `${CORPUS}.json`) };
}
