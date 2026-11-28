// Нарезка текста на куски (чанки) — перенос app/chunk.py один в один.
// Склеиваем абзацы, пока не наберётся MAX_WORDS слов; хвост предыдущего куска
// (OVERLAP_WORDS слов) переносим в начало следующего, чтобы граница не резала
// мысль пополам. Абзац длиннее MAX_WORDS режем скользящим окном с тем же перекрытием.

export const MAX_WORDS = 350;
export const OVERLAP_WORDS = 60;

// Plaintext-выгрузка Википедии оставляет заголовки разделов как "== Раздел ==".
// Смысла в них нет, а LLM иногда переписывала их в ответ дословно.
const WIKI_HEADER_RE = /=+\s*[^=\n]{1,80}?\s*=+/g;

export function stripWikiHeaders(text) {
  return text.replace(WIKI_HEADER_RE, ' ');
}

function splitParagraphs(text) {
  return text
    .split('\n')
    .map((p) => stripWikiHeaders(p).trim())
    .filter(Boolean);
}

const words = (s) => s.split(/\s+/).filter(Boolean);

export function chunkText(text, maxWords = MAX_WORDS, overlapWords = OVERLAP_WORDS) {
  const chunks = [];
  let current = [];

  for (const para of splitParagraphs(text)) {
    const paraWords = words(para);

    if (paraWords.length > maxWords) {
      if (current.length) {
        chunks.push(current.join(' '));
        current = [];
      }
      let start = 0;
      while (start < paraWords.length) {
        const end = start + maxWords;
        chunks.push(paraWords.slice(start, end).join(' '));
        if (end >= paraWords.length) break;
        start = end - overlapWords;
      }
      continue;
    }

    if (current.length + paraWords.length > maxWords && current.length) {
      chunks.push(current.join(' '));
      const overlap = current.length > overlapWords ? current.slice(-overlapWords) : current;
      current = [...overlap, ...paraWords];
    } else {
      current.push(...paraWords);
    }
  }

  if (current.length) chunks.push(current.join(' '));
  return chunks;
}
