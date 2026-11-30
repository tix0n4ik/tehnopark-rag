function tokenize(text) {
  return text.normalize('NFKC').toLowerCase().replaceAll('ё', 'е').match(/[\p{L}\p{N}]+/gu) ?? [];
}

export class BM25 {
  constructor(texts) {
    this.postings = new Map();
    this.lengths = texts.map((text, index) => {
      const tokens = tokenize(text);
      const counts = new Map();
      for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
      for (const [token, count] of counts) {
        if (!this.postings.has(token)) this.postings.set(token, []);
        this.postings.get(token).push([index, count]);
      }
      return tokens.length;
    });
    this.averageLength = this.lengths.reduce((sum, length) => sum + length, 0) / texts.length || 1;
  }

  rank(query) {
    const k1 = 1.2;
    const b = 0.75;
    const scores = new Map();
    for (const token of new Set(tokenize(query))) {
      const matches = this.postings.get(token);
      if (!matches) continue;
      const idf = Math.log1p((this.lengths.length - matches.length + 0.5) / (matches.length + 0.5));
      for (const [index, count] of matches) {
        const norm = k1 * (1 - b + b * this.lengths[index] / this.averageLength);
        const score = idf * count * (k1 + 1) / (count + norm);
        scores.set(index, (scores.get(index) ?? 0) + score);
      }
    }
    return [...scores].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([index]) => index);
  }
}
