// Exact SBV2 JP-Extra symbol table (112 entries), dumped from kotolite/vendor/sbv2/style_bert_vits2/nlp/symbols.py.
export const SYMBOLS = [
  "_", "AA", "E", "EE", "En", "N", "OO", "V", "a", "a:", "aa", "ae", "ah", "ai",
  "an", "ang", "ao", "aw", "ay", "b", "by", "c", "ch", "d", "dh", "dy", "e", "e:",
  "eh", "ei", "en", "eng", "er", "ey", "f", "g", "gy", "h", "hh", "hy", "i", "i0",
  "i:", "ia", "ian", "iang", "iao", "ie", "ih", "in", "ing", "iong", "ir", "iu",
  "iy", "j", "jh", "k", "ky", "l", "m", "my", "n", "ng", "ny", "o", "o:", "ong",
  "ou", "ow", "oy", "p", "py", "q", "r", "ry", "s", "sh", "t", "th", "ts", "ty",
  "u", "u:", "ua", "uai", "uan", "uang", "uh", "ui", "un", "uo", "uw", "v", "van",
  "ve", "vn", "w", "x", "y", "z", "zh", "zy", "!", "?", "…", ",", ".", "'", "-",
  "SP", "UNK",
];

export const SYMBOL_TO_ID = new Map(SYMBOLS.map((s, i) => [s, i]));
export const JP_TONE_START = 6;
export const UNK_PH_ID = SYMBOL_TO_ID.get("UNK");
export const PAD_PH_ID = 0;
export const PAD_CHAR_ID = 0;
export const UNK_CHAR_ID = 1;
