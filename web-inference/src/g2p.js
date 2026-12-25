import { analyzeWithWords, moraToPhones, moraTones } from "@jsr/hdae__yomi";
import {
  JP_TONE_START,
  PAD_CHAR_ID,
  PAD_PH_ID,
  SYMBOL_TO_ID,
  UNK_CHAR_ID,
  UNK_PH_ID,
} from "./symbols.js";

const PUNCTUATIONS = new Set(["!", "?", "…", ",", ".", "'", "-"]);

/**
 * Distribute `phoneCount` phones across `charCount` characters using SBV2's exact
 * integer floor + remainder rule (matches style_bert_vits2/nlp/japanese/g2p_utils.py).
 */
function distributePhone(phoneCount, charCount) {
  if (charCount <= 0) return [];
  const base = Math.floor(phoneCount / charCount);
  const rem = phoneCount % charCount;
  const out = new Array(charCount).fill(base);
  for (let i = 0; i < rem; i++) {
    out[i] += 1;
  }
  return out;
}

function intersperse(arr, padValue = 0) {
  const out = new Array(arr.length * 2 + 1).fill(padValue);
  for (let i = 0; i < arr.length; i++) {
    out[i * 2 + 1] = arr[i];
  }
  return out;
}

/**
 * Convert Japanese text into exact KotoLite/SBV2 JP-Extra ONNX tensors using `@jsr/hdae__yomi`.
 * Matches Python `clean_text(..., Languages.JP, use_jp_extra=True)` + `expand_char_ids(..., add_blank=True)`.
 */
export function textToKotoLiteInputs(dict, text, charVocab) {
  const { result, words } = analyzeWithWords(dict, text);

  // Build flat phone & tone lists from FrontendResult
  const phones = ["_"];
  const rawTones = [0]; // leading "_" -> tone 0 -> shifted to JP_TONE_START (6)

  for (const p of result.leadingPunctuations) {
    phones.push(p);
    rawTones.push(0);
  }
  for (const phrase of result.accentPhrases) {
    const mTones = moraTones(phrase.accentNucleus, phrase.moras.length);
    for (let i = 0; i < phrase.moras.length; i++) {
      const mPhones = moraToPhones(phrase.moras[i]);
      const t = mTones[i] ?? 0;
      for (const ph of mPhones) {
        phones.push(ph);
        rawTones.push(t);
      }
    }
    for (const p of phrase.punctuations) {
      phones.push(p);
      rawTones.push(0);
    }
  }
  phones.push("_");
  rawTones.push(0);

  // Build aligned character IDs from WordPhones (exact invariant: flat phones match `phones[1..-1]`)
  const charIdsFlat = [PAD_CHAR_ID];
  for (const w of words) {
    // SBV2 normalizes full-width punctuation (、。！？) to ASCII/canonical punct before char_ids lookup
    const surface =
      w.phones.length === 1 && PUNCTUATIONS.has(w.phones[0]) && w.surface.length === 1
        ? w.phones[0]
        : w.surface;
    const chars = Array.from(surface);
    const phLen = w.phones.length;
    if (chars.length === 0) {
      for (let i = 0; i < phLen; i++) charIdsFlat.push(UNK_CHAR_ID);
      continue;
    }
    const reps = distributePhone(phLen, chars.length);
    for (let ci = 0; ci < chars.length; ci++) {
      const cid = Object.prototype.hasOwnProperty.call(charVocab, chars[ci])
        ? charVocab[chars[ci]]
        : UNK_CHAR_ID;
      for (let r = 0; r < reps[ci]; r++) {
        charIdsFlat.push(cid);
      }
    }
  }
  charIdsFlat.push(PAD_CHAR_ID);

  // Safety align in case of any rare surface edge case
  while (charIdsFlat.length < phones.length) charIdsFlat.push(PAD_CHAR_ID);
  if (charIdsFlat.length > phones.length) charIdsFlat.length = phones.length;

  const phIds = phones.map((p) => (SYMBOL_TO_ID.has(p) ? SYMBOL_TO_ID.get(p) : UNK_PH_ID));
  const toneIds = rawTones.map((t) => t + JP_TONE_START);

  // add_blank=True: intersperse 0s for phone, tone, and char_ids
  const x = intersperse(phIds, PAD_PH_ID);
  const tone = intersperse(toneIds, 0);
  const charIds = intersperse(charIdsFlat, PAD_CHAR_ID);

  return {
    x,
    tone,
    charIds,
    phonesPreview: phones.slice(1, -1).join(" "),
    kanaPreview: result.accentPhrases.map((p) => p.moras.map((m) => m.kana).join("")).join(" "),
  };
}
