#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace pv {

// Ultra-fast (<0.02 ms), zero-dependency UTF-8 Devanagari -> natural Roman Hinglish transliterator.
// Leaves all Latin/English words, numbers, and ASCII punctuation 100% untouched, while converting
// Devanagari (U+0900..U+097F) words into natural Indian texting Hinglish with schwa deletion and
// a high-frequency conversational dictionary.
namespace romanizer {

inline bool decode_utf8(const std::string& s, size_t& i, uint32_t& cp) {
    if (i >= s.size()) return false;
    unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80) {
        cp = c0;
        ++i;
        return true;
    }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        i += 2;
        return true;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        cp = ((c0 & 0x0F) << 12) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
             (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        i += 3;
        return true;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        cp = ((c0 & 0x07) << 18) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
             ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
             (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        i += 4;
        return true;
    }
    cp = c0;
    ++i;
    return true;
}

inline bool is_devanagari(uint32_t cp) {
    return cp >= 0x0900 && cp <= 0x097F;
}

inline bool is_devanagari_consonant(uint32_t cp) {
    return (cp >= 0x0915 && cp <= 0x0939) || (cp >= 0x0958 && cp <= 0x095F);
}

inline bool is_devanagari_matra(uint32_t cp) {
    return (cp >= 0x093E && cp <= 0x094C) || cp == 0x094E || cp == 0x094F || cp == 0x0962 || cp == 0x0963;
}

inline bool is_labial_consonant(uint32_t cp) {
    return cp == 0x092A || cp == 0x092B || cp == 0x092C || cp == 0x092D || cp == 0x092E;
}

inline const char* consonant_base(uint32_t cp, bool nukta) {
    if (nukta) {
        switch (cp) {
            case 0x0915: return "q";
            case 0x0916: return "kh";
            case 0x0917: return "gh";
            case 0x091C: return "z";
            case 0x0921: return "r";
            case 0x0922: return "rh";
            case 0x092B: return "f";
            default: break;
        }
    }
    switch (cp) {
        case 0x0915: return "k";   // क
        case 0x0916: return "kh";  // ख
        case 0x0917: return "g";   // ग
        case 0x0918: return "gh";  // घ
        case 0x0919: return "ng";  // ङ
        case 0x091A: return "ch";  // च
        case 0x091B: return "chh"; // छ
        case 0x091C: return "j";   // ज
        case 0x091D: return "jh";  // झ
        case 0x091E: return "ny";  // ञ
        case 0x091F: return "t";   // ट
        case 0x0920: return "th";  // ठ
        case 0x0921: return "d";   // ड
        case 0x0922: return "dh";  // ढ
        case 0x0923: return "n";   // ण
        case 0x0924: return "t";   // त
        case 0x0925: return "th";  // थ
        case 0x0926: return "d";   // द
        case 0x0927: return "dh";  // ध
        case 0x0928: return "n";   // न
        case 0x0929: return "n";   // ऩ
        case 0x092A: return "p";   // प
        case 0x092B: return "ph";  // फ
        case 0x092C: return "b";   // ब
        case 0x092D: return "bh";  // भ
        case 0x092E: return "m";   // म
        case 0x092F: return "y";   // य
        case 0x0930: return "r";   // र
        case 0x0931: return "r";   // ऱ
        case 0x0932: return "l";   // ल
        case 0x0933: return "l";   // ळ
        case 0x0934: return "l";   // ऴ
        case 0x0935: return "v";   // व
        case 0x0936: return "sh";  // श
        case 0x0937: return "sh";  // ष
        case 0x0938: return "s";   // स
        case 0x0939: return "h";   // ह
        case 0x0958: return "q";   // क़
        case 0x0959: return "kh";  // ख़
        case 0x095A: return "gh";  // ग़
        case 0x095B: return "z";   // ज़
        case 0x095C: return "r";   // ड़
        case 0x095D: return "rh";  // ढ़
        case 0x095E: return "f";   // फ़
        case 0x095F: return "y";   // य़
        default: return "";
    }
}

inline const char* indep_vowel(uint32_t cp) {
    switch (cp) {
        case 0x0905: return "a";   // अ
        case 0x0906: return "aa";  // आ
        case 0x0907: return "i";   // इ
        case 0x0908: return "ee";  // ई
        case 0x0909: return "u";   // उ
        case 0x090A: return "oo";  // ऊ
        case 0x090B: return "ri";  // ऋ
        case 0x090D: return "e";   // ऍ
        case 0x090E: return "e";   // ऎ
        case 0x090F: return "e";   // ए
        case 0x0910: return "ai";  // ऐ
        case 0x0911: return "o";   // ऑ
        case 0x0912: return "o";   // ऒ
        case 0x0913: return "o";   // ओ
        case 0x0914: return "au";  // औ
        default: return "";
    }
}

inline const char* matra_str(uint32_t cp) {
    switch (cp) {
        case 0x093E: return "a";   // ा
        case 0x093F: return "i";   // ि
        case 0x0940: return "i";   // ी
        case 0x0941: return "u";   // ु
        case 0x0942: return "u";   // ू
        case 0x0943: return "ri";  // ृ
        case 0x0945: return "e";   // ॅ
        case 0x0946: return "e";   // ॆ
        case 0x0947: return "e";   // े
        case 0x0948: return "ai";  // ै
        case 0x0949: return "o";   // ॉ
        case 0x094A: return "o";   // ॊ
        case 0x094B: return "o";   // ो
        case 0x094C: return "au";  // ौ
        default: return "";
    }
}

inline const std::unordered_map<std::string, std::string>& common_hindi_words() {
    static const std::unordered_map<std::string, std::string> kDict = {
        {"मैं", "main"}, {"मेरा", "mera"}, {"मेरी", "meri"}, {"मेरे", "mere"},
        {"तुम", "tum"}, {"तुम्हारा", "tumhara"}, {"आप", "aap"}, {"आपका", "aapka"},
        {"हम", "hum"}, {"हमारा", "hamara"}, {"वह", "wo"}, {"वो", "wo"}, {"यह", "ye"}, {"ये", "ye"},
        {"है", "hai"}, {"हैं", "hain"}, {"हूँ", "hoon"}, {"हूं", "hoon"}, {"हो", "ho"},
        {"था", "tha"}, {"थी", "thi"}, {"थे", "the"}, {"थीं", "thi"},
        {"नहीं", "nahi"}, {"नही", "nahi"}, {"ना", "na"}, {"हाँ", "haan"}, {"हां", "haan"},
        {"क्या", "kya"}, {"क्यों", "kyon"}, {"क्योंकि", "kyunki"}, {"कैसे", "kaise"}, {"कैसा", "kaisa"},
        {"कब", "kab"}, {"कहाँ", "kahan"}, {"कहां", "kahan"}, {"यहाँ", "yahan"}, {"यहां", "yahan"},
        {"वहाँ", "wahan"}, {"वहां", "wahan"}, {"कौन", "kaun"}, {"किस", "kis"}, {"किसे", "kise"},
        {"और", "aur"}, {"या", "ya"}, {"पर", "par"}, {"लेकिन", "lekin"}, {"मगर", "magar"},
        {"में", "mein"}, {"से", "se"}, {"को", "ko"}, {"का", "ka"}, {"की", "ki"}, {"के", "ke"}, {"ने", "ne"},
        {"भी", "bhi"}, {"ही", "hi"}, {"तो", "toh"}, {"तक", "tak"}, {"साथ", "saath"}, {"लिए", "liye"},
        {"अभी", "abhi"}, {"अब", "ab"}, {"आज", "aaj"}, {"कल", "kal"}, {"फिर", "phir"}, {"बाद", "baad"},
        {"पहले", "pehle"}, {"बहुत", "bahut"}, {"थोड़ा", "thoda"}, {"ज़्यादा", "zyada"}, {"ज्यादा", "zyada"},
        {"अच्छा", "accha"}, {"अच्छी", "acchi"}, {"अच्छे", "acche"}, {"ठीक", "theek"}, {"सही", "sahi"},
        {"गलत", "galat"}, {"कुछ", "kuch"}, {"सब", "sab"}, {"कोई", "koi"}, {"एक", "ek"}, {"दो", "do"},
        {"तीन", "teen"}, {"चार", "chaar"}, {"पाँच", "paanch"}, {"पांच", "paanch"},
        {"कर", "kar"}, {"करो", "karo"}, {"करना", "karna"}, {"किया", "kiya"}, {"करके", "karke"},
        {"रहा", "raha"}, {"रही", "rahi"}, {"रहे", "rahe"}, {"होगा", "hoga"}, {"होगी", "hogi"}, {"होंगे", "honge"},
        {"दिया", "diya"}, {"लिया", "liya"}, {"गया", "gaya"}, {"गई", "gayi"}, {"गए", "gaye"},
        {"आया", "aaya"}, {"आयी", "aayi"}, {"आए", "aaye"}, {"जाना", "jaana"}, {"आना", "aana"},
        {"बोलो", "bolo"}, {"बताओ", "batao"}, {"देखो", "dekho"}, {"सुनो", "suno"}, {"चलो", "chalo"},
        {"यार", "yaar"}, {"भाई", "bhai"}, {"दोस्त", "dost"}, {"लोग", "log"}, {"काम", "kaam"},
        {"बात", "baat"}, {"समय", "samay"}, {"घर", "ghar"}, {"दिल", "dil"}, {"मत", "mat"},
        {"जब", "jab"}, {"तब", "tab"}, {"अगर", "agar"}, {"कह", "keh"}, {"रख", "rakh"},
        {"चाहिए", "chahiye"}, {"सकता", "sakta"}, {"सकती", "sakti"}, {"सकते", "sakte"},
        {"अपना", "apna"}, {"अपनी", "apni"}, {"अपने", "apne"}, {"उसका", "uska"}, {"उनका", "unka"},
        {"इसका", "iska"}, {"इसके", "iske"}, {"उसने", "usne"}, {"मैंने", "maine"}, {"तुमने", "tumne"},
        {"मुझे", "mujhe"}, {"तुझे", "tujhe"}, {"उसे", "use"}, {"हमें", "humein"}, {"उन्हें", "unhein"},
    };
    return kDict;
}

inline std::string transliterate_devanagari_word(const std::string& word_utf8,
                                                 const std::vector<uint32_t>& cps) {
    const auto& dict = common_hindi_words();
    auto it = dict.find(word_utf8);
    if (it != dict.end()) return it->second;

    std::string out;
    out.reserve(cps.size() * 2);

    // Count consonants to help apply natural Hindi schwa deletion
    const size_t n = cps.size();
    bool prev_had_halant = false;
    bool prev_was_vowel_sound = false;

    for (size_t i = 0; i < n; ++i) {
        uint32_t cp = cps[i];

        if (cp == 0x0964 || cp == 0x0965) {
            out += '.';
            prev_had_halant = false;
            prev_was_vowel_sound = false;
            continue;
        }
        if (cp >= 0x0966 && cp <= 0x096F) {
            out += static_cast<char>('0' + (cp - 0x0966));
            prev_had_halant = false;
            prev_was_vowel_sound = false;
            continue;
        }
        if (cp == 0x0902 || cp == 0x0901) {  // Anusvara / Chandrabindu
            uint32_t next_cp = (i + 1 < n) ? cps[i + 1] : 0;
            out += is_labial_consonant(next_cp) ? 'm' : 'n';
            prev_had_halant = false;
            continue;
        }
        if (cp == 0x0903) {  // Visarga
            out += 'h';
            prev_had_halant = false;
            continue;
        }
        if (cp == 0x093C || cp == 0x094D) {
            continue;
        }

        const char* iv = indep_vowel(cp);
        if (iv[0] != '\0') {
            out += iv;
            prev_had_halant = false;
            prev_was_vowel_sound = true;
            continue;
        }

        if (is_devanagari_consonant(cp)) {
            bool has_nukta = (i + 1 < n && cps[i + 1] == 0x093C);
            if (has_nukta) ++i;

            out += consonant_base(cp, has_nukta);

            // Check following halant or matra
            if (i + 1 < n && cps[i + 1] == 0x094D) {
                ++i;  // Consume halant -> no inherent 'a'
                prev_had_halant = true;
                prev_was_vowel_sound = false;
                continue;
            }
            if (i + 1 < n && is_devanagari_matra(cps[i + 1])) {
                ++i;
                out += matra_str(cps[i]);
                prev_had_halant = false;
                prev_was_vowel_sound = true;
                continue;
            }

            // Inherent schwa ('a') deletion rules for natural Hinglish:
            // 1. Word-final consonant drops schwa unless preceded by a conjunct (halant)
            bool at_word_end = (i + 1 == n) ||
                               (i + 2 == n && (cps[i + 1] == 0x0964 || cps[i + 1] == 0x0965));
            // 2. Medial schwa deletion: V C [a] C V (e.g., करना -> karna, समझना -> samajhna)
            bool medial_drop = false;
            if (!at_word_end && !prev_had_halant && prev_was_vowel_sound && i + 2 < n &&
                is_devanagari_consonant(cps[i + 1])) {
                // Next consonant must carry an explicit vowel (matra) and not halant
                size_t next_after = i + 2;
                if (next_after < n && cps[next_after] == 0x093C) ++next_after;
                if (next_after < n && is_devanagari_matra(cps[next_after])) {
                    medial_drop = true;
                }
            }

            if ((at_word_end && !prev_had_halant && n > 1) || medial_drop) {
                prev_was_vowel_sound = false;
            } else {
                out += 'a';
                prev_was_vowel_sound = true;
            }
            prev_had_halant = false;
            continue;
        }
    }
    return out;
}

inline std::string to_roman_hinglish(const std::string& input) {
    // Fast path: if pure ASCII, return immediately with zero work
    bool has_non_ascii = false;
    for (unsigned char c : input) {
        if (c >= 0x80) {
            has_non_ascii = true;
            break;
        }
    }
    if (!has_non_ascii) return input;

    std::string out;
    out.reserve(input.size() + 16);

    std::string cur_dev_utf8;
    std::vector<uint32_t> cur_dev_cps;

    auto flush_dev = [&]() {
        if (!cur_dev_cps.empty()) {
            out += transliterate_devanagari_word(cur_dev_utf8, cur_dev_cps);
            cur_dev_utf8.clear();
            cur_dev_cps.clear();
        }
    };

    size_t i = 0;
    while (i < input.size()) {
        size_t start = i;
        uint32_t cp = 0;
        decode_utf8(input, i, cp);
        if (is_devanagari(cp) && cp != 0x0964 && cp != 0x0965) {
            cur_dev_utf8.append(input, start, i - start);
            cur_dev_cps.push_back(cp);
        } else {
            flush_dev();
            if (cp == 0x0964 || cp == 0x0965) {
                out += '.';
            } else {
                out.append(input, start, i - start);
            }
        }
    }
    flush_dev();
    return out;
}

}  // namespace romanizer
}  // namespace pv
