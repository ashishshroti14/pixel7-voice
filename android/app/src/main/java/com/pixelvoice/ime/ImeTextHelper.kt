package com.pixelvoice.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo

/**
 * Pure, unit-tested text formatting, context-aware punctuation, filler-word cleanup,
 * and command helpers for VoiceOnlyImeService.
 */
object ImeTextHelper {

    data class ProcessedClause(
        val textToCommit: String,
        val stopRequested: Boolean
    )

    private val STOP_COMMAND_REGEX = Regex(
        """(?i)(?:[\s,;:\-—]+|^)(stop\s+(?:dictating|listening))[\.\!\?,\s]*$"""
    )

    // Pure hesitation fillers (never meaningful English words like "ER" or "err")
    private val FILLER_WORD_REGEX = Regex(
        """(?i)(?:^|(?<=[\s,;:\(\-—]))(?:u+h+|u+m+|e+r+m+|h+m+m*)(?:[,\s]+|(?=$|[\.\!\?;:\)]))"""
    )

    // Strictly parenthetical ", you know," (never touches "if you know him" or "do you know")
    private val PARENTHETICAL_YOU_KNOW_REGEX = Regex(
        """(?i),\s*you\s+know\s*,"""
    )

    // Immediate accidental single-word stutters like "the the", "I I", "can can"
    private val STUTTER_REPEAT_REGEX = Regex(
        """(?i)\b([a-z']+)\s+\1\b"""
    )

    private val MULTI_SPACE_REGEX = Regex("""\s{2,}""")
    private val SPACE_BEFORE_PUNCT_REGEX = Regex("""\s+([,\.\!\?;:])""")
    private val DOUBLE_PUNCT_REGEX = Regex("""([,;:])\s*\1+""")

    /**
     * Returns true when the active input field is a Search / Go / URL / Email / Filter box
     * where trailing periods ruin queries.
     */
    fun isSearchOrQueryField(imeOptions: Int, inputType: Int): Boolean {
        val action = imeOptions and EditorInfo.IME_MASK_ACTION
        if (action == EditorInfo.IME_ACTION_SEARCH || action == EditorInfo.IME_ACTION_GO) {
            return true
        }
        val klass = inputType and InputType.TYPE_MASK_CLASS
        if (klass == InputType.TYPE_CLASS_TEXT) {
            val variation = inputType and InputType.TYPE_MASK_VARIATION
            if (variation == InputType.TYPE_TEXT_VARIATION_URI ||
                variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS ||
                variation == InputType.TYPE_TEXT_VARIATION_FILTER
            ) {
                return true
            }
        }
        return false
    }

    fun isSingleLineField(inputType: Int): Boolean {
        val klass = inputType and InputType.TYPE_MASK_CLASS
        if (klass != InputType.TYPE_CLASS_TEXT) return true
        return (inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE) == 0 &&
            (inputType and InputType.TYPE_TEXT_FLAG_IME_MULTI_LINE) == 0
    }

    /**
     * Context-aware punctuation cleanup:
     *  - In Search / URL / Go fields: always strip trailing periods/commas (keep '?' for questions).
     *  - In single-line non-chat boxes: strip trailing '.' on short 1-3 word fragments (e.g. "YouTube.")
     *    unless the text contains an internal sentence break.
     */
    fun applyFieldPunctuation(text: String, isSearchField: Boolean, isSingleLine: Boolean): String {
        var out = text.trim()
        if (out.isEmpty()) return ""
        if (isSearchField) {
            out = out.trimEnd('.', ',')
            return out.trim()
        }
        if (isSingleLine && out.endsWith('.') && !out.endsWith("...")) {
            val withoutDot = out.dropLast(1)
            val wordCount = withoutDot.split(Regex("""\s+""")).count { it.isNotEmpty() }
            val hasInternalBreak = withoutDot.any { it == '.' || it == '?' || it == '!' }
            if (wordCount <= 3 && !hasInternalBreak) {
                return withoutDot.trim()
            }
        }
        return out
    }

    /**
     * Given the cumulative finalized string [fullText] and the previously committed prefix
     * [lastCommittedFull], returns only the newly finalized suffix.
     */
    fun extractDelta(fullText: String, lastCommittedFull: String): String {
        val full = fullText.trim()
        if (full.isEmpty()) return ""
        return if (lastCommittedFull.isNotEmpty() && full.startsWith(lastCommittedFull)) {
            full.substring(lastCommittedFull.length).trim()
        } else {
            full
        }
    }

    /**
     * Strips an unambiguous trailing voice stop command ("stop dictating" or "stop listening")
     * if present, and flags [ProcessedClause.stopRequested].
     * Never triggers on ordinary words like "stop" inside a normal sentence.
     */
    fun parseVoiceStopCommand(delta: String): ProcessedClause {
        val trimmed = delta.trim()
        if (trimmed.isEmpty()) return ProcessedClause("", false)
        val match = STOP_COMMAND_REGEX.find(trimmed) ?: return ProcessedClause(trimmed, false)
        val cleaned = trimmed.substring(0, match.range.first).trimEnd(' ', ',', ';', ':', '-', '—')
        return ProcessedClause(cleaned, true)
    }

    /**
     * Conservatively cleans spoken disfluencies ("uh", "um", "erm", "hmm"), strictly
     * parenthetical ", you know,", and immediate word stutters ("the the", "I I")
     * while preserving genuine phrasing and sentence capitalization.
     */
    fun cleanDisfluencies(text: String): String {
        val orig = text.trim()
        if (orig.isEmpty()) return ""

        val startedCapitalized = orig.firstOrNull { it.isLetter() }?.isUpperCase() == true
        var out = orig

        out = FILLER_WORD_REGEX.replace(out, " ")
        out = PARENTHETICAL_YOU_KNOW_REGEX.replace(out, ",")
        out = STUTTER_REPEAT_REGEX.replace(out) { m -> m.groupValues[1] }

        out = MULTI_SPACE_REGEX.replace(out, " ")
        out = SPACE_BEFORE_PUNCT_REGEX.replace(out, "$1")
        out = DOUBLE_PUNCT_REGEX.replace(out, "$1")
        out = out.trimStart(' ', ',', ';', ':').trimEnd()

        if (out.isEmpty()) return ""

        if (startedCapitalized && out[0].isLowerCase()) {
            out = out[0].uppercaseChar() + out.substring(1)
        }
        return out
    }

    /**
     * Formats [delta] for clean direct insertion via InputConnection.commitText() based on
     * the text immediately preceding the cursor ([textBeforeCursor]).
     * Adds a leading space when needed and fixes lowercase starts right after sentence-ending punctuation.
     */
    fun formatForCommit(delta: String, charBeforeCursor: Char?, textBeforeCursor: CharSequence? = null): String {
        var clean = delta.trim()
        if (clean.isEmpty()) return ""

        // If the text right before the cursor ended a sentence ('.', '?', '!'), capitalize a lowercase start
        val trimmedBefore = textBeforeCursor?.toString()?.trimEnd()
        val prevNonSpace = trimmedBefore?.lastOrNull() ?: charBeforeCursor
        if (prevNonSpace != null && prevNonSpace in setOf('.', '?', '!') && clean[0].isLowerCase()) {
            clean = clean[0].uppercaseChar() + clean.substring(1)
        }

        val needsLeadingSpace = charBeforeCursor != null &&
            !charBeforeCursor.isWhitespace() &&
            charBeforeCursor !in setOf('(', '[', '{', '"', '\'', '/', '@', '#')
        return if (needsLeadingSpace) " $clean" else clean
    }

    /**
     * Computes how many characters to delete backwards to erase one full word (including trailing spaces).
     */
    fun charsToDeleteLastWord(beforeCursor: CharSequence?): Int {
        if (beforeCursor.isNullOrEmpty()) return 0
        var i = beforeCursor.length
        while (i > 0 && beforeCursor[i - 1].isWhitespace()) {
            i--
        }
        while (i > 0 && !beforeCursor[i - 1].isWhitespace()) {
            i--
        }
        val count = beforeCursor.length - i
        return if (count > 0) count else 1
    }
}
