package com.pixelvoice.accessibility

/**
 * Pure cursor-preserving append/splice helper for AccessibilityService text injection.
 * Preserves text before and after the active selection and inserts clean spacing between clauses.
 */
object TextInsertion {

    data class SpliceResult(
        val newText: String,
        val newCursor: Int
    )

    fun spliceAtCursor(
        existing: String,
        selectionStart: Int,
        selectionEnd: Int,
        additionRaw: String
    ): SpliceResult {
        val addition = additionRaw.trim()
        if (addition.isEmpty()) {
            val safePos = selectionEnd.coerceIn(0, existing.length)
            return SpliceResult(existing, safePos)
        }

        val hasValidSel = selectionStart >= 0 && selectionEnd >= selectionStart && selectionEnd <= existing.length
        val start = if (hasValidSel) selectionStart else existing.length
        val end = if (hasValidSel) selectionEnd else existing.length

        val prefix = existing.substring(0, start)
        val suffix = existing.substring(end)

        val needLeadingSpace = prefix.isNotEmpty() &&
            !prefix.last().isWhitespace() &&
            addition.first() !in charArrayOf('.', ',', '?', '!', ';', ':', ')', ']')

        val needTrailingSpace = suffix.isNotEmpty() &&
            !suffix.first().isWhitespace() &&
            !addition.last().isWhitespace() &&
            suffix.first() !in charArrayOf('.', ',', '?', '!', ';', ':', ')', ']')

        val sb = StringBuilder(prefix.length + addition.length + suffix.length + 2)
        sb.append(prefix)
        if (needLeadingSpace) sb.append(' ')
        sb.append(addition)
        val cursorAfter = sb.length
        if (needTrailingSpace) sb.append(' ')
        sb.append(suffix)

        return SpliceResult(sb.toString(), cursorAfter)
    }
}
