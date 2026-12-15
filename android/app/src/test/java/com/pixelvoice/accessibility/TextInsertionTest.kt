package com.pixelvoice.accessibility

import org.junit.Assert.assertEquals
import org.junit.Test

class TextInsertionTest {

    @Test
    fun insertIntoEmptyField() {
        val r = TextInsertion.spliceAtCursor("", 0, 0, "Hello world.")
        assertEquals("Hello world.", r.newText)
        assertEquals(12, r.newCursor)
    }

    @Test
    fun preservePrefixAndSuffixAtMidCursor() {
        val r = TextInsertion.spliceAtCursor("Hello world", 5, 5, "fast")
        assertEquals("Hello fast world", r.newText)
        assertEquals(10, r.newCursor)
    }

    @Test
    fun replaceHighlightedSelectionCleanly() {
        val r = TextInsertion.spliceAtCursor("Use slow dictation now", 4, 8, "instant")
        assertEquals("Use instant dictation now", r.newText)
        assertEquals(11, r.newCursor)
    }

    @Test
    fun appendToEndWhenSelectionUnavailable() {
        val r = TextInsertion.spliceAtCursor("First sentence.", -1, -1, "Second sentence.")
        assertEquals("First sentence. Second sentence.", r.newText)
        assertEquals(32, r.newCursor)
    }

    @Test
    fun noExtraSpaceBeforePunctuation() {
        val r = TextInsertion.spliceAtCursor("Hello", 5, 5, "!")
        assertEquals("Hello!", r.newText)
        assertEquals(6, r.newCursor)
    }
}
