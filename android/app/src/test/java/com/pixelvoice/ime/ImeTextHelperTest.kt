package com.pixelvoice.ime

import com.pixelvoice.engine.SessionTelemetry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ImeTextHelperTest {

    @Test
    fun extractDeltaReturnsOnlyNewSuffix() {
        assertEquals("Hello world.", ImeTextHelper.extractDelta("Hello world.", ""))
        assertEquals(
            "How are you?",
            ImeTextHelper.extractDelta("Hello world. How are you?", "Hello world.")
        )
        assertEquals("", ImeTextHelper.extractDelta("Hello world.", "Hello world."))
    }

    @Test
    fun voiceStopCommandOnlyTriggersOnExplicitTwoWordPhrase() {
        val normal = ImeTextHelper.parseVoiceStopCommand("I don't want to stop manually.")
        assertFalse(normal.stopRequested)
        assertEquals("I don't want to stop manually.", normal.textToCommit)

        val explicit1 = ImeTextHelper.parseVoiceStopCommand("Send the build logs, stop dictating.")
        assertTrue(explicit1.stopRequested)
        assertEquals("Send the build logs", explicit1.textToCommit)

        val explicit2 = ImeTextHelper.parseVoiceStopCommand("Stop listening!")
        assertTrue(explicit2.stopRequested)
        assertEquals("", explicit2.textToCommit)
    }

    @Test
    fun cleanDisfluenciesStripsFillersAndStuttersWithoutManglingRealEnglish() {
        assertEquals(
            "I think we should ship this.",
            ImeTextHelper.cleanDisfluencies("Um, I think we should uh ship this.")
        )
        assertEquals(
            "How deep have you gone?",
            ImeTextHelper.cleanDisfluencies("Uh, erm, how deep have you gone?")
        )
        assertEquals(
            "This is the best experience.",
            ImeTextHelper.cleanDisfluencies("This is the the best experience.")
        )
        assertEquals(
            "And, it feels much cleaner.",
            ImeTextHelper.cleanDisfluencies("And, you know, it feels much cleaner.")
        )
        // Must NOT mangle legitimate "you know", "ER", "err", or words containing "um"/"uh"
        assertEquals(
            "Do you know if the album umbrella works?",
            ImeTextHelper.cleanDisfluencies("Do you know if the album umbrella works?")
        )
        assertEquals(
            "Go to the ER because to err is human.",
            ImeTextHelper.cleanDisfluencies("Go to the ER because to err is human.")
        )
        assertEquals("", ImeTextHelper.cleanDisfluencies("uh um hmm"))
    }

    @Test
    fun formatForCommitAddsLeadingSpaceOnlyWhenNeeded() {
        assertEquals("Hello", ImeTextHelper.formatForCommit("Hello", null))
        assertEquals("Hello", ImeTextHelper.formatForCommit("Hello", ' '))
        assertEquals("Hello", ImeTextHelper.formatForCommit("Hello", '\n'))
        assertEquals("Hello", ImeTextHelper.formatForCommit("Hello", '('))
        assertEquals(" World", ImeTextHelper.formatForCommit("world", '.'))
        assertEquals(" world", ImeTextHelper.formatForCommit("world", 'o'))
        assertEquals(" Has to be dealt with.", ImeTextHelper.formatForCommit("has to be dealt with.", '.', "the stuff."))
        assertEquals("Has to be dealt with.", ImeTextHelper.formatForCommit("has to be dealt with.", ' ', "the stuff. "))
    }

    @Test
    fun applyFieldPunctuationStripsTrailingPeriodInSearchAndShortSingleLineFields() {
        assertEquals("weather bangalore", ImeTextHelper.applyFieldPunctuation("weather bangalore.", isSearchField = true, isSingleLine = true))
        assertEquals("Pixel 7 Pro", ImeTextHelper.applyFieldPunctuation("Pixel 7 Pro.", isSearchField = true, isSingleLine = true))
        assertEquals("how tall is Everest?", ImeTextHelper.applyFieldPunctuation("how tall is Everest?", isSearchField = true, isSingleLine = true))
        assertEquals("YouTube", ImeTextHelper.applyFieldPunctuation("YouTube.", isSearchField = false, isSingleLine = true))
        // Multi-line chat boxes keep normal sentence punctuation
        assertEquals("Hello world.", ImeTextHelper.applyFieldPunctuation("Hello world.", isSearchField = false, isSingleLine = false))
        // Longer sentences in single-line fields keep punctuation
        assertEquals("Let us check the server logs today.", ImeTextHelper.applyFieldPunctuation("Let us check the server logs today.", isSearchField = false, isSingleLine = true))
    }

    @Test
    fun charsToDeleteLastWordHandlesTrailingSpacesAndSingleWord() {
        assertEquals(0, ImeTextHelper.charsToDeleteLastWord(""))
        assertEquals(5, ImeTextHelper.charsToDeleteLastWord("Hello world"))
        assertEquals(6, ImeTextHelper.charsToDeleteLastWord("Hello world "))
        assertEquals(5, ImeTextHelper.charsToDeleteLastWord("Hello"))
    }

    @Test
    fun sessionTelemetryFormatsCleanJsonAndLogLine() {
        val rec = SessionTelemetry.SessionRecord(
            timestampMs = 1797359999000L,
            durationMs = 12400L,
            micOpenMs = 45L,
            partialCount = 6,
            maxChunkMs = 312.4,
            maxDecodeMs = 18.2,
            finalizeMs = 0.4,
            stopToCommitMs = 14L,
            wordsCommitted = 34,
            charsCommitted = 195,
            autoStopped = true,
            maxRms = 0.142f
        )
        val json = rec.toJsonLine()
        assertTrue(json.contains("\"dur_ms\":12400"))
        assertTrue(json.contains("\"stop_to_commit_ms\":14"))
        assertTrue(json.contains("\"auto_stop\":true"))
        val log = rec.toLogLine()
        assertTrue(log.contains("SESSION dur=12.4s"))
        assertTrue(log.contains("finalize=0.4ms"))
        assertTrue(log.contains("words=34"))
    }
}
