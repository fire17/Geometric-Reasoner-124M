package dev.fire17.geometric

import dev.fire17.geometric.chat.ToolParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ToolParserTest {
    @Test fun validEachTool() {
        val calls = ToolParser.parse(
            "<tool>show_text Hello world</tool> <tool>show_emoji 🔥</tool> " +
                "<tool>set_color blue</tool> <tool>vibrate</tool>"
        )
        assertEquals(4, calls.size)
        assertTrue(calls.all { it.valid && it.error == null })
        assertEquals(listOf("show_text", "show_emoji", "set_color", "vibrate"), calls.map { it.name })
        assertEquals("Hello world", calls[0].arg)
        assertEquals("🔥", calls[1].arg)
        assertEquals("blue", calls[2].arg)
        assertEquals("", calls[3].arg)
        assertEquals("<tool>set_color blue</tool>", calls[2].raw)
    }

    @Test fun unknownToolInvalid() {
        val c = ToolParser.parse("<tool>launch_rockets now</tool>").single()
        assertFalse(c.valid)
        assertEquals("launch_rockets", c.name)
        assertNotNull(c.error)
    }

    @Test fun setColorBadColorInvalid() {
        val c = ToolParser.parse("<tool>set_color magenta</tool>").single()
        assertFalse(c.valid)
        assertTrue(c.error!!.contains("magenta"))
        assertTrue(ToolParser.parse("<tool>set_color RED</tool>").single().valid)
    }

    @Test fun missingArgInvalid() {
        val c = ToolParser.parse("<tool>show_text   </tool>").single()
        assertFalse(c.valid)
        assertNotNull(c.error)
    }

    @Test fun multipleCallsWithSurroundingText() {
        val calls = ToolParser.parse("Sure! <tool>set_color green</tool> and then <tool>show_text yay</tool> done.")
        assertEquals(2, calls.size)
        assertEquals("set_color", calls[0].name)
        assertEquals("yay", calls[1].arg)
    }

    @Test fun unterminatedTrailingTag() {
        val calls = ToolParser.parse("ok <tool>show_text first</tool> then <tool>show_text partial")
        assertEquals(2, calls.size)
        assertEquals("partial", calls[1].arg)
        assertTrue(calls[1].valid)
        assertEquals("<tool>show_text partial", calls[1].raw)
    }

    @Test fun lenientCaseSpacesAndQuotes() {
        val c = ToolParser.parse("< TOOL > Show_Text \"hi there\" </ Tool >").single()
        assertTrue(c.valid)
        assertEquals("show_text", c.name)
        assertEquals("hi there", c.arg)
        assertNull(c.error)
    }

    @Test fun noTagsGivesEmptyList() {
        assertTrue(ToolParser.parse("just a plain answer, no tools here").isEmpty())
        assertTrue(ToolParser.parse("").isEmpty())
    }
}
