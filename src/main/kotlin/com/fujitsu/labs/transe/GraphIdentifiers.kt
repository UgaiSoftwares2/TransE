package com.fujitsu.labs.transe

import java.net.URI

internal fun graphIdentifier(value: String): String =
    if (runCatching { URI(value).isAbsolute }.getOrDefault(false)) value else "http://ex.com/$value"
