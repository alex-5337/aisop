package com.aisop.scanner.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val Bg = Color(0xFF0E1512)
val Surface = Color(0xFF16201B)
val SurfaceHigh = Color(0xFF1D2A23)
val Green = Color(0xFF3FAE7A)
val GreenBright = Color(0xFF64D69E)
val Blue = Color(0xFF5FA8E8)
val Yellow = Color(0xFFE0B84C)
val Red = Color(0xFFE36A6A)
val TextMain = Color(0xFFE6EEE9)
val TextDim = Color(0xFF9FB1A7)
val Outline = Color(0xFF2C3C34)

private val scheme = darkColorScheme(
    primary = Green,
    onPrimary = Color(0xFF062015),
    primaryContainer = Color(0xFF1B3B2C),
    onPrimaryContainer = Color(0xFFB8F0D2),
    secondary = Blue,
    onSecondary = Color(0xFF071723),
    tertiary = Yellow,
    background = Bg,
    onBackground = TextMain,
    surface = Surface,
    onSurface = TextMain,
    surfaceVariant = SurfaceHigh,
    onSurfaceVariant = TextDim,
    error = Red,
    onError = Color(0xFF2B0A0A),
    outline = Outline
)

@Composable
fun AisopTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = scheme, typography = Typography(), content = content)
}