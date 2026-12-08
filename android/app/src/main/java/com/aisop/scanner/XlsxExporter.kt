package com.aisop.scanner

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.provider.MediaStore
import android.os.Build
import android.os.Environment
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * 把识别记录导出为 xlsx（单表，图片以缩略图嵌入单元格）。
 * 不依赖第三方库，直接按 OOXML 规范拼 XML 并打包 zip。
 */
object XlsxExporter {

    private const val MIME =
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    /**
     * 生成 xlsx 字节。records 按传入顺序逐行写入。
     */
    fun build(records: List<StoredRecord>): ByteArray {
        // 先准备每行图片缩略图（没有图的行跳过）
        val images = ArrayList<ByteArray?>()
        for (r in records) images.add(thumbnail(r.snapshot))

        val imageCount = images.count { it != null }
        val sb = StringBuilder()
        sb.append("""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""")
        sb.append("""<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" """)
        sb.append("""xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">""")
        sb.append("""<cols>""")
        sb.append("""<col min="1" max="1" width="20" customWidth="1"/>""")
        sb.append("""<col min="2" max="2" width="24" customWidth="1"/>""")
        sb.append("""<col min="3" max="3" width="70" customWidth="1"/>""")
        sb.append("""<col min="4" max="4" width="20" customWidth="1"/>""")
        sb.append("""<col min="5" max="7" width="11" customWidth="1"/>""")
        sb.append("""</cols><sheetData>""")

        // 表头
        sb.append("""<row r="1">""")
        val headers = listOf("时间戳", "图片", "识别内容", "日期时间", "对焦(ms)", "识别(ms)", "总(ms)")
        headers.forEachIndexed { i, h ->
            sb.append(cell(colName(i), 1, h))
        }
        sb.append("""</row>""")

        records.forEachIndexed { idx, r ->
            val row = idx + 2                     // 1 行表头，数据从第 2 行开始
            sb.append("""<row r="$row" ht="96" customHeight="1">""")
            sb.append(cell("A", row, r.taskCode))
            sb.append("""<c r="B$row"/>""")       // 图片锚定在这格
            sb.append(cell("C", row, contentOf(r), style = 1))
            sb.append(cell("D", row, r.time))
            sb.append(cell("E", row, r.focusMs.toString()))
            sb.append(cell("F", row, r.ocrMs.toString()))
            sb.append(cell("G", row, r.totalMs.toString()))
            sb.append("""</row>""")
        }
        sb.append("""</sheetData>""")
        if (imageCount > 0) sb.append("""<drawing r:id="rId1"/>""")
        sb.append("""</worksheet>""")

        // 图片锚点：每张图占 B 列对应行
        val draw = StringBuilder()
        draw.append("""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""")
        draw.append("""<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" """)
        draw.append("""xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" """)
        draw.append("""xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">""")
        var picId = 1
        var relId = 1
        images.forEachIndexed { idx, bytes ->
            if (bytes == null) return@forEachIndexed
            val row = idx + 1                     // 0-based
            draw.append("""<xdr:twoCellAnchor editAs="oneCell">""")
            draw.append("""<xdr:from><xdr:col>1</xdr:col><xdr:colOff>0</xdr:colOff>""")
            draw.append("""<xdr:row>$row</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>""")
            draw.append("""<xdr:to><xdr:col>2</xdr:col><xdr:colOff>0</xdr:colOff>""")
            draw.append("""<xdr:row>${row + 1}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>""")
            draw.append("""<xdr:pic><xdr:nvPicPr>""")
            draw.append("""<xdr:cNvPr id="${picId}" name="pic$picId"/>""")
            draw.append("""<xdr:cNvPicPr/></xdr:nvPicPr>""")
            draw.append("""<xdr:blipFill><a:blip r:embed="rId$relId"/>""")
            draw.append("""<a:stretch><a:fillRect/></a:stretch></xdr:blipFill>""")
            draw.append("""<xdr:spPr><a:xfrm><a:off x="0" y="0"/>""")
            draw.append("""<a:ext cx="1524000" cy="1143000"/></a:xfrm>""")
            draw.append("""<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>""")
            draw.append("""</xdr:spPr></xdr:pic><xdr:clientData/></xdr:twoCellAnchor>""")
            picId++
            relId++
        }
        draw.append("""</xdr:wsDr>""")

        val drawRels = StringBuilder()
        drawRels.append("""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""")
        drawRels.append("""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""")
        var ri = 1
        images.forEach { bytes ->
            if (bytes == null) return@forEach
            drawRels.append("""<Relationship Id="rId$ri" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image$ri.jpeg"/>""")
            ri++
        }
        drawRels.append("""</Relationships>""")

        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { zip ->
            fun put(name: String, text: String) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(text.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }

            put("[Content_Types].xml", contentTypes(imageCount))
            put("_rels/.rels", rootRels())
            put("xl/workbook.xml", workbook())
            put("xl/_rels/workbook.xml.rels", workbookRels())
            put("xl/styles.xml", styles())
            put("xl/worksheets/sheet1.xml", sb.toString())
            if (imageCount > 0) {
                put("xl/worksheets/_rels/sheet1.xml.rels", sheetRels())
                put("xl/drawings/drawing1.xml", draw.toString())
                put("xl/drawings/_rels/drawing1.xml.rels", drawRels.toString())
                var n = 1
                images.forEach { bytes ->
                    if (bytes == null) return@forEach
                    zip.putNextEntry(ZipEntry("xl/media/image$n.jpeg"))
                    zip.write(bytes)
                    zip.closeEntry()
                    n++
                }
            }
        }
        return out.toByteArray()
    }

    /** 写入系统下载目录（Android 10+）或应用外部目录，返回可读位置描述 */
    fun save(context: Context, name: String, bytes: ByteArray): String? {
        return try {
            if (Build.VERSION.SDK_INT >= 29) {
                val values = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                    put(MediaStore.MediaColumns.MIME_TYPE, MIME)
                    put(
                        MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/AisopScanner"
                    )
                }
                val uri = context.contentResolver
                    .insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return null
                context.contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
                "下载/AisopScanner/$name"
            } else {
                val dir = File(context.getExternalFilesDir(null), "exports").apply { mkdirs() }
                val f = File(dir, name)
                f.writeBytes(bytes)
                f.absolutePath
            }
        } catch (e: Exception) {
            null
        }
    }

    /** 记录里 data 是 JSON，导出时转成人能直接看的文本 */
    private fun contentOf(r: StoredRecord): String {
        val view = parseRecognitionJson(r.data) ?: return r.data
        val sb = StringBuilder()
        view.codes.forEach { (type, data) ->
            if (data.isNotBlank()) sb.append(if (type.isBlank()) data else "$type $data").append('\n')
        }
        view.ocr.forEach { if (it.isNotBlank()) sb.append(it).append('\n') }
        return sb.toString().trim()
    }

    private fun thumbnail(path: String): ByteArray? {
        val f = File(path)
        if (!f.exists()) return null
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            var sample = 1
            while (bounds.outWidth / sample > 480) sample *= 2
            val bmp = BitmapFactory.decodeFile(
                path, BitmapFactory.Options().apply { inSampleSize = sample }
            ) ?: return null
            val scaled = Bitmap.createScaledBitmap(bmp, 160, 120, true)
            ByteArrayOutputStream().use { os ->
                scaled.compress(Bitmap.CompressFormat.JPEG, 75, os)
                os.toByteArray()
            }
        } catch (e: Exception) {
            null
        }
    }

    private fun cell(col: String, row: Int, value: String, style: Int = 0): String {
        val s = if (style > 0) " s=\"$style\"" else ""
        return """<c r="$col$row"$s t="inlineStr"><is><t xml:space="preserve">${esc(value)}</t></is></c>"""
    }

    private fun esc(s: String): String = buildString {
        for (ch in s) {
            when (ch) {
                '&' -> append("&amp;")
                '<' -> append("&lt;")
                '>' -> append("&gt;")
                '"' -> append("&quot;")
                '\'' -> append("&apos;")
                '\n' -> append("&#10;")
                '\r' -> {}
                else -> if (ch >= ' ') append(ch)
            }
        }
    }

    private fun colName(i: Int): String =
        if (i < 26) ('A'.code + i).toChar().toString()
        else "A" + ('A'.code + i - 26).toChar()

    private fun contentTypes(images: Int): String {
        val img = if (images > 0) """<Default Extension="jpeg" ContentType="image/jpeg"/>""" else ""
        val draw = if (images > 0) {
            """<Override PartName="/xl/drawings/drawing1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>"""
        } else ""
        return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">""" +
            """<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>""" +
            """<Default Extension="xml" ContentType="application/xml"/>""" +
            img +
            """<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>""" +
            """<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>""" +
            """<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>""" +
            draw +
            """</Types>"""
    }

    private fun rootRels(): String =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""" +
            """<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>""" +
            """</Relationships>"""

    private fun workbook(): String =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" """ +
            """xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">""" +
            """<sheets><sheet name="识别记录" sheetId="1" r:id="rId1"/></sheets></workbook>"""

    private fun workbookRels(): String =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""" +
            """<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>""" +
            """<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>""" +
            """</Relationships>"""

    private fun styles(): String =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">""" +
            """<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>""" +
            """<fills count="2"><fill><patternFill patternType="none"/></fill>""" +
            """<fill><patternFill patternType="gray125"/></fill></fills>""" +
            """<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>""" +
            """<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>""" +
            """<cellXfs count="2">""" +
            """<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>""" +
            """<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">""" +
            """<alignment wrapText="1" vertical="top"/></xf>""" +
            """</cellXfs>""" +
            """<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>""" +
            """</styleSheet>"""

    private fun sheetRels(): String =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""" +
            """<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/>""" +
            """</Relationships>"""
}
