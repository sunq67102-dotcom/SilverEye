package com.silvereye.app.engine

import android.content.Context
import java.security.MessageDigest

/**
 * 静鉴（SilentLens）端侧统一分词器：
 *  - v3.5 模式：加载标准 21,128 词中文 BERT WordPiece 词表 (vocab.txt)，零汉字碰撞，
 *    支持长文案滑窗切分 (maxLen=256, stride=128) 防藏尾钩，并支持将 logit_token_risk 映射回手帐荧光笔高亮短语；
 *  - v2 兼容模式：保留确定性 MD5 哈希编码，无缝回退。
 */
object TextTokenizer {
    const val VOCAB_SIZE = 8192
    const val MAX_LEN = 192
    const val V3_MAX_LEN = 256
    const val V3_STRIDE = 128

    @Volatile
    private var vocabMap: HashMap<String, Long>? = null
    @Volatile
    private var idToToken: Array<String?>? = null
    private var clsId: Long = 101L
    private var sepId: Long = 102L
    private var unkId: Long = 100L
    private var padId: Long = 0L

    data class BertWindow(
        val inputIds: LongArray,
        val attentionMask: LongArray,
    )

    @Synchronized
    fun ensureWordPieceLoaded(context: Context, assetPath: String = "models/silvereye/vocab.txt"): Boolean {
        if (vocabMap != null) return true
        return runCatching {
            val map = HashMap<String, Long>(24576)
            val rev = ArrayList<String?>(24576)
            context.assets.open(assetPath).bufferedReader(Charsets.UTF_8).useLines { lines ->
                var id = 0L
                lines.forEach { raw ->
                    val tok = raw.trimEnd('\r', '\n')
                    if (tok.isNotEmpty()) map[tok] = id
                    rev.add(tok.ifEmpty { null })
                    id++
                }
            }
            if (map.size > 1000) {
                clsId = map["[CLS]"] ?: 101L
                sepId = map["[SEP]"] ?: 102L
                unkId = map["[UNK]"] ?: 100L
                padId = map["[PAD]"] ?: 0L
                vocabMap = map
                idToToken = rev.toTypedArray()
                true
            } else {
                false
            }
        }.getOrDefault(false)
    }

    fun isWordPieceReady(): Boolean = vocabMap != null

    /**
     * 将 v3.5 文本模型输出的词级风险 logit_token_risk [L] 映射回连续的中文高亮短语列表，
     * 供普通「静鉴」模式手帐荧光笔直接圈画（无需硬编码词表，抗同音错字）。
     */
    fun extractAiHighlightedPhrases(
        inputIds: LongArray,
        attentionMask: LongArray,
        tokenLogits: FloatArray,
        probThreshold: Float = 0.45f,
        maxPhrases: Int = 6,
    ): List<String> {
        val rev = idToToken ?: return emptyList()
        val n = minOf(inputIds.size, attentionMask.size, tokenLogits.size)
        val phrases = LinkedHashSet<String>()
        val cur = StringBuilder()

        fun flush() {
            val s = cur.toString().trim()
            val zhCnt = s.count { it in '\u4E00'..'\u9FA5' }
            if (s.length in 2..16 && zhCnt >= 2) {
                phrases.add(s)
            }
            cur.setLength(0)
        }

        for (i in 1 until n) {
            if (attentionMask[i] == 0L) {
                flush()
                continue
            }
            val tid = inputIds[i]
            if (tid == clsId || tid == sepId || tid == padId || tid == unkId) {
                flush()
                continue
            }
            val logit = tokenLogits[i].coerceIn(-40f, 40f)
            val prob = (1.0 / (1.0 + kotlin.math.exp(-logit.toDouble()))).toFloat()
            if (prob >= probThreshold) {
                val rawTok = rev.getOrNull(tid.toInt()) ?: continue
                val cleanTok = if (rawTok.startsWith("##")) rawTok.removePrefix("##") else rawTok
                if ((rawTok.startsWith("[") && rawTok.endsWith("]")) ||
                    (cleanTok.length == 1 && isPunctuation(cleanTok[0]))
                ) {
                    flush()
                } else {
                    cur.append(cleanTok)
                }
            } else {
                flush()
            }
        }
        flush()
        return phrases.take(maxPhrases)
    }

    /**
     * 标准中文 BERT BasicTokenizer + WordPiece 编码（与 HuggingFace BertTokenizer 高度一致），
     * 并输出最多 3 个滑窗（首窗 / 中窗 / 尾窗）彻底防御长科普藏尾钩。
     */
    fun encodeSlidingWindows(
        text: String,
        maxLen: Int = V3_MAX_LEN,
        stride: Int = V3_STRIDE,
    ): List<BertWindow> {
        val vocab = vocabMap ?: return emptyList()
        val rawIds = tokenizeToIds(text.lowercase(), vocab)
        val inner = maxLen - 2
        val chunks: List<List<Long>> = if (rawIds.size <= inner) {
            listOf(rawIds)
        } else {
            val all = mutableListOf<List<Long>>()
            var st = 0
            while (st < rawIds.size) {
                val ed = minOf(rawIds.size, st + inner)
                all.add(rawIds.subList(st, ed))
                if (ed >= rawIds.size) break
                st += stride
            }
            if (all.size > 4) listOf(all.first(), all[all.size / 2], all.last()) else all
        }

        return chunks.map { ch ->
            val ids = LongArray(maxLen) { padId }
            val mask = LongArray(maxLen) { 0L }
            ids[0] = clsId
            mask[0] = 1L
            val n = minOf(ch.size, inner)
            for (i in 0 until n) {
                ids[i + 1] = ch[i]
                mask[i + 1] = 1L
            }
            ids[n + 1] = sepId
            mask[n + 1] = 1L
            BertWindow(ids, mask)
        }
    }

    private fun isChineseChar(cp: Int): Boolean {
        return (cp in 0x4E00..0x9FFF) || (cp in 0x3400..0x4DBF) ||
            (cp in 0xF900..0xFAFF) || (cp in 0x3000..0x303F) || (cp in 0xFF00..0xFFEF)
    }

    private fun isPunctuation(ch: Char): Boolean {
        val cp = ch.code
        if ((cp in 33..47) || (cp in 58..64) || (cp in 91..96) || (cp in 123..126)) return true
        val t = Character.getType(ch)
        return t == Character.CONNECTOR_PUNCTUATION.toInt() ||
            t == Character.DASH_PUNCTUATION.toInt() ||
            t == Character.START_PUNCTUATION.toInt() ||
            t == Character.END_PUNCTUATION.toInt() ||
            t == Character.OTHER_PUNCTUATION.toInt() ||
            t == Character.INITIAL_QUOTE_PUNCTUATION.toInt() ||
            t == Character.FINAL_QUOTE_PUNCTUATION.toInt()
    }

    private fun tokenizeToIds(text: String, vocab: HashMap<String, Long>): List<Long> {
        val basicTokens = mutableListOf<String>()
        val buf = StringBuilder()
        fun flushBuf() {
            if (buf.isNotEmpty()) {
                basicTokens.add(buf.toString())
                buf.setLength(0)
            }
        }
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val charCount = Character.charCount(cp)
            val ch = text[i]
            when {
                Character.isWhitespace(cp) || cp == 0 || cp == 0xFFFD -> flushBuf()
                isChineseChar(cp) -> {
                    flushBuf()
                    basicTokens.add(String(Character.toChars(cp)))
                }
                charCount == 1 && isPunctuation(ch) -> {
                    flushBuf()
                    basicTokens.add(ch.toString())
                }
                else -> buf.appendCodePoint(cp)
            }
            i += charCount
        }
        flushBuf()

        val outIds = ArrayList<Long>(basicTokens.size + 16)
        for (tok in basicTokens) {
            val direct = vocab[tok]
            if (direct != null) {
                outIds.add(direct)
                continue
            }
            if (tok.length > 64) {
                outIds.add(unkId)
                continue
            }
            var start = 0
            var bad = false
            val subIds = mutableListOf<Long>()
            while (start < tok.length) {
                var end = tok.length
                var found: Long? = null
                while (start < end) {
                    val sub = if (start > 0) "##${tok.substring(start, end)}" else tok.substring(start, end)
                    val vid = vocab[sub]
                    if (vid != null) {
                        found = vid
                        break
                    }
                    end--
                }
                if (found == null) {
                    bad = true
                    break
                }
                subIds.add(found)
                start = end
            }
            if (bad) outIds.add(unkId) else outIds.addAll(subIds)
        }
        return outIds
    }

    /** v2 兼容哈希分词入口 */
    fun encode(text: String, vocabSize: Int = VOCAB_SIZE, maxLen: Int = MAX_LEN): LongArray {
        val ids = LongArray(maxLen) { 0L }
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return ids

        val md = MessageDigest.getInstance("MD5")
        ids[0] = 1L
        val mod = (vocabSize - 2).toLong()
        var idx = 1
        var i = 0
        while (i < trimmed.length && idx < maxLen) {
            val cp = trimmed.codePointAt(i)
            val charStr = String(Character.toChars(cp))
            val digest = md.digest(charStr.toByteArray(Charsets.UTF_8))
            val h = ((digest[0].toLong() and 0xFFL) shl 24) or
                ((digest[1].toLong() and 0xFFL) shl 16) or
                ((digest[2].toLong() and 0xFFL) shl 8) or
                (digest[3].toLong() and 0xFFL)
            ids[idx] = 2L + (h % mod)
            idx++
            i += Character.charCount(cp)
        }
        return ids
    }
}
