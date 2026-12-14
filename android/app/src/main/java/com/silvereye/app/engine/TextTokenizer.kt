package com.silvereye.app.engine

import java.security.MessageDigest

/**
 * 端侧中文字符确定性 MD5 哈希分词器（vocab_size=8192, max_len=192）。
 * 与 Python 训练端 FastChineseCharTokenizer 100% 逐字节对齐，零外部词表文件依赖。
 */
object TextTokenizer {
    const val VOCAB_SIZE = 8192
    const val MAX_LEN = 192

    fun encode(text: String, vocabSize: Int = VOCAB_SIZE, maxLen: Int = MAX_LEN): LongArray {
        val ids = LongArray(maxLen) { 0L }
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return ids

        val md = MessageDigest.getInstance("MD5")
        ids[0] = 1L // 保留 CLS / UNK 起始位
        val mod = (vocabSize - 2).toLong()
        var idx = 1
        var i = 0
        while (i < trimmed.length && idx < maxLen) {
            val cp = trimmed.codePointAt(i)
            val charStr = String(Character.toChars(cp))
            val digest = md.digest(charStr.toByteArray(Charsets.UTF_8))
            // 取前 4 字节无符号大端整数，与 Python int(md5.hexdigest()[:8], 16) 完全等价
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
