package com.aisop.scanner

import android.util.Base64
import java.security.MessageDigest
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

/**
 * 令牌落盘加密：AES/GCM，密钥由内置常量派生（SHA-256）。
 * 密文格式 enc:v1:Base64(iv[12] + 密文 + tag[16])；
 * 无前缀的旧明文原样返回，下次保存时自动升级为密文。
 * 密钥内置于安装包：防配置/DB/字符串直接泄露明文，不防专业逆向。
 */
object TokenCipher {
    private const val PREFIX = "enc:v1:"
    private const val K1 = "aisop"
    private const val K2 = "llm-token"
    private const val K3 = "v1"
    private const val K4 = "sc9f2c41"
    private const val IV_LEN = 12
    private const val TAG_BITS = 128

    private val key: SecretKeySpec by lazy {
        val material = "$K1|$K2|$K3|$K4"
        SecretKeySpec(
            MessageDigest.getInstance("SHA-256").digest(material.toByteArray(Charsets.UTF_8)),
            "AES"
        )
    }

    fun encrypt(plain: String): String {
        if (plain.isEmpty()) return ""
        val iv = ByteArray(IV_LEN).also { SecureRandom().nextBytes(it) }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(TAG_BITS, iv))
        val body = cipher.doFinal(plain.toByteArray(Charsets.UTF_8))
        return PREFIX + Base64.encodeToString(iv + body, Base64.NO_WRAP)
    }

    fun decrypt(stored: String): String {
        if (!stored.startsWith(PREFIX)) return stored
        return runCatching {
            val raw = Base64.decode(stored.removePrefix(PREFIX), Base64.NO_WRAP)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(
                Cipher.DECRYPT_MODE, key,
                GCMParameterSpec(TAG_BITS, raw.copyOfRange(0, IV_LEN))
            )
            String(cipher.doFinal(raw.copyOfRange(IV_LEN, raw.size)), Charsets.UTF_8)
        }.getOrDefault("")
    }
}
