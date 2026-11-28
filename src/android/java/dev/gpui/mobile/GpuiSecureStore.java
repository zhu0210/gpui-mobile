package dev.gpui.mobile;

import android.content.Context;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.security.MessageDigest;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/**
 * Java helper for gpui-mobile's credential store on Android.
 *
 * <p>Each value is sealed with AES-256-GCM under one non-exportable key in {@code AndroidKeyStore}
 * and kept, as {@code iv || ciphertext}, in a file under the app's private files named by the
 * SHA-256 of its service. The service is the GCM associated data, so a file moved to another
 * name doesn't open. All methods are {@code static}, called from Rust via JNI, and throw on
 * failure; only a value never written (or whose key is gone) reads as {@code null}.</p>
 */
public final class GpuiSecureStore {
    private static final String KEYSTORE = "AndroidKeyStore";
    private static final String ALIAS = "gpui-secure-store";
    private static final String DIR = "gpui-secure-store";
    private static final String CIPHER = "AES/GCM/NoPadding";
    private static final int IV_LEN = 12;
    private static final int TAG_BITS = 128;

    public static synchronized void write(Context context, String service, byte[] value) throws Exception {
        Cipher cipher = Cipher.getInstance(CIPHER);
        // The keystore picks the IV; a caller-chosen one is refused by default.
        cipher.init(Cipher.ENCRYPT_MODE, key(true));
        cipher.updateAAD(service.getBytes(StandardCharsets.UTF_8));
        byte[] iv = cipher.getIV();
        byte[] sealed = cipher.doFinal(value);
        File file = file(context, service);
        File tmp = new File(file.getPath() + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(iv);
            out.write(sealed);
            out.getFD().sync();
        }
        if (!tmp.renameTo(file)) {
            tmp.delete();
            throw new java.io.IOException("can't replace " + file.getName());
        }
    }

    public static synchronized byte[] read(Context context, String service) throws Exception {
        File file = file(context, service);
        if (!file.exists()) return null;
        SecretKey key = key(false);
        // No key (the app's data was restored elsewhere, or the key was cleared): nothing opens.
        if (key == null) return null;
        byte[] all = new byte[(int) file.length()];
        try (FileInputStream in = new FileInputStream(file)) {
            int at = 0;
            while (at < all.length) {
                int n = in.read(all, at, all.length - at);
                if (n < 0) throw new java.io.IOException("short read");
                at += n;
            }
        }
        if (all.length < IV_LEN) throw new java.io.IOException("stored value is cut short");
        Cipher cipher = Cipher.getInstance(CIPHER);
        cipher.init(Cipher.DECRYPT_MODE, key, new GCMParameterSpec(TAG_BITS, all, 0, IV_LEN));
        cipher.updateAAD(service.getBytes(StandardCharsets.UTF_8));
        return cipher.doFinal(all, IV_LEN, all.length - IV_LEN);
    }

    public static synchronized void delete(Context context, String service) throws Exception {
        File file = file(context, service);
        if (file.exists() && !file.delete()) {
            throw new java.io.IOException("can't delete " + file.getName());
        }
    }

    private static SecretKey key(boolean create) throws Exception {
        KeyStore ks = KeyStore.getInstance(KEYSTORE);
        ks.load(null);
        SecretKey key = (SecretKey) ks.getKey(ALIAS, null);
        if (key != null || !create) return key;
        KeyGenerator gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE);
        gen.init(new KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build());
        return gen.generateKey();
    }

    private static File file(Context context, String service) throws Exception {
        File dir = new File(context.getFilesDir(), DIR);
        if (!dir.isDirectory() && !dir.mkdirs()) throw new java.io.IOException("can't create " + DIR);
        byte[] hash = MessageDigest.getInstance("SHA-256").digest(service.getBytes(StandardCharsets.UTF_8));
        StringBuilder name = new StringBuilder();
        for (byte b : hash) name.append(String.format("%02x", b));
        return new File(dir, name.toString());
    }

    private GpuiSecureStore() {}
}
