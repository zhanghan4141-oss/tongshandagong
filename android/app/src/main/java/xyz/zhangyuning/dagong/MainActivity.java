package xyz.zhangyuning.dagong;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    private static final int AUDIO_PERMISSION_REQUEST = 701;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        registerPlugin(ApkInstallerPlugin.class); // 须在 super.onCreate 前注册
        super.onCreate(savedInstanceState);
        WebView wv = getBridge() != null ? getBridge().getWebView() : null;
        if(wv != null) wv.addJavascriptInterface(new AudioPermissionBridge(), "TSNativeAudio");
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if(requestCode != AUDIO_PERMISSION_REQUEST) return;
        boolean granted = grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED;
        WebView wv = getBridge() != null ? getBridge().getWebView() : null;
        if(wv != null) wv.evaluateJavascript("window.__tsAudioPermissionResult && window.__tsAudioPermissionResult(" + (granted ? "true" : "false") + ")", null);
    }

    private class AudioPermissionBridge {
        @JavascriptInterface public void request() {
            runOnUiThread(() -> {
                if(android.os.Build.VERSION.SDK_INT < 23 || checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED){
                    WebView wv = getBridge() != null ? getBridge().getWebView() : null;
                    if(wv != null) wv.evaluateJavascript("window.__tsAudioPermissionResult && window.__tsAudioPermissionResult(true)", null);
                    return;
                }
                requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO, Manifest.permission.MODIFY_AUDIO_SETTINGS}, AUDIO_PERMISSION_REQUEST);
            });
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if(!hasFocus) return;
        // 下拉通知栏/快捷设置收起后，部分机型会重新露出状态栏，WebView 顶部还会残留旧画面。
        // 重新获得焦点时再隐藏一次状态栏，并让 WebView 重绘一遍。
        try {
            WindowInsetsControllerCompat c = WindowCompat.getInsetsController(
                    getWindow(), getWindow().getDecorView());
            if(c != null) {
                c.hide(WindowInsetsCompat.Type.statusBars());
                c.setSystemBarsBehavior(WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            }
            WebView wv = getBridge() != null ? getBridge().getWebView() : null;
            if(wv != null) wv.invalidate();
        } catch(Exception ignored) {}
    }
}
