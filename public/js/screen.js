/* =========================================================
 * 通山打拱 · 强制横屏（进入房间后生效，仅 app / 移动端）
 * 流程：
 *   1) 进入牌桌（房间）→ 尝试 screen.orientation.lock('landscape') 锁定横屏
 *   2) 锁定失败 / 浏览器不支持（WebView、iOS 等常见）→
 *      竖屏状态下把 #app 旋转 90° 铺满屏幕，同样呈横屏观感
 *   3) 回大厅时撤掉旋转、解除锁定（大厅可竖屏）
 * Capacitor Android App（装了 @capacitor/screen-orientation）：
 *   进房间用原生插件锁横屏、回大厅锁竖屏——大厅保持竖屏，仅牌桌横屏。
 * PC 端不受任何影响（isMobile 判断拦截）。
 * ========================================================= */
(function(){
"use strict";

var isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent)
  || (navigator.maxTouchPoints > 0 && window.innerWidth < 1024);

var inTable = false;   // 是否已进入牌桌
var rotated = false;   // 旋转兜底是否生效
var locked  = false;   // 系统横屏锁定是否成功
var curLandscape = 'landscape-primary'; // 当前横屏方向（正向/反向）

function isPortrait(){ return window.innerHeight > window.innerWidth; }

// Capacitor 原生插件（仅原生 App 里存在；web 返回 null）
function getOrientationPlugin(){
  try{
    var C = window.Capacitor;
    if(C && C.Plugins && C.Plugins.ScreenOrientation && typeof C.Plugins.ScreenOrientation.lock === 'function'){
      return C.Plugins.ScreenOrientation;
    }
  }catch(e){}
  return null;
}

// 尝试系统横屏锁定（仅支持时有效）
function tryLock(){
  if(!window.screen || !window.screen.orientation || !window.screen.orientation.lock){
    return Promise.resolve(false);
  }
  try{
    return window.screen.orientation.lock('landscape')
      .then(function(){ return true; })
      .catch(function(){ return false; });
  }catch(e){ return Promise.resolve(false); }
}
function unlock(){
  try{
    if(window.screen && window.screen.orientation && window.screen.orientation.unlock){
      window.screen.orientation.unlock();
    }
  }catch(e){}
}

// 旋转兜底：把 #app 旋成横屏铺满物理竖屏
function applyRotate(){
  if(rotated || !isMobile || !inTable) return;
  rotated = true;
  var app = document.getElementById('app');
  if(app) app.classList.add('landscapeRotate');
  syncRotateSize();
  document.body.classList.add('landscapeCompat');
  document.documentElement.style.overflow = 'hidden';
}
function viewportSize(){
  var vv=window.visualViewport;
  return {w:vv&&vv.width||window.innerWidth,h:vv&&vv.height||window.innerHeight};
}
function syncRotateSize(){
  if(!rotated) return;
  var app=document.getElementById('app'), v=viewportSize();
  if(app){ app.style.width=v.h+'px'; app.style.height=v.w+'px'; }
}
function clearRotate(){
  if(!rotated) return;
  rotated = false;
  var app = document.getElementById('app');
  if(app) app.classList.remove('landscapeRotate');
  if(app){ app.style.width=''; app.style.height=''; }
  document.body.classList.remove('landscapeCompat');
  document.documentElement.style.overflow = '';
}

// 依据当前朝向统一状态
function sync(){
  if(!inTable || !isMobile) return;
  if(isPortrait()){
    // 物理竖屏：先试锁定，失败则旋转兜底
    tryLock().then(function(ok){
      locked = ok;
      if(ok) clearRotate(); else applyRotate();
    });
  } else {
    // 已横屏（锁定生效或用户转动了手机）：撤掉兜底
    locked = true;
    clearRotate();
  }
}

window.addEventListener('orientationchange', function(){ setTimeout(sync, 250); });
window.addEventListener('resize', function(){ setTimeout(function(){ sync(); syncRotateSize(); }, 250); });
if(window.visualViewport) window.visualViewport.addEventListener('resize', function(){ syncRotateSize(); });

window.LANDSCAPE = {
  enter: function(){
    inTable = true;
    curLandscape = 'landscape-primary';
    // Capacitor 原生：锁固定横屏（正向）；失败则退回 CSS 旋转兜底
    var p = getOrientationPlugin();
    if(p){
      p.lock({ orientation: 'landscape-primary' })
        .then(function(){ clearRotate(); })
        .catch(function(){ setTimeout(sync, 250); });
      return;
    }
    setTimeout(sync, 250);
  },
  flip: function(){
    // 手动翻转横屏方向：正向 ↔ 反向（仅 Capacitor 原生有效）
    if(!inTable) return;
    var p = getOrientationPlugin();
    if(!p) return;
    curLandscape = (curLandscape === 'landscape-primary') ? 'landscape-secondary' : 'landscape-primary';
    p.lock({ orientation: curLandscape }).catch(function(){});
  },
  exit: function(){
    inTable = false;
    clearRotate();
    unlock();
    // Capacitor 原生：回大厅锁竖屏（大厅保持竖屏；web 无插件则无操作）
    var p = getOrientationPlugin();
    if(p){ p.lock({ orientation: 'portrait' }).catch(function(){}); }
  },
};
// App 端启动：大厅保持竖屏 → 启动即锁竖屏；进牌桌 LANDSCAPE.enter 锁固定横屏（正向），
// 「更多」里的「翻转方向」按钮在正/反横屏之间手动切换。
(function(){
  var p = getOrientationPlugin();
  if(p){ p.lock({ orientation: 'portrait' }).catch(function(){}); }
})();
})();