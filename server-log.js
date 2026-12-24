/* =========================================================
 * 落盘业务日志：按天分文件，保留近 N 天，方便排查牌局/连接问题。
 *  - 文件：logs/game-YYYY-MM-DD.log
 *  - 保留天数：环境变量 LOG_KEEP_DAYS（默认 7 天）
 *  - 写入是异步流式（createWriteStream），不阻塞主循环
 * ========================================================= */
"use strict";
const fs = require('fs');
const path = require('path');

const LOG_DIR = path.join(__dirname, 'logs');
const KEEP_DAYS = Math.max(1, Number(process.env.LOG_KEEP_DAYS || 7));

let stream = null;
let streamDay = '';

function ensureDir(){
  if(!fs.existsSync(LOG_DIR)){ try{ fs.mkdirSync(LOG_DIR, {recursive:true}); }catch(e){} }
}
function dayStr(){
  const d = new Date();
  const m = String(d.getMonth()+1).padStart(2,'0');
  const dd = String(d.getDate()).padStart(2,'0');
  return `${d.getFullYear()}-${m}-${dd}`;
}
// 清理超过保留天数的日志文件
function prune(){
  try{
    const cutoff = KEEP_DAYS*24*3600*1000;
    const now = Date.now();
    for(const f of fs.readdirSync(LOG_DIR)){
      const m = f.match(/^game-(\d{4}-\d{2}-\d{2})\.log$/);
      if(!m) continue;
      const t = new Date(m[1]+'T00:00:00').getTime();
      if(now - t > cutoff) fs.unlinkSync(path.join(LOG_DIR, f));
    }
  }catch(e){}
}
function getStream(){
  const d = dayStr();
  if(stream && streamDay === d) return stream;
  ensureDir();
  stream = fs.createWriteStream(path.join(LOG_DIR, `game-${d}.log`), {flags:'a'});
  streamDay = d;
  prune();
  return stream;
}

/* roomCode：房间码（可为空，如服务器级事件）；msg：单行文本 */
function append(roomCode, msg){
  try{
    getStream().write(`[${new Date().toISOString()}] [${roomCode||'-'}] ${msg}\n`);
  }catch(e){ /* 日志写入失败不影响游戏 */ }
}

module.exports = { append, LOG_DIR };
