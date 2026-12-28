/* =========================================================
 * 逐手牌局记录（JSONL，供监督学习 / 复盘 / 诊断）
 *  - 文件：data/plays.jsonl，每行一条决策（出牌或过牌），含决策前状态 + 动作
 *  - 只记「权威服务端视角」：自己的手牌 + 已出牌历史 + 各家手数 + 当前压牌 + 局面元信息
 *  - isHuman 标记真人 vs AI（监督学习只用真人 = 专家数据，AI 数据用于诊断）
 * ========================================================= */
"use strict";
const fs = require('fs');
const path = require('path');

const LOG_PATH = process.env.PLAYLOG_PATH || path.join(__dirname, '..', 'data', 'plays.jsonl');

let stream = null;
function ensureStream(){
  if(stream) return;
  const dir = path.dirname(LOG_PATH);
  if(!fs.existsSync(dir)){ try{ fs.mkdirSync(dir, {recursive:true}); }catch(e){} }
  stream = fs.createWriteStream(LOG_PATH, { flags:'a' });
}

// 压缩记录手牌/最后出的牌：每张 [r,s,j]（r=点数0-12, s=花色0-3, j=是否王）
function cardArr(c){ return [c.r, c.s, c.j?1:0]; }
function idOf(c){ return (c && typeof c==='object') ? c.id : c; }

/* G：决策前的权威局面（调用后随即 doPlay/handlePass 会改它，所以必须在动作前调用）
 * seat：出牌座；isHuman：是否真人；action：{cards:[...]} 或 {pass:true}
 * alt（可选）：真人出牌时，服务端算出的「AI 反事实出法」（同 action 格式），
 *   用于复盘「同一局面下真人 vs AI 的分歧」，定位 AI 的傻点。 */
function record(G, seat, isHuman, action, alt){
  try{
    ensureStream();
    const s = G.seats[seat];
    const a = action && action.pass ? { p:1 } : { cards: (action.cards||[]).map(idOf) };
    const rec = {
      t: Date.now(),
      gid: String(G.seed!=null?G.seed:0), // 稳定局 ID（同一局所有决策同 gid；seed 每局随机）
      pn: G.playNo||0, // 本局内出牌序号（排序用）
      rn: G.roundNo||1, // 场次第几局
      seat,
      h: isHuman ? 1 : 0,
      hand: s.hand.map(cardArr),
      played: (G.played||[]).map(h=>[h.seat, h.cards]),
      cnt: [0,1,2,3].map(i=>G.seats[i].hand.length),
      out: [0,1,2,3].map(i=>G.seats[i].out?1:0),
      lp: G.lastPlay ? { ty:G.lastPlay.type, val:G.lastPlay.val, top:G.lastPlay.top, sz:G.lastPlay.size, fan:G.lastPlay.fan } : null,
      tp: G.trickPoints||0,
      md: G.mode, ld: G.landlord, pt: G.partner, hs: G.hardSeat, rv: G.revealed?1:0,
      a,
    };
    if(alt !== undefined){
      rec.alt = alt && alt.pass ? { p:1 } : { cards: (alt.cards||[]).map(idOf) };
    }
    stream.write(JSON.stringify(rec)+'\n');
  }catch(e){ /* 记录失败不影响游戏 */ }
}

// 局末结算：记最终胜负与各家番数，供「以赢最多番为目标」的训练把每手决策关联到结果
function recordEnd(G, settle){
  try{
    ensureStream();
    const rec = {
      t: Date.now(),
      e: 1, // 结算标记（区别于决策行）
      gid: String(G.seed!=null?G.seed:0),
      rn: G.roundNo||1,
      mode: G.mode,
      win: settle.winnerSeats,
      lose: settle.loserSeats,
      fen: [0,1,2,3].map(i=>settle.perFen[i]||0), // 各家最终番（赢队正、输队负，含王/硬炸奖金）
      caught: settle.caught,
    };
    stream.write(JSON.stringify(rec)+'\n');
  }catch(e){ /* 记录失败不影响游戏 */ }
}

module.exports = { record, recordEnd, LOG_PATH };
