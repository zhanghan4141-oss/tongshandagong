/* =========================================================
 * js/clone.js — 对局状态深拷贝（mc.js / solver.js 共用）
 * 抽成独立模块以打破 mc.js ⇄ solver.js 的循环依赖。
 * 拷贝覆盖所有影响「继续出牌 + 结算 perSeat」的字段。
 * ========================================================= */
(function(){
  if(typeof require!=='function'){ throw new Error('clone.js 仅用于 Node 端'); }

  function cloneCard(c){ return {id:c.id, r:c.r, s:c.s, j:c.j}; }
  function cloneSeat(s){
    return {
      name:s.name, hand:s.hand.map(cloneCard), caught:s.caught, out:s.out, outOrder:s.outOrder,
      isLandlord:s.isLandlord, isPartner:s.isPartner,
      rollcages:s.rollcages.map(r=>({fan:r.fan})), lastCards:s.lastCards.map(cloneCard),
      passed:s.passed, choice:s.choice, kings:s.kings, kingPlayed:s.kingPlayed,
      hardBombBonus:s.hardBombBonus,
    };
  }
  function cloneG(G){
    return {
      seats: G.seats.map(cloneSeat), rnd: G.rnd, seed: G.seed, cfg: G.cfg,
      mode: G.mode, hardSeat: G.hardSeat, landlord: G.landlord, partner: G.partner,
      called: G.called ? {r:G.called.r, s:G.called.s} : null, revealed: G.revealed,
      turn: G.turn, leader: G.leader, lastPlay: G.lastPlay ? Object.assign({}, G.lastPlay) : null,
      lastCards: G.lastCards.map(cloneCard), lastSeat: G.lastSeat,
      passes: G.passes, passSeq: G.passSeq, trickPoints: G.trickPoints, roundNo: G.roundNo,
      firstOut: G.firstOut, ended: G.ended, started: G.started, log: G.log ? G.log.slice() : [],
      playNo: G.playNo, confirming: G.confirming, mingduSeat: G.mingduSeat, confirms: G.confirms ? G.confirms.slice() : [],
      played: G.played.map(h=>({seat:h.seat, cards:h.cards.slice()})),
      hist: G.hist ? G.hist.map(h=>({seat:h.seat, cards:h.cards?h.cards.slice():null, pass:h.pass, lp:h.lp?Object.assign({},h.lp):null, on:h.on?Object.assign({},h.on):null})) : [],
    };
  }

  const CLONE = { cloneCard, cloneSeat, cloneG };
  if(typeof module!=='undefined'&&module.exports) module.exports = CLONE;
})();
