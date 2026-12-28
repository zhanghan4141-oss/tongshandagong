/* 蒙特卡洛前瞻（PIMC — Perfect Information Monte Carlo）——
 * 顶级不完美信息牌类 AI 的通行做法（桥牌/杜拉克/升级）。
 *
 * 思路：AI 只能看到自己手牌 + 已出牌历史 + 各家手数（公开信息，公平不偷看）。
 * 对手与队友的「未出手牌」是隐藏的 → 把「未见牌池」随机分配给三家未知座，
 * 得到一个「全信息」的确定化局面，然后用神级启发式（god）把这个局面 rollout 到底，
 * 结算得到我方收益。对每个候选出牌动作重复 M 次确定性化、求平均 → 选收益最大的动作。
 *
 * 关键：确定性化对每个候选动作用同一组随机隐藏手牌（相关采样），大幅降方差，
 * 让「前瞻」真正能分辨出不同动作的好坏，而不是被发牌噪声淹没。
 */
(function(){
  if(typeof require!=='function'){ throw new Error('mc.js 仅用于 Node 端'); }
  const TS = require('./engine.js');
  const TSAI = require('./ai.js');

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
    };
  }

  // 未见牌池（deck - 自己手牌 - 已出牌）随机分配给三家未知座（不含自己、不含已跑者）。
  // 返回 [{i, cards}]，card 为全新对象；各家数量 = 其公开手数。
  function sampleHidden(G, seat, rnd){
    const deck = TS.buildDeck(G.cfg.kings||8);
    const seen = new Set();
    for(const c of G.seats[seat].hand) seen.add(c.id);
    if(G.played) for(const h of G.played) for(const id of h.cards) seen.add(id);
    const pool = deck.filter(c=>!seen.has(c.id));
    for(let i=pool.length-1;i>0;i--){ const j=Math.floor(rnd()*(i+1)); const t=pool[i]; pool[i]=pool[j]; pool[j]=t; }
    const assign=[]; let pi=0;
    for(let i=0;i<4;i++){
      if(i===seat || G.seats[i].out) continue;
      const n = G.seats[i].hand.length; // 公开手数（服务端全信息下 = 实际手数）
      const cards = pool.slice(pi, pi+n); pi += n;
      assign.push({i, cards});
    }
    return assign;
  }

  function inject(Gd, assign){
    for(const {i, cards} of assign){
      const s = Gd.seats[i];
      s.hand = cards.map(cloneCard);
      s.kings = cards.filter(c=>c.j).length;
      s.hardBombBonus = TS.hardBombBonusOf(cards);
    }
  }

  // 确定化世界里的 rollout：所有座都用神级启发式（确定化后即全信息），下到终局。
  function rollout(Gd, seat){
    let guard=0;
    while(!Gd.ended && guard++<2000){
      if(Gd.confirming){ TS.confirmAdvance(Gd, Gd.turn); continue; }
      const s = Gd.turn;
      if(Gd.seats[s].out){ TS.advanceTurn(Gd); continue; }
      const ch = TSAI.aiChoose(Gd, s); // 默认档：hasFullInfo → god
      if(ch===null){ TS.handlePass(Gd, s); }
      else { TS.doPlay(Gd, s, ch.cards); }
    }
    if(!Gd.ended) return null;
    const st = TS.settleRound(Gd);
    return st.perSeat[seat];
  }

  const keyOf = it => it.cards.map(c=>c.id).sort((a,b)=>a-b).join(',');

  // 候选构建：公平启发式基线 + 贪心 topK 短名单（供 mcChoose / mcValues 共用）
  function buildCands(G, seat, K){
    const mustBeat = G.lastPlay;
    const hand = G.seats[seat].hand;
    const cands = TSAI.genCandidates(hand, mustBeat||null, G.cfg);
    const fair = TSAI.aiChoose(G, seat, {level:'fair'});
    const seen = new Set(); const list=[];
    const add = it => { if(!it) return; const k=keyOf(it); if(seen.has(k)) return; seen.add(k); list.push(it); };
    add(fair);
    const rest = cands.filter(it=>!seen.has(keyOf(it)));
    const score = it => {
      let w=0; for(const c of it.cards) if(c.j) w++;
      const bp = TSAI.breakPenalty(it.cards, hand);
      const st = TSAI.playStrength(it.play);
      return w*10000 + bp*100 + st;
    };
    rest.sort((a,b)=>score(a)-score(b));
    for(let i=0;i<rest.length && list.length<K;i++) add(rest[i]);
    return { list, hasPass: !!mustBeat, fair };
  }

  // 对候选集做 M 次确定性化 rollout，返回每个候选的平均收益（perSeat），含过牌
  function evaluate(G, seat, list, hasPass, opts){
    const M = opts.samples||16;
    const base = ((opts.seed==null ? G.seed : opts.seed) + (G.playNo||0)*1009 + seat*31) >>> 0;
    const acc = new Array(list.length).fill(0);
    let accPass = 0;
    for(let m=0;m<M;m++){
      const rnd = TS.mulberry32((base + m*7919)>>>0);
      const assign = sampleHidden(G, seat, rnd); // 相关采样：同一样本所有候选用同一组隐藏手牌
      for(let ci=0; ci<list.length; ci++){
        const Gd = cloneG(G); inject(Gd, assign);
        const r = TS.doPlay(Gd, seat, list[ci].cards);
        if(!r || !r.ok) continue;
        const v = rollout(Gd, seat);
        if(v!=null) acc[ci]+=v;
      }
      if(hasPass){
        const Gd = cloneG(G); inject(Gd, assign);
        TS.handlePass(Gd, seat);
        const v = rollout(Gd, seat);
        if(v!=null) accPass+=v;
      }
    }
    return { values: acc.map(v=>v/M), passValue: hasPass ? accPass/M : null };
  }

  // 完整评估（供蒸馏/诊断）：候选集 + 每候选 MC 平均收益 + 过牌收益
  function mcValues(G, seat, opts){
    opts = opts||{};
    const S = G.seats[seat];
    if(!S || S.out || G.ended || G.confirming) return null;
    const K = opts.topK||10;
    const { list, hasPass, fair } = buildCands(G, seat, K);
    if(!list.length) return { list:[], values:[], passValue:null, hasPass:false, fair };
    const ev = evaluate(G, seat, list, hasPass, opts);
    return { list, values: ev.values, passValue: ev.passValue, hasPass, fair };
  }

  /* 主入口：MC 前瞻选牌。返回 {cards, play} 或 null（pass）。
   * opts: { samples: 每动作确定性化次数(默认 16), topK: 候选数上限(默认 10), seed: 基种子 } */
  function mcChoose(G, seat, opts){
    const r = mcValues(G, seat, opts);
    if(!r) return null;
    if(!r.list.length) return r.fair;
    let best=-1, bv=-Infinity;
    for(let ci=0;ci<r.list.length;ci++){ if(r.values[ci]>bv){ bv=r.values[ci]; best=ci; } }
    if(r.hasPass && r.passValue>bv) return null;
    return best<0 ? r.fair : r.list[best];
  }

  const MC = { mcChoose, mcValues, cloneG, sampleHidden, inject, rollout };
  if(typeof module!=='undefined'&&module.exports) module.exports = MC;
})();
