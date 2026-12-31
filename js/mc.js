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
  const { cloneCard, cloneG } = require('./clone.js');
  const SOLVER = require('./solver.js');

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

  // 确定化世界里的 rollout。mode:
  //   'god'  （默认，现状）：所有座都用神级启发式（确定化后即全信息）→ 有策略融合
  //   'fair' ：轮到座 s 只用 s 自己手牌+公开信息（公平启发式），模拟真实对手/队友
  function rollout(Gd, seat, mode, solverOpts){
    mode = mode || 'god';
    let guard=0;
    while(!Gd.ended && guard++<2000){
      // 残局接入：剩余手牌足够少时，用精确求解（αβ）替代继续 rollout
      if(solverOpts && solverOpts.on && totalActiveHand(Gd) <= (solverOpts.totalCards || 12)){
        const r = SOLVER.solveExact(Gd, seat, { maxNodes: solverOpts.maxNodes || 100000 });
        if(r && r.value !== null) return r.value; // 精确值
        // 超预算 → 继续 rollout 兜底
      }
      if(Gd.confirming){ TS.confirmAdvance(Gd, Gd.turn); continue; }
      const s = Gd.turn;
      if(Gd.seats[s].out){ TS.advanceTurn(Gd); continue; }
      const ch = mode === 'fair' ? TSAI.aiChoose(Gd, s, {level:'fair'}) : TSAI.aiChoose(Gd, s);
      if(ch===null){ TS.handlePass(Gd, s); }
      else { TS.doPlay(Gd, s, ch.cards); }
    }
    if(!Gd.ended) return null;
    const st = TS.settleRound(Gd);
    return st.perSeat[seat];
  }
  // 活跃座剩余手牌总数（残局阈值判断）
  function totalActiveHand(G){
    let t = 0;
    for(const s of G.seats) if(!s.out) t += s.hand.length;
    return t;
  }

  // 候选构建：启发式首选 + curateCandidates 关键候选保留（供 mcChoose / mcValues 共用）
  function buildCands(G, seat, K){
    const mustBeat = G.lastPlay;
    const hand = G.seats[seat].hand;
    const cands = TSAI.genCandidates(hand, mustBeat||null, G.cfg);
    const fair = TSAI.aiChoose(G, seat, {level:'fair'});
    const list = TSAI.curateCandidates(cands, hand, fair, K);
    return { list, hasPass: !!mustBeat, fair };
  }

  // 对候选集做 M 次确定性化 rollout，返回每个候选的平均收益（perSeat），含过牌
  // opts.bombPenalty：炸弹候选的机会成本惩罚（番）。god 全知 rollout 会让「炸」的收益虚高
  // （全知消除了「炸弹留着应对万一」的保险价值），此惩罚把这份虚高压回现实。
  function evaluate(G, seat, list, hasPass, opts){
    const M = opts.samples||16;
    const pen = opts.bombPenalty || 0;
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
        let v = rollout(Gd, seat, opts.rollout, opts.solver);
        if(v==null) continue;
        if(pen && TS.isBomb(list[ci].play)) v -= pen;
        acc[ci]+=v;
      }
      if(hasPass){
        const Gd = cloneG(G); inject(Gd, assign);
        TS.handlePass(Gd, seat);
        const v = rollout(Gd, seat, opts.rollout, opts.solver);
        if(v!=null) accPass+=v;
      }
    }
    return { values: acc.map(v=>v/M), passValue: hasPass ? accPass/M : null };
  }

  // sequential halving 评估：总预算与 evaluate 对齐（M*n），但把采样逐轮集中到强候选。
  // 每轮所有存活候选共享同一组隐藏手牌（相关采样），按均值淘汰一半，直到只剩 1 个。
  // 返回 { bestIdx, bestValue, passValue }（只精确估值冠军，其余候选不再保留估值）。
  function evaluateSequential(G, seat, list, hasPass, opts){
    const M = opts.samples||16;
    const pen = opts.bombPenalty || 0;
    const n = list.length;
    if(n <= 2){
      // 候选过少，halving 无意义；退回普通相关采样，但保持 {bestIdx,bestValue,passValue} 形状
      const ev = evaluate(G, seat, list, hasPass, opts);
      let bestIdx = 0, bestValue = -Infinity;
      for(let ci = 0; ci < n; ci++){ if(ev.values[ci] > bestValue){ bestValue = ev.values[ci]; bestIdx = ci; } }
      return { bestIdx, bestValue, passValue: ev.passValue };
    }
    const base = ((opts.seed==null ? G.seed : opts.seed) + (G.playNo||0)*1009 + seat*31) >>> 0;
    const R = Math.ceil(Math.log2(n));
    const budget = M * n;
    const acc = new Array(n).fill(0);
    const cnt = new Array(n).fill(0);
    let alive = list.map((_, ci) => ci);
    let sampleIdx = 0;
    while(alive.length > 1){
      const perRound = Math.max(1, Math.floor(budget / (alive.length * R)));
      for(let m=0; m<perRound; m++){
        const rnd = TS.mulberry32((base + (sampleIdx++)*7919)>>>0);
        const assign = sampleHidden(G, seat, rnd);
        for(const ci of alive){
          const Gd = cloneG(G); inject(Gd, assign);
          const r = TS.doPlay(Gd, seat, list[ci].cards);
          if(!r || !r.ok) continue;
          let v = rollout(Gd, seat, opts.rollout, opts.solver);
          if(v==null) continue;
          if(pen && TS.isBomb(list[ci].play)) v -= pen;
          acc[ci]+=v; cnt[ci]++;
        }
      }
      alive.sort((a,b)=> (acc[b]/Math.max(1,cnt[b])) - (acc[a]/Math.max(1,cnt[a])));
      alive = alive.slice(0, Math.ceil(alive.length/2));
    }
    const best = alive[0];
    const bestValue = cnt[best] ? acc[best]/cnt[best] : -Infinity;
    let passValue = null;
    if(hasPass){
      let accPass = 0, nPass = 0;
      for(let m=0; m<M; m++){
        const rnd = TS.mulberry32((base + (sampleIdx++)*7919)>>>0);
        const assign = sampleHidden(G, seat, rnd);
        const Gd = cloneG(G); inject(Gd, assign);
        TS.handlePass(Gd, seat);
        const v = rollout(Gd, seat, opts.rollout, opts.solver);
        if(v!=null){ accPass+=v; nPass++; }
      }
      passValue = nPass ? accPass/nPass : null;
    }
    return { bestIdx: best, bestValue, passValue };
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

  // 该压不压兜底：MC 采样在「对手临跑/桌面有分」时可能低估压牌价值——
  // PIMC 把对手未来手牌也随机化，拦牌收益被稀释，导致 passValue 偶发偏高、误判过牌。
  // 同步启发式（level fair）的 E1 已能正确识别这类「该压的干净牌」，故当 MC 判过、
  // 而公平启发式给出「非炸·不费王·不送分」的压法时，以启发式为准强制压。
  function forcePress(G, seat, r){
    const fair = r && r.fair;
    if(!fair || !fair.cards || !fair.cards.length) return null;
    if(!G.lastPlay) return null;
    if(TS.isBomb(fair.play)) return null;                          // 只压普通牌，不强制用炸
    if(G.lastSeat>=0 && TS.teamOf(G, seat).includes(G.lastSeat)) return null; // 队友出的，不干预
    const oppHand = G.lastSeat>=0 ? G.seats[G.lastSeat].hand.length : 999;
    const urgent = (G.trickPoints||0) >= 5 || oppHand <= 2;        // 有分 或 对手临跑
    if(!urgent) return null;
    for(const c of fair.cards) if(c.j) return null;                // 不费王
    for(const c of fair.cards) if(TS.pointOf(c) > 0) return null;  // 不送分（K/10/5 留手）
    return fair;
  }

  /* 主入口：MC 前瞻选牌。返回 {cards, play} 或 null（pass）。
   * opts: { samples: 每动作确定性化次数(默认 16), topK: 候选数上限(默认 10),
   *         seed: 基种子, rollout: 'god'|'fair', solver: {on,totalCards,maxNodes},
   *         sequential: true 走 sequential halving（同预算、采样集中到强候选） } */
  function mcChoose(G, seat, opts){
    opts = opts||{};
    // 队友出的牌：直接走 god 单步的 A 分支（跑完/顺队友小牌/过，绝不炸/压队友）。
    // MC 的 god 全知 rollout 在这里有两害：①把「炸队友」误判为高收益（翻盘幻觉，实测
    // 明鸡公开后仍 21 次炸队友）；②把「顺队友」误判为负收益（rollout 里队友也是 god 打法，
    // 顺牌的配合价值被抵消，实测顺牌 ev < 过牌 ev，导致「有牌不顺」）。A 分支是专门
    // 调优过的队友配合逻辑（SMOOTH 分层顺牌），直接信任它，不做 MC 前瞻。
    if(G.lastPlay && G.lastSeat>=0 && G.lastSeat!==seat && TS.teamOf(G, seat).includes(G.lastSeat)){
      return TSAI.aiChoose(G, seat, {level:'god'});
    }
    // 领出：god 单步的 chooseLead（组合优先甩牌、不拆炸、不先出零牌）。MC 的 god 全知
    // rollout 在领出场景有「保留强牌」幻觉——把大牌/组合牌留到后面推演成能赢，导致
    // 系统性先出零散小单张（实测领出 38.9% 出单张≤J）。chooseLead 是专门调优的出牌规划。
    if(!G.lastPlay){
      return TSAI.aiChoose(G, seat, {level:'god'});
    }
    if(opts.sequential){
      const S = G.seats[seat];
      if(!S || S.out || G.ended || G.confirming) return null;
      const K = opts.topK||10;
      const { list, hasPass, fair } = buildCands(G, seat, K);
      if(!list.length) return fair;
      const ev = evaluateSequential(G, seat, list, hasPass, opts);
      if(hasPass && ev.passValue!=null && ev.passValue > ev.bestValue) return forcePress(G, seat, {fair});
      return ev.bestIdx<0 ? fair : list[ev.bestIdx];
    }
    const r = mcValues(G, seat, opts);
    if(!r) return null;
    if(!r.list.length) return r.fair;
    let best=-1, bv=-Infinity;
    for(let ci=0;ci<r.list.length;ci++){ if(r.values[ci]>bv){ bv=r.values[ci]; best=ci; } }
    if(r.hasPass && r.passValue>bv) return forcePress(G, seat, r);
    return best<0 ? r.fair : r.list[best];
  }

  const MC = { mcChoose, mcValues, cloneG, sampleHidden, inject, rollout };
  if(typeof module!=='undefined'&&module.exports) module.exports = MC;
})();
