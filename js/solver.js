/* =========================================================
 * js/solver.js — 残局精确求解器（队际零和 α-β + 置换表 + 走法排序）
 *
 * 输入：全信息「确定化世界」G（各家手牌真实可见），rootSeat = 决策者座位。
 * 输出：rootSeat 所在队的最优终局净番（= settleRound(G).perSeat[rootSeat]）。
 *
 * 原理：确定化后即完美信息；两队效用零和（perSeat 队内同号、队间反号），
 *   rootSeat 队走 max，对手队走 min。动作 = genCandidates(hand, mustBeat) + 过牌。
 * 与桥牌「双明手」同构。超节点预算返回 null（调用方回退 rollout）。
 *
 * 性能：裸 αβ 在 4 张手牌就要 ~50 万节点，不可用；加「走法排序 + 置换表」
 *   后大幅收敛（跑牌优先 + exact/lower/upper 界值缓存）。
 * ========================================================= */
(function(){
  if(typeof require!=='function'){ throw new Error('solver.js 仅用于 Node 端'); }
  const TS = require('./engine.js');
  const TSAI = require('./ai.js');
  const { cloneG } = require('./clone.js');

  // 该座位的所有合法动作：出法列表 + 过牌（mustBeat 存在时可选）。
  function actionsOf(G, seat){
    const mustBeat = G.lastPlay;
    const hand = G.seats[seat].hand;
    const cands = TSAI.genCandidates(hand, mustBeat || null, G.cfg);
    const acts = cands.map(c => ({ cards: c.cards, play: c.play }));
    if(mustBeat) acts.push(null); // 过牌
    return acts;
  }

  function applyAction(G, seat, a){
    if(a === null){ TS.handlePass(G, seat); return true; } // handlePass 返回 false=一圈结束（合法），不是失败
    const r = TS.doPlay(G, seat, a.cards);
    return !!(r && r.ok);
  }

  // 走法排序（αβ 剪枝效率关键）：先跑牌（出后剩余少），再非炸弹小牌，炸弹/过牌后置。
  function orderActs(acts, hand){
    return acts
      .map((a, i) => ({ a, i }))
      .sort((x, y) => {
        const a = x.a, b = y.a;
        if(a === null || b === null) return a === null ? 1 : -1; // 过牌最后
        const ra = hand.length - a.cards.length;
        const rb = hand.length - b.cards.length;
        if(ra !== rb) return ra - rb;                            // 跑牌优先
        const ba = TS.isBomb(a.play) ? 1 : 0, bb = TS.isBomb(b.play) ? 1 : 0;
        if(ba !== bb) return ba - bb;                            // 非炸弹优先
        return TSAI.playStrength(a.play) - TSAI.playStrength(b.play); // 小牌优先
      })
      .map(x => x.a);
  }

  // 完整状态键：覆盖所有影响结算(perSeat)的字段。
  function stateKey(G){
    const hands = G.seats.map(s => s.hand.map(c => c.id).sort((a,b)=>a-b).join(',')).join('/');
    const out = G.seats.map(s => s.out ? '1' : '0').join('');
    const oo = G.seats.map(s => s.outOrder).join(',');
    const caught = G.seats.map(s => s.caught).join(',');
    const rc = G.seats.map(s => s.rollcages.map(r => r.fan).sort((a,b)=>a-b).join(',')).join('/');
    const kings = G.seats.map(s => s.kings).join(',');
    const kp = G.seats.map(s => s.kingPlayed ? '1' : '0').join('');
    const hb = G.seats.map(s => s.hardBombBonus).join(',');
    const lp = G.lastPlay
      ? `${G.lastPlay.type}:${G.lastPlay.val}:${G.lastPlay.top}:${G.lastPlay.sz}:${G.lastPlay.fan}:${G.lastPlay.tonghua?1:0}:${G.lastPlay.suit}`
      : '-';
    return [G.mode, G.hardSeat, G.landlord, G.partner, G.turn, G.lastSeat, G.passes,
      G.trickPoints, G.revealed?1:0, G.firstOut, lp, hands, out, oo, caught, rc, kings, kp, hb].join('|');
  }

  // 精确 minimax + 置换表 + 走法排序。opts: { maxNodes }
  function solveExact(G, rootSeat, opts){
    opts = opts || {};
    const maxNodes = opts.maxNodes || 1000000;
    const rootTeam = TS.teamOf(G, rootSeat);
    const TT = new Map();
    let nodes = 0;

    function search(G, alpha, beta){
      if(nodes >= maxNodes) return null;
      nodes++;
      if(G.ended) return TS.settleRound(G).perSeat[rootSeat];

      const seat = G.turn;
      const isRoot = rootTeam.includes(seat);
      const key = stateKey(G);

      // 置换表查表（exact / lower / upper 界值）
      const e = TT.get(key);
      if(e !== undefined){
        if(e.flag === 'exact') return e.v;
        if(e.flag === 'lower' && e.v >= beta) return e.v;
        if(e.flag === 'upper' && e.v <= alpha) return e.v;
        if(e.flag === 'lower' && e.v > alpha) alpha = e.v;
        if(e.flag === 'upper' && e.v < beta) beta = e.v;
      }
      const alphaOrig = alpha, betaOrig = beta;

      let acts = orderActs(actionsOf(G, seat), G.seats[seat].hand);
      if(acts.length === 0){ TS.advanceTurn(G); return search(G, alpha, beta); } // 防御（理论不发生）

      let best;
      if(isRoot){
        best = -Infinity;
        for(const a of acts){
          const Gd = cloneG(G);
          if(!applyAction(Gd, seat, a)) continue;
          const v = search(Gd, alpha, beta);
          if(v === null) return null;
          if(v > best) best = v;
          if(best > alpha) alpha = best;
          if(alpha >= beta) break;
        }
      } else {
        best = Infinity;
        for(const a of acts){
          const Gd = cloneG(G);
          if(!applyAction(Gd, seat, a)) continue;
          const v = search(Gd, alpha, beta);
          if(v === null) return null;
          if(v < best) best = v;
          if(best < beta) beta = best;
          if(alpha >= beta) break;
        }
      }

      let flag;
      if(best <= alphaOrig) flag = 'upper';
      else if(best >= betaOrig) flag = 'lower';
      else flag = 'exact';
      TT.set(key, { v: best, flag });
      return best;
    }

    const v = search(G, -Infinity, Infinity);
    return { value: v, nodes };
  }

  const SOLVER = { solveExact, actionsOf, applyAction, stateKey, orderActs };
  if(typeof module!=='undefined'&&module.exports) module.exports = SOLVER;
})();
