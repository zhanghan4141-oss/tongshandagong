/* =========================================================
 * 通山打拱 · AI 与候选生成（基于 engine）
 *   genCandidates(hand, mustBeat, cfg) —— 手牌所有合法出法
 *   aiChoose(G, seat) —— AI 决策（出牌 / 过）
 *     · 全信息环境（服务端 AI 补位 / Node 自对弈）：甲级 oracle 决策
 *       （拆组必胜计划 / 队友送权 / 对手拦截 / 分牌与炸弹经济）
 *     · 脱敏快照（客户端「AI出牌」）：启发式决策（chooseLead/chooseFollow）
 *   runSim —— 自动跑完整局，供测试用
 * ========================================================= */
(function (global) {
  "use strict";
  const TS = (global && global.TS) || (typeof window!=='undefined' && window.TS) || require('./engine.js');

  /* ---------- 候选生成 ---------- */
  function genCandidates(hand, mustBeat, cfg){
    const cnt=new Array(TS.RANKS.length).fill(0);
    const byRank=[]; for(let i=0;i<TS.RANKS.length;i++) byRank.push([]);
    let wilds=0;
    const jokers=[];
    for(const c of hand){ if(c.j){ wilds++; jokers.push(c); } else { cnt[c.r]++; byRank[c.r].push(c); } }
    const out=[];
    const tryAdd=(cs)=>{ const p=TS.analyzePlay(cs, cfg); if(!p) return; if(mustBeat&&!TS.canBeat(mustBeat,p)) return; out.push({cards:cs.slice(),play:p}); };
    const dedupe=()=>{
      const seen=new Set(), res=[];
      for(const it of out){
        const key=it.cards.map(c=>c.id).sort((a,b)=>a-b).join(',');
        if(!seen.has(key)){ seen.add(key); res.push(it); }
      }
      return res;
    };
    const canUseJokers=(need)=>{ // 本手能否用王补齐；王在任意组合都可癞子
      return wilds>=need;
    };
    // 单张
    for(let r=0;r<TS.RANKS.length;r++) if(cnt[r]>0) tryAdd([byRank[r][0]]);
    if(wilds>0) tryAdd([jokers[0]]);
    // 对子（含王补） / 三条（含王补）
    for(let r=0;r<TS.RANKS.length;r++){
      for(let sz=2;sz<=3;sz++){
        const have=cnt[r];
        if(have+wilds>=sz && have>0){
          const cs=byRank[r].slice(0,sz);
          let need=sz-have; if(need<0) need=0;
          for(let i=0;i<need;i++) cs.push(jokers[i]);
          if(cs.length===sz) tryAdd(cs);
        }
      }
    }
    // 纯王 对/三条
    if(wilds>=2) tryAdd([jokers[0],jokers[1]]);
    if(wilds>=3) tryAdd([jokers[0],jokers[1],jokers[2]]);
    // 五十K（含 1-3 张王补齐；7/8 王补单）
    const has=r=>cnt[r]>0, pick=r=>byRank[r][0];
    const r5=2, r10=7, rK=10;
    const mk50=(arr)=>{ if(arr.length!==3)return; tryAdd(arr); };
    if(has(r5)&&has(r10)&&has(rK)){
      // 纯真牌五十K：枚举所有同花组合（每门花色至多一个；同花能压非同花、花色小压花色大）
      const suits=new Set();
      for(const c5 of byRank[r5]) for(const c10 of byRank[r10]) for(const cK of byRank[rK]){
        if(c5.s===c10.s && c10.s===cK.s && !suits.has(c5.s)){ suits.add(c5.s); mk50([c5,c10,cK]); }
      }
      if(suits.size===0) mk50([pick(r5),pick(r10),pick(rK)]); // 无同花 → 兜底一种非同花
    }
    if(has(r5)&&has(r10)&&wilds>=1) mk50([pick(r5),pick(r10),jokers[0]]);
    if(has(r5)&&has(rK)&&wilds>=1) mk50([pick(r5),jokers[0],pick(rK)]);
    if(has(r10)&&has(rK)&&wilds>=1) mk50([jokers[0],pick(r10),pick(rK)]);
    if(has(r5)&&wilds>=2) mk50([pick(r5),jokers[0],jokers[1]]);
    if(has(r10)&&wilds>=2) mk50([jokers[0],pick(r10),jokers[1]]);
    if(has(rK)&&wilds>=2) mk50([jokers[0],jokers[1],pick(rK)]);
    // 五十K大炸：5/10/K 三类各 t 张（t≥4），每类缺的用王补（三类同步）
    for(let t=4; t*3<=hand.length; t++){
      const need5=t-(cnt[r5]||0), need10=t-(cnt[r10]||0), needK=t-(cnt[rK]||0);
      if(need5<0||need10<0||needK<0) continue; // 某一类真牌已超 t，无法同步
      if(need5+need10+needK>wilds) continue;    // 王不够补缺
      const cs=byRank[r5].slice(0,Math.min(t,cnt[r5]||0))
        .concat(byRank[r10].slice(0,Math.min(t,cnt[r10]||0)))
        .concat(byRank[rK].slice(0,Math.min(t,cnt[rK]||0)));
      let taken=0;
      const needA=[need5,need10,needK];
      for(const nw of needA){ for(let i=0;i<nw;i++) cs.push(jokers[taken++]); }
      tryAdd(cs);
    }
    // 同牌炸 4 张起（含王补，可超过 8 张）—— 无番(4-6)按现行规则也可领出（屋规原为不可领出，已放开）
    for(let r=0;r<TS.RANKS.length;r++){
      for(let sz=4;sz<=cnt[r]+wilds;sz++){
        const have=cnt[r];
        if(have>0 && have+wilds>=sz){
          const cs=byRank[r].slice(0,Math.min(have,sz));
          let need=sz-have; if(need<0) need=0;
          for(let i=0;i<need;i++) cs.push(jokers[i]);
          if(cs.length===sz){
            const p=TS.analyzePlay(cs, cfg);
            if(p) tryAdd(cs); // 无番炸按现行规则也可领出
          }
        }
      }
    }
    // 滚笼（s 张/组 × k 组，可含王补；点数环形，2 与 3 相邻）
    for(let s=4;s<=8;s++) for(let k=2;k<=6;k++){
      if(s*k>hand.length) continue;
      for(let st=0; st<TS.RANKS.length; st++){
        let need=0, ok=true, cs=[];
        for(let i=0;i<k;i++){
          const r=(st+i)%TS.RANKS.length;
          if(cnt[r]>s){ ok=false; break; }
          need += s-cnt[r];
          cs = cs.concat(byRank[r].slice(0,Math.min(cnt[r],s)));
        }
        if(!ok) continue;
        if(wilds>=need){
          let cs2=cs.slice();
          for(let i=0;i<need;i++) cs2.push(jokers[i]);
          if(cs2.length===s*k) tryAdd(cs2);
        }
      }
    }
    // 连对（不含 2）：k 组双张，k=2..6
    for(let k=2;k<=6;k++){
      for(let st=0; st+k-1<=11; st++){
        let need=0, ok=true, cs=[];
        for(let i=0;i<k;i++){
          const r=st+i;
          if(cnt[r]>2){ ok=false; break; }
          need += 2-cnt[r];
          cs = cs.concat(byRank[r].slice(0,Math.min(cnt[r],2)));
        }
        if(!ok) continue;
        if(wilds>=need && cnt[st]+cnt[st+k-1]>0){
          const cs2=cs.slice(); for(let i=0;i<need;i++) cs2.push(jokers[i]);
          if(cs2.length===2*k) tryAdd(cs2);
        }
      }
    }
    // 飞机（不含 2）：k 组三条
    for(let k=2;k<=6;k++){
      for(let st=0; st+k-1<=11; st++){
        let need=0, ok=true, cs=[];
        for(let i=0;i<k;i++){
          const r=st+i;
          if(cnt[r]>3){ ok=false; break; }
          need += 3-cnt[r];
          cs = cs.concat(byRank[r].slice(0,Math.min(cnt[r],3)));
        }
        if(!ok) continue;
        if(wilds>=need){
          const cs2=cs.slice(); for(let i=0;i<need;i++) cs2.push(jokers[i]);
          if(cs2.length===3*k) tryAdd(cs2);
        }
      }
    }
    // 王炸
    if(wilds>=4){ const cs=jokers.slice(0,wilds); tryAdd(cs); }
    return dedupe();
  }

  /* ---------- 候选筛选（供 MC 搜索）----------
   * 区别于 pickBest（单步贪心）：curate 保证「关键候选」不被打分截断漏掉——
   *   1) fair 首选（启发式认为最好）
   *   2) 整手一次跑完（直接赢）
   *   3) 同花五十K（能压非同花/普通牌，花色小压花色大）
   *   4) 炸弹类（预算内保留最便宜的若干，最多占 K 的一半且 ≤4）
   * 其余普通牌按 拆牌代价 + 王耗 + 强度 排序填满 K，普通跟牌也保证有代表。 */
  function curateCandidates(cands, hand, fair, K){
    const keyOf = it => it.cards.map(c=>c.id).sort((a,b)=>a-b).join(',');
    const seen = new Set(), out = [];
    const add = it => { if(!it) return; const k=keyOf(it); if(seen.has(k)) return; seen.add(k); out.push(it); };
    const score = it => {
      let w=0; for(const c of it.cards) if(c.j) w++;
      return breakPenalty(it.cards, hand)*100 + w*10000 + playStrength(it.play);
    };

    add(fair);
    for(const it of cands) if(it.cards.length === hand.length) add(it);
    for(const it of cands) if(it.play.type==='fiftyK' && it.play.tonghua) add(it);

    const bombs = cands.filter(it => TS.isBomb(it.play)).sort((a,b)=>score(a)-score(b));
    const norm  = cands.filter(it => !TS.isBomb(it.play)).sort((a,b)=>score(a)-score(b));
    const bombCap = Math.min(4, Math.max(1, Math.floor(K/2)));
    for(const it of bombs){ if(out.length>=K) break; if(out.filter(x=>TS.isBomb(x.play)).length>=bombCap) break; add(it); }
    for(const it of norm){ if(out.length>=K) break; add(it); }
    for(const it of bombs){ if(out.length>=K) break; add(it); }
    return out;
  }

  /* ---------- 强度（用于 AI 及提示排序） ---------- */
  function playStrength(p){
    if(p.type==='single') return 100+p.val;
    if(p.type==='pair') return 200+p.val;
    if(p.type==='triple') return 300+p.val;
    if(p.type==='seqPair') return 400+p.top;
    if(p.type==='airplane') return 500+p.top;
    if(p.type==='fiftyK') return 10000;
    if(p.type==='bomb') return p.size<=6 ? 20000+p.size*10 : 30000+p.fan*100;
    if(p.type==='fiftyCage') return 30000+p.fan*100;
    if(p.type==='rollcage') return 30000+p.fan*100;
    if(p.type==='kingBomb') return 40000+p.fan*100;
    return 0;
  }

  /* ---------- AI 决策 ----------
   * 更聪明的打法：
   *   1) 王（癞子）不乱出 —— 优先留作 王炸/五十K/滚笼，凑对/凑三条/软炸
   *      只在王充裕（>4 张）或快跑完时才动用
   *   2) 快速跑掉 —— 整手能出完直接出；手少时优先一次性大甩
   *   3) 辅助队友 —— 队友的牌稳拿圈时不干预（让它控场/带风）；可能被对手截走时
   *      用「确定接得住」的牌顺一把；队友将跑完时送低牌
   *   4) 不炸队友 —— 队友最后出的牌不压炸；对手要跑完才舍得用炸拦 */
  function handJokers(hand){ let n=0; for(const c of hand) if(c.j) n++; return n; }
  const wildsOf=it=>{ let n=0; for(const c of it.cards) if(c.j) n++; return n; };
  // 王用在当口的牌算不算浪费：五十K/王炸/滚笼 是正当用途；凑对/凑三条/软炸 算浪费
  function wildWaste(play, wildsUsed, jokers){
    if(wildsUsed===0) return false;
    if(play.type==='kingBomb'||play.type==='fiftyK'||play.type==='rollcage') return false;
    return jokers - 4 < wildsUsed; // 王不充裕（不足"王炸+富余"）时动用就算浪费
  }
  // 结构破坏程度：出这手牌后，手牌里有多少「已成组的点数」被拆坏。
  // 整组用光不算破坏；还剩牌就算拆：对子+2、三条+3、炸弹+6（王是癞子，不参与点数分组）。
  function breakPenalty(cards, hand){
    const cnt={}, used={};
    for(const c of hand){ if(!c.j) cnt[c.r]=(cnt[c.r]||0)+1; }
    for(const c of cards){ if(!c.j) used[c.r]=(used[c.r]||0)+1; }
    let p=0;
    for(const r in used){
      const before=cnt[r]||0, after=before-used[r];
      if(after<=0 || before<2) continue;
      if(before>=4) p+=6;
      else if(before===3) p+=3;
      else p+=2;
    }
    return p;
  }
  // 普通候选挑选：王耗少优先；keepStruct 时优先不拆对/三条/炸弹；最后比强度
  function pickBest(list, hand, keepStruct){
    if(!list.length) return null;
    list.sort((a,b)=>{
      const wa=wildsOf(a), wb=wildsOf(b);
      if(wa!==wb) return wa-wb;
      if(keepStruct && hand){
        const pa=breakPenalty(a.cards, hand), pb=breakPenalty(b.cards, hand);
        if(pa!==pb) return pa-pb;
      }
      return playStrength(a.play)-playStrength(b.play);
    });
    return list[0];
  }

  // 领出：主动出击或甩牌
  function chooseLead(G, seat, cands, fair){
    const S=G.seats[seat], hand=S.hand;
    const jokers=handJokers(hand);
    const mates = fair ? knownMates(G,seat) : TS.teamOf(G,seat);
    const partner = fair ? (mates.length?mates[0]:-1) : (mates.length>1?mates.find(i=>i!==seat):-1);
    const pOut = partner>=0 ? G.seats[partner].out : true;

    // 0) 整手一次出完（跑牌最终步）
    const whole=TS.analyzePlay(hand, G.cfg);
    if(whole) return {cards:hand, play:whole};

    // 1) 手牌少：优先一次大甩、接近跑完（省王优先）；不给对手拖的机会
    //    跑窗放宽到 10 张：“想尽办法跑掉”——中盘也优先大甩加速跑
    if(hand.length<=10){
      let best=null, bestKey=null;
      for(const it of cands){
        const rest=hand.length-it.cards.length;
        const wu=wildsOf(it);
        if(rest>2 && !(rest<=4 && wu===0)) continue; // 只考虑剩≤2或 0 王的大甩
        const key=rest*1000+wu;
        if(bestKey===null||key<bestKey){ bestKey=key; best=it; }
      }
      if(best) return {cards:best.cards, play:best.play};
    }

    // 2) 队友（即将跑完）送权：队友手越少，越该出小而稳的牌让队友接
    //    这里简化：队友快跑完时优先出非王的最小普通牌（甩低牌也顺手）
    if(!pOut && partner>=0 && G.seats[partner].hand.length<=3 && hand.length>4){
      const low=cands.filter(it=>!TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
      const picked=pickBest(low, hand, true);
      if(picked) return {cards:picked.cards, play:picked.play};
    }

    // 3) 组合优先（甩得最多）：连对/飞机/五十K/滚笼（王炸一般留作跟牌杀器）
    //    费王的组合只有当甩得多/是滚笼才上，否则留王（王不乱出）
    const combo=cands.filter(it=>{
      const p=it.play, wu=wildsOf(it);
      if(p.type!=='seqPair'&&p.type!=='airplane'&&p.type!=='fiftyK'&&p.type!=='rollcage') return false;
      if(wu===0) return true;
      if(p.type==='airplane'&&wu<=2) return true;
      if(p.type==='rollcage') return true;
      return false;
    });
    if(combo.length){
      combo.sort((a,b)=>{
        const wa=wildsOf(a), wb=wildsOf(b);
        if(wa!==wb) return wa-wb;
        const la=a.cards.length, lb=b.cards.length;
        if(la!==lb) return lb-la;              // 先甩多张的
        return playStrength(a.play)-playStrength(b.play);
      });
      return {cards:combo[0].cards, play:combo[0].play};
    }

    // 4) 普通单/对/三条：最小的真实小牌（不用王）
    const norm=cands.filter(it=>!TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
    const n0=pickBest(norm, hand, true);
    if(n0) return {cards:n0.cards, play:n0.play};

    // 5) 只剩炸：小炸先动（无番/五十K），王炸/滚笼留着
    const bombs=cands.filter(it=>TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
    if(bombs.length){
      bombs.sort((a,b)=>playStrength(a.play)-playStrength(b.play));
      return {cards:bombs[0].cards, play:bombs[0].play};
    }

    // 6) 兜底：最小强度的出法（罕见）
    const it=pickBest(cands, hand, true);
    return {cards:it.cards, play:it.play};
  }

  /* 顺牌层开关（调试/基准用）。基准结论：t1 中性、t2 负收益（弃用）、
   * t3 正收益且无需分数门槛（小牌随时可顺：半诈性质，交换不吃亏）。 */
  const SMOOTH={t1:true,t2:false,t3:true,t3gate:false};

  // 脱敏快照他家 hand=[]（只有 handCount）：统一取手数
  function handLenOf(s){ return (s&&s.handCount!=null) ? s.handCount : (s?s.hand.length:0); }
  // 顺队友的牌：对手是否「接不住」我的跟牌（队友接得住反而更好，不算威胁）。
  // fair=true 强制记牌池最坏推理（公平档不看对手手牌）；否则有全信息用真实牌。
  function canCover(G, seat, opps, play, fair){
    if(!fair && hasFullInfo(G,seat)) return !opps.some(o=>capCanBeatSeat(G,o,play,false));
    return !poolCanBeat(G,seat,play,false);
  }
  // 队友的牌是否「稳拿圈」：对手确定压不过队友，圈权必留在队友。fair 同上。
  function mateTrickSafe(G, seat, opps, mustBeat, fair){
    if(!fair && hasFullInfo(G,seat)) return !opps.some(o=>capCanBeatSeat(G,o,mustBeat));
    return !poolCanBeat(G,seat,mustBeat);
  }

  // 跟牌：能压则压，但绝不炸队友、不浪费王
  // fair=true：公平档调用（池推理，不看对手手牌）
  function chooseFollow(G, seat, mustBeat, cands, fair){
    const S=G.seats[seat], hand=S.hand;
    const jokers=handJokers(hand);
    const team = fair ? knownMates(G,seat) : TS.teamOf(G,seat);
    const lastIsTeammate = G.lastSeat>=0 && team.includes(G.lastSeat);
    const beats=cands.filter(it=>TS.canBeat(mustBeat,it.play));

    // A) 队友刚出的牌：
    //    A0. 我整手跑完 → 直接出（任何情况跑牌优先）
    //    A1. 队友稳拿圈（他家确定压不过队友）→ 不干预（让队友控场/带风）
    //    A2. 分层顺牌（前提：圈不安全，对手可能截走）：
    //        候选 = 能压队友的非炸、不费王、不拆炸（与压对手的成本口径一致）
    //        层1 小牌+确定接得住 → 无条件顺：零成本换先手（下次领出甩小牌）
    //        层2 确定接得住（可能是大牌）→ 有分(≥5)/对手近跑/自己近跑才值得花
    //        层3 小牌但可能被压 → 有分/对手近跑才顺（半诈：对手要么让圈、
    //             要么被迫用更大的牌来接——牌值交换我方不吃亏）
    //        不炸队友、不费王、不拆炸
    //    其余 → 过（没有值得付出的顺牌，保留牌力）
    if(lastIsTeammate){
      const run=beats.filter(it=>it.cards.length===hand.length);
      const r0=pickBest(run);
      if(r0) return {cards:r0.cards, play:r0.play};
      // A1 队友稳拿圈（对手含炸都压不过）→ 不干预（让队友控场/带风）
      const opps=activeExcept(G,seat).filter(i=>!team.includes(i));
      if(!opps.length || mateTrickSafe(G,seat,opps,mustBeat,fair)) return null;
      // A2 分层顺牌（基准验证：t1 中性、t3 小牌半诈顺 +0.12；t2 大牌负收益弃用）
      const pts=G.trickPoints;
      const nearOut=opps.some(i=>handLenOf(G.seats[i])<=3);
      const cand=beats.filter(it=>!TS.isBomb(it.play)&&wildsOf(it)===0
        &&breakPenalty(it.cards,hand)<6);
      if(cand.length){
        const isCheap=p=>(p.type==='single'&&p.val<=8)||(p.type==='pair'&&p.val<=7)
          ||(p.type==='triple'&&p.val<=7); // 单≤J / 对、三条≤10
        const covered=cand.filter(it=>canCover(G,seat,opps,it.play,fair));
        const t1=covered.filter(it=>isCheap(it.play));
        if(SMOOTH.t1 && t1.length){ const m=minimalBeat(t1,null); if(m) return {cards:m.cards, play:m.play}; }
        if(SMOOTH.t2 && (pts>=5||nearOut||hand.length<=4)){
          if(covered.length){ const m=minimalBeat(covered,null); if(m) return {cards:m.cards, play:m.play}; }
        }
        if(SMOOTH.t3 && (!SMOOTH.t3gate || pts>=5||nearOut)){
          const cheap=cand.filter(it=>isCheap(it.play));
          if(cheap.length){ const m=minimalBeat(cheap,null); if(m) return {cards:m.cards, play:m.play}; }
        }
      }
      return null;
    }
    if(beats.length===0) return null;

    // B) 自己能一手跑完：直接出（少耗王优先）
    const goOut=beats.filter(it=>it.cards.length===hand.length);
    const g0=pickBest(goOut);
    if(g0) return {cards:g0.cards, play:g0.play};

    // C) 自己也快跑完（剩≤2）：大甩清仓（近跑窗同步放宽到 ≤8）
    if(hand.length<=8){
      const near=beats.filter(it=>hand.length-it.cards.length<=2);
      const n0=pickBest(near);
      if(n0) return {cards:n0.cards, play:n0.play};
    }

    // —— 统一 EV 评估（对手持圈）——
    // 每个选项（含「过」）折算期望番数，取最大者。硬规则只留安全底线：
    // 不炸队友、不费王压（王留王炸/滚笼），其余全交给 EV。
    // 队友持圈已在上面 lastIsTeammate 分支处理并 return，此处必为对手持圈。
    const team2 = fair ? knownMates(G,seat) : TS.teamOf(G,seat);
    const opps=activeExcept(G,seat).filter(i=>!team2.includes(i));
    const fairMode=!!fair;
    // —— 对手持圈：普通跟牌优先，炸弹只在必要时用 ——
    // D/E 顺序修复（用户实测两个 bug）：
    //   bug1「有牌不压」：旧 E 的 breakPenalty<6 过滤把「拆炸弹组跟牌」全禁了
    //       （手里 9999 时 99 算拆炸被滤掉）→ 唯一压法被滤光就干过。
    //       修法：先选不拆组的普通压法；没有则允许拆组（拆组<拆炸优先级）。
    //   bug2「能管上却用炸」：旧 D（对手近跑用炸拦）排在 E 之前 → 有普通
    //       压法也先上炸。修法：D 降级为 E 之后的兜底（没有普通压法才炸）。
    const oppHand = G.lastSeat>=0 ? G.seats[G.lastSeat].hand.length : 999;
    // E1) 普通跟：最小能压的普通牌（不费王、优先不拆组；拆组可接受）
    const normStrict=beats.filter(it=>!TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers)
      && breakPenalty(it.cards,hand)<6);
    const normLoose=beats.filter(it=>!TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
    const n0=pickBest(normStrict.length?normStrict:normLoose, hand, true);
    if(n0) return {cards:n0.cards, play:n0.play};

    // F) 对方上炸：必须回炸，用最小能压的炸（优先真实炸）
    if(TS.isBomb(mustBeat)){
      const bombs=beats.filter(it=>TS.isBomb(it.play));
      const b0=pickBest(bombs);
      if(b0) return {cards:b0.cards, play:b0.play};
      return null;
    }

    // D) 对手马上要跑完（手≤2）且没有普通压法：用炸拦（优先小炸、不浪费王）
    if(oppHand<=2){
      const stop=beats.filter(it=>TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
      const s0=pickBest(stop);
      if(s0) return {cards:s0.cards, play:s0.play};
    }

    // G) 对方普通大牌，只能靠炸/费王去压：手牌少快跑时才舍得用
    if(hand.length<=6){
      const press=beats.filter(it=>TS.isBomb(it.play)&&!wildWaste(it.play,wildsOf(it),jokers));
      const p0=pickBest(press);
      if(p0) return {cards:p0.cards, play:p0.play};
    }
    return null;
  }

  /* ---------- 甲级 AI（全信息 oracle）----------
   * 仅在能看见真实手牌的环境生效（服务端 AI 补位 / Node 自对弈）；
   * 客户端「AI出牌」拿到的是脱敏快照（他家 hand=[]）→ 自动退回上面的启发式。
   * 核心思路（顶级棋牌 AI 的通行做法：信息 + 计划 + 经济）：
   *   1) 手牌拆组 + 全场可压判定：全部组不可压 = 必胜计划，按组甩完
   *   2) 队友存在必胜计划 → 送权（只出「队友能接、对手压不了」的小牌）
   *   3) 对手近跑（≤3张）/ 存在必胜计划 → 抢权拦截（不可压优先，不惜动炸）
   *   4) 分牌经济：5/10/K 桌面分数驱动跟牌接管；赢方清分可逼输方 0 分翻倍
   *   5) 炸弹经济：引擎规则「打炸未跑完番数归对方」→ 无局势收益绝不轻启炸 */
  function hasFullInfo(G, seat){
    for(let i=0;i<4;i++){
      if(i===seat) continue;
      const s=G.seats[i]; if(!s) return false;
      if(s.out) continue;
      if(!Array.isArray(s.hand)||s.hand.length===0) return false; // mask 快照他家手牌为空
    }
    return true;
  }
  // seat 在当前公开信息下「能确定的队友座位」（不含自己，可能为空）。
  // 明鸡未公开(revealed=false)前，只有 partner 本人知道自己对家是 landlord；
  // 其余座位（含 landlord）都不确定队友是谁 —— 公平档据此禁用配合偷看。
  function knownMates(G, seat){
    if(G.mode==='hard') return seat===G.hardSeat ? [] : [0,1,2,3].filter(i=>i!==G.hardSeat && i!==seat);
    if(G.revealed || G.ended) return TS.teamOf(G, seat).filter(i=>i!==seat);
    if(seat===G.partner) return [G.landlord];
    return [];
  }
  function ptsOf(cards){ let p=0; for(const c of cards) p+=TS.pointOf(c); return p; }
  function sameCards(a,b){
    if(a.length!==b.length) return false;
    const ids=new Set(a.map(c=>c.id));
    for(const c of b) if(!ids.has(c.id)) return false;
    return true;
  }
  const activeExcept=(G,i)=>{ const r=[]; for(let x=0;x<4;x++) if(x!==i&&!G.seats[x].out) r.push(x); return r; };

  /* —— 能力索引 seatCap：某家手牌「能否压过 P」的从宽判定 ——
   * 从宽 = 只会高估不会低估（高估只是少判「不可压」，方向安全）：
   * 王可同时投到每一门取最大；同番细节比较一律视为可压。 */
  function seatCap(hand){
    const cnt=new Array(TS.RANKS.length).fill(0); let wilds=0, maxRank=-1;
    for(const c of hand){ if(c.j) wilds++; else { cnt[c.r]++; if(c.r>maxRank) maxRank=c.r; } }
    const bestOf=n=>{ let m=-1;
      for(let r=0;r<TS.RANKS.length;r++){ if(cnt[r]>0 && cnt[r]+wilds>=n) m=r; }
      return m; };
    const cap={cnt,wilds,
      maxSingle:maxRank,          // 王单出 val 最低，不参与压制
      maxPair:bestOf(2), maxTriple:bestOf(3),
      chain:(k,s)=>{ // 连对/飞机可行性（不含 2；王补缺；须有真牌）
        for(let st=0;st+k-1<=11;st++){
          let need=0,ok=true;
          for(let i=0;i<k;i++){ const r=st+i; if(cnt[r]>s){ok=false;break;} need+=s-cnt[r]; }
          if(ok && need<=wilds && need<k*s) return true; // 全王窗口不算（那是纯王牌型）
        }
        return false; }};
    let fanMax=-1;
    for(let r=0;r<TS.RANKS.length;r++){
      if(cnt[r]<1) continue;
      const n=cnt[r]+wilds;
      if(n>=4){ const f=(n<=6)?0:Math.pow(2,n-7)*(wilds>0?1:2); if(f>fanMax) fanMax=f; }
    }
    if(wilds>=4){ cap.kingBomb=true; const f=2*wilds-4; if(f>fanMax) fanMax=f; }
    const p5=cnt[2]>0,p10=cnt[7]>0,pK=cnt[10]>0;
    cap.fiftyK = (p5&&p10&&pK)||(p5&&p10&&wilds>=1)||(p5&&pK&&wilds>=1)||(p10&&pK&&wilds>=1)
      ||(p5&&wilds>=2)||(p10&&wilds>=2)||(pK&&wilds>=2);
    for(let s=4;s<=8;s++) for(let k=2;k<=6;k++){
      for(let st=0;st<TS.RANKS.length;st++){
        let need=0,ok=true,anyReal=false;
        for(let i=0;i<k;i++){ const r=(st+i)%TS.RANKS.length; if(cnt[r]>s){ok=false;break;} need+=s-cnt[r]; if(cnt[r]>0)anyReal=true; }
        if(!ok||!anyReal||need>wilds) continue;
        cap.rollcage=true;
        const f=(need>0?1:2)*Math.pow(2,(s-4)+(k-2));
        if(f>fanMax) fanMax=f;
      }
    }
    const sum5tk=cnt[2]+cnt[7]+cnt[10], mx=Math.max(cnt[2],cnt[7],cnt[10]);
    for(let t=4;t*3<=sum5tk+wilds;t++){
      if(t<mx) continue;
      if(3*t-sum5tk<=wilds){ cap.fiftyCage=true; const f=(3*t-sum5tk>0?2:4)*Math.pow(2,t-4); if(f>fanMax) fanMax=f; }
    }
    cap.fanMax=fanMax;
    cap.maxBombSize=-1; cap.maxBombRank=-1;
    for(let r=0;r<TS.RANKS.length;r++){
      if(cnt[r]>=1){ const n=cnt[r]+wilds; if(n>=4){ if(n>cap.maxBombSize) cap.maxBombSize=n; if(r>cap.maxBombRank) cap.maxBombRank=r; } }
    }
    return cap;
  }
  function capCanBeat(cap,P,budget,allowBomb){
    if(!cap) return false;
    if(allowBomb==null) allowBomb=true;
    const inf=budget==null;
    const can=n=>inf||n<=budget; // 该对手手数是否够组成压法
    const anyBomb=allowBomb&&((can(4)&&cap.fanMax>=0)||(can(3)&&cap.fiftyK));
    const tb=TS.bombTier(P);
    if(tb<0){ // 普通牌型：同型更高（须手数够组）或任意炸（须手数≥4）
      if(P.type==='single') return (can(1)&&cap.maxSingle>P.val)||anyBomb;
      if(P.type==='pair') return (can(2)&&cap.maxPair>P.val)||anyBomb;
      if(P.type==='triple') return (can(3)&&cap.maxTriple>P.val)||anyBomb;
      if(P.type==='seqPair') return (can(P.len*2)&&cap.chain(P.len,2))||anyBomb;
      if(P.type==='airplane') return (can(P.len*3)&&cap.chain(P.len,3))||anyBomb;
      return anyBomb;
    }
    if(tb===0) return (can(3)&&cap.fiftyK)||anyBomb; // 五十K：另一副五十K或更大炸
    if(tb===1){
      if(can(P.size+1)&&cap.maxBombSize>P.size) return true;
      if(can(P.size)&&cap.maxBombRank>P.rank) return true;
      return can(4)&&(cap.kingBomb||cap.fanMax>0||cap.rollcage||cap.fiftyCage);
    }
    if(can(4)&&(cap.fanMax>P.fan||cap.kingBomb)) return true;
    if(can(8)&&cap.rollcage) return true;
    if(can(12)&&cap.fiftyCage) return true;
    if(cap.fanMax===P.fan&&can(4)) return true; // 同番细节从宽
    return false;
  }
  /* 每局缓存各座位当前手牌的能力索引（手牌变化时按签名失效） */
  const _oc=new WeakMap();
  function ocOf(G){ let c=_oc.get(G); if(!c){ c={seat:new Map()}; _oc.set(G,c); } return c; }
  function capCanBeatSeat(G,i,P,allowBomb){
    const s=G.seats[i]; if(!s||s.out) return false;
    let sig=''; for(const c of s.hand) sig+=c.id+',';
    const box=ocOf(G); let e=box.seat.get(i);
    if(!e||e.sig!==sig){ e={sig,cap:seatCap(s.hand)}; box.seat.set(i,e); }
    return capCanBeat(e.cap,P,null,allowBomb);
  }

  /* —— 手牌拆组：滚笼→同点炸→软炸→五十K→飞机→连对→三条→对/单（王尽量整组留用）—— */
  function decompose(hand, cfg){
    const cnt=new Array(TS.RANKS.length).fill(0);
    const byRank=[]; for(let i=0;i<TS.RANKS.length;i++) byRank.push([]);
    const jokers=[];
    for(const c of hand){ if(c.j) jokers.push(c); else { cnt[c.r]++; byRank[c.r].push(c); } }
    const groups=[];
    const addGroup=(cards)=>{
      const p=TS.analyzePlay(cards,cfg); if(!p) return false;
      groups.push({cards:cards.slice(),play:p});
      const ids=new Set(cards.map(c=>c.id));
      for(let i=0;i<TS.RANKS.length;i++){
        if(byRank[i].some(c=>ids.has(c.id))){ byRank[i]=byRank[i].filter(c=>!ids.has(c.id)); cnt[i]=byRank[i].length; }
      }
      for(let i=jokers.length-1;i>=0;i--) if(ids.has(jokers[i].id)) jokers.splice(i,1);
      return true;
    };
    if(jokers.length>=4) addGroup(jokers.slice()); // 王炸
    for(let again=true; again; ){
      again=false;
      let best=null,bestFan=-1; // 滚笼：可行最大番
      for(let s=4;s<=8;s++) for(let k=2;k<=6;k++){
        for(let st=0;st<TS.RANKS.length;st++){
          let need=0,ok=true,anyReal=false;
          for(let i=0;i<k;i++){ const r=(st+i)%TS.RANKS.length; if(cnt[r]>s){ok=false;break;} need+=s-cnt[r]; if(cnt[r]>0)anyReal=true; }
          if(!ok||!anyReal||need>jokers.length) continue;
          const f=(need>0?1:2)*Math.pow(2,(s-4)+(k-2));
          if(f>bestFan){ bestFan=f; best={s,k,st,need}; }
        }
      }
      if(best){
        const cs=[];
        for(let i=0;i<best.k;i++){ const r=(best.st+i)%TS.RANKS.length; for(let x=0;x<Math.min(cnt[r],best.s);x++) cs.push(byRank[r][x]); }
        for(let i=0;i<best.need;i++) cs.push(jokers[i]);
        if(addGroup(cs)){ again=true; continue; }
      }
      let br=-1; // 同点炸（纯，先提小点数）
      for(let r=0;r<TS.RANKS.length;r++) if(cnt[r]>=4){ br=r; break; }
      if(br>=0 && addGroup(byRank[br].slice())){ again=true; continue; }
      if(jokers.length>0 && jokers.length<4){ // 软炸：3 真牌 + 1 王（王不足王炸才肯花）
        let sr=-1; for(let r=0;r<TS.RANKS.length;r++) if(cnt[r]===3){ sr=r; break; }
        if(sr>=0){ const cs=byRank[sr].slice(); cs.push(jokers[0]); if(addGroup(cs)){ again=true; continue; } }
      }
    }
    if(cnt[2]>0&&cnt[7]>0&&cnt[10]>0) addGroup([byRank[2][0],byRank[7][0],byRank[10][0]]); // 纯五十K
    for(let k=6;k>=2;k--) for(let st=0;st+k-1<=11;st++){ // 飞机（纯）
      let ok=true; for(let i=0;i<k;i++) if(cnt[st+i]!==3){ ok=false; break; }
      if(ok){ let cs=[]; for(let i=0;i<k;i++) cs=cs.concat(byRank[st+i]); addGroup(cs); break; }
    }
    for(let k=6;k>=2;k--) for(let st=0;st+k-1<=11;st++){ // 连对（纯）
      let ok=true; for(let i=0;i<k;i++) if(cnt[st+i]<2){ ok=false; break; }
      if(ok){ let cs=[]; for(let i=0;i<k;i++) cs=cs.concat(byRank[st+i].slice(0,2)); addGroup(cs); break; }
    }
    for(let r=0;r<TS.RANKS.length;r++) if(cnt[r]===3) addGroup(byRank[r].slice());
    for(let r=0;r<TS.RANKS.length;r++) if(cnt[r]>=2) addGroup(byRank[r].slice(0,2));
    for(let r=0;r<TS.RANKS.length;r++) while(cnt[r]>0) addGroup([byRank[r][0]]);
    for(const j of jokers.slice()) addGroup([j]);
    return {groups};
  }

  /* —— 计划判定：全组不可压 = 必胜；部分组不可压 = 保护组（别拆） —— */
  function planOf(G,seat,against){
    const s=G.seats[seat];
    if(!s||s.out||!s.hand.length) return {groups:null,unbeatIds:new Set()};
    const d=decompose(s.hand,G.cfg);
    if(!d.groups.length) return {groups:null,unbeatIds:new Set()};
    const unbeatIds=new Set(); let all=true;
    for(const g of d.groups){
      let u=true;
      for(const o of against){ if(capCanBeatSeat(G,o,g.play)){ u=false; break; } }
      if(u){ for(const c of g.cards) unbeatIds.add(c.id); } else all=false;
    }
    return {groups: all?d.groups:null, unbeatIds};
  }
  const fwOf=(G,seat,against)=>planOf(G,seat,against).groups;

  function minimalBeat(list, protectIds){
    if(!list||!list.length) return null;
    let pool=list;
    if(protectIds){
      pool=list.filter(it=>!it.cards.some(c=>protectIds.has(c.id)));
      if(!pool.length) return null;
    }
    pool=pool.slice();
    pool.sort((a,b)=>{
      const ba=TS.isBomb(a.play)?1:0, bb=TS.isBomb(b.play)?1:0;
      if(ba!==bb) return ba-bb;                       // 非炸优先
      const wa=wildsOf(a), wb=wildsOf(b);
      if(wa!==wb) return wa-wb;                       // 少费王
      return playStrength(a.play)-playStrength(b.play); // 低强度
    });
    return pool[0];
  }

  /* 跟牌分牌层级：≥20 分最小压接管；≥10 分最小压（可被反压则升为最小「稳收」）；
   * ≥5 分只做零费稳收；<5 分交回启发式。护组牌一律不拆。 */
  function captureTier(G,beats,pts,protect,others){
    const nonBomb=beats.filter(it=>!TS.isBomb(it.play)&&!it.cards.some(c=>protect.has(c.id)));
    if(!nonBomb.length) return null;
    const unbeaten=it=>!others.some(o=>capCanBeatSeat(G,o,it.play));
    if(pts>=20) return minimalBeat(nonBomb,null);
    if(pts>=10){
      const m=minimalBeat(nonBomb,null);
      if(m){
        if(unbeaten(m)) return m;
        const us=nonBomb.filter(unbeaten);
        if(us.length) return minimalBeat(us,null);
        return m;
      }
    }
    if(pts>=5){
      const us=nonBomb.filter(it=>unbeaten(it)&&wildsOf(it)===0);
      if(us.length) return minimalBeat(us,null);
    }
    return null;
  }

  /* —— 领出（全信息）—— */
  /* ---------- 公平 AI（高手档）：记牌 + 未见牌池最坏推理 ----------
   * 不看他人手牌。信息源：自己手牌 + 已出牌历史 G.played + 各家手数（公开）。
   * 推理口径：把「所有未见牌」当作对手可能持有的一切，做最坏情况判定——
   *   池里都凑不出能压的牌 = 确定不可压（保真）；池里凑得出 = 视为可能被压（保守）。
   * 战术骨架与神级 oracle 同源（必胜计划 / 送权 / 拦截 / 分牌层级 / 炸弹经济），
   * 只把「对手实际手牌能力」降级为「未见牌池能力」。确定性、零方差。 */
  function unseenPool(G, seat){
    const deck=TS.buildDeck(G.cfg.kings||8);
    const seen=new Set();
    for(const c of G.seats[seat].hand) seen.add(c.id);
    if(G.played) for(const h of G.played) for(const id of h.cards) seen.add(id);
    return deck.filter(c=>!seen.has(c.id));
  }
  const _fc=new WeakMap();
  function poolCapOf(G, seat){
    if(!G.played) return null;
    let c=_fc.get(G);
    if(!c){ c={}; _fc.set(G,c); }
    const n=G.played.length;
    if(c.seat===seat && c.n===n && c.cap) return c.cap;
    const cap=seatCap(unseenPool(G,seat));
    c.seat=seat; c.n=n; c.cap=cap;
    return cap;
  }
  // 任何对手（以未见牌池计）是否可能压过 P。分摊预算：单家手数不足的牌型压不了
  //（池里有王炸但每家手数都 <4 时，王炸威胁不存在）——这是记牌推理的关键收紧
  function poolCanBeat(G, seat, P, allowBomb){
    const cap=poolCapOf(G,seat);
    if(!cap) return true; // 信息不足按可压处理（保守）
    let maxHand=0;
    for(let i=0;i<4;i++){ if(i!==seat&&!G.seats[i].out) maxHand=Math.max(maxHand,handLenOf(G.seats[i])); }
    return capCanBeat(cap,P,maxHand,allowBomb);
  }
  function poolPlanOf(G, seat){
    // 与 planOf 同构：对手能力换成「未见牌池」——计划组全不可压 = 确定必胜计划
    const s=G.seats[seat];
    if(!s||s.out||!s.hand.length) return {groups:null,unbeatIds:new Set()};
    const d=decompose(s.hand,G.cfg);
    if(!d.groups.length) return {groups:null,unbeatIds:new Set()};
    const unbeatIds=new Set(); let all=true;
    for(const g of d.groups){
      if(!poolCanBeat(G,seat,g.play)){ all=false; continue; }
      for(const c of g.cards) unbeatIds.add(c.id);
    }
    return {groups: all?d.groups:null, unbeatIds};
  }

  function fairLead(G,seat,cands){
    const hand=G.seats[seat].hand;
    const whole=TS.analyzePlay(hand,G.cfg);
    if(whole) return {cards:hand.slice(),play:whole};
    // 主体：启发式领出；增强：甩牌会被池内牌压 → 换等张数「确定不可压」的
    //（残局计划甩牌经基准反复验证为负收益：拆组甩大组破坏既有牌型协作，弃用）
    const base=chooseLead(G,seat,cands,true);
    if(base&&!TS.isBomb(base.play)&&base.cards.length>=2&&poolCanBeat(G,seat,base.play)){
      const alt=cands.filter(it=>!TS.isBomb(it.play)&&it.cards.length===base.cards.length
        &&!poolCanBeat(G,seat,it.play));
      if(alt.length){
        alt.sort((a,b)=>playStrength(a.play)-playStrength(b.play));
        return {cards:alt[0].cards,play:alt[0].play};
      }
    }
    return base;
  }
  function fairFollow(G,seat,mustBeat,cands){
    const hand=G.seats[seat].hand;
    const beats=cands;
    if(!beats.length) return null;
    const goOut=beats.filter(it=>it.cards.length===hand.length);
    if(goOut.length){ const g0=pickBest(goOut); return {cards:g0.cards,play:g0.play}; }
    const holder=G.lastSeat;
    const holderMate=holder!==seat&&knownMates(G,seat).includes(holder);
    const pts=G.trickPoints;
    const plan=poolPlanOf(G,seat);
    // 增强：大分圈（≥15）「确定收」——最小压制且池内无人能接（基准唯一正收益项）
    if(!holderMate && pts>=15){
      const nonBomb=beats.filter(it=>!TS.isBomb(it.play)&&!it.cards.some(c=>plan.unbeatIds.has(c.id)));
      const sure=nonBomb.filter(it=>!poolCanBeat(G,seat,it.play));
      const pick=sure.length?sure:nonBomb;
      const m=minimalBeat(pick.length?pick:nonBomb,null);
      if(m) return {cards:m.cards,play:m.play};
    }
    return chooseFollow(G,seat,mustBeat,cands,true);
  }
  function fairChoose(G,seat){
    const S=G.seats[seat], mustBeat=G.lastPlay;
    const cands=genCandidates(S.hand, mustBeat||null, G.cfg);
    if(!cands.length) return null;
    if(!G.played) return mustBeat?chooseFollow(G,seat,mustBeat,cands,true):chooseLead(G,seat,cands,true);
    return mustBeat?fairFollow(G,seat,mustBeat,cands):fairLead(G,seat,cands);
  }

  /* —— 神级档（god）：fair 的已验证增强 + 真实信息 ——
   * 与 fairLead/fairFollow 完全同构，仅把「池推理 poolCanBeat」换成
   * 「对手真实手牌 capCanBeatSeat」（信息严格更准）。
   * 其余全信息增强（抢权/送权/计划）经 god-vs-fair 基准证伪，不启用。 */
  function godLead(G,seat,cands){
    const hand=G.seats[seat].hand;
    const whole=TS.analyzePlay(hand,G.cfg);
    if(whole) return {cards:hand.slice(),play:whole};
    const others=activeExcept(G,seat);
    // 全信息专属（原理保证安全）：所有组都真实不可压 → 按组甩 = 永不失牌权 = 保证一游。
    // fair 做不到（池推理保守，无法确认「全部不可压」）；此前负收益的是池推理假必胜，
    // 真实信息无假阳性。甩最大组优先（组数固定，次序不影响必胜，先清多张）。
    const fw=fwOf(G,seat,others);
    if(fw && fw.length>=1){
      fw.sort((a,b)=>b.cards.length-a.cards.length||playStrength(b.play)-playStrength(a.play));
      return {cards:fw[0].cards,play:fw[0].play};
    }
    const base=chooseLead(G,seat,cands,false);
    if(base&&!TS.isBomb(base.play)&&base.cards.length>=2&&others.some(o=>capCanBeatSeat(G,o,base.play))){
      const alt=cands.filter(it=>!TS.isBomb(it.play)&&it.cards.length===base.cards.length
        &&!others.some(o=>capCanBeatSeat(G,o,it.play)));
      if(alt.length){
        alt.sort((a,b)=>playStrength(a.play)-playStrength(b.play));
        return {cards:alt[0].cards,play:alt[0].play};
      }
    }
    return base;
  }
  function godFollow(G,seat,mustBeat,cands){
    const hand=G.seats[seat].hand;
    const team=TS.teamOf(G,seat);
    const opps=[0,1,2,3].filter(i=>!team.includes(i)&&!G.seats[i].out);
    const others=activeExcept(G,seat);
    const beats=cands;
    if(!beats.length) return null;
    const goOut=beats.filter(it=>it.cards.length===hand.length);
    if(goOut.length){ const g0=pickBest(goOut); return {cards:g0.cards,play:g0.play}; }
    const holder=G.lastSeat;
    const holderMate=holder!==seat&&TS.teamOf(G,holder).includes(seat);
    const pts=G.trickPoints;
    const plan=planOf(G,seat,others);
    if(!holderMate && pts>=15){
      const nonBomb=beats.filter(it=>!TS.isBomb(it.play)&&!it.cards.some(c=>plan.unbeatIds.has(c.id)));
      const sure=nonBomb.filter(it=>!others.some(o=>capCanBeatSeat(G,o,it.play)));
      const pick=sure.length?sure:nonBomb;
      const m=minimalBeat(pick.length?pick:nonBomb,null);
      if(m) return {cards:m.cards,play:m.play};
    }
    return chooseFollow(G,seat,mustBeat,cands);
  }

  function aiChoose(G, seat, opts){
    opts=opts||{};
    const S=G.seats[seat];
    const mustBeat=G.lastPlay;
    if(S.out||G.ended) return null;
    if(opts.level==='god' && hasFullInfo(G,seat)){ // 神级：全信息（fair 架构 + 真实信息）
      const cands=genCandidates(S.hand, mustBeat||null, G.cfg);
      if(cands.length===0) return null;
      return mustBeat ? godFollow(G,seat,mustBeat,cands) : godLead(G,seat,cands);
    }
    if(opts.level==='fair'){ // 高手：公平记牌（不看他人手牌）
      return fairChoose(G,seat);
    }
    // 默认：有全信息就用 god（Node 自对弈/服务端补位），否则启发式（客户端脱敏快照）
    if(hasFullInfo(G,seat)){
      const cands=genCandidates(S.hand, mustBeat||null, G.cfg);
      if(cands.length===0) return null;
      return mustBeat ? godFollow(G,seat,mustBeat,cands) : godLead(G,seat,cands);
    }
    const cands=genCandidates(S.hand, mustBeat||null, G.cfg);
    if(cands.length===0) return null; // 无牌可出（过）
    if(!mustBeat) return chooseLead(G,seat,cands,true);
    return chooseFollow(G,seat,mustBeat,cands,true); // 脱敏快照 partner=-1，必须走 knownMates 而非 teamOf（否则对家误判成队友、该压不压）
  }

  /* ---------- 模拟一局 ---------- */
  function runSim(seed, rounds){
    const G=TS.newGame(seed);
    let guard=0, n=0;
    const results=[];
    while(!G.ended && guard++<2000){
      // 确认轮：庄家小概率硬牌，其余一律「不明独」——不处理则 turn 会停在庄家转不动、模拟空转
      if(G.confirming){
        if(n===0 && G.mode==='2v2' && G.turn===G.landlord && G.rnd()<(rounds>0?0.12:0)){
          if(TS.declareHard(G, G.turn)) continue; // 硬牌成立（确认轮已结束）
        }
        TS.confirmAdvance(G, G.turn);
        continue;
      }
      const seat=G.turn;
      if(G.seats[seat].out){ TS.advanceTurn(G); continue; }
      const ch=aiChoose(G,seat);
      if(ch===null){ TS.handlePass(G,seat); }
      else { const r=TS.doPlay(G,seat,ch.cards); if(r&&r.ok){} }
      n++;
    }
    if(G.ended){ const s=TS.settleRound(G); results.push({G,s}); }
    return results;
  }

  const TSAI={ genCandidates, curateCandidates, playStrength, breakPenalty, aiChoose, runSim,
    seatCap, capCanBeat, decompose, planOf, hasFullInfo, knownMates,
    poolCanBeat, poolPlanOf, mateTrickSafe, canCover, SMOOTH };
  if(typeof module!=='undefined'&&module.exports) module.exports=TSAI;
  if(global) global.TSAI=TSAI;
})(typeof window!=='undefined'?window:globalThis);