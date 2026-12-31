/* 验证 MC 领出短路：组合优先甩牌、不拆炸、全散牌出最小牌 */
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');
const mk = r => ({ id: Math.random()*1e9, r: TS.RANK_OF[r], s: 0, j: false });
let pass=0, fail=0;
const T=(n,c,d)=>{ if(c){pass++;console.log('PASS '+n);} else {fail++;console.log('FAIL '+n+(d!==undefined?' => '+JSON.stringify(d):''));} };

function leadG(hand){
  const G = TS.newGame(1);
  G.mode='2v2'; G.landlord=0; G.partner=1;
  G.turn=2; G.lastSeat=-1; G.lastPlay=null; G.ended=false; G.confirming=false;
  G.seats[2].hand=hand;
  return G;
}

/* A) 有连对 + 散牌 → 甩连对（组合优先，不先出零牌） */
{
  const hand=[mk('3'),mk('3'),mk('4'),mk('4'),mk('6'),mk('7'),mk('8')];
  const ch=MC.mcChoose(leadG(hand), 2, {samples:16, topK:10});
  T('领出有连对 → 甩连对（组合优先）', !!ch && ch.play.type==='seqPair', {r: ch && ch.play.type});
}

/* B) 有 3333 炸 + 散牌 → 不拆炸出单3，出整炸 */
{
  const hand=[mk('3'),mk('3'),mk('3'),mk('3'),mk('6'),mk('7'),mk('8'),mk('9')];
  const ch=MC.mcChoose(leadG(hand), 2, {samples:16, topK:10});
  T('领出有3333炸 → 不拆炸（出整炸）', !!ch && ch.play.type==='bomb' && ch.cards.length===4, {r: ch && ch.play.type+'x'+ch.cards.length});
}

/* C) 全散牌 → 出最小单张（无组合可甩，合理） */
{
  const hand=[mk('3'),mk('6'),mk('7'),mk('8'),mk('9'),mk('J'),mk('K')];
  const ch=MC.mcChoose(leadG(hand), 2, {samples:16, topK:10});
  T('领出全散牌 → 最小单张', !!ch && ch.play.type==='single', {r: ch && ch.play.type});
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail?1:0);
