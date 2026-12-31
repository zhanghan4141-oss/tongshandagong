/* 验证 MC 修复：队友出的牌不炸、不用大牌压，只「整手跑完」或「过」 */
const TS = require('../js/engine.js');
const MC = require('../js/mc.js');
const mk = r => ({ id: Math.random()*1e9, r: TS.RANK_OF[r], s: 0, j: false });
const mkj = () => ({ id: Math.random()*1e9, r: -1, s: -1, j: true });
let pass=0, fail=0;
const T=(n,c,d)=>{ if(c){pass++;console.log('PASS '+n);} else {fail++;console.log('FAIL '+n+(d!==undefined?' => '+JSON.stringify(d):''));} };

function build(hand, leadPlay, lastSeat){
  const G = TS.newGame(1);
  G.mode='2v2'; G.landlord=0; G.partner=1; // seat2 与 seat3 一队
  G.turn=2; G.lastSeat=lastSeat; G.lastPlay=leadPlay; G.ended=false; G.confirming=false;
  G.seats[2].hand=hand;
  if(leadPlay) G.passes=0;
  return G;
}

/* A) 队友出单9，我(seat2)有王炸+杂牌（8张，整手不能跑完）→ 不炸队友（过 或 非炸） */
{
  const hand=[mkj(),mkj(),mkj(),mkj(),mk('K'),mk('9'),mk('8'),mk('7')];
  const G=build(hand, {type:'single',val:TS.RANK_OF['9']}, 3);
  const ch=MC.mcChoose(G, 2, {samples:16, topK:10});
  T('队友出单9 有王炸也不炸（过或非炸）', !ch || !TS.isBomb(ch.play), {r: ch ? ch.play.type : '过'});
}

/* B) 队友出单9，我整手8张滚笼能跑完 → 整手跑完 */
{
  const hand=[mk('3'),mk('3'),mk('3'),mk('3'),mk('4'),mk('4'),mk('4'),mk('4')];
  const G=build(hand, {type:'single',val:TS.RANK_OF['9']}, 3);
  const ch=MC.mcChoose(G, 2, {samples:16, topK:10});
  T('队友出单9 整手滚笼 → 整手跑完', !!ch && ch.cards.length===hand.length, {r: ch ? ch.play.type+'x'+ch.cards.length : '过'});
}

/* C) 队友出单9，我有大牌单K能压 → 不用大牌压队友（过，除非整手跑完） */
{
  const hand=[mk('K'),mk('9'),mk('8'),mk('7'),mk('6'),mk('5'),mk('4'),mk('3')];
  const G=build(hand, {type:'single',val:TS.RANK_OF['9']}, 3);
  const ch=MC.mcChoose(G, 2, {samples:16, topK:10});
  T('队友出单9 有大牌单K也不用大牌压（过）', !ch, {r: ch ? ch.play.type+' val='+ch.play.val : '过'});
}

/* D) 对手出对K，我有对A → 正常压对手（确认「对手」分支未被误伤） */
{
  const hand=[mk('A'),mk('A'),mk('8'),mk('7'),mk('6'),mk('5'),mk('4'),mk('3')];
  const G=build(hand, {type:'pair',val:TS.RANK_OF['K']}, 1);
  const ch=MC.mcChoose(G, 2, {samples:16, topK:10});
  T('对手出对K 有对A → 正常压（保留进攻）', !!ch && ch.play.type==='pair', {r: ch ? ch.play.type : '过'});
}

/* E) 队友出单5，我有单6/单8能确定顺（对手压不过）→ 顺队友（修复「有牌不顺」） */
{
  const hand=[mk('8'),mk('6'),mk('6'),mk('3'),mk('4')];
  const G=build(hand, {type:'single',val:TS.RANK_OF['5']}, 3);
  G.seats[0].hand=[mk('7'),mk('6'),mk('5'),mk('4')]; // 单7能压队友单5（圈不安全），但压不过我的单8
  G.seats[1].hand=[mk('7'),mk('6'),mk('5'),mk('4')];
  const ch=MC.mcChoose(G, 2, {samples:16, topK:10});
  T('队友出单5 有单6能顺 → 顺队友（不干过）', !!ch && !TS.isBomb(ch.play) && ch.cards.length < hand.length, {r: ch ? ch.play.type+' val='+ch.play.val : '过'});
}

console.log(`\n结果：${pass} 通过, ${fail} 失败`);
process.exit(fail?1:0);
