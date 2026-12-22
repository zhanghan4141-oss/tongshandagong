/* 数值梯度对拍（临时诊断脚本） */
'use strict';
const M=require('../ml/model.js');

// 极小网络 [2,3,1]
const m=M.makeMLP([2,3,1], 7);
const X=new Float32Array([0.5,-0.3, -0.7,0.2]);
const Y=new Float32Array([0.4,-0.6]);

function lossOf(model){
  // 手工实现前向+MSE（不依赖 trainBatch）
  let loss=0;
  for(let r=0;r<2;r++){
    const x=[X[r*2],X[r*2+1]];
    let a=x;
    for(let l=0;l<m.L;l++){
      const nIn=m.sizes[l],nOut=m.sizes[l+1],W=m.W[l],b=m.B[l];
      const z=[];
      for(let o=0;o<nOut;o++){
        let s=b[o];
        for(let i=0;i<nIn;i++) s+=W[o*nIn+i]*a[i];
        z.push((l<m.L-1&&s<0)?0:s);
      }
      a=z;
    }
    loss+=(a[0]-Y[r])**2;
  }
  return loss/2;
}

const base=lossOf(m);
// 复制权重做数值差分
function numGrad(eps){
  const g={W:m.W.map(w=>new Float32Array(w.length)), B:m.B.map(b=>new Float32Array(b.length))};
  for(let l=0;l<m.L;l++){
    for(let i=0;i<m.W[l].length;i++){
      const old=m.W[l][i];
      m.W[l][i]=old+eps; const lp=lossOf(m);
      m.W[l][i]=old-eps; const lm=lossOf(m);
      m.W[l][i]=old;
      g.W[l][i]=(lp-lm)/(2*eps);
    }
    for(let i=0;i<m.B[l].length;i++){
      const old=m.B[l][i];
      m.B[l][i]=old+eps; const lp=lossOf(m);
      m.B[l][i]=old-eps; const lm=lossOf(m);
      m.B[l][i]=old;
      g.B[l][i]=(lp-lm)/(2*eps);
    }
  }
  return g;
}
const ng=numGrad(1e-3);

// trainBatch 的解析梯度：手动复刻（从 trainBatch 提取）——这里直接调用 trainBatch 一步 lr=0 会更新吗？
// lr=0 时 Adam 不更新权重，但梯度只在内部。改为：拷贝模型，trainBatch 一步，再由 ΔW/Δlr 反推……不可靠。
// 直接给 model.js 加导出 trainBatchGrad？——这里用另一种办法：lr 极小做一步，Δw ≈ -lrT * m̂/(sqrt(v̂)+eps) ≈ -lr*sign(g)。
// 更直接：在本地重新实现解析梯度（同 trainBatch 逻辑）对拍数值梯度。
function anaGrad(){
  const L=m.L, sizes=m.sizes;
  const gW=m.W.map(w=>new Float32Array(w.length));
  const gB=m.B.map(b=>new Float32Array(b.length));
  const acts=[]; for(let l=0;l<L;l++) acts.push(new Float32Array(sizes[l+1]));
  const dCur=new Float32Array(sizes[L]);
  const dOut=[]; for(let l=0;l<L;l++) dOut.push(l>0?new Float32Array(sizes[l]):null);
  const B=2, IN=sizes[0];
  for(let r=0;r<B;r++){
    const xOff=r*IN;
    for(let l=0;l<L;l++){
      const nIn=sizes[l],nOut=sizes[l+1],W=m.W[l],b=m.B[l],z=acts[l];
      if(l===0){
        for(let o=0;o<nOut;o++){ let s=b[o]; for(let i=0;i<nIn;i++) s+=W[o*nIn+i]*X[xOff+i]; z[o]=(s<0)?0:s; }
      }else{
        const a=acts[l-1];
        for(let o=0;o<nOut;o++){ let s=b[o]; for(let i=0;i<nIn;i++) s+=W[o*nIn+i]*a[i]; z[o]=(l<L-1&&s<0)?0:s; }
      }
    }
    const yhat=acts[L-1][0], y=Y[r], e=yhat-y;
    dCur[0]=2*e/B;
    for(let l=L-1;l>=0;l--){
      const nIn=sizes[l],nOut=sizes[l+1],W=m.W[l],gw=gW[l],gb=gB[l];
      const d=(l===L-1)?dCur:dOut[l+1];
      const dNext=l>0?dOut[l]:null;
      if(dNext) dNext.fill(0,0,nIn);
      for(let o=0;o<nOut;o++){
        const dv=d[o];
        if(dv===0) continue;
        const off=o*nIn;
        gb[o]+=dv;
        if(l===0){ for(let i=0;i<nIn;i++) gw[off+i]+=dv*X[xOff+i]; }
        else{
          const aPrev=acts[l-1];
          for(let i=0;i<nIn;i++) gw[off+i]+=dv*aPrev[i];
          for(let i=0;i<nIn;i++) dNext[i]+=W[off+i]*dv;
        }
      }
      if(dNext){
        const zp=acts[l-1];
        for(let i=0;i<nIn;i++) if(zp[i]<=0) dNext[i]=0;
      }
    }
  }
  return {gW,gB};
}
const ag=anaGrad();

let worst=0, worstName='';
for(let l=0;l<m.L;l++){
  for(let i=0;i<ng.W[l].length;i++){
    const a=ag.gW[l][i], n=ng.W[l][i];
    const err=Math.abs(a-n)/Math.max(1e-6,Math.abs(n)+Math.abs(a));
    if(err>worst){ worst=err; worstName=`W${l}[${i}] ana=${a.toExponential(3)} num=${n.toExponential(3)}`; }
  }
  for(let i=0;i<ng.B[l].length;i++){
    const a=ag.gB[l][i], n=ng.B[l][i];
    const err=Math.abs(a-n)/Math.max(1e-6,Math.abs(n)+Math.abs(a));
    if(err>worst){ worst=err; worstName=`B${l}[${i}] ana=${a.toExponential(3)} num=${n.toExponential(3)}`; }
  }
}
console.log('数值梯度 vs 解析梯度 最大相对误差:', worst.toFixed(6));
console.log('最差项:', worstName);

// 再看 trainBatch 本身：lr 很小跑一步，权重变化方向应与 -grad 一致
const before=m.W.map(w=>Float32Array.from(w));
const adam={};
M.trainBatch(m, X, Y, 2, adam, 1e-4);
let worst2=0, name2='';
for(let l=0;l<m.L;l++) for(let i=0;i<before[l].length;i++){
  const dw=m.W[l][i]-before[l][i];
  const expect=-1e-4*ag.gW[l][i]; // Adam 首步近似 -lr*g/(|g|)≈-lr*sign(g)
  // 不精确对拍，只检查符号一致
  if(Math.abs(ag.gW[l][i])>1e-8 && dw*ag.gW[l][i]>0){ if(Math.abs(dw)>1e-12){ worst2=Math.max(worst2,1); name2=`W${l}[${i}] dw=${dw} grad=${ag.gW[l][i]}`; } }
}
console.log('trainBatch 更新方向反例:', worst2? name2 : '无（方向全部正确）');
console.log('lossOf(base)=', base);
